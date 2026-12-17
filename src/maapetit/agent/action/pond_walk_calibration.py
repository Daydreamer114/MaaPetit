"""Experimental pond walk calibration task (#768): calibrate, view or reset the walk model.

`calibrate` walks the pond white line the way pond fishing patrols it, without fishing, and measures the cruise
speeds on steady stretches, each the rest of a straight once the character is under way: walking only at first,
straight on to the first corner or end of the line and, after turning there, to the next, until
`STRETCHES_PER_GAIT` straights of normal walking were measured and their speeds agree (`_gait_done`: more are
measured while they do not); then sprinting on the straights as the patrol does, until the same holds for
normal sprinting. The median speed of each gait becomes its cruise speed. A gait is given up after
`MAX_STRAIGHTS_PER_GAIT` straights walked in its phase.

While a stretch of the gait being measured is under way without a unique speed yet, an extra frame or two
(`PROBES_WALK`, `PROBES_SPRINT`) is taken right before each patrol frame, `PROBE_INTERVAL_S` from one capture to
the next, the capture's own time included: pairs that short show the ground's shift outright even where it repeats
tile by tile, which pins the speed of the stretch (`pond_walk.cruise`). The walk model processes such a frame only
once the next one is in, so its own work does not widen the pair. The patrol then goes on at its own pace, the walk
model measuring the later pairs of the stretch by that speed. Calibrating, the walk model logs every frame pair:
how far apart, how long each capture took, how well the ground matched, and why a pair was not measured.

How the character starts and stops is not tried out on its own: the walk model keeps learning it from the
start-to-stop runs of this patrol and of pond fishing with the walk model on. The result goes to the same profile
pond fishing uses. `view` writes the saved profiles to the log file; `reset` deletes them.

The walk model is a tester's tool: its data (every stretch and run, the summary, the profiles) goes to the log
file only (`runtime.log(..., detail=True)`), which the client exports. The run log keeps what the operator must
act on: the start (hands off the keys), why the task stopped early, and where the data went.
"""
from __future__ import annotations

from typing import Any, Literal

from maa.custom_action import CustomAction

from maapetit.agent.action.inland_lake_fishing import (
    DEAD_END_CONFIRM_TICKS,
    _ContinuousLinePatrol,
    _resolve_inland_segmenter,
    _safe_is_sprinting,
)
from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.fishing_vision import FishingVision, ensure_fishing_rod_equipped
from maapetit.agent.game_view import DisplayProfile
from maapetit.agent.img_types import Frame
from maapetit.agent.inland_ai import InlandSegResult, normalize_inland_line_model
from maapetit.agent.navigation.controller import ForegroundInput, relative_camera
from maapetit.agent.navigation.line_contour import LineContour2DPlan, plan_white_line_contour_2d
from maapetit.agent.navigation.models import NavigationError
from maapetit.agent.pond_walk import Gait, PondWalkTracker
from maapetit.agent.pond_walk.profile import OUTDATED_NOTE, clear_all_profiles, list_profile_paths, read_profile
from maapetit.agent.pond_walk.report import GAIT_LABELS, profile_report_lines
from maapetit.agent.pond_walk.tracker import READY_CONFIDENCE
from maapetit.agent.registration import agent_action
from maapetit.agent.task_control import task_time

CalibrationAction = Literal["calibrate", "view", "reset"]
DEFAULT_MAX_SECONDS = 300.0
MIN_MAX_SECONDS = 45.0
MAX_MAX_SECONDS = 600.0
# Straights (steady stretches) to measure per gait at least; more while their speeds do not agree well enough
# for the gait's confidence to reach `READY_CONFIDENCE`.
STRETCHES_PER_GAIT = 2
# Extra frames taken right before each patrol frame until a stretch has its speed, walking and sprinting (a
# sprint stretch is shorter and its pairs farther apart); and the time (s) from one's capture returning to the
# next's, which keeps such a pair under half a tile at either gait while long enough to tell speeds apart (see the
# module docstring).
PROBES_WALK = 1
PROBES_SPRINT = 2
PROBE_INTERVAL_S = 0.08
# Give a gait up after this many straights walked in its phase without it calibrated (`counts.long_holds`).
MAX_STRAIGHTS_PER_GAIT = 6
# Give up on sprinting after more than this many patrol `Shift` taps without a frame showing sprint.
MAX_SPRINT_TOGGLES = 4
# Where the walk model's data is, for the run log.
LOG_FILE_HINT = "可在「设置 → 调试 → 导出日志」打包查看。"


def _normalize_action(raw: object) -> CalibrationAction:
    value = str(raw or "calibrate").strip().lower()
    if value == "view":
        return "view"
    if value == "reset":
        return "reset"
    return "calibrate"


def _view_profiles(runtime: Runtime) -> bool:
    """The profiles go to the log file only (a tester's tool); the run log just says how many and where."""
    paths = list_profile_paths()
    if not paths:
        runtime.log("还没有走路标定档案：开启鱼塘自动钓鱼的「走路标定（实验性）」或运行本任务的标定后会生成。")
        return True
    shown = broken = outdated = 0
    for path in paths:
        profile, reason = read_profile(path)
        if profile is None:
            broken += 1
            outdated += int(OUTDATED_NOTE in reason)
            runtime.log(f"{reason}：{path}", detail=True)
            continue
        shown += 1
        for line in profile_report_lines(profile, ready=READY_CONFIDENCE, path=path):
            runtime.log(line, detail=True)
    note = f"，另有 {broken} 份无法读取" if broken else ""
    if outdated:
        note += f"（其中 {outdated} 份是旧版标定，请重新运行走路标定）"
    runtime.log(f"已把 {shown} 份走路标定档案写入日志文件{note}；{LOG_FILE_HINT}")
    return True


def _reset_profiles(runtime: Runtime) -> bool:
    removed, failed = clear_all_profiles()
    if failed:
        runtime.log(f"重置走路标定失败：有 {len(failed)} 个档案未能删除。")
        return False
    if removed:
        runtime.log(f"已重置走路标定：删除 {len(removed)} 个档案，下次从默认模型重新学习。")
    else:
        runtime.log("还没有走路标定档案，无需重置。")
    return True


def _shows_sprint(runtime: Runtime, frame: Frame) -> bool:
    return _safe_is_sprinting(frame, horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0))


def _counts_text(tracker: PondWalkTracker) -> str:
    return "、".join(
        f"{GAIT_LABELS[g]} {tracker.cruise_count(g)} 段（置信度 {tracker.gait_confidence(g):.2f}）"
        for g in ("walk", "sprint")
    )


def _gait_done(tracker: PondWalkTracker, gait: Gait) -> bool:
    """`gait` is calibrated: at least `STRETCHES_PER_GAIT` of its stretches this time, and their speeds (with those
    the profile keeps) agree well enough for its confidence to reach `READY_CONFIDENCE`."""
    return tracker.cruise_count(gait) >= STRETCHES_PER_GAIT and tracker.gait_confidence(gait) >= READY_CONFIDENCE


def _give_up_text(tracker: PondWalkTracker, gait: Gait) -> str:
    """Why `gait` is given up after `MAX_STRAIGHTS_PER_GAIT` straights, and what comes of it."""
    label = GAIT_LABELS[gait]
    count = tracker.cruise_count(gait)
    if count < STRETCHES_PER_GAIT:
        short = "；直道太短跑不起来时常见" if gait == "sprint" else ""
        why = f"走了 {MAX_STRAIGHTS_PER_GAIT} 段直道仍未测出 {STRETCHES_PER_GAIT} 段{label}匀速（测了 {count} 段{short}）"
        then = "跳过奔跑的匀速标定。" if gait == "sprint" else f"走路标定提前结束；{LOG_FILE_HINT}"
    else:
        why = (
            f"走了 {MAX_STRAIGHTS_PER_GAIT} 段直道，{label}匀速测了 {count} 段，各段速度相差较大"
            f"（置信度 {tracker.gait_confidence(gait):.2f}，不足 {READY_CONFIDENCE:.2f}）"
        )
        then = "不再继续测奔跑。" if gait == "sprint" else f"走路标定提前结束；{LOG_FILE_HINT}"
    return f"{why}，{then}"


def _capture_timed(runtime: Runtime) -> tuple[Frame | None, float, float]:
    """A frame, how long the capture took (s), and when it returned (task clock)."""
    start = task_time.monotonic()
    frame = runtime.capture()
    returned = task_time.monotonic()
    return (frame, max(0.0, returned - start), returned)


def _probe(runtime: Runtime, tracker: PondWalkTracker, count: int) -> None:
    """`count` frames for the walk model alone right before the patrol's next one, `PROBE_INTERVAL_S` from each to
    the capture after it returning (the capture just taken stands for how long the next one takes). They are only
    noted: the walk model processes each when the next frame comes."""
    for _ in range(count):
        frame, capture_s, returned = _capture_timed(runtime)
        if frame is None:
            return
        tracker.note_capture(frame, capture_s=capture_s, probe=True)
        rest = PROBE_INTERVAL_S - (task_time.monotonic() - returned) - capture_s
        if rest > 0.0:
            runtime.sleep(rest)


def _probes_due(phase: Gait, patrol: _ContinuousLinePatrol, tracker: PondWalkTracker) -> int:
    """Extra frames before the patrol's next one: while a stretch of the gait being measured is under way
    without its speed yet."""
    if not patrol.walking or not tracker.cruise_needs_frames(phase):
        return 0
    return PROBES_WALK if phase == "walk" else PROBES_SPRINT


def run_pond_walk_calibration(
    runtime: Runtime,
    adapter: ForegroundInput,
    params: dict[str, Any],
) -> bool:
    max_seconds = DEFAULT_MAX_SECONDS
    try:
        max_seconds = float(params.get("max_seconds", DEFAULT_MAX_SECONDS))
    except (TypeError, ValueError):
        pass
    max_seconds = max(MIN_MAX_SECONDS, min(MAX_MAX_SECONDS, max_seconds))
    f_vision = FishingVision(
        fullscreen=runtime.display_profile == DisplayProfile.FULLSCREEN,
        horizontal_scale_fn=lambda: runtime.capture_horizontal_scale,
    )
    seg_model, active_model, _ = _resolve_inland_segmenter(
        normalize_inland_line_model(params.get("line_model")),
        inland_segmenter=None,
        fish_detector_fn=None,
        runtime=runtime,
    )
    patrol_ref: list[_ContinuousLinePatrol] = []

    def _segment(img: Frame) -> InlandSegResult | None:
        return seg_model.segment(img) if seg_model is not None else None

    def _plan(img: Frame, seg_res: InlandSegResult | None = None) -> LineContour2DPlan:
        sr = _segment(img) if seg_res is None else seg_res
        mask = sr.white_line_mask if (sr is not None and sr.white_line_px >= 600) else None
        return plan_white_line_contour_2d(
            img,
            seg_white_line_mask=mask,
            preferred_side_sign=patrol_ref[0].preferred_side_sign if patrol_ref else 0,
            fuse_cv_white_line=active_model == "v4",
        )

    patrol = _ContinuousLinePatrol(
        plan_fn=_plan,
        camera_move_fn=lambda *a, **kw: relative_camera(*a, **kw),
        dead_end_confirm_ticks=2 if active_model == "v4" else DEAD_END_CONFIRM_TICKS,
    )
    patrol_ref.append(patrol)
    tracker: PondWalkTracker | None = None
    try:
        if not ensure_fishing_rod_equipped(runtime, adapter, f_vision):
            runtime.log("走路标定需要和鱼塘自动钓鱼一样手持鱼竿站在白线上，未能装备鱼竿，标定停止。")
            return False
        ok, _, _, _ = patrol.startup(runtime, adapter, align_camera=True)
        if not ok:
            return False
        tracker = PondWalkTracker.for_runtime(runtime, mode="calibration")
        patrol.attach_walk_tracker(tracker)
        runtime.log(tracker.startup_line(), detail=True)
        runtime.log(
            f"走路标定开始：沿白线巡逻，先步行走 {STRETCHES_PER_GAIT} 段直道（走到拐角或终点为一段，转向或掉头后再走一段），"
            f"再在 {STRETCHES_PER_GAIT} 段直道上奔跑，测量匀速（各段速度相差较大时多走几段），最长 {max_seconds:.0f} 秒；"
            "请勿操作键鼠。"
        )
        deadline = task_time.monotonic() + max_seconds
        phase: Gait = "walk"
        # Straights walked before the phase began.
        phase_start = tracker.counts.long_holds
        # Patrol `Shift` taps to sprint since a frame last showed sprint.
        sprint_taps = 0
        while not runtime.stopped:
            if _gait_done(tracker, phase):
                if phase == "sprint":
                    break
                runtime.log(
                    f"步行匀速已测 {tracker.cruise_count('walk')} 段直道（置信度 {tracker.gait_confidence('walk'):.2f}），"
                    "开始在直道上奔跑。",
                    detail=True,
                )
                phase = "sprint"
                phase_start = tracker.counts.long_holds
                continue
            if tracker.counts.long_holds - phase_start >= MAX_STRAIGHTS_PER_GAIT:
                runtime.log(_give_up_text(tracker, phase))
                break
            if task_time.monotonic() >= deadline:
                runtime.log(
                    f"走路标定达到时长上限：匀速测了{_counts_text(tracker)}；每种步态至少 {STRETCHES_PER_GAIT} 段、"
                    f"置信度达到 {READY_CONFIDENCE:.2f} 才算标定完。"
                )
                break
            if tracker.failed:
                runtime.log(f"走路模型内部出错，走路标定提前结束；{LOG_FILE_HINT}")
                break
            _probe(runtime, tracker, _probes_due(phase, patrol, tracker))
            frame, capture_s, _ = _capture_timed(runtime)
            if frame is None:
                runtime.log("未获取到游戏画面，走路标定停止。")
                break
            tracker.note_capture(frame, capture_s=capture_s)
            seg_res = _segment(frame)
            plan = _plan(frame, seg_res)
            tracker.observe(frame, plan=plan, seg=seg_res, walking=patrol.walking, cam_px_per_deg=patrol.cam_px_per_deg)
            # The glow of every frame: a stretch counts for the gait its frames show.
            sprinting = _shows_sprint(runtime, frame)
            tracker.note_sprint_state(sprinting, frame=frame)
            if sprinting:
                sprint_taps = 0
            toggled_at, stopped_at = patrol.last_sprint_toggle_at, patrol.last_sprint_stop_at
            status, _ = patrol.step(
                runtime,
                adapter,
                frame,
                plan,
                now=task_time.monotonic(),
                align_camera=True,
                loop_at_end=True,
                has_fish_candidate=False,
                enable_sprint=phase == "sprint",
            )
            tracker.note_step(status)
            if phase == "sprint" and patrol.last_sprint_toggle_at != toggled_at and patrol.last_sprint_stop_at == stopped_at:
                # The patrol tapped `Shift` to sprint while walking; the next frames show whether it took.
                sprint_taps += 1
                if sprint_taps > MAX_SPRINT_TOGGLES:
                    runtime.log("多次按 Shift 都没有进入奔跑，跳过奔跑的匀速标定。")
                    break
            if status == "line_lost":
                runtime.log("看不到脚下的白线，走路标定提前结束。")
                break
            if status in ("route_end", "corner_needs_camera"):
                runtime.log("白线路线走到头了，走路标定提前结束。")
                break
        return not runtime.stopped
    except NavigationError as exc:
        if runtime.stopped:
            return False
        runtime.log(f"走路标定因操作异常停止：{exc}")
        return False
    finally:
        patrol.close(adapter)
        adapter.release()
        if tracker is not None:
            for line in tracker.finish_report():
                runtime.log(line, detail=True)
            runtime.log(f"走路标定结束，结果与每段匀速、每次起停的数据已写入日志文件；{LOG_FILE_HINT}", after_stop=True)


@agent_action("maapetit.pond_walk_calibration")
class PondWalkCalibrationAction(CustomAction):
    """Experimental: calibrate, view or reset the pond walk model (#768)."""

    def run(self, context, argv) -> bool:
        runtime = Runtime(context)
        params = parse_custom_param(argv.custom_action_param)
        action = _normalize_action(params.get("action"))
        if action == "view":
            return _view_profiles(runtime)
        if action == "reset":
            return _reset_profiles(runtime)
        adapter = runtime._foreground_input()
        return run_pond_walk_calibration(runtime, adapter, params)

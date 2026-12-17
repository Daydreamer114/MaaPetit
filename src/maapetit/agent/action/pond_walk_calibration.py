"""Experimental pond walk calibration task (#768): calibrate, view or reset the walk model.

`calibrate` walks the pond white line the way pond fishing patrols it, without fishing. Walking first: on long
straight stretches it stops and holds `W` for a set time from standing, with frames taken through each start
and stop. Then sprinting: the game only takes `Shift` while the character moves, so the patrol walks and
sprints as usual, and once a frame shows sprint on a long straight, the trial keeps on a set time more and lets
go, watching the glide from sprint speed to a stop. Everything it walks is learned from, and the result goes to
the same profile pond fishing uses with its walk model option on. `view` writes the saved profiles to the log
file; `reset` deletes them.

The walk model is a tester's tool: its data (every run, the summary, the profiles) goes to the log file only
(`runtime.log(..., detail=True)`), which the client exports. The run log keeps what the operator must act on:
the start (hands off the keys), why the task stopped early, and where the data went.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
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
from maapetit.agent.navigation.line_contour import (
    LineContour2DPlan,
    plan_white_line_contour_2d,
    white_line_corner_ahead_px,
)
from maapetit.agent.navigation.models import NavigationError
from maapetit.agent.pond_walk import Gait, PondWalkTracker
from maapetit.agent.pond_walk.profile import OUTDATED_NOTE, clear_all_profiles, list_profile_paths, read_profile
from maapetit.agent.pond_walk.report import profile_report_lines
from maapetit.agent.pond_walk.tracker import READY_CONFIDENCE
from maapetit.agent.registration import agent_action
from maapetit.agent.task_control import task_time

CalibrationAction = Literal["calibrate", "view", "reset"]
DEFAULT_MAX_SECONDS = 150.0
MIN_MAX_SECONDS = 45.0
MAX_MAX_SECONDS = 600.0
# Holds (s) tried from standing, each twice: short taps, the ramp up, and some cruise.
WALK_TRIAL_HOLDS_S: tuple[float, ...] = (0.05, 0.1, 0.16, 0.24, 0.34, 0.48, 0.65)
# How much longer (s) to keep sprinting once a frame shows sprint, before letting go, each twice.
SPRINT_TRIAL_EXTRA_S: tuple[float, ...] = (0.0, 0.15, 0.3)
TRIAL_REPEATS = 2
# A trial needs the line to run straight ahead of the feet for its distance (by the model so far) with room.
TRIAL_MAX_BEARING_DEG = 6.0
TRIAL_MAX_PREVIEW_DEG = 12.0
TRIAL_MAX_LINE_DIST_PX = 40.0
TRIAL_DISTANCE_MARGIN = 1.3
TRIAL_DISTANCE_SLACK_PX = 40.0
# A walk trial starts facing the camera's forward (no turn first): after a turn in place the patrol walks on
# before the next trial.
TRIAL_MAX_FACING_DEG = 3.0
# Frames while holding and gliding: one about every `TRIAL_FRAME_GAP_S`; a capture takes up to about this long.
TRIAL_FRAME_GAP_S = 0.05
CAPTURE_ALLOWANCE_S = 0.04
GLIDE_MAX_FRAMES = 16
# Extra wait after the model says the character stands, so the reference frame of a trial is taken at rest
# even while the model still under-estimates the glide; then frames until the walk model sees it still.
EXTRA_SETTLE_S = 0.15
SETTLE_MAX_FRAMES = 8
SETTLE_POLL_S = 0.03
# Give up on sprint trials after more than this many patrol `Shift` taps without a frame showing sprint.
MAX_SPRINT_TOGGLES = 4
# Patrol steps before the next walk trial once a frame at rest still showed sprint (the patrol leaves sprint
# while it walks: the game takes `Shift` only while the character moves).
WALK_ON_TICKS = 3
# Where the walk model's data is, for the run log.
LOG_FILE_HINT = "可在「设置 → 调试 → 导出日志」打包查看。"


@dataclass
class _Trial:
    gait: Gait
    hold_s: float


def _normalize_action(raw: object) -> CalibrationAction:
    value = str(raw or "calibrate").strip().lower()
    if value == "view":
        return "view"
    if value == "reset":
        return "reset"
    return "calibrate"


def _trial_queue() -> list[_Trial]:
    """Walk trials (`hold_s` from standing), then sprint trials (`hold_s` more once sprint shows)."""
    queue = [_Trial("walk", h) for _ in range(TRIAL_REPEATS) for h in WALK_TRIAL_HOLDS_S]
    queue += [_Trial("sprint", h) for _ in range(TRIAL_REPEATS) for h in SPRINT_TRIAL_EXTRA_S]
    return queue


def trial_fits(plan: LineContour2DPlan, distance_px: float) -> bool:
    """The line runs straight on ahead far enough for a trial of `distance_px` (screen px, forward)."""
    if not plan.found or plan.at_dead_end:
        return False
    if abs(plan.bearing_deg) > TRIAL_MAX_BEARING_DEG or abs(plan.preview_bearing_deg) > TRIAL_MAX_PREVIEW_DEG:
        return False
    if plan.dist_to_line_px > TRIAL_MAX_LINE_DIST_PX:
        return False
    need = distance_px * TRIAL_DISTANCE_MARGIN + TRIAL_DISTANCE_SLACK_PX
    if plan.reach_px < need:
        return False
    corner = white_line_corner_ahead_px(plan)
    return corner is None or corner >= need


def pick_trial(queue: list[_Trial], plan: LineContour2DPlan, tracker: PondWalkTracker) -> _Trial | None:
    """The first queued walk trial that fits the straight ahead, while the character faces the camera's forward."""
    if not queue or queue[0].gait != "walk":
        return None
    facing = tracker.facing_offset_deg
    if facing is None or facing > TRIAL_MAX_FACING_DEG:
        return None
    for trial in queue:
        if trial.gait != "walk":
            break
        if trial_fits(plan, tracker.hold_distance_px("walk", trial.hold_s)):
            return trial
    return None


def pick_sprint_trial(queue: list[_Trial], plan: LineContour2DPlan, tracker: PondWalkTracker) -> _Trial | None:
    """The first queued sprint trial whose extra sprint and glide (by the model so far) fit the straight ahead."""
    if not queue or queue[0].gait != "sprint":
        return None
    glide = tracker.stop_distance_px()
    speed = tracker.cruise_speed_px_s("sprint")
    for trial in queue:
        if trial.gait == "sprint" and trial_fits(plan, glide + speed * trial.hold_s):
            return trial
    return None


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


def _capture_observe(runtime: Runtime, tracker: PondWalkTracker) -> Frame | None:
    frame = runtime.capture()
    tracker.observe_capture(frame)
    return frame


def _shows_sprint(runtime: Runtime, frame: Frame) -> bool:
    return _safe_is_sprinting(frame, horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0))


def _settled_frame(runtime: Runtime, tracker: PondWalkTracker) -> Frame | None:
    """A frame with the character at rest: the open run waited out (the model's stop, or a glide seen going on
    past it) and frames taken until the walk model closes it."""
    if tracker.run_open:
        runtime.sleep(tracker.settle_wait_s() + EXTRA_SETTLE_S)
    frame: Frame | None = None
    for _ in range(SETTLE_MAX_FRAMES):
        frame = _capture_observe(runtime, tracker)
        if frame is None or runtime.stopped or not tracker.run_open:
            break
        runtime.sleep(max(SETTLE_POLL_S, tracker.settle_wait_s()))
    return frame


def _hold_forward(runtime: Runtime, adapter: ForegroundInput, tracker: PondWalkTracker, seconds: float) -> None:
    """Keep the held `W` down `seconds` more, taking a frame about every `TRIAL_FRAME_GAP_S`."""
    deadline = time.perf_counter() + max(0.0, seconds)
    while not runtime.stopped:
        left = deadline - time.perf_counter()
        if left <= 0.0:
            break
        if left > TRIAL_FRAME_GAP_S + CAPTURE_ALLOWANCE_S:
            adapter.wait(TRIAL_FRAME_GAP_S, restore=False)
            _capture_observe(runtime, tracker)
        else:
            adapter.wait(left, restore=False)


def _watch_glide(runtime: Runtime, tracker: PondWalkTracker) -> Frame | None:
    """Frames after letting go until the walk model sees the character stand still; the last one."""
    frame: Frame | None = None
    for _ in range(GLIDE_MAX_FRAMES):
        if runtime.stopped:
            break
        wait_s = tracker.settle_wait_s()
        runtime.sleep(min(TRIAL_FRAME_GAP_S, wait_s) if wait_s > 0.0 else 0.02)
        frame = _capture_observe(runtime, tracker)
        if not tracker.run_open:
            break
    return frame


def run_trial(
    runtime: Runtime,
    adapter: ForegroundInput,
    patrol: _ContinuousLinePatrol,
    tracker: PondWalkTracker,
    trial: _Trial,
) -> Literal["done", "sprint_on", "not_settled", "no_frame"]:
    """Walk trial: stand, take a reference frame, hold `W` for the trial and watch the glide to a stop."""
    patrol.stop_walk(adapter)
    ref = _settled_frame(runtime, tracker)
    if ref is None:
        return "no_frame"
    if tracker.run_open:
        # Still gliding by the frames: a press now would go on with that run, not start from standing.
        return "not_settled"
    if _shows_sprint(runtime, ref):
        # Walk trials walk; the game ignores `Shift` standing, so the patrol leaves sprint as it walks on.
        return "sprint_on"
    tracker.set_context("calibration")
    try:
        patrol.start_walk(adapter)
        _hold_forward(runtime, adapter, tracker, trial.hold_s)
    finally:
        patrol.stop_walk(adapter)
        tracker.set_context(None)
    patrol.walk_seconds += trial.hold_s
    _watch_glide(runtime, tracker)
    return "done"


def run_sprint_trial(
    runtime: Runtime,
    adapter: ForegroundInput,
    patrol: _ContinuousLinePatrol,
    tracker: PondWalkTracker,
    trial: _Trial,
) -> None:
    """Sprint trial, while the patrol sprints with `W` held: keep on `trial.hold_s` more, let go, watch the
    glide to a stop. The run (from the patrol's start through the `Shift` tap) counts as a calibration run."""
    tracker.set_run_category("calibration")
    try:
        _hold_forward(runtime, adapter, tracker, trial.hold_s)
    finally:
        patrol.stop_walk(adapter)
    patrol.walk_seconds += trial.hold_s
    last = _watch_glide(runtime, tracker)
    # Standing now: the patrol walks a few straight steps before it taps `Shift` again (the game takes it only
    # while the character moves), unless the frame at rest still shows sprint.
    patrol.straight_ticks = 0
    if last is not None:
        sprinting = _shows_sprint(runtime, last)
        patrol.currently_sprinting = sprinting
        tracker.note_sprint_state(sprinting, frame=last)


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
        queue = _trial_queue()
        walk_n = sum(1 for t in queue if t.gait == "walk")
        runtime.log(
            f"走路标定开始：沿白线走，在长直道上停下试走 {walk_n} 次步行，再在奔跑中松键 {len(queue) - walk_n} 次，"
            f"最长 {max_seconds:.0f} 秒；请勿操作键鼠。"
        )
        deadline = task_time.monotonic() + max_seconds
        # Patrol `Shift` taps to sprint since a frame last showed sprint.
        sprint_taps = 0
        sprint_announced = False
        walk_on_ticks = 0
        while not runtime.stopped and queue:
            if task_time.monotonic() >= deadline:
                runtime.log(f"走路标定达到时长上限，还有 {len(queue)} 次试走未完成。")
                break
            if tracker.failed:
                runtime.log(f"走路模型内部出错，走路标定提前结束；{LOG_FILE_HINT}")
                break
            frame = runtime.capture()
            if frame is None:
                runtime.log("未获取到游戏画面，走路标定停止。")
                break
            tracker.note_capture(frame)
            seg_res = _segment(frame)
            plan = _plan(frame, seg_res)
            tracker.observe(frame, plan=plan, seg=seg_res, walking=patrol.walking, cam_px_per_deg=patrol.cam_px_per_deg)
            phase = queue[0].gait
            if phase == "sprint":
                if not sprint_announced:
                    sprint_announced = True
                    runtime.log("步行试走完成，开始奔跑试走：沿线奔跑，在长直道上松键。", detail=True)
                if _shows_sprint(runtime, frame):
                    sprint_taps = 0
                    sprint_trial = pick_sprint_trial(queue, plan, tracker) if patrol.walking else None
                    if sprint_trial is not None:
                        # The HUD shows sprint: let the patrol and the walk model read it (no `Shift` tap).
                        patrol.sync_sprint(runtime, adapter, frame, task_time.monotonic(), want=True)
                        run_sprint_trial(runtime, adapter, patrol, tracker, sprint_trial)
                        queue.remove(sprint_trial)
                        runtime.log(
                            f"试走（奔跑中再跑 {sprint_trial.hold_s * 1000:.0f}ms 后松键）完成，还剩 {len(queue)} 次。",
                            detail=True,
                        )
                        continue
            else:
                trial = None
                if walk_on_ticks > 0:
                    walk_on_ticks -= 1
                elif not _shows_sprint(runtime, frame):
                    trial = pick_trial(queue, plan, tracker)
                if trial is not None:
                    result = run_trial(runtime, adapter, patrol, tracker, trial)
                    if result == "no_frame":
                        break
                    if result == "done":
                        queue.remove(trial)
                        runtime.log(
                            f"试走（步行按住 {trial.hold_s * 1000:.0f}ms）完成，还剩 {len(queue)} 次。", detail=True
                        )
                    elif result == "sprint_on":
                        walk_on_ticks = WALK_ON_TICKS
                    continue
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
                    runtime.log("多次按 Shift 都没有进入奔跑，跳过奔跑试走。")
                    queue = [t for t in queue if t.gait != "sprint"]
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
            runtime.log(f"走路标定结束，结果与每次起停的数据已写入日志文件；{LOG_FILE_HINT}", after_stop=True)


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

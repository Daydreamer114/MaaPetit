"""Experimental pond walk calibration task (#768): calibrate, view or reset the walk model.

`calibrate` walks the pond white line the way pond fishing patrols it, without fishing. On long straight
stretches it stops for trials: `W` held for a set time from standing, first walking, then with sprint on, with
frames taken through each start and stop. Everything it walks is learned from, and the result goes to the same
profile pond fishing uses with its walk model option on. `view` writes the saved profiles to the log file;
`reset` deletes them.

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
from maapetit.agent.pond_walk.profile import clear_all_profiles, list_profile_paths, read_profile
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
SPRINT_TRIAL_HOLDS_S: tuple[float, ...] = (0.1, 0.2, 0.32, 0.45)
TRIAL_REPEATS = 2
# A trial needs the line to run straight ahead of the feet for its distance (by the model so far) with room.
TRIAL_MAX_BEARING_DEG = 6.0
TRIAL_MAX_PREVIEW_DEG = 12.0
TRIAL_MAX_LINE_DIST_PX = 40.0
TRIAL_DISTANCE_MARGIN = 1.3
TRIAL_DISTANCE_SLACK_PX = 40.0
# Frames while holding and gliding: one about every `TRIAL_FRAME_GAP_S`; a capture takes up to about this long.
TRIAL_FRAME_GAP_S = 0.05
CAPTURE_ALLOWANCE_S = 0.04
GLIDE_MAX_FRAMES = 16
# Extra wait after the model says the character stands, so the reference frame of a trial is taken at rest
# even while the model still under-estimates the glide.
EXTRA_SETTLE_S = 0.15
# Give up on sprint trials after this many `Shift` taps did not show sprint on the HUD.
MAX_SPRINT_TOGGLES = 4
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
    queue = [_Trial("walk", h) for _ in range(TRIAL_REPEATS) for h in WALK_TRIAL_HOLDS_S]
    queue += [_Trial("sprint", h) for _ in range(TRIAL_REPEATS) for h in SPRINT_TRIAL_HOLDS_S]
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
    """The first queued trial of the current gait phase that fits the straight ahead."""
    if not queue:
        return None
    gait = queue[0].gait
    for trial in queue:
        if trial.gait != gait:
            break
        if trial_fits(plan, tracker.hold_distance_px(trial.gait, trial.hold_s)):
            return trial
    return None


def _view_profiles(runtime: Runtime) -> bool:
    """The profiles go to the log file only (a tester's tool); the run log just says how many and where."""
    paths = list_profile_paths()
    if not paths:
        runtime.log("还没有走路标定档案：开启鱼塘自动钓鱼的「走路标定（实验性）」或运行本任务的标定后会生成。")
        return True
    shown = broken = 0
    for path in paths:
        profile, reason = read_profile(path)
        if profile is None:
            broken += 1
            runtime.log(f"{reason}：{path}", detail=True)
            continue
        shown += 1
        for line in profile_report_lines(profile, ready=READY_CONFIDENCE, path=path):
            runtime.log(line, detail=True)
    note = f"，另有 {broken} 份无法读取" if broken else ""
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


def run_trial(
    runtime: Runtime,
    adapter: ForegroundInput,
    patrol: _ContinuousLinePatrol,
    tracker: PondWalkTracker,
    trial: _Trial,
) -> Literal["done", "sprint_toggled", "sprint_waiting", "no_frame"]:
    """Stand, take a reference frame, hold `W` for the trial and watch the glide to a stop."""
    patrol.stop_walk(adapter)
    if tracker.run_open:
        runtime.sleep(tracker.settle_wait_s() + EXTRA_SETTLE_S)
    ref = _capture_observe(runtime, tracker)
    if ref is None:
        return "no_frame"
    want_sprint = trial.gait == "sprint"
    if patrol.sync_sprint(runtime, adapter, ref, task_time.monotonic(), want=want_sprint):
        # Toggled just now: the next reference frame shows whether it took.
        return "sprint_toggled"
    if patrol.currently_sprinting != want_sprint:
        return "sprint_waiting"
    tracker.set_context("calibration")
    try:
        deadline = time.perf_counter() + trial.hold_s
        patrol.start_walk(adapter)
        while not runtime.stopped:
            left = deadline - time.perf_counter()
            if left <= 0.0:
                break
            if left > TRIAL_FRAME_GAP_S + CAPTURE_ALLOWANCE_S:
                adapter.wait(TRIAL_FRAME_GAP_S, restore=False)
                _capture_observe(runtime, tracker)
            else:
                adapter.wait(left, restore=False)
    finally:
        patrol.stop_walk(adapter)
        tracker.set_context(None)
    patrol.walk_seconds += trial.hold_s
    for _ in range(GLIDE_MAX_FRAMES):
        if runtime.stopped:
            break
        wait_s = tracker.settle_wait_s()
        runtime.sleep(min(TRIAL_FRAME_GAP_S, wait_s) if wait_s > 0.0 else 0.02)
        _capture_observe(runtime, tracker)
        if not tracker.run_open:
            break
    return "done"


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
            f"走路标定开始：沿白线走，在长直道上停下试走 {walk_n} 次步行、{len(queue) - walk_n} 次奔跑，"
            f"最长 {max_seconds:.0f} 秒；请勿操作键鼠。"
        )
        deadline = task_time.monotonic() + max_seconds
        sprint_toggles = 0
        sprint_announced = False
        while not runtime.stopped and queue:
            if task_time.monotonic() >= deadline:
                runtime.log(f"走路标定达到时长上限，还有 {len(queue)} 次试走未完成。")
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
            if phase == "sprint" and not sprint_announced:
                sprint_announced = True
                runtime.log("步行试走完成，开始奔跑试走。", detail=True)
            trial = pick_trial(queue, plan, tracker)
            if trial is not None:
                result = run_trial(runtime, adapter, patrol, tracker, trial)
                if result == "done":
                    queue.remove(trial)
                    if trial.gait == "sprint":
                        sprint_toggles = 0
                    runtime.log(
                        f"试走（{'奔跑' if trial.gait == 'sprint' else '步行'}按住 {trial.hold_s * 1000:.0f}ms）完成，"
                        f"还剩 {len(queue)} 次。",
                        detail=True,
                    )
                elif result == "sprint_toggled" and trial.gait == "sprint":
                    sprint_toggles += 1
                    if sprint_toggles > MAX_SPRINT_TOGGLES:
                        runtime.log("多次按 Shift 都没有进入奔跑，跳过奔跑试走。")
                        queue = [t for t in queue if t.gait != "sprint"]
                elif result == "no_frame":
                    break
                continue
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

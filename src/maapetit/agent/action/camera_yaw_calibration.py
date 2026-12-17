"""Experimental tasks: calibrate the camera's yaw against a straight white line, and clear it (issue #769).

The character stands on a straight stretch of white line. At the patrol's top-down pitch the camera turns in place
one full turn and then back and forth for the checks, reading the line's direction on screen after every move. The
line is fixed on the ground, so each reading gives the camera's yaw on the ground up to 180 deg
(`navigation.camera_yaw`):

1. a small move, doubled until it turns the camera a few degrees, gives a first estimate of counts per degree;
2. twelve ~30 deg moves round a full turn fit counts per degree and the ground foreshortening (a 16:9 frame at the
   top-down pitch reads ~0.75; a camera not at that pitch reads otherwise);
3. turns of ±90, ±180 and ±360 deg with the fit check it against the line and keep how far each missed;
4. the camera turns back to where it started.

The profile is saved per client resolution (`config/camera_yaw/<W>x<H>.json`) for the pond patrol's experimental
switch. Moves go out in pieces no larger than the patrol's measured turns use, so the calibration sees the camera
exactly as the patrol drives it.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from maa.custom_action import CustomAction

from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.img_types import Frame
from maapetit.agent.inland_ai import get_inland_segmenter
from maapetit.agent.navigation.camera_yaw import (
    AXIS_WINDOW_DEG,
    CAMERA_YAW_MAX_COUNTS_PER_DEG,
    CAMERA_YAW_MAX_FORESHORTENING,
    CAMERA_YAW_MIN_CONFIDENCE,
    CAMERA_YAW_MIN_COUNTS_PER_DEG,
    CAMERA_YAW_MIN_FORESHORTENING,
    FIT_FORESHORTENING_STEP,
    GROUND_FORESHORTENING,
    CameraYawProfile,
    CameraYawStore,
    LineAxis,
    YawFit,
    YawObservation,
    calibration_confidence,
    camera_yaw_resolution,
    clear_camera_yaw_files,
    current_pointer_settings,
    describe_camera_yaw_profile,
    fit_camera_yaw,
    ground_axis_to_screen_deg,
    measure_line_axis,
    now_text,
    screen_axis_to_ground_deg,
    wrap_axis_deg,
    wrap_deg,
)
from maapetit.agent.navigation.controller import ForegroundInput, relative_camera
from maapetit.agent.navigation.line_route import pitch_to_top_down
from maapetit.agent.navigation.models import NavigationError
from maapetit.agent.registration import agent_action
from maapetit.agent.tree_chopping_line import (
    GAME_DEFAULT_SUNRISE_H,
    GAME_DEFAULT_SUNSET_H,
    detect_route_line,
    game_hour_now,
    line_light,
    set_line_light,
)

# As the patrol's measured turns (`PIVOT_ONE_SHOT_PIECE_DX`, `PIVOT_ONE_SHOT_PIECE_GAP_S`).
CALIB_PIECE_DX: int = 300
CALIB_PIECE_GAP_S: float = 0.03
# The patrol's turn-in-place readings showed no dependence on settling between 0.26 and 0.6 s (#758 traces).
CALIB_SETTLE_S: float = 0.30
CALIB_RECAPTURE_S: float = 0.12
CALIB_MAX_CAPTURES: int = 5
# Two captures in a row agreeing this closely: the camera has stopped.
CALIB_AGREE_DEG: float = 0.4
BOOTSTRAP_DX: int = 60
BOOTSTRAP_MAX_DX: int = 1920
BOOTSTRAP_MIN_TURN_DEG: float = 3.0
# A first move of `BOOTSTRAP_DX` turns at most 40 deg at the most sensitive camera accepted.
BOOTSTRAP_WINDOW_DEG: float = 45.0
SWEEP_STEP_DEG: float = 30.0
SWEEP_STEPS: int = 12
SWEEP_MIN_READINGS: int = 9
CHECK_TURNS_DEG: tuple[float, ...] = (90.0, 180.0, 360.0)
RETURN_ALIGN_MIN_DEG: float = 0.5
SEG_MIN_LINE_PX: int = 600

LineMaskFn = Callable[[Frame], Frame | None]


@dataclass(frozen=True)
class CameraYawCalibrationResult:
    ok: bool
    reason: str
    profile: CameraYawProfile | None = None


class _CalibrationFailed(Exception):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


class _Stopped(Exception):
    pass


def default_line_mask_fn() -> LineMaskFn:
    """White-line mask as the pond patrol reads it: the line segmenter, else the color detector."""
    seg = get_inland_segmenter()

    def _mask(frame: Frame) -> Frame | None:
        if seg is not None:
            res = seg.segment(frame)
            if res is not None and res.white_line_px >= SEG_MIN_LINE_PX:
                return res.white_line_mask
        return detect_route_line(frame)

    return _mask


class _Session:
    """Camera moves sent so far and the line readings taken after them."""

    def __init__(self, runtime: Runtime, move_fn: Callable[..., object], mask_fn: LineMaskFn) -> None:
        self.rt = runtime
        self.move = move_fn
        self.mask_fn = mask_fn
        self.counts = 0
        self.readings: list[YawObservation] = []
        # Counts per degree as far as known, to turn back if the calibration fails on the way.
        self.estimate: float | None = None

    def turn(self, dx: int) -> None:
        """Turn the camera by `dx` counts, in pieces of at most `CALIB_PIECE_DX`, and let it settle."""
        sign = 1 if dx > 0 else -1
        left = abs(int(dx))
        sent = 0
        while left > 0:
            if self.rt.stopped:
                self.counts += sign * sent
                raise _Stopped()
            if sent:
                self.rt.sleep(CALIB_PIECE_GAP_S)
            piece = min(CALIB_PIECE_DX, left)
            if self.move(self.rt.controller, sign * piece, 0) is False:
                raise _CalibrationFailed(
                    "camera_input",
                    "镜头旋转标定失败：镜头移动没有发出（游戏窗口可能不在前台）。请让游戏窗口保持在前台后重试。",
                )
            sent += piece
            left -= piece
        self.counts += sign * sent
        self.rt.sleep(CALIB_SETTLE_S)

    def read(self, expect_screen_deg: float | None, window_deg: float = AXIS_WINDOW_DEG) -> LineAxis | None:
        """The line's axis once the camera has stopped: two captures in a row that agree."""
        last: LineAxis | None = None
        for i in range(CALIB_MAX_CAPTURES):
            if self.rt.stopped:
                raise _Stopped()
            if i:
                self.rt.sleep(CALIB_RECAPTURE_S)
            frame = self.rt.capture()
            mask = self.mask_fn(frame) if frame is not None else None
            axis = (
                measure_line_axis(mask, expect_screen_deg=expect_screen_deg, window_deg=window_deg)
                if mask is not None
                else None
            )
            if axis is None:
                last = None
                continue
            if last is not None:
                diff = wrap_axis_deg(axis.screen_deg - last.screen_deg)
                if abs(diff) <= CALIB_AGREE_DEG:
                    return replace(axis, screen_deg=wrap_axis_deg(last.screen_deg + 0.5 * diff))
            last = axis
        return None

    def record(self, axis: LineAxis) -> None:
        self.readings.append(YawObservation(counts=self.counts, screen_deg=axis.screen_deg))

    def expected_screen_deg(self, counts_per_deg: float, foreshortening: float) -> float:
        """Where the line should read now, from the last reading and the counts sent since."""
        last = self.readings[-1]
        ground = screen_axis_to_ground_deg(last.screen_deg, foreshortening=foreshortening)
        ground -= (self.counts - last.counts) / counts_per_deg
        return ground_axis_to_screen_deg(ground, foreshortening=foreshortening)

    def turn_back(self) -> None:
        """Best effort, after a failure: turn back to about where the camera started."""
        if self.estimate is None or self.counts == 0:
            return
        back = -wrap_deg(self.counts / self.estimate)
        dx = int(round(back * self.estimate))
        if dx == 0:
            return
        try:
            self.turn(dx)
        except (_Stopped, _CalibrationFailed):
            pass


def _lost_line(stage: str) -> _CalibrationFailed:
    return _CalibrationFailed(
        "lost_line",
        f"镜头旋转标定失败：{stage}时看不清脚下的白线。请站在一段笔直白线的中间（离拐角至少两格、"
        "附近没有树冠遮挡），标定期间不要移动鼠标，然后重试。",
    )


def _bootstrap(session: _Session, start: LineAxis) -> float:
    """Counts per degree from small moves, doubled until one turns the camera a few degrees."""
    dx = BOOTSTRAP_DX
    prev = start
    while True:
        session.turn(dx)
        axis = session.read(prev.screen_deg, BOOTSTRAP_WINDOW_DEG)
        if axis is None:
            raise _lost_line("开始转动")
        session.record(axis)
        turned = -wrap_axis_deg(
            screen_axis_to_ground_deg(axis.screen_deg) - screen_axis_to_ground_deg(prev.screen_deg)
        )
        if abs(turned) >= BOOTSTRAP_MIN_TURN_DEG:
            if turned < 0.0:
                raise _CalibrationFailed(
                    "inverted",
                    "镜头旋转标定失败：鼠标右移时镜头向左转。请在游戏设置中关闭镜头水平反转后重试。",
                )
            session.estimate = dx / turned
            return dx / turned
        if dx >= BOOTSTRAP_MAX_DX:
            raise _CalibrationFailed(
                "no_turn",
                "镜头旋转标定失败：移动鼠标后镜头几乎没有转动。请确认游戏窗口在前台、没有打开菜单或对话框，"
                "游戏内镜头灵敏度不是最低后重试。",
            )
        dx *= 2
        prev = axis


def _sweep(session: _Session, guess: float) -> YawFit:
    """Readings round a full turn in ~30 deg moves, fitted."""
    step = max(1, int(round(SWEEP_STEP_DEG * guess)))
    estimate = guess
    good = 0
    for _ in range(SWEEP_STEPS):
        session.turn(step)
        axis = session.read(session.expected_screen_deg(estimate, GROUND_FORESHORTENING))
        if axis is None:
            continue
        session.record(axis)
        good += 1
        fit = fit_camera_yaw(session.readings, counts_per_deg_guess=estimate, foreshortening=GROUND_FORESHORTENING)
        if fit is not None:
            estimate = fit.counts_per_deg
            session.estimate = estimate
    if good < SWEEP_MIN_READINGS:
        raise _lost_line("转动一圈")
    fit = fit_camera_yaw(session.readings, counts_per_deg_guess=estimate)
    if fit is None:
        raise _CalibrationFailed(
            "inconsistent",
            "镜头旋转标定失败：转动一圈的读数前后不一致（可能有人移动了鼠标，或脚下不是笔直白线）。请站在白线直段中间重试。",
        )
    return fit


def _verify(session: _Session, fit: YawFit) -> dict[str, float]:
    """Turn ±90, ±180 and ±360 deg with the fit; how far past (positive) or short of each turn the camera went."""
    k = fit.foreshortening
    session.estimate = fit.counts_per_deg
    if session.readings[-1].counts != session.counts:
        # The last sweep move went unread: read where the camera is now.
        axis = session.read(session.expected_screen_deg(fit.counts_per_deg, k))
        if axis is None:
            raise _lost_line("检验转动")
        session.record(axis)
    checks: dict[str, float] = {}
    for target in CHECK_TURNS_DEG:
        for sign in (1, -1):
            before = session.readings[-1]
            session.turn(sign * int(round(target * fit.counts_per_deg)))
            axis = session.read(session.expected_screen_deg(fit.counts_per_deg, k))
            if axis is None:
                raise _lost_line(f"检验转动 {target:.0f}°")
            session.record(axis)
            change = screen_axis_to_ground_deg(axis.screen_deg, foreshortening=k) - screen_axis_to_ground_deg(
                before.screen_deg, foreshortening=k
            )
            predicted = -sign * target
            turned = -(predicted + wrap_axis_deg(change - predicted))
            checks[f"{'+' if sign > 0 else '-'}{target:.0f}"] = sign * turned - target
    return checks


def _return_to_start(session: _Session, profile: CameraYawProfile, start: LineAxis) -> None:
    """Turn back to the yaw the camera started at."""
    back = -wrap_deg(profile.deg_for_counts(session.counts))
    dx = profile.counts_for_deg(back)
    if dx != 0:
        session.turn(dx)
    axis = session.read(start.screen_deg)
    if axis is None:
        return
    k = profile.foreshortening
    miss = wrap_axis_deg(
        screen_axis_to_ground_deg(axis.screen_deg, foreshortening=k)
        - screen_axis_to_ground_deg(start.screen_deg, foreshortening=k)
    )
    if abs(miss) >= RETURN_ALIGN_MIN_DEG:
        session.turn(profile.counts_for_deg(miss))


def _check_range(counts_per_deg: float) -> float:
    if not CAMERA_YAW_MIN_COUNTS_PER_DEG <= counts_per_deg <= CAMERA_YAW_MAX_COUNTS_PER_DEG:
        raise _CalibrationFailed(
            "out_of_range",
            f"镜头旋转标定失败：测得每度 {counts_per_deg:.1f} 计数，超出支持范围"
            f"（{CAMERA_YAW_MIN_COUNTS_PER_DEG:g}–{CAMERA_YAW_MAX_COUNTS_PER_DEG:g}）。请调整游戏内镜头灵敏度后重试。",
        )
    return counts_per_deg


def _check_pitch(foreshortening: float) -> None:
    """A foreshortening at the edge of the range searched: the camera is not at the top-down pitch."""
    edge = 1.5 * FIT_FORESHORTENING_STEP
    if (
        foreshortening <= CAMERA_YAW_MIN_FORESHORTENING + edge
        or foreshortening >= CAMERA_YAW_MAX_FORESHORTENING - edge
    ):
        raise _CalibrationFailed(
            "pitch",
            f"镜头旋转标定失败：地面透视压缩读数异常（{foreshortening:.2f}），镜头可能没有处于最大俯视角度。"
            "请关闭菜单、不要拉近镜头后重试。",
        )


def _format_checks(checks: dict[str, float]) -> str:
    parts = []
    for target in CHECK_TURNS_DEG:
        plus, minus = checks.get(f"+{target:.0f}"), checks.get(f"-{target:.0f}")
        if plus is None or minus is None:
            continue
        parts.append(f"±{target:.0f}° {plus:+.1f}°/{minus:+.1f}°")
    return "，".join(parts)


def run_camera_yaw_calibration(
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    line_mask_fn: LineMaskFn | None = None,
    camera_move_fn: Callable[..., object] | None = None,
    store: CameraYawStore | None = None,
) -> CameraYawCalibrationResult:
    """Calibrate the camera's yaw on the straight white line under the character and save the profile."""
    move_fn: Callable[..., object] = relative_camera if camera_move_fn is None else camera_move_fn
    mask_fn = default_line_mask_fn() if line_mask_fn is None else line_mask_fn
    set_line_light(line_light(game_hour_now(), GAME_DEFAULT_SUNRISE_H, GAME_DEFAULT_SUNSET_H))
    runtime.log(
        "镜头旋转标定开始：请让角色站在笔直白线的中间，标定期间不要移动鼠标；"
        "镜头会原地转一圈，再来回转 90°、180°、360° 检验，最后转回原朝向。"
    )
    session = _Session(runtime, move_fn, mask_fn)
    try:
        pitch_to_top_down(runtime, adapter, camera_move_fn=move_fn)
        if runtime.stopped:
            raise _Stopped()
        start = session.read(None)
        if start is None:
            raise _CalibrationFailed(
                "no_line",
                "镜头旋转标定失败：未在角色脚下找到笔直的白线。请站到鱼塘白线（耕种土路 + 绿茵场印花）"
                "一段直线的中间，离拐角至少两格、附近没有树冠遮挡后重试。",
            )
        session.record(start)
        resolution = camera_yaw_resolution(runtime)
        if resolution is None:
            raise _CalibrationFailed("resolution", "镜头旋转标定失败：未能确定游戏画面分辨率。")
        target = CameraYawStore(resolution) if store is None else store
        previous, _ = target.inspect()
        if previous is not None:
            runtime.log(f"当前已有镜头旋转标定：{describe_camera_yaw_profile(previous)}；本次重新标定。")
        guess = _check_range(_bootstrap(session, start))
        fit = _sweep(session, guess)
        _check_pitch(fit.foreshortening)
        checks = _verify(session, fit)
        final = fit_camera_yaw(session.readings, counts_per_deg_guess=fit.counts_per_deg) or fit
        _check_range(final.counts_per_deg)
        _check_pitch(final.foreshortening)
        confidence = calibration_confidence(final.rel_err, [v / float(key[1:]) for key, v in checks.items()])
        viewport = getattr(runtime, "frame_viewport", None)
        content_size = getattr(viewport, "content_size", None)
        detected = getattr(viewport, "detected_profile", None)
        now = now_text()
        profile = CameraYawProfile(
            counts_per_deg=final.counts_per_deg,
            foreshortening=final.foreshortening,
            confidence=confidence,
            residual_deg=final.residual_deg,
            samples=final.used,
            checks=checks,
            calibrated_counts_per_deg=final.counts_per_deg,
            resolution=resolution,
            content_size=(int(content_size[0]), int(content_size[1])) if content_size is not None else None,
            display=str(getattr(detected, "value", "") or ""),
            pointer=current_pointer_settings(),
            calibrated_at=now,
            updated_at=now,
        )
        _return_to_start(session, profile, start)
    except _Stopped:
        return CameraYawCalibrationResult(False, "stopped")
    except _CalibrationFailed as exc:
        runtime.log(exc.message)
        session.turn_back()
        return CameraYawCalibrationResult(False, exc.reason)

    summary = (
        f"每度 {profile.counts_per_deg:.2f} 计数（地面透视压缩 {profile.foreshortening:.3f}，"
        f"读数残差 {profile.residual_deg:.2f}°，置信度 {profile.confidence:.0%}）；"
        f"按标定转动的偏差：{_format_checks(checks)}"
    )
    if profile.confidence < CAMERA_YAW_MIN_CONFIDENCE:
        runtime.log(
            f"镜头旋转标定未保存：{summary}，误差过大。请确认角色站在笔直白线中间、标定期间没有移动鼠标后重试。"
        )
        return CameraYawCalibrationResult(False, "low_confidence", profile)
    if not target.save(profile):
        runtime.log("镜头旋转标定失败：标定结果无法写入 config/camera_yaw/，请检查数据目录是否可写。")
        return CameraYawCalibrationResult(False, "save_failed", profile)
    change = ""
    if previous is not None and previous.counts_per_deg > 0.0:
        change = f"；上次为每度 {previous.counts_per_deg:.2f} 计数（{profile.counts_per_deg / previous.counts_per_deg - 1.0:+.1%}）"
    runtime.log(
        f"镜头旋转标定完成（{resolution[0]}×{resolution[1]}）：{summary}{change}。"
        "已保存；在鱼塘自动钓鱼中开启「镜头旋转标定（实验）」后使用。"
    )
    return CameraYawCalibrationResult(True, "", profile)


@agent_action("maapetit.camera_yaw_calibration")
class CameraYawCalibrationAction(CustomAction):
    """Calibrate mouse counts per degree of camera yaw on a straight white line (experimental)."""

    def run(self, context, argv) -> bool:
        del argv
        runtime = Runtime(context)
        adapter = runtime._foreground_input()
        try:
            return run_camera_yaw_calibration(runtime, adapter).ok
        except NavigationError as exc:
            if not runtime.stopped:
                runtime.log(f"镜头旋转标定因操作异常停止：{exc}")
            return False
        finally:
            adapter.release()


@agent_action("maapetit.clear_camera_yaw_calibration")
class ClearCameraYawCalibrationAction(CustomAction):
    """Delete the saved camera yaw calibration for every resolution."""

    def run(self, context, argv) -> bool:
        del argv
        runtime = Runtime(context)
        removed, failed = clear_camera_yaw_files()
        if failed:
            runtime.log(f"清除镜头旋转标定失败：{len(failed)} 个文件未能删除。")
            return False
        if removed:
            runtime.log(f"已清除镜头旋转标定：共删除 {len(removed)} 个文件。")
        else:
            runtime.log("未找到镜头旋转标定，无需清除。")
        return True

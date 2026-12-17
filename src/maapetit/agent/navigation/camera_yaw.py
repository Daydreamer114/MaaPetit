"""Camera yaw calibration: mouse counts per degree of in-game camera yaw (issue #769, experimental).

The pond patrol turns the camera with relative mouse moves (`relative_camera`, in counts). How far a count turns it
depends on the in-game camera sensitivity, and on the Windows pointer settings if the game reads the cursor instead
of raw input; the physical mouse's DPI never applies, since the moves are injected. The patrol used to learn it
afresh in every session from its own turns in place, and turned with fixed guesses until it had three of them. This
module measures it once against an absolute reference, a straight white line under the character, keeps it per
client resolution, and refines it from the patrol's turns in place.

Angles here are yaw on the ground, relative to the camera: 0 straight ahead (up the screen), positive to the right,
as `plan_white_line_contour_2d` reports `bearing_deg`. At the patrol's top-down pitch the ground is foreshortened
vertically (a tile 100 px wide is 75 px tall), so a screen direction maps to a ground one through
`GROUND_FORESHORTENING`. A positive `dx` turns the camera right, so a bearing on the ground falls by
`deg_for_counts(dx)`.

Registration-free module safe to import from actions and unit tests.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
import functools
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
from typing import Any, Literal

import cv2
import numpy as np
import numpy.typing as npt

from maapetit.agent.img_types import Frame
from maapetit.agent.tree_chopping_vision import (
    GRID_STEP_X,
    GRID_STEP_Y,
    PLAYER_TILE_CENTER_XY,
    build_player_sprite_mask,
)

# A tile is `GRID_STEP_X` px wide and `GRID_STEP_Y` px tall on screen at the top-down pitch.
GROUND_FORESHORTENING: float = GRID_STEP_Y / GRID_STEP_X

CAMERA_YAW_PROFILE_VERSION: int = 1
CAMERA_YAW_PITCH: str = "top_down"
# The same sane range the patrol accepts for a turn-in-place sample.
CAMERA_YAW_MIN_COUNTS_PER_DEG: float = 1.5
CAMERA_YAW_MAX_COUNTS_PER_DEG: float = 60.0
CAMERA_YAW_MIN_FORESHORTENING: float = 0.55
CAMERA_YAW_MAX_FORESHORTENING: float = 0.95
# Confidence falls to 0 at this relative error of `counts_per_deg` (a 90 deg turn ~2.7 deg off); a profile is used
# from half of it (~1.5 %, a 90 deg turn ~1.4 deg off: the patrol finishes a turn within 3 deg of the line).
CAMERA_YAW_REL_ERR_SCALE: float = 0.03
CAMERA_YAW_MIN_CONFIDENCE: float = 0.5

# Refinement from the patrol's turns in place. On the #758 patrol traces (346 standing turns with the character
# within 25 px of the line before and after) a turn read 18.18 counts/deg against 18.25 from a least-squares fit of
# all of them, and the median of 8 turns in a row stayed within 4 % of it; with the character farther off the line
# the planner's look-ahead point moves with the camera and medians of 8 strayed up to 15 %.
LEARN_MIN_DX: int = 40
LEARN_MAX_DIST_PX: float = 25.0
LEARN_MAX_BEARING_DEG: float = 75.0
LEARN_MIN_TURN_DEG: float = 4.0
LEARN_MAX_SAMPLES: int = 400
# A session whose turns disagree with the profile by more than this is not using the calibrated camera (sensitivity
# or pointer settings changed): it falls back to its own measure and leaves the profile alone.
MISMATCH_MIN_SAMPLES: int = 8
MISMATCH_MAX_REL: float = 0.08
# A session moves the profile toward its own median by `n / (n + MERGE_PRIOR_SAMPLES)` of the way, at most
# `MERGE_MAX_STEP`, and never farther than `MERGE_MAX_DRIFT` from the calibrated value.
MERGE_MIN_SAMPLES: int = 8
MERGE_PRIOR_SAMPLES: float = 40.0
MERGE_MAX_STEP: float = 0.01
MERGE_MAX_DRIFT: float = 0.03

# Line axis measurement: white-line pixels in a ring around the feet, in ground px (screen `y` unfolded by
# `GROUND_FORESHORTENING`). The whole ring stays on screen and clear of the HUD at any yaw, so the camera turning in
# place shows the same stretch of line at every angle.
AXIS_INNER_PX: float = 60.0
AXIS_OUTER_PX: float = 330.0
# A line ~10-20 px wide seen over ~400 px of screen is thousands of pixels; a few hundred is a fragment.
AXIS_MIN_PIXELS: int = 400
AXIS_MIN_SPAN_PX: float = 120.0
# Half-width of the band around the line's center (screen px): the line is ~20 px wide across, ~15 px when level.
AXIS_BAND_PX: float = 11.0
# The line must pass this close to the feet (screen px, across it).
AXIS_MAX_OFFSET_PX: float = 60.0
AXIS_WINDOW_DEG: float = 20.0
# Both ends of the stretch (either side of the feet) must run the same way: a corner in the ring bends it.
AXIS_HALF_MIN_PIXELS: int = 200
AXIS_HALF_MIN_SPAN_PX: float = 60.0
AXIS_MAX_BEND_DEG: float = 4.0
# Hats, hair, wings and held items stick out above the sprite rectangle and segment as pale ribbon (line_contour's
# outfit zone, issues #554, #598, #619).
_OUTFIT_HALF_W_PX: float = 70.0
_OUTFIT_TOP_PX: float = 175.0
_OUTFIT_BOTTOM_PX: float = 15.0
_REF_W, _REF_H = 1280, 720

# Fit: the foreshortening searched, and residuals dropped as outliers.
FIT_MIN_OBSERVATIONS: int = 4
FIT_FORESHORTENING_STEP: float = 0.0025
FIT_OUTLIER_MIN_DEG: float = 0.75
FIT_OUTLIER_SIGMA: float = 4.0
FIT_MIN_KEEP_FRACTION: float = 0.75

CameraYawStatus = Literal["ok", "missing", "invalid", "low_confidence", "pointer_changed"]


def wrap_deg(deg: float) -> float:
    """`deg` folded into [-180, 180)."""
    return (float(deg) + 180.0) % 360.0 - 180.0


def wrap_axis_deg(deg: float) -> float:
    """An undirected axis `deg` folded into [-90, 90)."""
    return (float(deg) + 90.0) % 180.0 - 90.0


def ground_bearing_deg(dx: float, dy: float, *, foreshortening: float = GROUND_FORESHORTENING) -> float:
    """Ground yaw of the screen vector `(dx, dy)` (`dy` down): 0 straight ahead, positive to the right, ±180 behind."""
    return math.degrees(math.atan2(float(dx), -float(dy) / float(foreshortening)))


def leg_bearing_deg(slope: float, side: int, *, foreshortening: float = GROUND_FORESHORTENING) -> float:
    """Ground yaw of a leg running at screen slope `slope` (dy/dx) toward `side` (+1 right, -1 left).

    For the leg past a corner ahead (`white_line_corner_leg_slope`): a level leg is ±90, one rising up the screen
    lies ahead of the side (under 90), one falling toward the feet behind it.
    """
    s = 1.0 if side >= 0 else -1.0
    return ground_bearing_deg(s, s * float(slope), foreshortening=foreshortening)


def screen_axis_to_ground_deg(screen_deg: float, *, foreshortening: float = GROUND_FORESHORTENING) -> float:
    """Ground axis, in [-90, 90), of a line at screen angle `screen_deg` (0 up the screen, positive clockwise)."""
    r = math.radians(float(screen_deg))
    return wrap_axis_deg(ground_bearing_deg(math.sin(r), -math.cos(r), foreshortening=foreshortening))


def ground_axis_to_screen_deg(ground_deg: float, *, foreshortening: float = GROUND_FORESHORTENING) -> float:
    """Screen angle, in [-90, 90), of a line whose ground axis is `ground_deg` (inverse of the above)."""
    r = math.radians(float(ground_deg))
    return wrap_axis_deg(math.degrees(math.atan2(math.sin(r), float(foreshortening) * math.cos(r))))


def reproject_bearing_deg(bearing_deg: float, foreshortening: float) -> float:
    """A planner bearing (read with `GROUND_FORESHORTENING`) re-read with another `foreshortening`."""
    r = math.radians(float(bearing_deg))
    return math.degrees(math.atan2(math.sin(r), GROUND_FORESHORTENING * math.cos(r) / float(foreshortening)))


@dataclass(frozen=True)
class CameraYawProfile:
    """Mouse counts per degree of camera yaw at the patrol's top-down pitch, for one client resolution."""

    counts_per_deg: float
    foreshortening: float = GROUND_FORESHORTENING
    confidence: float = 1.0
    # Robust spread of the calibration's line readings about the fit.
    residual_deg: float = 0.0
    samples: int = 0
    # Verification turns ("+90", "-180", ...): how far past (positive) or short of the turn the camera went, the
    # fixed error a turn of that size keeps.
    checks: dict[str, float] = field(default_factory=dict)
    # The calibration's own value; refinement keeps within `MERGE_MAX_DRIFT` of it.
    calibrated_counts_per_deg: float | None = None
    resolution: tuple[int, int] | None = None
    content_size: tuple[int, int] | None = None
    display: str = ""
    # Windows pointer speed (1-20) and "Enhance pointer precision" when calibrated, if known.
    pointer: tuple[int, bool] | None = None
    calibrated_at: str = ""
    updated_at: str = ""
    refined_sessions: int = 0
    refined_samples: int = 0

    def counts_for_deg(self, deg: float) -> int:
        """Signed `dx` (mouse counts) that turns the camera by `deg` (positive: to the right)."""
        return int(round(float(deg) * self.counts_per_deg))

    def deg_for_counts(self, counts: float) -> float:
        """Camera yaw in degrees (positive: to the right) that a `dx` of `counts` turns."""
        return float(counts) / self.counts_per_deg


def camera_yaw_directory() -> Path:
    from maapetit.agent.runtime_paths import data_directory
    from maapetit.paths import app_root

    return data_directory(app_root()) / "config" / "camera_yaw"


def clear_camera_yaw_files(root: Path | None = None) -> tuple[list[Path], list[Path]]:
    """Delete every saved camera yaw profile; returns `(removed, failed)`."""
    folder = camera_yaw_directory() if root is None else Path(root)
    if not folder.is_dir():
        return [], []
    removed: list[Path] = []
    failed: list[Path] = []
    for path in sorted(folder.glob("*.json")):
        if not path.is_file():
            continue
        try:
            path.unlink()
        except OSError:
            failed.append(path)
        else:
            removed.append(path)
    return removed, failed


def current_pointer_settings() -> tuple[int, bool] | None:
    """Windows pointer speed (1-20) and whether "Enhance pointer precision" is on; `None` elsewhere or unreadable."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        user32 = ctypes.windll.user32
        speed = ctypes.c_int(0)
        if not user32.SystemParametersInfoW(0x0070, 0, ctypes.byref(speed), 0):  # SPI_GETMOUSESPEED
            return None
        mouse = (ctypes.c_int * 3)()
        if not user32.SystemParametersInfoW(0x0003, 0, mouse, 0):  # SPI_GETMOUSE: thresholds, acceleration
            return None
        return (int(speed.value), bool(mouse[2]))
    except (AttributeError, OSError, ValueError):
        return None


def camera_yaw_resolution(runtime: Any) -> tuple[int, int] | None:
    """Client resolution a profile is kept for: the controller's raw screen size, else the last capture's."""
    controller = getattr(runtime, "controller", None)
    try:
        res = getattr(controller, "resolution", None)
        if res is not None:
            w, h = int(res[0]), int(res[1])
            if w > 0 and h > 0:
                return (w, h)
    except (TypeError, ValueError, IndexError, OSError, RuntimeError):
        pass
    viewport = getattr(runtime, "frame_viewport", None)
    size = getattr(viewport, "content_size", None)
    if size is not None:
        try:
            w, h = int(size[0]), int(size[1])
        except (TypeError, ValueError, IndexError):
            return None
        if w > 0 and h > 0:
            return (w, h)
    return None


def now_text() -> str:
    """Local time for a profile's `calibrated_at` / `updated_at`."""
    return datetime.now().isoformat(timespec="seconds")


def _number(value: object, lo: float, hi: float) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) and lo <= v <= hi else None


def _pair(value: object) -> tuple[int, int] | None:
    if not isinstance(value, list) or len(value) != 2:
        return None
    a, b = value[0], value[1]
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):
        return None
    return (a, b) if a > 0 and b > 0 else None


def profile_to_json(profile: CameraYawProfile) -> dict[str, object]:
    return {
        "version": CAMERA_YAW_PROFILE_VERSION,
        "pitch": CAMERA_YAW_PITCH,
        "resolution": list(profile.resolution) if profile.resolution is not None else None,
        "content_size": list(profile.content_size) if profile.content_size is not None else None,
        "display": profile.display,
        "counts_per_deg": round(float(profile.counts_per_deg), 4),
        "calibrated_counts_per_deg": (
            round(float(profile.calibrated_counts_per_deg), 4) if profile.calibrated_counts_per_deg is not None else None
        ),
        "foreshortening": round(float(profile.foreshortening), 4),
        "confidence": round(float(profile.confidence), 3),
        "residual_deg": round(float(profile.residual_deg), 3),
        "samples": int(profile.samples),
        "checks": {k: round(float(v), 2) for k, v in profile.checks.items()},
        "pointer": (
            {"speed": int(profile.pointer[0]), "enhance_precision": bool(profile.pointer[1])}
            if profile.pointer is not None
            else None
        ),
        "calibrated_at": profile.calibrated_at,
        "updated_at": profile.updated_at,
        "refined_sessions": int(profile.refined_sessions),
        "refined_samples": int(profile.refined_samples),
    }


def profile_from_json(data: object, *, resolution: tuple[int, int] | None = None) -> CameraYawProfile | None:
    """The profile in `data` (a parsed file), or `None` if it is not a valid one for `resolution`."""
    if not isinstance(data, dict):
        return None
    if type(data.get("version")) is not int or data.get("version") != CAMERA_YAW_PROFILE_VERSION:
        return None
    if data.get("pitch") != CAMERA_YAW_PITCH:
        return None
    res = _pair(data.get("resolution"))
    if resolution is not None and res != (int(resolution[0]), int(resolution[1])):
        return None
    cpd = _number(data.get("counts_per_deg"), CAMERA_YAW_MIN_COUNTS_PER_DEG, CAMERA_YAW_MAX_COUNTS_PER_DEG)
    k = _number(data.get("foreshortening"), CAMERA_YAW_MIN_FORESHORTENING, CAMERA_YAW_MAX_FORESHORTENING)
    conf = _number(data.get("confidence"), 0.0, 1.0)
    if cpd is None or k is None or conf is None:
        return None
    anchor_raw = data.get("calibrated_counts_per_deg")
    anchor = (
        None
        if anchor_raw is None
        else _number(anchor_raw, CAMERA_YAW_MIN_COUNTS_PER_DEG, CAMERA_YAW_MAX_COUNTS_PER_DEG)
    )
    if anchor_raw is not None and anchor is None:
        return None
    residual = _number(data.get("residual_deg", 0.0), 0.0, 90.0)
    checks_raw = data.get("checks", {})
    checks: dict[str, float] = {}
    if isinstance(checks_raw, dict):
        for key, value in checks_raw.items():
            v = _number(value, -180.0, 180.0)
            if isinstance(key, str) and v is not None:
                checks[key] = v
    pointer_raw = data.get("pointer")
    pointer: tuple[int, bool] | None = None
    if isinstance(pointer_raw, dict):
        speed, enhance = pointer_raw.get("speed"), pointer_raw.get("enhance_precision")
        if type(speed) is int and isinstance(enhance, bool):
            pointer = (int(speed), bool(enhance))

    def _count(key: str) -> int:
        value = data.get(key, 0)
        return int(value) if type(value) is int and value >= 0 else 0

    def _text(key: str) -> str:
        value = data.get(key, "")
        return value if isinstance(value, str) else ""

    return CameraYawProfile(
        counts_per_deg=cpd,
        foreshortening=k,
        confidence=conf,
        residual_deg=residual if residual is not None else 0.0,
        samples=_count("samples"),
        checks=checks,
        calibrated_counts_per_deg=anchor,
        resolution=res,
        content_size=_pair(data.get("content_size")),
        display=_text("display"),
        pointer=pointer,
        calibrated_at=_text("calibrated_at"),
        updated_at=_text("updated_at"),
        refined_sessions=_count("refined_sessions"),
        refined_samples=_count("refined_samples"),
    )


class CameraYawStore:
    """Atomic per-resolution profile storage under `config/camera_yaw/<W>x<H>.json` (top-down pitch only)."""

    def __init__(self, resolution: tuple[int, int], *, path: Path | None = None) -> None:
        w, h = int(resolution[0]), int(resolution[1])
        if w <= 0 or h <= 0:
            raise ValueError("camera yaw resolution must be positive")
        self.resolution: tuple[int, int] = (w, h)
        self.path = Path(path) if path is not None else camera_yaw_directory() / f"{w}x{h}.json"

    def inspect(self, *, pointer: tuple[int, bool] | None = None) -> tuple[CameraYawProfile | None, CameraYawStatus]:
        """The saved profile and whether it can be used (`"ok"`) now that the pointer settings are `pointer`."""
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return (None, "missing")
        except OSError:
            return (None, "invalid")
        try:
            profile = profile_from_json(json.loads(text), resolution=self.resolution)
        except (ValueError, RecursionError):
            profile = None
        if profile is None:
            return (None, "invalid")
        if pointer is not None and profile.pointer is not None and tuple(profile.pointer) != tuple(pointer):
            return (profile, "pointer_changed")
        if profile.confidence < CAMERA_YAW_MIN_CONFIDENCE:
            return (profile, "low_confidence")
        return (profile, "ok")

    def load(self, *, pointer: tuple[int, bool] | None = None) -> CameraYawProfile | None:
        profile, status = self.inspect(pointer=pointer)
        return profile if status == "ok" else None

    def save(self, profile: CameraYawProfile) -> bool:
        payload = profile_to_json(replace(profile, resolution=self.resolution))
        tmp: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=self.path.parent, mode="w", encoding="utf-8", delete=False, suffix=".tmp"
            ) as stream:
                tmp = Path(stream.name)
                json.dump(payload, stream, allow_nan=False, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
            tmp = None
            return True
        except (OSError, ValueError):
            return False
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass


def describe_camera_yaw_profile(profile: CameraYawProfile) -> str:
    """One line on a saved profile, for the logs."""
    text = f"每度 {profile.counts_per_deg:.2f} 计数，置信度 {profile.confidence:.0%}"
    if profile.checks:
        text += f"，校验转动的偏差不超过 {max(abs(v) for v in profile.checks.values()):.1f}°"
    anchor = profile.calibrated_counts_per_deg
    if profile.refined_sessions > 0 and anchor:
        text += f"，巡逻中已微调 {profile.refined_sessions} 次（{profile.counts_per_deg / anchor - 1.0:+.1%}）"
    if profile.calibrated_at:
        text += f"，标定于 {profile.calibrated_at.replace('T', ' ')}"
    return text


def camera_yaw_status_message(
    status: CameraYawStatus, resolution: tuple[int, int] | None, profile: CameraYawProfile | None = None
) -> str:
    """Why a profile cannot be used now, and what to do (empty for `"ok"`)."""
    res = f"{resolution[0]}×{resolution[1]}" if resolution is not None else "当前分辨率"
    if status == "ok":
        return ""
    if status == "missing":
        why = f"游戏分辨率 {res} 还没有镜头旋转标定"
    elif status == "invalid":
        why = f"{res} 的镜头旋转标定文件无法读取或格式不对，本次不使用"
    elif status == "low_confidence":
        conf = f"（{profile.confidence:.0%}）" if profile is not None else ""
        why = f"{res} 的镜头旋转标定置信度不足{conf}，本次不使用"
    else:
        why = "系统鼠标指针速度或「提高指针精确度」与标定时不同，镜头旋转标定可能已失效，本次不使用"
    return f"{why}；请在「实验性任务」中添加并运行「镜头旋转标定」。"


class CameraYawLearner:
    """This session's turns in place, read against a profile: refines it, or tells that it no longer applies.

    Only the patrol's turns made standing still feed it (`_ContinuousLinePatrol._calibrate_camera`); nothing is
    learned while aiming a cast, and the profile changes only when the session ends (`merged`). Other readings of the
    session's turns can find the profile out too (`mark_mismatch`).
    """

    def __init__(self, profile: CameraYawProfile) -> None:
        self.profile = profile
        # Counts per degree each turn read, over the profile's, and their median.
        self.ratios: list[float] = []
        self._median: float | None = None
        # The first verdict that the profile does not apply: what read the turns, and the camera's counts per degree
        # it read (`None`: not read).
        self._mismatch_by: tuple[str, float | None] | None = None

    def add(
        self,
        dx: int,
        before_deg: float,
        after_deg: float,
        dist_before_px: float = 0.0,
        dist_after_px: float = 0.0,
    ) -> bool:
        """Read one turn in place: a camera `dx` took the planner's bearing from `before_deg` to `after_deg`."""
        if abs(int(dx)) < LEARN_MIN_DX:
            return False
        if max(float(dist_before_px), float(dist_after_px)) > LEARN_MAX_DIST_PX:
            return False
        if max(abs(float(before_deg)), abs(float(after_deg))) > LEARN_MAX_BEARING_DEG:
            return False
        k = self.profile.foreshortening
        turned = reproject_bearing_deg(after_deg, k) - reproject_bearing_deg(before_deg, k)
        if abs(turned) < LEARN_MIN_TURN_DEG or int(dx) * turned >= 0.0:
            return False
        sample = abs(int(dx)) / abs(turned)
        if not CAMERA_YAW_MIN_COUNTS_PER_DEG <= sample <= CAMERA_YAW_MAX_COUNTS_PER_DEG:
            return False
        self.ratios = (self.ratios + [sample / self.profile.counts_per_deg])[-LEARN_MAX_SAMPLES:]
        self._median = float(statistics.median(self.ratios))
        if (
            self._mismatch_by is None
            and self.count >= MISMATCH_MIN_SAMPLES
            and abs(self._median - 1.0) > MISMATCH_MAX_REL
        ):
            self._mismatch_by = ("原地转向", self._median * self.profile.counts_per_deg)
        return True

    def mark_mismatch(self, *, source: str, turn_ratio: float) -> None:
        """Another reading of this session's turns disagrees with the profile: it is dropped as for turns in place.

        `source` names what read the turns, as a short phrase for the patrol's notice (e.g. "弯道预转向").
        `turn_ratio` is how far the camera turned over how far the profile said the counts sent would turn it (1.0
        agrees, 1.13 turned 13% further), so the camera took about `counts_per_deg / turn_ratio` counts a degree.
        The first verdict of the session stands. From then on the profile is not used for the rest of the session
        (`_ContinuousLinePatrol.camera_yaw` is `None`), it is not refined when the session ends (`merged`), and the
        patrol says so once (`_ContinuousLinePatrol.take_camera_yaw_notice`).
        """
        if self._mismatch_by is not None:
            return
        ratio = float(turn_ratio)
        seen = self.profile.counts_per_deg / ratio if math.isfinite(ratio) and ratio > 0.0 else None
        self._mismatch_by = (str(source) or "转向", seen)

    @property
    def count(self) -> int:
        return len(self.ratios)

    @property
    def median_ratio(self) -> float | None:
        return self._median

    @property
    def session_counts_per_deg(self) -> float | None:
        ratio = self.median_ratio
        return None if ratio is None else ratio * self.profile.counts_per_deg

    @property
    def mismatch(self) -> bool:
        """This session's turns disagreed with the profile (turns in place, or `mark_mismatch`); stays so."""
        return self._mismatch_by is not None

    @property
    def mismatch_by(self) -> tuple[str, float | None] | None:
        """What first found the profile out, and the counts per degree it read (`None`: not read); `None` if nothing."""
        return self._mismatch_by

    def merged(self) -> CameraYawProfile | None:
        """The profile moved toward this session's turns, or `None` when they are too few or disagree with it."""
        if self.count < MERGE_MIN_SAMPLES or self.mismatch:
            return None
        # Drop the stray turns before taking the median (MAD, as for the calibration fit).
        arr = np.asarray(self.ratios, dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) * 1.4826
        kept = arr[np.abs(arr - med) <= max(0.02, 3.0 * mad)]
        if kept.size < MERGE_MIN_SAMPLES:
            return None
        ratio = float(np.median(kept))
        weight = kept.size / (kept.size + MERGE_PRIOR_SAMPLES)
        step = max(-MERGE_MAX_STEP, min(MERGE_MAX_STEP, (ratio - 1.0) * weight))
        p = self.profile
        anchor = p.calibrated_counts_per_deg if p.calibrated_counts_per_deg is not None else p.counts_per_deg
        cpd = p.counts_per_deg * (1.0 + step)
        cpd = max(anchor * (1.0 - MERGE_MAX_DRIFT), min(anchor * (1.0 + MERGE_MAX_DRIFT), cpd))
        return replace(
            p,
            counts_per_deg=cpd,
            calibrated_counts_per_deg=anchor,
            updated_at=now_text(),
            refined_sessions=p.refined_sessions + 1,
            refined_samples=p.refined_samples + int(kept.size),
        )


# --- Measuring the line under the feet -------------------------------------------------------------------------


@dataclass(frozen=True)
class LineAxis:
    """A straight stretch of white line through (or beside) the feet, as seen on screen."""

    # Screen angle of the line in [-90, 90): 0 runs up the screen, positive leans right at the top.
    screen_deg: float
    # Signed distance of the line from the feet across it (screen px).
    offset_px: float
    pixels: int
    # Length of line seen along it (screen px).
    span_px: float


@functools.lru_cache(maxsize=1)
def _excluded_zone() -> npt.NDArray[np.bool_]:
    zone = build_player_sprite_mask(_REF_H, _REF_W) > 0
    px, py = PLAYER_TILE_CENTER_XY
    zone[
        max(0, int(py - _OUTFIT_TOP_PX)) : min(_REF_H, int(py + _OUTFIT_BOTTOM_PX) + 1),
        max(0, int(px - _OUTFIT_HALF_W_PX)) : min(_REF_W, int(px + _OUTFIT_HALF_W_PX) + 1),
    ] = True
    zone.setflags(write=False)
    return zone


def _wrap_axis_arr(deg: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return np.mod(deg + 90.0, 180.0) - 90.0


def _normal_offsets(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], screen_deg: float) -> npt.NDArray[np.float64]:
    """Signed distance of each point across a line at `screen_deg` through the feet (positive: right of it)."""
    r = math.radians(screen_deg)
    return x * math.cos(r) + y * math.sin(r)


def _along(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], screen_deg: float) -> npt.NDArray[np.float64]:
    r = math.radians(screen_deg)
    return x * math.sin(r) - y * math.cos(r)


def _principal_axis_deg(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> float:
    dx, dy = x - x.mean(), y - y.mean()
    sxx, syy, sxy = float(np.mean(dx * dx)), float(np.mean(dy * dy)), float(np.mean(dx * dy))
    ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    return wrap_axis_deg(math.degrees(math.atan2(math.cos(ang), -math.sin(ang))))


def _dominant_axis_deg(phi: npt.NDArray[np.float64]) -> float:
    """Axis most of the points lie along, as seen from the feet (doubled-angle histogram, 1 deg bins)."""
    hist, _ = np.histogram(np.mod(2.0 * phi, 360.0), bins=180, range=(0.0, 360.0))
    padded = np.concatenate([hist[-2:], hist, hist[:2]]).astype(np.float64)
    smooth = np.convolve(padded, np.array([1.0, 4.0, 6.0, 4.0, 1.0]), mode="valid")
    return wrap_axis_deg(float(np.argmax(smooth)) + 0.5)


def _offset_peak(d: npt.NDArray[np.float64]) -> float | None:
    """Offset across the axis of the strongest line within `AXIS_MAX_OFFSET_PX` of the feet."""
    lim = AXIS_MAX_OFFSET_PX
    near = d[np.abs(d) <= lim + AXIS_BAND_PX]
    if near.size < AXIS_MIN_PIXELS:
        return None
    bins = int(round(2.0 * (lim + AXIS_BAND_PX) / 2.0))
    hist, edges = np.histogram(near, bins=bins, range=(-lim - AXIS_BAND_PX, lim + AXIS_BAND_PX))
    width = max(1, int(round(AXIS_BAND_PX / 2.0)))
    smooth = np.convolve(hist.astype(np.float64), np.ones(2 * width + 1), mode="same")
    centers = 0.5 * (edges[:-1] + edges[1:])
    smooth[np.abs(centers) > lim] = -1.0
    i = int(np.argmax(smooth))
    return float(centers[i]) if smooth[i] > 0 else None


def measure_line_axis(
    mask: Frame,
    *,
    expect_screen_deg: float | None = None,
    window_deg: float = AXIS_WINDOW_DEG,
    player_xy: tuple[float, float] = PLAYER_TILE_CENTER_XY,
) -> LineAxis | None:
    """The straight white line under the feet in a white-line `mask` of a normalized frame, or `None`.

    With `expect_screen_deg` the line is looked for within `window_deg` of it (a camera turned by a known amount);
    without, along the axis most line pixels around the feet lie on.
    """
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape[:2] != (_REF_H, _REF_W):
        m = cv2.resize(m, (_REF_W, _REF_H), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero((m > 0) & ~_excluded_zone())
    x = xs.astype(np.float64) - float(player_xy[0])
    y = ys.astype(np.float64) - float(player_xy[1])
    ring = np.hypot(x, y / GROUND_FORESHORTENING)
    keep = (ring >= AXIS_INNER_PX) & (ring <= AXIS_OUTER_PX)
    x, y = x[keep], y[keep]
    if x.size < AXIS_MIN_PIXELS:
        return None
    phi = np.degrees(np.arctan2(x, -y))
    theta = _dominant_axis_deg(phi) if expect_screen_deg is None else wrap_axis_deg(expect_screen_deg)
    window = np.abs(_wrap_axis_arr(phi - theta)) <= float(window_deg)
    if np.count_nonzero(window) < AXIS_MIN_PIXELS:
        return None
    d = _normal_offsets(x, y, theta)
    center = _offset_peak(d[window])
    if center is None:
        return None
    band = window & (np.abs(d - center) <= AXIS_BAND_PX)
    for _ in range(3):
        if np.count_nonzero(band) < AXIS_MIN_PIXELS:
            return None
        theta = _principal_axis_deg(x[band], y[band])
        d = _normal_offsets(x, y, theta)
        center = float(np.median(d[band]))
        band = np.abs(d - center) <= AXIS_BAND_PX
    pixels = int(np.count_nonzero(band))
    if pixels < AXIS_MIN_PIXELS or abs(center) > AXIS_MAX_OFFSET_PX:
        return None
    bx, by = x[band], y[band]
    t = _along(bx, by, theta)
    span = float(t.max() - t.min())
    if span < AXIS_MIN_SPAN_PX:
        return None
    ahead, behind = t > 0.0, t < 0.0
    if (
        np.count_nonzero(ahead) >= AXIS_HALF_MIN_PIXELS
        and np.count_nonzero(behind) >= AXIS_HALF_MIN_PIXELS
        and float(t.max()) >= AXIS_HALF_MIN_SPAN_PX
        and float(-t.min()) >= AXIS_HALF_MIN_SPAN_PX
    ):
        bend = wrap_axis_deg(
            _principal_axis_deg(bx[ahead], by[ahead]) - _principal_axis_deg(bx[behind], by[behind])
        )
        if abs(bend) > AXIS_MAX_BEND_DEG:
            return None
    return LineAxis(screen_deg=theta, offset_px=center, pixels=pixels, span_px=span)


# --- Fitting ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class YawObservation:
    """The line's screen axis after `counts` of camera `dx` in all (signed, since the first reading)."""

    counts: int
    screen_deg: float


@dataclass(frozen=True)
class YawFit:
    counts_per_deg: float
    foreshortening: float
    # Robust spread of the readings about the fit, and the fit's relative standard error of `counts_per_deg`.
    residual_deg: float
    rel_err: float
    used: int
    # Ground axis of the first reading, and each reading's residual (deg; NaN when dropped as an outlier).
    start_axis_deg: float
    residuals: tuple[float, ...]


def _unwrapped_axes(obs: Sequence[YawObservation], k: float, counts_per_deg: float) -> npt.NDArray[np.float64]:
    """Ground axes of the readings, unwrapped along the turns (each within 90 deg of the turn's prediction)."""
    out = np.empty(len(obs), dtype=np.float64)
    out[0] = screen_axis_to_ground_deg(obs[0].screen_deg, foreshortening=k)
    for i in range(1, len(obs)):
        pred = out[i - 1] - (obs[i].counts - obs[i - 1].counts) / counts_per_deg
        raw = screen_axis_to_ground_deg(obs[i].screen_deg, foreshortening=k)
        out[i] = pred + wrap_axis_deg(raw - pred)
    return out


def _solve(
    alpha: npt.NDArray[np.float64],
    counts: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float, float] | None:
    """Least squares of `alpha = a0 - counts / c`: (params, residuals, rms, standard error of 1/c)."""
    design = np.stack([np.ones_like(counts), -counts], axis=1)
    n, p = design.shape
    if n <= p:
        return None
    params, *_ = np.linalg.lstsq(design, alpha, rcond=None)
    resid = alpha - design @ params
    dof = n - p
    sigma2 = float(resid @ resid) / dof
    try:
        cov = sigma2 * np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return None
    return (params, resid, math.sqrt(float(resid @ resid) / n), math.sqrt(max(0.0, float(cov[1, 1]))))


def fit_camera_yaw(
    observations: Sequence[YawObservation],
    *,
    counts_per_deg_guess: float,
    foreshortening: float | None = None,
) -> YawFit | None:
    """Fit counts per degree (and the foreshortening, unless given) to readings of one line while the camera turns.

    The readings must follow each other by less than 90 deg of turn at `counts_per_deg_guess` (the line is an
    undirected axis). Readings off the fit by more than `FIT_OUTLIER_SIGMA` robust deviations are dropped.
    """
    n = len(observations)
    if n < FIT_MIN_OBSERVATIONS or not counts_per_deg_guess > 0.0:
        return None
    counts = np.asarray([o.counts for o in observations], dtype=np.float64)
    if foreshortening is not None:
        ks: list[float] = [float(foreshortening)]
    else:
        steps = int(round((CAMERA_YAW_MAX_FORESHORTENING - CAMERA_YAW_MIN_FORESHORTENING) / FIT_FORESHORTENING_STEP))
        ks = [CAMERA_YAW_MIN_FORESHORTENING + i * FIT_FORESHORTENING_STEP for i in range(steps + 1)]
    keep = np.ones(n, dtype=bool)
    guess = float(counts_per_deg_guess)
    for _ in range(4):
        best: tuple[float, float, npt.NDArray[np.float64], npt.NDArray[np.float64], float] | None = None
        for k in ks:
            alpha = _unwrapped_axes(observations, k, guess)
            solved = _solve(alpha[keep], counts[keep])
            if solved is None:
                continue
            params, _, rms, se_a = solved
            if best is None or rms < best[0]:
                best = (rms, k, params, alpha, se_a)
        if best is None:
            return None
        _, k, params, alpha, se_a = best
        a = float(params[1])
        if not a > 0.0:
            return None
        guess = 1.0 / a
        model = params[0] - a * counts
        resid = alpha - model
        med = float(np.median(resid[keep]))
        mad = float(np.median(np.abs(resid[keep] - med))) * 1.4826
        new_keep = np.abs(resid) <= max(FIT_OUTLIER_MIN_DEG, FIT_OUTLIER_SIGMA * mad)
        if np.count_nonzero(new_keep) < max(FIT_MIN_OBSERVATIONS, math.ceil(FIT_MIN_KEEP_FRACTION * n)):
            return None
        if np.array_equal(new_keep, keep):
            used = int(np.count_nonzero(keep))
            robust = float(np.median(np.abs(resid[keep]))) * 1.4826
            return YawFit(
                counts_per_deg=1.0 / a,
                foreshortening=k,
                residual_deg=robust,
                rel_err=se_a / a,
                used=used,
                start_axis_deg=float(params[0]),
                residuals=tuple(float(r) if kk else float("nan") for r, kk in zip(resid, keep, strict=True)),
            )
        keep = new_keep
    return None


def calibration_confidence(rel_err: float, check_rel_errs: Sequence[float] = ()) -> float:
    """Confidence in [0, 1] from the fit's relative error and the verification turns' (|miss| / turn)."""
    worst = max([2.0 * float(rel_err), *(abs(float(e)) for e in check_rel_errs)])
    return max(0.0, min(1.0, 1.0 - worst / CAMERA_YAW_REL_ERR_SCALE))

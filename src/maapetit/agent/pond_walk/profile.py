"""Persistent pond walk profile: model, confidence and error statistics (issue #768).

One file per game content resolution, `config/pond_walk/pond-<W>x<H>.json` under the data directory, written
atomically like the cast-aim calibration. The file also records the view it was learned in (resolution, camera
pitch, tile size on screen); a profile learned in another view is not reused.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

from maapetit.agent.pond_walk.model import GAITS, Gait, MotionParams
from maapetit.paths import app_root

PROFILE_VERSION = 1
# v2: ground shifts no longer alias by a whole tile on repeating ground; profiles learned before are not reused.
MODEL_TAG = "pond_walk_kinematics_v2"
_OUTDATED_MODEL_TAGS = frozenset({"pond_walk_kinematics_v1"})
# Why a profile learned by an older model is not used: what the tester must do about it.
OUTDATED_NOTE = "旧版标定的档案，地面位移量错过整格，请重新运行走路标定"
PITCH_TOP_DOWN = "top_down_limit"
# Corners sit on tile centers, so the legs between them are whole tiles long. The ratio of the measured to the
# nearest whole length is the tile size on screen relative to the nominal one; a change this large means the
# camera zoom or pitch changed since the profile was learned.
LATTICE_SCALE_TOLERANCE = 0.08
_RECENT_MAX = 40
_HISTORY_MAX = 12
# Steady stretches kept per gait (the calibration's 10 and those since).
_CRUISE_MAX = 20

# Error categories, by where a start-to-stop run came from.
CATEGORY_LABELS: dict[str, str] = {
    "patrol": "沿线巡逻",
    "corner": "拐点修正",
    "shore": "靠岸",
    "return": "回线",
    "cast_stop": "抛竿停点",
}


def pond_walk_directory() -> Path:
    from maapetit.agent.runtime_paths import data_directory

    return data_directory(app_root()) / "config" / "pond_walk"


def profile_path(content_size: tuple[int, int]) -> Path:
    width, height = content_size
    return pond_walk_directory() / f"pond-{int(width)}x{int(height)}.json"


@dataclass(frozen=True)
class ViewSignature:
    """The view a profile is valid in: content resolution, camera pitch, tile size on the normalized frame."""

    content_size: tuple[int, int]
    pitch: str = PITCH_TOP_DOWN
    tile_px: tuple[float, float] = (100.0, 75.0)
    # Measured tile size along the legs relative to `tile_px` (see `LATTICE_SCALE_TOLERANCE`), once known.
    lattice_scale: float | None = None

    def mismatch(self, other: ViewSignature) -> str | None:
        """Why a profile learned in `other` cannot be used in this view, or `None`."""
        if tuple(self.content_size) != tuple(other.content_size):
            return "游戏分辨率不同"
        if self.pitch != other.pitch:
            return "镜头俯仰不同"
        if any(abs(a - b) > 0.5 for a, b in zip(self.tile_px, other.tile_px)):
            return "画面比例不同"
        if (
            self.lattice_scale is not None
            and other.lattice_scale is not None
            and abs(self.lattice_scale - other.lattice_scale) > LATTICE_SCALE_TOLERANCE * other.lattice_scale
        ):
            return "地砖在画面上的大小变了（镜头远近或俯仰不同）"
        return None

    def to_json(self) -> dict[str, object]:
        return {
            "content_size": [int(self.content_size[0]), int(self.content_size[1])],
            "pitch": self.pitch,
            "tile_px": [round(float(self.tile_px[0]), 3), round(float(self.tile_px[1]), 3)],
            "lattice_scale": None if self.lattice_scale is None else round(float(self.lattice_scale), 4),
        }

    @classmethod
    def from_json(cls, data: object) -> ViewSignature | None:
        if not isinstance(data, Mapping):
            return None
        size = data.get("content_size")
        tile = data.get("tile_px")
        pitch = data.get("pitch")
        scale_raw = data.get("lattice_scale")
        if not (isinstance(size, list) and len(size) == 2 and isinstance(tile, list) and len(tile) == 2):
            return None
        width, height = _count(size[0]), _count(size[1])
        tile_x, tile_y = _number(tile[0]), _number(tile[1])
        if width is None or height is None or width <= 0 or height <= 0:
            return None
        if tile_x is None or tile_y is None or tile_x <= 0.0 or tile_y <= 0.0:
            return None
        if not isinstance(pitch, str) or not pitch:
            return None
        scale = _number(scale_raw)
        if scale_raw is not None and (scale is None or not 0.5 <= scale <= 2.0):
            return None
        return cls((width, height), pitch, (tile_x, tile_y), scale)


def cruise_spread(speeds: list[float]) -> float | None:
    """How much steady-stretch speeds disagree: their median absolute deviation over their median (0.02: 2%)."""
    if len(speeds) < 2:
        return None
    mid = statistics.median(speeds)
    if mid <= 0.0:
        return None
    return statistics.median(abs(v - mid) for v in speeds) / mid


def _cruise_from_json(value: object) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {g: [] for g in GAITS}
    if not isinstance(value, Mapping):
        return out
    for gait in GAITS:
        items = value.get(gait)
        if not isinstance(items, list):
            continue
        for item in items[-_CRUISE_MAX:]:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            seconds, tiles = _number(item[0]), _number(item[1])
            if seconds is not None and tiles is not None and 0.0 < seconds <= 30.0 and 0.0 < tiles <= 500.0:
                out[gait].append((seconds, tiles))
    return out


def _count(value: object) -> int | None:
    """A JSON integer (not a bool), else `None`."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _number(value: object) -> float | None:
    """A finite JSON number (not a bool), else `None`."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


@dataclass
class ErrorStat:
    """Signed errors of one kind (screen px, or tiles for anchors): running totals plus a recent window."""

    count: int = 0
    sum_signed: float = 0.0
    sum_abs: float = 0.0
    recent: list[float] = field(default_factory=list)
    recent_rel: list[float] = field(default_factory=list)

    def add(self, error: float, *, relative: float | None = None) -> None:
        if not math.isfinite(error):
            return
        self.count += 1
        self.sum_signed += float(error)
        self.sum_abs += abs(float(error))
        self.recent = (self.recent + [round(float(error), 3)])[-_RECENT_MAX:]
        if relative is not None and math.isfinite(relative):
            self.recent_rel = (self.recent_rel + [round(float(relative), 4)])[-_RECENT_MAX:]

    def merge(self, other: ErrorStat) -> None:
        self.count += other.count
        self.sum_signed += other.sum_signed
        self.sum_abs += other.sum_abs
        self.recent = (self.recent + other.recent)[-_RECENT_MAX:]
        self.recent_rel = (self.recent_rel + other.recent_rel)[-_RECENT_MAX:]

    @property
    def mean(self) -> float:
        return self.sum_signed / self.count if self.count else 0.0

    @property
    def mae(self) -> float:
        return self.sum_abs / self.count if self.count else 0.0

    @property
    def recent_p90_abs(self) -> float:
        if not self.recent:
            return 0.0
        values = sorted(abs(v) for v in self.recent)
        return values[min(len(values) - 1, int(math.ceil(0.9 * len(values))) - 1)]

    @property
    def recent_median_rel(self) -> float | None:
        return self.median_rel()

    def median_rel(self, *, last: int | None = None) -> float | None:
        """Median relative error of the recent window, or of its `last` entries."""
        values = self.recent_rel if last is None else self.recent_rel[-max(1, int(last)) :]
        return statistics.median(values) if values else None

    def to_json(self) -> dict[str, object]:
        return {
            "count": self.count,
            "sum_signed": round(self.sum_signed, 4),
            "sum_abs": round(self.sum_abs, 4),
            "recent": list(self.recent),
            "recent_rel": list(self.recent_rel),
        }

    @classmethod
    def from_json(cls, data: object) -> ErrorStat:
        if not isinstance(data, Mapping):
            return cls()
        count = _count(data.get("count"))
        sum_signed = _number(data.get("sum_signed"))
        sum_abs = _number(data.get("sum_abs"))
        if count is None or count < 0 or sum_signed is None or sum_abs is None:
            return cls()
        return cls(count, sum_signed, sum_abs, _numbers(data.get("recent")), _numbers(data.get("recent_rel")))


def _numbers(value: object) -> list[float]:
    if not isinstance(value, list):
        return []
    out = [_number(v) for v in value]
    return [v for v in out if v is not None][-_RECENT_MAX:]


@dataclass
class PondWalkProfile:
    view: ViewSignature
    params: MotionParams = field(default_factory=MotionParams)
    # Runs the model learned from, per gait (a run that switches gait counts for both), and runs left out.
    runs: dict[str, int] = field(default_factory=lambda: {g: 0 for g in GAITS})
    outlier_runs: int = 0
    confidence: dict[str, float] = field(default_factory=lambda: {g: 0.0 for g in GAITS})
    # Start-to-stop displacement errors (px, measured minus predicted before learning), by run category.
    errors: dict[str, ErrorStat] = field(default_factory=dict)
    # Release-to-stop errors reported through `note_release`, by tag.
    release_errors: dict[str, ErrorStat] = field(default_factory=dict)
    # Position corrections at corners and revisited anchors (tiles).
    corner_snap: ErrorStat = field(default_factory=ErrorStat)
    anchor_drift: ErrorStat = field(default_factory=ErrorStat)
    cam_px_per_deg: float | None = None
    sessions: int = 0
    updated_at: str = ""
    history: list[dict[str, object]] = field(default_factory=list)
    # Steady stretches of normal walking / sprinting per gait, `(seconds, tiles walked)`, oldest first: the
    # cruise speeds (`cruise_speeds`) come from these.
    cruise: dict[str, list[tuple[float, float]]] = field(default_factory=lambda: {g: [] for g in GAITS})

    def gait_confidence(self, gait: Gait) -> float:
        return float(self.confidence.get(gait, 0.0))

    def add_cruise(self, gait: Gait, seconds: float, tiles: float) -> None:
        samples = self.cruise.setdefault(gait, [])
        samples.append((round(float(seconds), 4), round(float(tiles), 4)))
        self.cruise[gait] = samples[-_CRUISE_MAX:]

    def cruise_speeds(self, gait: Gait) -> list[float]:
        """Speeds (tiles/s) of the kept steady stretches of `gait`, oldest first."""
        return [tiles / seconds for seconds, tiles in self.cruise.get(gait, []) if seconds > 0.0]

    def stat(self, category: str) -> ErrorStat:
        return self.errors.setdefault(category, ErrorStat())

    def release_stat(self, tag: str) -> ErrorStat:
        return self.release_errors.setdefault(tag, ErrorStat())

    def push_history(self, entry: dict[str, object]) -> None:
        self.history = (self.history + [entry])[-_HISTORY_MAX:]

    def to_json(self) -> dict[str, object]:
        return {
            "version": PROFILE_VERSION,
            "model": MODEL_TAG,
            "view": self.view.to_json(),
            "params": self.params.to_json(),
            "runs": {g: int(self.runs.get(g, 0)) for g in GAITS},
            "outlier_runs": int(self.outlier_runs),
            "confidence": {g: round(float(self.confidence.get(g, 0.0)), 4) for g in GAITS},
            "errors": {k: v.to_json() for k, v in sorted(self.errors.items())},
            "release_errors": {k: v.to_json() for k, v in sorted(self.release_errors.items())},
            "corner_snap": self.corner_snap.to_json(),
            "anchor_drift": self.anchor_drift.to_json(),
            "cam_px_per_deg": None if self.cam_px_per_deg is None else round(float(self.cam_px_per_deg), 4),
            "sessions": int(self.sessions),
            "updated_at": self.updated_at,
            "history": list(self.history),
            "cruise": {g: [[s, t] for s, t in self.cruise.get(g, [])] for g in GAITS},
        }

    @classmethod
    def from_json(cls, data: object) -> tuple[PondWalkProfile | None, str]:
        """Parse a saved profile; `(None, reason)` when it is not a valid profile of this version."""
        if not isinstance(data, Mapping):
            return (None, "档案格式无效")
        if data.get("version") == PROFILE_VERSION and data.get("model") in _OUTDATED_MODEL_TAGS:
            return (None, OUTDATED_NOTE)
        if data.get("version") != PROFILE_VERSION or data.get("model") != MODEL_TAG:
            return (None, "档案版本不同")
        view = ViewSignature.from_json(data.get("view"))
        params = MotionParams.from_json(data.get("params"))
        if view is None or params is None:
            return (None, "档案内容无效")
        runs_raw = data.get("runs")
        conf_raw = data.get("confidence")
        runs: dict[str, int] = {g: 0 for g in GAITS}
        conf: dict[str, float] = {g: 0.0 for g in GAITS}
        for g in GAITS:
            n = _count(runs_raw.get(g)) if isinstance(runs_raw, Mapping) else None
            if n is not None and n >= 0:
                runs[g] = n
            c = _number(conf_raw.get(g)) if isinstance(conf_raw, Mapping) else None
            if c is not None:
                conf[g] = max(0.0, min(1.0, c))
        errors_raw = data.get("errors")
        release_raw = data.get("release_errors")
        ppd = _number(data.get("cam_px_per_deg"))
        outliers = _count(data.get("outlier_runs"))
        sessions = _count(data.get("sessions"))
        history = data.get("history")
        updated = data.get("updated_at")
        profile = cls(
            view=view,
            params=params,
            runs=runs,
            outlier_runs=outliers if outliers is not None and outliers >= 0 else 0,
            confidence=conf,
            errors={
                str(k): ErrorStat.from_json(v) for k, v in errors_raw.items()
            } if isinstance(errors_raw, Mapping) else {},
            release_errors={
                str(k): ErrorStat.from_json(v) for k, v in release_raw.items()
            } if isinstance(release_raw, Mapping) else {},
            corner_snap=ErrorStat.from_json(data.get("corner_snap")),
            anchor_drift=ErrorStat.from_json(data.get("anchor_drift")),
            cam_px_per_deg=ppd if ppd is not None and 1.0 <= ppd <= 80.0 else None,
            sessions=sessions if sessions is not None and sessions >= 0 else 0,
            updated_at=updated if isinstance(updated, str) else "",
            history=[dict(h) for h in history if isinstance(h, Mapping)][-_HISTORY_MAX:]
            if isinstance(history, list)
            else [],
            cruise=_cruise_from_json(data.get("cruise")),
        )
        return (profile, "")


class PondWalkProfileStore:
    """Atomic load / save / reset of one resolution's profile."""

    def __init__(self, content_size: tuple[int, int], *, path: Path | None = None) -> None:
        width, height = content_size
        if width <= 0 or height <= 0:
            raise ValueError("pond walk content size must be positive")
        self.content_size = (int(width), int(height))
        self.path = Path(path) if path is not None else profile_path(self.content_size)

    def exists(self) -> bool:
        return self.path.is_file()

    def load(self, view: ViewSignature | None = None) -> tuple[PondWalkProfile | None, str]:
        """The saved profile and `""`, or `None` and why it cannot be used in `view`."""
        profile, reason = read_profile(self.path)
        if profile is None:
            return (None, reason)
        if view is not None:
            why = view.mismatch(profile.view)
            if why is not None:
                return (None, f"走路标定档案与当前视角不一致（{why}），不复用")
        return (profile, "")

    def save(self, profile: PondWalkProfile) -> bool:
        profile.updated_at = datetime.now().isoformat(timespec="seconds")
        tmp: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=self.path.parent, mode="w", encoding="utf-8", delete=False, suffix=".tmp"
            ) as stream:
                tmp = Path(stream.name)
                json.dump(profile.to_json(), stream, ensure_ascii=False, allow_nan=False, indent=1)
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

    def reset(self) -> bool:
        """Delete this resolution's profile; `True` when it is gone."""
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            return False
        return True


def read_profile(path: Path) -> tuple[PondWalkProfile | None, str]:
    """The profile saved at `path` and `""`, or `None` and why it cannot be read."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return (None, "还没有走路标定档案")
    except OSError:
        return (None, "走路标定档案读取失败")
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return (None, "走路标定档案已损坏")
    profile, reason = PondWalkProfile.from_json(data)
    if profile is None:
        return (None, f"走路标定档案不可用（{reason}）")
    return (profile, "")


def list_profile_paths() -> list[Path]:
    root = pond_walk_directory()
    if not root.is_dir():
        return []
    return sorted(p for p in root.glob("pond-*.json") if p.is_file())


def clear_all_profiles() -> tuple[list[Path], list[Path]]:
    """Delete every saved pond walk profile; returns `(removed, failed)`."""
    removed: list[Path] = []
    failed: list[Path] = []
    for path in list_profile_paths():
        try:
            path.unlink()
        except OSError:
            failed.append(path)
        else:
            removed.append(path)
    return removed, failed


__all__ = [
    "CATEGORY_LABELS",
    "LATTICE_SCALE_TOLERANCE",
    "MODEL_TAG",
    "OUTDATED_NOTE",
    "PITCH_TOP_DOWN",
    "PROFILE_VERSION",
    "ErrorStat",
    "PondWalkProfile",
    "PondWalkProfileStore",
    "ViewSignature",
    "clear_all_profiles",
    "cruise_spread",
    "list_profile_paths",
    "pond_walk_directory",
    "profile_path",
    "read_profile",
]

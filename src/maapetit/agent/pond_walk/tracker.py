"""Pond walk tracker (issue #768): learns walk / sprint kinematics and the grid position while patrolling.

The patrol tells the tracker when keys go down and up, when the camera turns and when frames are taken; the
tracker measures how far the ground moved between consecutive frames and keeps everything else to itself. It
never presses a key or moves the camera, so with the tracker attached the patrol acts exactly as without it.

Cruise speeds come from steady stretches: the frames of a straight taken while only `W` has been held for a while,
in one gait (normal walking, normal sprinting). Their ground shifts give the speed; the median of the kept
stretches sets the gait's cruise speed (the calibration task walks two straights of each). Where the ground
repeats tile by tile, a frame pair too long for the model to tell its whole tiles is still kept for the stretch,
up to whole tiles: the stretch's speed is the one that explains all its pairs (`cruise.resolve_cruise`), taken
only when unique; it then restores those pairs, and leads the measurement of the stretch's later pairs.

How the character starts and stops is learned from start-to-stop runs (`fit.WalkRun`): every key press from rest
to the next rest, whatever started it (patrol, corner taps, the shore approach and the walk back to the line, the
stop before a cast). Each closed run is first scored against the current model (the error statistics), then
joins a window of recent runs that the model is refit to every few runs, moving a bounded step at a time; a
cruise speed set by steady stretches stays as it is.

Times are `time.perf_counter()` seconds (the clock is injectable for tests); distances returned to callers
are 1280x720 screen px along the camera's forward axis (the screen's vertical) unless stated otherwise.

Everything the tracker reports goes to the log file only (testers export it): one line per start-to-stop run
and per release-to-stop measurement while running (calibrating, also one per frame pair: `pairs.pair_line`),
and `summary_lines` at the end.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import functools
import math
from pathlib import Path
import statistics
import time
from typing import Any, Literal, NamedTuple, TypeVar, cast

from maapetit.agent.img_types import Frame
from maapetit.agent.inland_ai import InlandSegResult
from maapetit.agent.navigation.line_contour import LineContour2DPlan
from maapetit.agent.pond_walk.cruise import MIN_MARGIN, TIMING_S, CruiseFit, CruisePair, resolve_cruise
from maapetit.agent.pond_walk.fit import FitResult, Increment, WalkRun, blend_params, fit_motion_params, relative_error
from maapetit.agent.pond_walk.model import (
    GAIT_BOUNDS,
    GAITS,
    Gait,
    GaitSwitch,
    KinematicTrace,
    MotionParams,
    MotionState,
    Press,
    describe_gait,
    hold_distance,
    with_gait,
)
from maapetit.agent.pond_walk.position import GridPositionEstimator, LineReading, PositionEstimate
from maapetit.agent.pond_walk.profile import (
    PITCH_TOP_DOWN,
    ErrorStat,
    PondWalkProfile,
    PondWalkProfileStore,
    ViewSignature,
    cruise_spread,
)
from maapetit.agent.pond_walk.report import (
    GAIT_LABELS,
    confidence_text,
    cruise_sample_line,
    cruise_text,
    error_lines,
    flag_text,
    release_line,
    run_line,
    view_line,
)
from maapetit.agent.pond_walk.pairs import PairNote, PairStats, pair_line
from maapetit.agent.pond_walk.vision import (
    ALIAS_TRUST_FRACTION,
    FramePrep,
    ShiftDiagnostics,
    measure_ground_shift,
    prepare_frame,
)
from maapetit.agent.task_control import TaskStopped
from maapetit.agent.tree_chopping_vision import GRID_STEP_X, GRID_STEP_Y

TrackerMode = Literal["patrol", "calibration"]
MOVE_KEYS: tuple[str, ...] = ("forward", "backward", "left", "right")
_KEY_VECTORS: dict[str, tuple[float, float]] = {
    "forward": (0.0, 1.0),
    "backward": (0.0, -1.0),
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
}
READY_CONFIDENCE = 0.5
# Runs to learn from before a gait's confidence counts in full, and the error (relative to the distance
# walked) at which it drops to nothing.
FULL_COVERAGE_RUNS = 10
CONFIDENCE_ERR_FREE = 0.06
CONFIDENCE_ERR_SPAN = 0.24
REFIT_EVERY_RUNS = 8
REFIT_EVERY_RUNS_CALIBRATION = 4
RUN_BUFFER = 48
MAX_RUN_INCREMENTS = 150
SETTLE_MARGIN_S = 0.04
RELEASE_FRAME_MATCH_S = 0.005
# A frame pair is not measured across a camera turn the patch search cannot follow.
MAX_PAIR_TURN_DEG = 6.0
MAX_PAIR_TURN_PX_UNKNOWN_PPD = 60.0
# Between frames with no camera turn heard of, the ground must not swing round more than this.
MAX_UNEXPLAINED_TURN_DEG = 2.5
MIN_SHIFT_QUALITY = 0.35
PAUSE_SLACK_S = 0.3
# A turn this unknown makes everything before cruise depend on it (`WalkRun.fit_after`).
UNKNOWN_TURN_SKIP_S = 0.45
# How far off the expected shift between two frames may be (px: a base plus a share of the shift, the share
# shrinking as the gait's confidence grows); on repeating ground it decides whether a shift is taken.
PRED_SIGMA_BASE_PX = 4.0
PRED_SIGMA_REL_CONFIDENT = 0.10
PRED_SIGMA_REL_UNSURE = 0.20
# A frame the model says comes after the stop, but whose ground moved this much more than the model expects
# since the frame before, shows the character still going: the run stays open (for at most `MAX_OVERRUN_S`)
# until a frame shows it still.
OVERRUN_PX = 6.0
MAX_OVERRUN_S = 0.8
OVERRUN_POLL_S = 0.06
# Runs whose presses turned the character more than this (deg) are scored by category but left out of the
# gait confidence, which speaks for walking on straight ahead (what #770 predicts).
STRAIGHT_TURN_DEG = 20.0
# The gait confidence follows the median relative error of this many latest scored runs.
CONFIDENCE_WINDOW = 15
# A tap this close to a corner read ahead is the corner walk-on (`_approach_corner`).
CORNER_CATEGORY_TILES = 2.7
DIRECTION_CHANGE_DEG = 10.0
# The sprint glow may take a moment to follow a `Shift` tap: a reading this soon after a toggle is not news.
SPRINT_READ_GRACE_S = 0.6
# Steady stretches (cruise speeds). A pair of frames is part of one once only `W` has been held for the start lag,
# the ramp and a turn first with some margin (at least `CRUISE_SETTLE_S`), and the gait has not changed for the
# ramp between gaits with that margin (at least `CRUISE_SWITCH_SETTLE_S`). Consecutive such pairs make a
# stretch, normally the rest of the straight, up to where the keys or the gait change (or `CRUISE_MAX_S`). It is
# taken when it ends after at least `CRUISE_MIN_S` and `CRUISE_MIN_PAIRS` measured pairs, once its speed is
# unique. Taken that long after a toggle, it reaches past `SPRINT_READ_GRACE_S`: a glow reading saying the
# toggle did not take still comes in time to drop it.
CRUISE_SETTLE_S = 0.5
CRUISE_SETTLE_MARGIN_S = 0.15
CRUISE_SWITCH_SETTLE_S = 0.45
CRUISE_MIN_S = 0.5
CRUISE_MAX_S = 20.0
CRUISE_MIN_PAIRS = 3
# A camera turn between two frames past this keeps the pair out (the patrol's steering on a straight stays under).
CRUISE_MAX_TURN_DEG = 4.0
CRUISE_MAX_TURN_PX_UNKNOWN_PPD = 30.0
# Speeds searched for a stretch, as shares of the gait's current cruise speed (within `GAIT_BOUNDS`).
CRUISE_SEARCH_RANGE = (0.4, 2.5)
# A gait's cruise speed is the median of its kept stretches from the first one on. Each stretch adds this much
# to its confidence (one alone stays under `READY_CONFIDENCE`: a second straight must agree), times how well
# they agree: the spread of their speeds (median deviation over the median) allowed in full, and over which the
# confidence drops to 0.
CRUISE_MIN_SAMPLES = 1
CRUISE_CONFIDENCE_PER_STRETCH = 0.4
CRUISE_SPREAD_FREE = 0.03
CRUISE_SPREAD_SPAN = 0.12
# Once a gait's cruise speed is that sure, pond fishing leans on it (as `resolve_cruise`'s prior, and to measure
# pairs at cruise) with this uncertainty.
CRUISE_PRIOR_REL = 0.05
# Stretches of a gait left without a unique speed this session, kept to be solved together with the next.
CRUISE_PENDING_MAX = 4
# How clearly a stretch's speed must be unique (`CruiseFit.margin`) before frames taken close together stop being
# wanted: the later pairs, noisy as they come, must not leave it ambiguous again.
CRUISE_PROBE_MARGIN = 2.0 * MIN_MARGIN
# A run holding `W` this long counts as a straight walked (`_SessionCounts.long_holds`).
LONG_HOLD_S = 1.5
# Longest wait `settle_wait_s` asks for (a sprint glide is about 0.2 s).
MAX_SETTLE_WAIT_S = 0.4
# Run flags that keep a run out of the error statistics and the fit.
_UNCLEAN_FLAGS = frozenset({"timeline", "gait", "direction", "pause", "external", "blocked"})
# Run flags that keep its frames out of steady stretches (keys unknown, held up, or the camera's turns unknown).
_CRUISE_SPOILERS = frozenset({"timeline", "blocked", "external"})
_FORWARD_ONLY = frozenset({"forward"})

_F = TypeVar("_F", bound=Callable[..., Any])


def _guarded(default: object) -> Callable[[_F], _F]:
    """Run a public method; any failure disables the tracker (once, logged) instead of reaching the patrol."""

    def deco(fn: _F) -> _F:
        @functools.wraps(fn)
        def wrapper(self: PondWalkTracker, *args: Any, **kwargs: Any) -> Any:
            if self.failed:
                return default
            try:
                return fn(self, *args, **kwargs)
            except TaskStopped:
                raise
            except Exception as exc:  # noqa: BLE001 - an experimental observer must never stop the patrol
                self._fail(getattr(fn, "__name__", "tracker"), exc)
                return default

        return cast(_F, wrapper)

    return deco


def _direction(keys: Iterable[str]) -> tuple[float, float]:
    r = f = 0.0
    for key in keys:
        vec = _KEY_VECTORS.get(key)
        if vec is not None:
            r += vec[0]
            f += vec[1]
    norm = math.hypot(r, f)
    if norm < 1e-9:
        return (0.0, 1.0)
    return (r / norm, f / norm)


def _angle_deg(direction: tuple[float, float]) -> float:
    """Camera-frame angle of a direction: 0 forward, 90 right, -90 left, 180 back."""
    return math.degrees(math.atan2(direction[0], direction[1]))


def _wrap180(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


def _pinned(fit: CruiseFit | None) -> bool:
    """Whether a stretch's speed is found: unique, from enough pairs."""
    return fit is not None and fit.unique and fit.pairs >= CRUISE_MIN_PAIRS


def _with_cruise_speeds(params: MotionParams, profile: PondWalkProfile, gaits: Iterable[Gait]) -> MotionParams:
    """`params` with the cruise speed of each of `gaits` that has steady stretches set to their median."""
    lo, hi = GAIT_BOUNDS["speed"]
    for gait in gaits:
        speeds = profile.cruise_speeds(gait)
        if len(speeds) >= CRUISE_MIN_SAMPLES:
            params = with_gait(params, gait, speed=min(hi, max(lo, statistics.median(speeds))))
    return params


@dataclass
class _PressRec:
    t_down: float
    t_up: float | None
    turn_deg: float | None


@dataclass
class _Run:
    origin: float
    has_ref: bool
    gait0: Gait
    direction: tuple[float, float]
    category: str
    presses: list[_PressRec] = field(default_factory=list)
    switches: list[GaitSwitch] = field(default_factory=list)
    increments: list[Increment] = field(default_factory=list)
    flags: set[str] = field(default_factory=set)
    gaps: int = 0
    # When a frame first showed the character still going past the model's stop (see `OVERRUN_PX`).
    overrun_since: float | None = None

    def held_at(self, t: float) -> bool:
        return any(p.t_down <= t and (p.t_up is None or t < p.t_up) for p in self.presses)

    def gait_now(self) -> Gait:
        """The gait the run is in after its last switch."""
        if not self.switches:
            return self.gait0
        return max(self.switches, key=lambda s: s.t).gait

    def gait_at(self, t: float) -> Gait:
        gait = self.gait0
        for switch in sorted(self.switches, key=lambda s: s.t):
            if switch.t > t:
                break
            gait = switch.gait
        return gait

    def switched_between(self, t_a: float, t_b: float) -> bool:
        return any(t_a < s.t <= t_b for s in self.switches)

    def presses_rel(self, *, release_at: float | None = None) -> tuple[Press, ...]:
        out: list[Press] = []
        for p in self.presses:
            t_up = p.t_up
            if t_up is None and release_at is not None:
                t_up = max(p.t_down, release_at)
            out.append(
                Press(
                    p.t_down - self.origin,
                    None if t_up is None else t_up - self.origin,
                    0.0 if p.turn_deg is None else p.turn_deg,
                )
            )
        return tuple(out)

    def switches_rel(self) -> tuple[GaitSwitch, ...]:
        return tuple(GaitSwitch(s.t - self.origin, s.gait) for s in self.switches)

    def trace(self, params: MotionParams, *, release_at: float | None = None) -> KinematicTrace:
        return KinematicTrace(
            params,
            self.presses_rel(release_at=release_at),
            self.switches_rel(),
            gait0=self.gait0,
        )

    @property
    def held(self) -> bool:
        return any(p.t_up is None for p in self.presses)


@dataclass
class _CruiseStep:
    """One frame pair of a steady stretch: its ground shift (px), the forward part right only up to whole tiles
    (`wrapped`) or not, and whether it was measured when it came (then it is already one of the run's)."""

    t_a: float
    t_b: float
    dx: float
    dy: float
    wrapped: bool
    online: bool
    residual_px: float


@dataclass
class _CruiseWindow:
    """A steady stretch in progress: frames `t0`..`t1` of `run`, the measured pairs, how many were not measured,
    and the speed that explains them so far."""

    gait: Gait
    run: _Run
    t0: float
    t1: float
    steps: list[_CruiseStep] = field(default_factory=list)
    gaps: int = 0
    fit: CruiseFit | None = None
    complete: bool = False


class _Capture(NamedTuple):
    """A frame noted on capture, not processed yet: when the capture returned, the task clock then, how long it
    took (s, when the caller said), and whether it was a near frame (`note_capture`)."""

    frame: Frame
    t: float
    session_t: float | None
    capture_s: float | None
    probe: bool


@dataclass
class _FrameRec:
    prep: FramePrep | None
    t: float
    time_known: bool
    # Forward displacement (tiles, camera forward) accumulated over the session, and how many frame pairs
    # up to this frame were filled in by the model instead of measured.
    odo: float
    unmeasured: int
    # The task clock at the capture (pause-adjusted), to tell a task pause from a long gap between frames.
    session_t: float | None = None
    # How long its capture took (s, when the caller said), and whether it was a near frame (for the pair log).
    capture_s: float | None = None
    probe: bool = False


@dataclass
class _ReleaseRec:
    predicted_px: float
    ref_t: float | None
    state: Literal["waiting", "armed", "done", "dropped"] = "waiting"
    ref_odo: float = 0.0
    ref_unmeasured: int = 0
    motion_end: float = 0.0


@dataclass
class _SessionCounts:
    frames: int = 0
    measured: int = 0
    unmeasured: int = 0
    # Shifts on repeating ground: taken by the model's expected shift, by the stretch's speed, restored once the
    # stretch's speed was found, and put a whole tile away by the ground; and not measured as they repeat.
    ambiguous: int = 0
    led: int = 0
    restored: int = 0
    realigned: int = 0
    unresolved: int = 0
    runs: int = 0
    learnable: int = 0
    outliers: int = 0
    fits: int = 0
    # Runs holding `W` at least `LONG_HOLD_S` (straights walked).
    long_holds: int = 0
    # Steady stretches taken; ones long enough but dropped (keys or gait reading off, speed not unique or out of
    # range), and of those the ones whose speed was not unique.
    cruise: int = 0
    cruise_dropped: int = 0
    cruise_unresolved: int = 0


def _fit_text(fit: CruiseFit | None) -> str:
    """For the log: the speed that explains a stretch best and the best other, and how far apart they fit."""
    if fit is None:
        return "画面位移不够求速度"
    text = f"最可能 {fit.speed_px_s:.0f}px/s"
    if fit.runner_up_px_s is not None and math.isfinite(fit.margin):
        text += (
            f"，其次 {fit.runner_up_px_s:.0f}px/s，两者拟合差距 {fit.margin:.1f}，{MIN_MARGIN:.0f} 以上才算唯一"
        )
    return text


class PondWalkTracker:
    """Observes the pond patrol; see the module docstring. Public queries never raise."""

    def __init__(
        self,
        *,
        content_size: tuple[int, int],
        tile_px: tuple[float, float] = (float(GRID_STEP_X), float(GRID_STEP_Y)),
        store: PondWalkProfileStore | None = None,
        mode: TrackerMode = "patrol",
        clock: Callable[[], float] = time.perf_counter,
        session_clock: Callable[[], float] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.mode: TrackerMode = mode
        self.clock = clock
        # Run start times in the log count from here.
        self._t0 = clock()
        self.session_clock = session_clock
        self._log_fn = log
        self.failed = False
        self.store = store
        self.view = ViewSignature((int(content_size[0]), int(content_size[1])), PITCH_TOP_DOWN, tile_px)
        self.tile_px = (float(tile_px[0]), float(tile_px[1]))
        loaded: PondWalkProfile | None = None
        reason = "未保存档案"
        if store is not None:
            loaded, reason = store.load(self.view)
        self.profile_loaded = loaded is not None
        self.profile_note = "" if loaded is not None else reason
        self.profile: PondWalkProfile = loaded if loaded is not None else PondWalkProfile(view=self.view)
        self.params: MotionParams = self.profile.params
        self.mismatch_reason: str | None = None
        # The mismatch the profile was started over for (`_rebuild_for_new_view`), for the summary.
        self._rebuilt_for: str | None = None
        self.position = GridPositionEstimator()
        self._ppd: float | None = self.profile.cam_px_per_deg
        self._held: set[str] = set()
        # When the set of held movement keys changed, and to what (for steady stretches).
        self._key_log: deque[tuple[float, frozenset[str]]] = deque(maxlen=64)
        self._gait: Gait = "walk"
        self._facing: float | None = None
        self._run: _Run | None = None
        self._prev_trace: tuple[float, KinematicTrace, tuple[float, float]] | None = None
        self._rest_since = -math.inf
        self._pending: _Capture | None = None
        self._last: _FrameRec | None = None
        self._last_frame_obj: Frame | None = None
        self._frames: deque[_FrameRec] = deque(maxlen=40)
        self._cam_events: list[tuple[float, float, float]] = []
        self._chain_broken = True
        self._external: str | None = None
        self._last_reading: LineReading | None = None
        self._buffer: deque[WalkRun] = deque(maxlen=RUN_BUFFER)
        self._new_runs = 0
        self._last_fit: FitResult | None = None
        self._releases: dict[str, _ReleaseRec] = {}
        self._outcomes: dict[str, tuple[float, float]] = {}
        self.counts = _SessionCounts()
        self.session_errors: dict[str, ErrorStat] = {}
        self.session_release_errors: dict[str, ErrorStat] = {}
        self.last_frame_captured_at: float | None = None
        self._last_toggle_at = -math.inf
        # Steady stretches: the one in progress, those left without a unique speed (per gait), and those taken this
        # session.
        self._cruise: _CruiseWindow | None = None
        self._pending_cruise: dict[Gait, list[_CruiseWindow]] = {}
        self._session_cruise: list[tuple[Gait, float, float]] = []
        # The session's frame pairs, for the summary (`pairs.PairStats`).
        self.pair_stats = PairStats()
        self._update_confidence()

    # -- factory --------------------------------------------------------------------------------------
    @classmethod
    def for_runtime(cls, runtime: object, *, mode: TrackerMode = "patrol") -> PondWalkTracker:
        """Tracker for the game view of `runtime`'s last capture, with its saved profile."""
        from maapetit.agent.task_control import task_time

        viewport = getattr(runtime, "frame_viewport", None)
        size = getattr(viewport, "content_size", None)
        if not (isinstance(size, tuple) and len(size) == 2 and int(size[0]) > 0 and int(size[1]) > 0):
            size = (1280, 720)
        h_scale = float(getattr(runtime, "capture_horizontal_scale", 1.0) or 1.0)
        v_scale = float(getattr(runtime, "capture_vertical_scale", 1.0) or 1.0)
        log_method = getattr(runtime, "log", None)

        def _log(text: str) -> None:
            if callable(log_method):
                log_method(text, detail=True)

        return cls(
            content_size=(int(size[0]), int(size[1])),
            tile_px=(GRID_STEP_X * h_scale, GRID_STEP_Y * v_scale),
            store=PondWalkProfileStore((int(size[0]), int(size[1]))),
            mode=mode,
            session_clock=task_time.monotonic,
            log=_log,
        )

    # -- failure handling -----------------------------------------------------------------------------
    def _fail(self, where: str, exc: BaseException) -> None:
        self.failed = True
        self._log(f"走路标定（实验性）内部出错，本次停用（{where}: {type(exc).__name__}: {exc}）；巡逻和钓鱼不受影响。")

    def _log(self, text: str) -> None:
        if self._log_fn is None:
            return
        try:
            self._log_fn(text)
        except TaskStopped:
            raise
        except Exception:  # noqa: BLE001 - logging must not break the observer
            pass

    # -- availability (#770) --------------------------------------------------------------------------
    @property
    def model_confidence(self) -> float:
        return self.gait_confidence("walk")

    def gait_confidence(self, gait: Gait) -> float:
        if self.failed:
            return 0.0
        return float(self.profile.confidence.get(gait, 0.0))

    def gait_ready(self, gait: Gait) -> bool:
        return (not self.failed) and self.mismatch_reason is None and self.gait_confidence(gait) >= READY_CONFIDENCE

    @property
    def model_ready(self) -> bool:
        return self.gait_ready("walk")

    @property
    def unavailable_reason(self) -> str | None:
        if self.failed:
            return "走路标定内部出错，已停用"
        if self.mismatch_reason is not None:
            return self.mismatch_reason
        conf = self.gait_confidence("walk")
        if conf < READY_CONFIDENCE:
            runs = int(self.profile.runs.get("walk", 0))
            steady = len(self.profile.cruise_speeds("walk"))
            return (
                f"步行模型置信度不足（{conf:.2f} < {READY_CONFIDENCE:.2f}，匀速标定 {steady} 段，已学 {runs} 段起停）"
            )
        return None

    def cruise_count(self, gait: Gait) -> int:
        """Steady stretches of `gait` taken this session."""
        return sum(1 for g, _, _ in self._session_cruise if g == gait)

    def cruise_needs_frames(self, gait: Gait) -> bool:
        """Whether a steady stretch of `gait` is under way, or begins with the next frame, without its speed found
        clearly yet (`CRUISE_PROBE_MARGIN`): frames taken close together then pin it (the calibration task takes
        some); once found, the stretch measures its later pairs by itself."""
        if self.failed or self._run is None:
            return False
        window = self._cruise
        if window is not None and window.run is self._run:
            if window.gait != gait:
                return False
            fit = window.fit
            return not (fit is not None and _pinned(fit) and fit.margin >= CRUISE_PROBE_MARGIN)
        last = self._last
        return last is not None and self._cruise_gait(last.t, self.clock()) == gait

    @property
    def position_trusted(self) -> bool:
        if self.failed or self.mismatch_reason is not None:
            return False
        return self.position.estimate().trusted

    @property
    def facing_offset_deg(self) -> float | None:
        """How far the character faces from the camera's forward (deg); `None` when not known."""
        if self.failed or self._facing is None:
            return None
        return abs(_wrap180(self._facing))

    # -- model queries (#770); px along the camera's forward axis -------------------------------------
    @property
    def px_per_tile(self) -> float:
        return self.tile_px[1]

    @_guarded(0.0)
    def cruise_speed_px_s(self, gait: Gait) -> float:
        return self.params.gait(gait).speed * self.px_per_tile

    @_guarded(0.0)
    def glide_px(self, gait: Gait, speed_px_s: float | None = None) -> float:
        speed = None if speed_px_s is None else max(0.0, float(speed_px_s)) / self.px_per_tile
        return self.params.gait(gait).glide_tiles(speed) * self.px_per_tile

    @_guarded(0.0)
    def hold_distance_px(
        self, gait: Gait, hold_s: float, *, from_rest: bool = True, include_glide: bool = True
    ) -> float:
        return hold_distance(
            self.params, gait, hold_s, from_rest=from_rest, include_glide=include_glide
        ) * self.px_per_tile

    @_guarded("stationary")
    def motion_state(self) -> MotionState:
        run = self._run
        if run is None:
            return "stationary"
        return run.trace(self.params).state(self.clock() - run.origin)

    @_guarded(0.0)
    def speed_px_s(self) -> float:
        run = self._run
        if run is None:
            return 0.0
        return run.trace(self.params).speed(self.clock() - run.origin) * self.px_per_tile

    @_guarded(0.0)
    def stop_distance_px(self) -> float:
        """How far the character would still go if it let go now (rest of an acceleration, stop lag, glide)."""
        run = self._run
        if run is None:
            return 0.0
        now = self.clock()
        trace = run.trace(self.params, release_at=now)
        rel = now - run.origin
        return max(0.0, trace.total - trace.position(rel)) * self.px_per_tile

    # -- release feedback (#770) ----------------------------------------------------------------------
    @_guarded(None)
    def note_release(self, *, tag: str, predicted_stop_px: float, frame_captured_at: float | None = None) -> None:
        """Pair the next `W` release with a predicted stop (px from `frame_captured_at`, or from the release)."""
        old = self._releases.get(str(tag))
        if old is not None and old.state in ("waiting", "armed"):
            self._drop_release(str(tag), old, "未结算就被下一次取代")
        self._releases[str(tag)] = _ReleaseRec(float(predicted_stop_px), frame_captured_at)
        self._outcomes.pop(str(tag), None)

    def release_outcome(self, tag: str) -> tuple[float, float] | None:
        """`(predicted_px, measured_px)` of the last `note_release` with `tag`, once measured."""
        if self.failed:
            return None
        return self._outcomes.get(str(tag))

    # -- hooks: keys, sprint, camera ------------------------------------------------------------------
    @_guarded(None)
    def note_forward(self, down: bool) -> None:
        self._note_keys(("forward",), down, None)

    @_guarded(None)
    def note_keys(self, keys: tuple[str, ...], *, down: bool, category: str | None = None) -> None:
        self._note_keys(tuple(k for k in keys if k in _KEY_VECTORS), down, category)

    def _note_keys(self, keys: tuple[str, ...], down: bool, category: str | None) -> None:
        if not keys:
            return
        now = self.clock()
        if down:
            new = [k for k in keys if k not in self._held]
            if not new:
                return
            was_idle = not self._held
            self._held.update(new)
            self._key_log.append((now, frozenset(self._held)))
            if was_idle:
                self._on_press(_direction(keys), now, category)
        else:
            gone = [k for k in keys if k in self._held]
            if not gone:
                return
            self._held.difference_update(gone)
            self._key_log.append((now, frozenset(self._held)))
            if not self._held:
                self._on_release(now, forward="forward" in gone)

    def _keys_at(self, t: float) -> tuple[float, frozenset[str]]:
        """The movement keys held at `t`, and since when."""
        since: float = -math.inf
        keys: frozenset[str] = frozenset()
        for t_change, held in self._key_log:
            if t_change > t:
                break
            since, keys = t_change, held
        return since, keys

    def _press_category(self, category: str | None) -> str:
        if category is not None:
            return category
        reading = self._last_reading
        if (
            reading is not None
            and reading.corner_ahead_tiles is not None
            and 0.0 <= reading.corner_ahead_tiles <= CORNER_CATEGORY_TILES
        ):
            return "corner"
        return "patrol"

    def _on_press(self, direction: tuple[float, float], now: float, category: str | None) -> None:
        for tag, rec in self._releases.items():
            if rec.state == "armed":
                self._drop_release(tag, rec, "停稳前又按了键")
        run = self._run
        if run is not None and not self._moving(run, now):
            self._close_run(settled=False)
            run = None
        if run is None:
            ref = self._last
            has_ref = (
                ref is not None
                and ref.time_known
                and ref.prep is not None
                and ref.t >= self._rest_since
                and not self._chain_broken
            )
            origin = ref.t if (has_ref and ref is not None) else now
            run = _Run(origin, has_ref, self._gait, direction, self._press_category(category))
            if self._external is not None:
                run.flags.add("external")
            self._run = run
        else:
            if abs(_wrap180(_angle_deg(direction) - _angle_deg(run.direction))) > DIRECTION_CHANGE_DEG:
                run.flags.add("direction")
            run.overrun_since = None
            if run.gait_now() != self._gait:
                # The gait changed while the character glided on without keys: it moves in it from this press.
                run.switches.append(GaitSwitch(now, self._gait))
        angle = _angle_deg(direction)
        turn = None if self._facing is None else abs(_wrap180(angle - self._facing))
        if turn is None:
            run.flags.add("turn_unknown")
        run.presses.append(_PressRec(now, None, turn))
        self._facing = angle

    def _on_release(self, now: float, *, forward: bool) -> None:
        run = self._run
        if run is not None:
            for press in reversed(run.presses):
                if press.t_up is None:
                    press.t_up = now
                    break
        if forward:
            self._arm_releases(now)

    @_guarded(None)
    def note_sprint_toggle(self, want: bool) -> None:
        """A sprint toggle went out (the patrol taps `Shift`)."""
        now = self.clock()
        self._last_toggle_at = now
        self._switch_gait("sprint" if want else "walk", now)

    @_guarded(None)
    def note_sprint_state(self, sprinting: bool, *, frame: Frame | None = None) -> None:
        """The sprint glow read off a frame.

        A reading from before the last toggle showed is ignored. One taken before the run's first press tells
        the gait the run started in. The game may leave sprint once the keys are let go, so a reading taken
        with no key held only sets the gait of the next press; one taken while a key was held that disagrees
        with the toggles sent marks the run unreliable.
        """
        gait: Gait = "sprint" if sprinting else "walk"
        if gait == self._gait:
            return
        t = self.clock()
        if frame is not None and frame is self._last_frame_obj and self._last is not None:
            t = self._last.t
        elif frame is not None and self._pending is not None and frame is self._pending.frame:
            t = self._pending.t
        if t < self._last_toggle_at + SPRINT_READ_GRACE_S:
            return
        run = self._run
        if run is not None and run.presses and not run.switches and t <= run.presses[0].t_down:
            run.gait0 = gait
            self._gait = gait
            return
        if run is not None and run.held_at(t) and self._moving(run, t):
            run.flags.add("gait")
        self._switch_gait(gait, t)

    def _switch_gait(self, gait: Gait, t: float) -> None:
        """Gait from `t` on. With no key held then, the glide keeps the gait it was let go in: the switch lands
        on the next press of the run (now, or in `_on_press` when it comes)."""
        if gait == self._gait:
            return
        self._gait = gait
        run = self._run
        if run is None:
            return
        if run.held_at(t):
            run.switches.append(GaitSwitch(t, gait))
            return
        later = [p.t_down for p in run.presses if p.t_down > t]
        if later:
            run.switches.append(GaitSwitch(min(later), gait))

    @_guarded(None)
    def note_camera(self, dx: float, dy: float) -> None:
        now = self.clock()
        self._cam_events.append((now, float(dx), float(dy)))
        if abs(dx) < 1e-6:
            return
        standing = not self._held and (self._run is None or not self._moving(self._run, now))
        self.position.camera_turn(float(dx), px_per_deg=self._ppd, standing=standing)
        if not self._held and self._facing is not None:
            if self._ppd is not None and self._ppd > 0:
                self._facing = _wrap180(self._facing - float(dx) / self._ppd)
            elif abs(dx) > 8.0:
                self._facing = None

    @_guarded(None)
    def set_run_category(self, category: str) -> None:
        """Re-label the run in progress (the stop before a cast, known only once the fish is confirmed)."""
        if self._run is not None:
            self._run.category = category

    # -- hooks: frames --------------------------------------------------------------------------------
    @_guarded(None)
    def note_capture(self, frame: Frame | None, *, capture_s: float | None = None, probe: bool = False) -> None:
        """Call right after `runtime.capture()` returns. `capture_s`: how long the capture took, for the log.
        `probe`: a frame taken for the walk model alone (the calibration task's near frames): it need not be
        observed, the next frame noted or observed processes it."""
        if frame is None:
            return
        now = self.clock()
        if self._pending is not None:
            self._flush_pending()
        took = None
        if capture_s is not None and math.isfinite(capture_s) and capture_s >= 0.0:
            took = float(capture_s)
        self._pending = _Capture(frame, now, self._session_now(), took, bool(probe))
        self.pair_stats.add_capture(took)
        self.last_frame_captured_at = now

    @_guarded(None)
    def observe(
        self,
        frame: Frame | None,
        *,
        plan: LineContour2DPlan | None = None,
        seg: InlandSegResult | None = None,
        walking: bool | None = None,
        cam_px_per_deg: float | None = None,
    ) -> None:
        """Process a frame (the last one `note_capture` saw, or a stand-in such as a re-captured guard frame)."""
        if frame is None:
            return
        if cam_px_per_deg is not None and cam_px_per_deg > 0:
            self._ppd = float(cam_px_per_deg)
        elif self.position.learned_px_per_deg is not None:
            self._ppd = self.position.learned_px_per_deg
        if walking is not None:
            self._reconcile_forward(bool(walking))
        if frame is self._last_frame_obj:
            pass  # flushed already (a release needed it first): only the line reading is new
        elif self._pending is not None and frame is self._pending.frame:
            pending, self._pending = self._pending, None
            self._process(frame, pending.t, True, seg, pending.session_t, pending.capture_s, pending.probe)
        else:
            if self._pending is not None:
                self._flush_pending()
            self._process(frame, self.clock(), False, seg, self._session_now())
        if plan is not None:
            reading = LineReading.from_plan(plan, tile_px=self.tile_px)
            self._last_reading = reading
            self.position.observe_line(reading)
            self._check_lattice()

    def observe_capture(self, frame: Frame | None, *, seg: InlandSegResult | None = None) -> None:
        """`note_capture` + `observe` for helpers that capture and use a frame right away."""
        self.note_capture(frame)
        self.observe(frame, seg=seg)

    @_guarded(None)
    def note_step(self, status: str) -> None:
        if status == "turned_around":
            self.position.turnaround()

    @_guarded(None)
    def begin_external(self, tag: str) -> None:
        """Something the tracker cannot follow starts (fishing: the aim may turn the camera)."""
        if self._pending is not None:
            self._flush_pending()
        self._end_cruise()
        self._external = tag
        if self._run is not None:
            self._run.flags.add("external")

    @_guarded(None)
    def end_external(self, *, walking: bool | None = None) -> None:
        self._external = None
        self._chain_broken = True
        self._facing = None
        self.position.gap()
        if walking is not None:
            self._reconcile_forward(bool(walking))

    @_guarded(None)
    def break_chain(self) -> None:
        """Frames since the last one observed may not show the ground (a popup, a menu, a recovery): drop
        them, and compare the next frame with nothing."""
        self._pending = None
        self._chain_broken = True
        if self._run is not None:
            self._run.gaps += 1

    @_guarded(None)
    def note_blocked(self) -> None:
        """The character is held up (pushing against the shore air-wall): the run says nothing of its speed."""
        self._cruise = None
        if self._run is not None:
            self._run.flags.add("blocked")

    @property
    def run_open(self) -> bool:
        """A start-to-stop run is still going on (or has not been seen to end on a frame yet)."""
        return self._run is not None

    @property
    def overrunning(self) -> bool:
        """The last frames showed the character still going after the model's stop (see `settle_wait_s`)."""
        run = self._run
        return (not self.failed) and run is not None and run.overrun_since is not None

    @_guarded(0.0)
    def settle_wait_s(self) -> float:
        """Seconds until the character should stand still by the model (0 when it does, or a key is held).

        Callers wait this long and capture a frame before something the tracker cannot follow (fishing), so
        the run just ended, and a release noted for it, are measured to the end.
        """
        run = self._run
        if run is None or self._held:
            return 0.0
        if run.overrun_since is not None:
            return OVERRUN_POLL_S
        end = run.trace(self.params).motion_end
        if end is None:
            return 0.0
        return max(0.0, min(MAX_SETTLE_WAIT_S, run.origin + end + SETTLE_MARGIN_S - self.clock()))

    # -- frame processing -----------------------------------------------------------------------------
    def _session_now(self) -> float | None:
        if self.session_clock is None:
            return None
        try:
            return float(self.session_clock())
        except TaskStopped:
            raise
        except Exception:  # noqa: BLE001 - the pause check is optional
            return None

    def _flush_pending(self) -> None:
        if self._pending is None:
            return
        pending, self._pending = self._pending, None
        self._process(pending.frame, pending.t, True, None, pending.session_t, pending.capture_s, pending.probe)

    def _reconcile_forward(self, walking: bool) -> None:
        held = "forward" in self._held
        if held == walking:
            return
        # The key changed without the patrol hooks (eating releases it, `adapter.release()` at the end).
        if self._run is not None:
            self._run.flags.add("timeline")
        self._note_keys(("forward",), walking, None)

    def _paused(self, t: float, session_t: float | None) -> bool:
        """The task was paused between the last frame and this one (its clock stood still meanwhile)."""
        prev = self._last
        if prev is None or prev.session_t is None or session_t is None:
            return False
        return (t - prev.t) - (session_t - prev.session_t) > PAUSE_SLACK_S

    def _predicted_move(self, t_a: float, t_b: float) -> tuple[float, float]:
        """Model displacement (right, forward tiles in the camera frame) between two times."""
        right = forward = 0.0
        parts: list[tuple[float, KinematicTrace, tuple[float, float]]] = []
        if self._prev_trace is not None:
            parts.append(self._prev_trace)
        if self._run is not None:
            parts.append((self._run.origin, self._run.trace(self.params), self._run.direction))
        for origin, trace, (r, f) in parts:
            d = trace.position(t_b - origin) - trace.position(t_a - origin)
            right += r * d
            forward += f * d
        return (right, forward)

    def _pair_turn(self, t_a: float, t_b: float) -> tuple[float, bool]:
        """Camera turn (px) and whether the pitch moved between two frames; old events are dropped."""
        dx_sum = 0.0
        pitch = False
        keep: list[tuple[float, float, float]] = []
        for t, dx, dy in self._cam_events:
            if t <= t_a:
                continue
            keep.append((t, dx, dy))
            if t <= t_b:
                dx_sum += dx
                pitch = pitch or abs(dy) > 0.5
        self._cam_events = keep
        return (dx_sum, pitch)

    def _process(
        self,
        frame: Frame,
        t: float,
        time_known: bool,
        seg: InlandSegResult | None,
        session_t: float | None,
        capture_s: float | None = None,
        probe: bool = False,
    ) -> None:
        self.counts.frames += 1
        if self._cruise is not None and self._cruise.complete:
            # Taken now, once the gait reading of its last frame is in.
            self._end_cruise()
        water = seg.water_mask if (seg is not None and seg.water_px >= 2000) else None
        prep = prepare_frame(frame, water)
        prev = self._last
        paused = self._paused(t, session_t)
        measured = False
        right = forward = 0.0
        dx_px = dy_px = sigma_px = 0.0
        # How much farther the ground moved along the run than the model expects between the two frames (px).
        excess_px: float | None = None
        side = self.params.side_scale
        sx, sy = self.tile_px
        # What came of the pair with the frame before, for the log (`pairs`); none across a break.
        note: PairNote | None = None
        if prev is not None:
            turn_px, pitch = self._pair_turn(prev.t, t)
            pred_r, pred_f = self._predicted_move(prev.t, t)
            comparable = not self._chain_broken and prev.prep is not None and prep is not None
            usable = comparable and not pitch
            if usable and self._ppd is not None:
                usable = abs(turn_px) / self._ppd <= MAX_PAIR_TURN_DEG
            elif usable:
                usable = abs(turn_px) <= MAX_PAIR_TURN_PX_UNKNOWN_PPD
            timed = time_known and prev.time_known and not paused
            # The gait this pair cruises in when it belongs to a steady stretch.
            steady = self._cruise_gait(prev.t, t) if (usable and timed and self._small_turn(turn_px)) else None
            if comparable:
                note = self._pair_note(prev, t, capture_s, probe, paused, steady)
                if pitch:
                    note.reason = "pitch"
                elif not usable:
                    note.reason = "turn"
                    ppd_now = self._ppd if (self._ppd is not None and self._ppd > 0) else None
                    note.turn = (abs(turn_px) / ppd_now, True) if ppd_now is not None else (abs(turn_px), False)
            cruise_step: _CruiseStep | None = None
            if usable and prev.prep is not None and prep is not None:
                pred_dx, pred_dy = -pred_r * sx * side, pred_f * sy
                conf = self.gait_confidence(self._gait)
                pred_px = math.hypot(pred_dx, pred_dy)
                search = 30.0 + 0.35 * pred_px + 50.0 * (1.0 - conf)
                sigma_pred = PRED_SIGMA_BASE_PX + pred_px * (
                    PRED_SIGMA_REL_CONFIDENT + PRED_SIGMA_REL_UNSURE * (1.0 - conf)
                )
                lead = self._cruise_lead(steady, t - prev.t) if steady is not None else None
                if lead is not None:
                    pred_dy, sigma_pred = lead
                diag = ShiftDiagnostics() if note is not None else None
                if note is not None:
                    note.pred_px, note.sigma_px, note.led = pred_dy, sigma_pred, lead is not None
                    note.alias_limit_px = ALIAS_TRUST_FRACTION * 0.5 * min(sx, sy)
                ppd = self._ppd if (self._ppd is not None and self._ppd > 0) else None
                # The camera turn heard of (right positive), undone before matching when its size is known.
                known_turn = turn_px / ppd if ppd is not None else 0.0
                shift = measure_ground_shift(
                    prev.prep,
                    prep,
                    predicted=(pred_dx, pred_dy),
                    search_px=search,
                    tile_px=(sx, sy),
                    rotation_deg=known_turn,
                    prediction_sigma_px=sigma_pred,
                    keep_unresolved=steady is not None,
                    diag=diag,
                )
                # A turn of unknown size explains any swing of the ground; otherwise only the turn heard of.
                unexplained = 0.0
                if shift is not None and not (ppd is None and abs(turn_px) > 0.0):
                    unexplained = abs(shift.rotation_deg - known_turn)
                if note is not None:
                    note.diag, note.shift = diag, shift
                    if shift is None:
                        note.reason = (diag.reason if diag is not None else None) or "match"
                    elif shift.quality < MIN_SHIFT_QUALITY:
                        note.reason = "quality"
                    elif unexplained > MAX_UNEXPLAINED_TURN_DEG:
                        note.reason = "rotation"
                        note.rotation = (shift.rotation_deg, known_turn)
                    else:
                        note.outcome = "wrapped" if shift.unresolved else "measured"
                if (
                    shift is not None
                    and shift.quality >= MIN_SHIFT_QUALITY
                    and unexplained <= MAX_UNEXPLAINED_TURN_DEG
                ):
                    if not shift.unresolved:
                        measured = True
                        dx_px, dy_px = shift.dx, shift.dy
                        sigma_px = 2.0 + 0.04 * math.hypot(dx_px, dy_px) + shift.residual_px
                        right = -dx_px / (sx * side)
                        forward = dy_px / sy
                        by_stretch = shift.ambiguous and lead is not None
                        self.counts.ambiguous += int(shift.ambiguous and not by_stretch)
                        self.counts.led += int(by_stretch)
                        self.counts.realigned += int(shift.realigned)
                    else:
                        self.counts.unresolved += 1
                    if steady is not None:
                        # Picked by a speed the stretch itself is to find, or not picked at all: the stretch
                        # settles the whole tiles of this pair from all of its pairs.
                        wrapped = shift.unresolved or (shift.ambiguous and lead is not None)
                        cruise_step = _CruiseStep(prev.t, t, shift.dx, shift.dy, wrapped, measured, shift.residual_px)
            if not measured:
                if self._chain_broken:
                    right = forward = 0.0
                else:
                    right, forward = pred_r, pred_f
            step = math.hypot(right, forward)
            sigma_tiles = (0.02 + 0.03 * step) if measured else (0.05 + 0.2 * step)
            self.position.advance(right, forward, sigma_tiles)
            run = self._run
            if run is not None and measured:
                r, f = run.direction
                along = (right - pred_r) * r + (forward - pred_f) * f
                excess_px = along * math.hypot(r * sx * side, f * sy)
            if run is not None and prev.t >= run.origin - 1e-6:
                if measured and timed:
                    if len(run.increments) < MAX_RUN_INCREMENTS:
                        run.increments.append(Increment(prev.t, t, dx_px, dy_px, sigma_px))
                else:
                    run.gaps += 1
                if paused:
                    run.flags.add("pause")
            self._cruise_pair(prev.t, t, steady, cruise_step)
        if note is not None:
            index = self.pair_stats.add(note)
            if self.mode == "calibration":
                self._log(pair_line(index, note))
        if measured:
            self.counts.measured += 1
        elif prev is not None and not self._chain_broken:
            self.counts.unmeasured += 1
        odo = (prev.odo if prev is not None else 0.0) + forward
        unmeasured = (prev.unmeasured if prev is not None else 0) + (0 if measured or prev is None else 1)
        rec = _FrameRec(prep, t, time_known, odo, unmeasured, session_t, capture_s, probe)
        self._last = rec
        self._last_frame_obj = frame
        self._frames.append(rec)
        self._chain_broken = prep is None
        run = self._run
        if run is not None and time_known and not self._held and not self._model_moving(run, t):
            if excess_px is not None and excess_px > OVERRUN_PX:
                # Still going past the model's stop: wait for a frame that shows the character still.
                if run.overrun_since is None:
                    run.overrun_since = t
                if t - run.overrun_since > MAX_OVERRUN_S:
                    self._close_run(settled=False, rest_at=t)
            else:
                rest_at = prev.t if (prev is not None and run.overrun_since is not None) else None
                self._close_run(settled=True, rest_at=rest_at)
        self._resolve_releases(rec)

    def _pair_note(
        self,
        prev: _FrameRec,
        t: float,
        capture_s: float | None,
        probe: bool,
        paused: bool,
        steady: Gait | None,
    ) -> PairNote:
        """The pair note of frames `prev`..`t`, before measuring: when, the keys held then, and the gait."""
        run = self._run
        _, keys = self._keys_at(t)
        return PairNote(
            t_a=prev.t,
            t_b=t,
            probe_a=prev.probe,
            probe_b=probe,
            capture_a=prev.capture_s,
            capture_b=capture_s,
            held="forward" in keys,
            gait=run.gait_at(prev.t) if run is not None else self._gait,
            paused=paused,
            steady=steady,
        )

    # -- runs -----------------------------------------------------------------------------------------
    def _model_moving(self, run: _Run, t: float) -> bool:
        if run.held:
            return True
        end = run.trace(self.params).motion_end
        return end is not None and t < run.origin + end + SETTLE_MARGIN_S

    def _moving(self, run: _Run, t: float) -> bool:
        """Moving by the model, or seen still going past the model's stop (`OVERRUN_PX`)."""
        return run.overrun_since is not None or self._model_moving(run, t)

    # -- steady stretches -----------------------------------------------------------------------------
    def _small_turn(self, turn_px: float) -> bool:
        if self._ppd is not None and self._ppd > 0:
            return abs(turn_px) / self._ppd <= CRUISE_MAX_TURN_DEG
        return abs(turn_px) <= CRUISE_MAX_TURN_PX_UNKNOWN_PPD

    def _cruise_gait(self, t_a: float, t_b: float) -> Gait | None:
        """The gait the character cruised in from frame `t_a` to frame `t_b`, or `None` if it may not have."""
        run = self._run
        if run is None or self._external is not None or t_a < run.origin - 1e-6 or run.flags & _CRUISE_SPOILERS:
            return None
        since, keys = self._keys_at(t_b)
        if keys != _FORWARD_ONLY:
            return None
        gait = run.gait_at(t_a)
        if run.switched_between(t_a - self._switch_settle_s(gait), t_b):
            return None
        g = self.params.gait(gait)
        settle = max(
            CRUISE_SETTLE_S, g.start_lag_s + g.accel_s + self.params.turn_s_per_180 + CRUISE_SETTLE_MARGIN_S
        )
        return gait if since <= t_a - settle else None

    def _switch_settle_s(self, gait: Gait) -> float:
        """How long after a switch into `gait` its stretch may begin: the ramp to its speed, with a margin."""
        g = self.params.gait(gait)
        return max(CRUISE_SWITCH_SETTLE_S, g.stop_lag_s + g.accel_s + CRUISE_SETTLE_MARGIN_S)

    def _cruise_range(self, gait: Gait) -> tuple[float, float]:
        """Speeds (px/s) a stretch of `gait` is searched over."""
        per_tile = self.px_per_tile
        lo, hi = GAIT_BOUNDS["speed"]
        v = self.params.gait(gait).speed * per_tile
        return (max(lo * per_tile, CRUISE_SEARCH_RANGE[0] * v), min(hi * per_tile, CRUISE_SEARCH_RANGE[1] * v))

    def _cruise_prior(self, gait: Gait) -> tuple[float, float] | None:
        """`(speed, sigma)` px/s of `gait` once calibrated well enough; not while calibrating, which measures anew."""
        if self.mode == "calibration" or self._cruise_confidence(gait) < READY_CONFIDENCE:
            return None
        v = self.params.gait(gait).speed * self.px_per_tile
        return (v, CRUISE_PRIOR_REL * v)

    def _resolve(self, windows: list[_CruiseWindow], gait: Gait) -> CruiseFit | None:
        """The one speed that explains every pair of `windows` (stretches of `gait`)."""
        pairs = [CruisePair(s.t_b - s.t_a, s.dy, s.wrapped) for w in windows for s in w.steps]
        return resolve_cruise(
            pairs,
            period_px=self.tile_px[1],
            speed_range=self._cruise_range(gait),
            prior=self._cruise_prior(gait),
        )

    def _window_fit(self, window: _CruiseWindow) -> CruiseFit | None:
        """The speed of `window`: from its own pairs, else together with the stretches of its gait left over this
        session because theirs was not unique either (the same gait cruises at the same speed); the fit covers
        those first, then `window`."""
        own = self._resolve([window], window.gait)
        pending = self._pending_cruise.get(window.gait, [])
        if (own is not None and own.unique) or not pending:
            return own
        joint = self._resolve([*pending, window], window.gait)
        return joint if (joint is not None and joint.unique) else own

    def _cruise_lead(self, gait: Gait, dt: float) -> tuple[float, float] | None:
        """The forward shift (px) to expect over `dt` cruising in `gait`, and how good that is: from the speed of
        the stretch in progress once unique, else from a calibrated cruise speed; `None` without either."""
        window = self._cruise
        fit = window.fit if (window is not None and window.gait == gait and window.run is self._run) else None
        if fit is not None and _pinned(fit):
            v = fit.speed_px_s
            return (v * dt, PRED_SIGMA_BASE_PX + 2.0 * fit.speed_sigma_px_s * dt + v * TIMING_S)
        prior = self._cruise_prior(gait)
        if prior is not None:
            v, sigma = prior
            return (v * dt, PRED_SIGMA_BASE_PX + sigma * dt + v * TIMING_S)
        return None

    def _cruise_pair(self, t_a: float, t_b: float, gait: Gait | None, step: _CruiseStep | None) -> None:
        """Add the frame pair `t_a`..`t_b` to the steady stretch of `gait` (`step`: its shift, `None` when not
        measured), or end the stretch (`gait` is `None`)."""
        window = self._cruise
        if window is not None and (gait != window.gait or window.run is not self._run or abs(t_a - window.t1) > 1e-6):
            self._end_cruise()
            window = None
        if gait is None or self._run is None:
            return
        if window is None:
            window = self._cruise = _CruiseWindow(gait, self._run, t_a, t_a)
        window.t1 = t_b
        if step is None:
            window.gaps += 1
        else:
            window.steps.append(step)
            window.fit = self._window_fit(window)
        if window.t1 - window.t0 >= CRUISE_MAX_S - 1e-6:
            window.complete = True

    def _end_cruise(self) -> None:
        """End the steady stretch in progress. Once clean (later readings are in) with a unique speed, it is taken
        if long enough, and its pairs not measured when they came join the run. A long one without a unique speed
        waits for the next of its gait, and the stretches waiting are solved with each such one first."""
        window, self._cruise = self._cruise, None
        if window is None or not window.steps:
            return
        gait = window.gait
        run = window.run
        seconds = window.t1 - window.t0
        long_enough = seconds >= CRUISE_MIN_S - 1e-6 and len(window.steps) >= CRUISE_MIN_PAIRS
        label = GAIT_LABELS[gait]
        if run.flags & _CRUISE_SPOILERS or run.switched_between(window.t0 - self._switch_settle_s(gait), window.t1):
            if long_enough:
                self.counts.cruise_dropped += 1
                self._log(f"{label}匀速段作废（{seconds:.2f}s）：按键或步态读数与这段不符。")
            return
        pending = self._pending_cruise.setdefault(gait, [])
        windows = [*pending, window] if long_enough else [window]
        fit = self._resolve(windows, gait)
        if (fit is None or not fit.unique) and len(windows) > 1:
            windows = [window]
            fit = self._resolve(windows, gait)
        if fit is not None and fit.unique:
            if len(windows) > 1:
                pending.clear()
            offset = 0
            for w in windows:
                n = len(w.steps)
                tiles, inliers = fit.tiles[offset : offset + n], fit.inliers[offset : offset + n]
                offset += n
                if w is window:
                    self._restore_steps(w, tiles, inliers)
                if long_enough:
                    self._take_stretch(w, tiles, inliers, together=len(windows) - 1)
            return
        if not long_enough:
            return
        wrapped = sum(1 for s in window.steps if s.wrapped)
        pending.append(window)
        missed = f"，另有 {window.gaps} 对未测出" if window.gaps else ""
        self._log(
            f"{label}匀速段暂缓（{seconds:.2f}s，测得 {len(window.steps)} 对画面位移，其中 {wrapped} 对地砖纹理重复、"
            f"只知不足一格的部分{missed}）：速度还不能唯一确定（{_fit_text(fit)}），等下一段直道一起求解。"
        )
        if len(pending) > CRUISE_PENDING_MAX:
            self._drop_pending(pending.pop(0))

    def _drop_pending(self, window: _CruiseWindow) -> None:
        self.counts.cruise_dropped += 1
        self.counts.cruise_unresolved += 1
        fit = self._resolve([window], window.gait)
        self._log(
            f"{GAIT_LABELS[window.gait]}匀速段不计（{window.t1 - window.t0:.2f}s）：与其他直道一起也求不出唯一的速度"
            f"（这段自己：{_fit_text(fit)}）。"
        )

    def _take_stretch(
        self, window: _CruiseWindow, tiles: tuple[int, ...], inliers: tuple[bool, ...], *, together: int
    ) -> None:
        """Keep `window` as a steady stretch, its pairs that agree with the speed found (`tiles` restored)."""
        period = self.tile_px[1]
        seconds = px = 0.0
        pairs = restored = 0
        for step, k, ok in zip(window.steps, tiles, inliers):
            if not ok:
                continue
            seconds += step.t_b - step.t_a
            px += step.dy + k * period
            pairs += 1
            restored += int(step.wrapped)
        label = GAIT_LABELS[window.gait]
        lo, hi = GAIT_BOUNDS["speed"]
        if pairs < CRUISE_MIN_PAIRS or seconds <= 0.0 or not lo <= px / period / seconds <= hi:
            self.counts.cruise_dropped += 1
            self._log(f"{label}匀速段作废（{window.t1 - window.t0:.2f}s）：和求出的速度相符的画面太少或速度不合理。")
            return
        tiles_walked = px / period
        self.profile.add_cruise(window.gait, seconds, tiles_walked)
        self._session_cruise.append((window.gait, seconds, tiles_walked))
        self.counts.cruise += 1
        self._apply_cruise(window.gait)
        speeds = self.profile.cruise_speeds(window.gait)
        self._update_confidence()
        line = cruise_sample_line(
            self.cruise_count(window.gait),
            window.gait,
            seconds=seconds,
            tiles=tiles_walked,
            pairs=pairs,
            restored=restored,
            px_per_tile=self.px_per_tile,
            kept=len(speeds),
            median_speed=statistics.median(speeds),
            confidence=self.gait_confidence(window.gait),
            ready=READY_CONFIDENCE,
            together=together,
        )
        self._log(line)

    def _restore_steps(self, window: _CruiseWindow, tiles: tuple[int, ...], inliers: tuple[bool, ...]) -> None:
        """The stretch's pairs that were not measured when they came, with their whole tiles back: into its run
        (still open: a stretch ends before its run does)."""
        run = window.run
        if run is not self._run:
            return
        period = self.tile_px[1]
        restored = False
        for step, k, ok in zip(window.steps, tiles, inliers):
            if step.online or not ok:
                continue
            dy = step.dy + k * period
            if len(run.increments) < MAX_RUN_INCREMENTS:
                sigma = 2.0 + 0.04 * math.hypot(step.dx, dy) + step.residual_px
                run.increments.append(Increment(step.t_a, step.t_b, step.dx, dy, sigma))
                run.gaps = max(0, run.gaps - 1)
                restored = True
            self.counts.measured += 1
            self.counts.unmeasured = max(0, self.counts.unmeasured - 1)
            self.counts.unresolved = max(0, self.counts.unresolved - 1)
            self.counts.restored += 1
        if restored:
            run.increments.sort(key=lambda inc: inc.t_a)

    def _apply_cruise(self, gait: Gait) -> None:
        self.params = _with_cruise_speeds(self.params, self.profile, (gait,))
        self.profile.params = self.params

    def _fixed_speeds(self, profile: PondWalkProfile) -> list[Gait]:
        return [g for g in GAITS if len(profile.cruise_speeds(g)) >= CRUISE_MIN_SAMPLES]

    def _close_run(self, *, settled: bool, rest_at: float | None = None) -> None:
        """End the run; `rest_at`: when a frame showed the character still, if later than the model's stop."""
        run = self._run
        if run is None:
            return
        self._end_cruise()
        self._run = None
        trace = run.trace(self.params)
        end = trace.motion_end if trace.motion_end is not None else 0.0
        self._rest_since = max(run.origin + end, rest_at if rest_at is not None else -math.inf)
        self._prev_trace = (run.origin, trace, run.direction)
        self.counts.runs += 1
        if sum(p.t_up - p.t_down for p in run.presses if p.t_up is not None) >= LONG_HOLD_S:
            self.counts.long_holds += 1
        presses = run.presses_rel()
        fit_after = -math.inf
        if "turn_unknown" in run.flags and presses:
            fit_after = presses[0].t_down + UNKNOWN_TURN_SKIP_S
        incs = tuple(
            Increment(i.t_a - run.origin, i.t_b - run.origin, i.dx_px, i.dy_px, i.sigma_px)
            for i in run.increments
        )
        walk_run = WalkRun(
            category=run.category,
            gait0=run.gait0,
            presses=presses,
            switches=run.switches_rel(),
            direction=run.direction,
            increments=incs,
            tile_px=self.tile_px,
            settled=settled and run.has_ref and run.gaps == 0,
            turn_known="turn_unknown" not in run.flags,
            fit_after=fit_after,
        )
        clean = not (run.flags & _UNCLEAN_FLAGS)
        measured_px: float | None = None
        predicted_px: float | None = None
        rel: float | None = None
        not_scored: str | None = None
        if not clean:
            not_scored = flag_text(run.flags & _UNCLEAN_FLAGS)
        elif not walk_run.settled:
            not_scored = "缺少起步前或停稳后的画面"
        elif "turn_unknown" in run.flags:
            not_scored = "起步前朝向未知"
        else:
            measured = walk_run.measured_total(self.params)
            if measured is None:
                not_scored = "地面位移未测出"
            else:
                predicted = walk_run.predicted_total(self.params)
                px_per_tile = walk_run.px_per_tile(self.params.side_scale)
                err_px = (measured - predicted) * px_per_tile
                rel = relative_error(measured, predicted)
                measured_px, predicted_px = measured * px_per_tile, predicted * px_per_tile
                straight = all(p.turn_deg is not None and p.turn_deg <= STRAIGHT_TURN_DEG for p in run.presses)
                keys = [run.category]
                if straight:
                    keys += [f"gait:{g}" for g in sorted(walk_run.gaits)]
                for key in keys:
                    self.session_errors.setdefault(key, ErrorStat()).add(err_px, relative=rel)
                    self.profile.stat(key).add(err_px, relative=rel)
        learned = clean and bool(walk_run.fit_increments())
        self._log_run(
            run, measured_px=measured_px, predicted_px=predicted_px, relative=rel, not_scored=not_scored, learned=learned
        )
        if learned:
            self.counts.learnable += 1
            self._buffer.append(walk_run)
            self._new_runs += 1
            for gait in walk_run.gaits:
                self.profile.runs[gait] = int(self.profile.runs.get(gait, 0)) + 1
            every = REFIT_EVERY_RUNS_CALIBRATION if self.mode == "calibration" else REFIT_EVERY_RUNS
            if self._new_runs >= every:
                self._refit()
        self._update_confidence()

    def _log_run(
        self,
        run: _Run,
        *,
        measured_px: float | None,
        predicted_px: float | None,
        relative: float | None,
        not_scored: str | None,
        learned: bool,
    ) -> None:
        """The log-file record of one closed run (the issue's per-run record: gait, keys, times, error)."""
        gaits = [run.gait0]
        for switch in run.switches:
            if switch.gait != gaits[-1]:
                gaits.append(switch.gait)
        hold_s = sum(max(0.0, p.t_up - p.t_down) for p in run.presses if p.t_up is not None)
        start_gait = self.params.walk if run.gait0 == "walk" else self.params.sprint
        # A single press let go before the model reaches cruise speed (start lag + acceleration).
        short = len(run.presses) == 1 and hold_s < start_gait.start_lag_s + start_gait.accel_s
        start = run.presses[0].t_down if run.presses else run.origin
        self._log(
            run_line(
                self.counts.runs,
                category=run.category,
                gaits=gaits,
                presses=len(run.presses),
                hold_s=hold_s,
                short=short,
                turn_deg=run.presses[0].turn_deg if run.presses else 0.0,
                frames=len(run.increments),
                start_s=start - self._t0,
                measured_px=measured_px,
                predicted_px=predicted_px,
                relative=relative,
                not_scored=not_scored,
                learned=learned,
            )
        )

    def _refit(self) -> None:
        self._new_runs = 0
        runs = list(self._buffer)
        if not runs:
            return
        total = sum(int(v) for v in self.profile.runs.values())
        fresh = (not self.profile_loaded and total < 3 * REFIT_EVERY_RUNS) or self.mode == "calibration"
        result = fit_motion_params(
            runs, self.params, prior_scale=2.5 if fresh else 1.0, fixed_speeds=self._fixed_speeds(self.profile)
        )
        self.counts.fits += 1
        self._last_fit = result
        if result.outlier_indices:
            drop = {id(runs[i]) for i in result.outlier_indices}
            self.counts.outliers += len(drop)
            self.profile.outlier_runs += len(drop)
            self._buffer = deque((r for r in self._buffer if id(r) not in drop), maxlen=RUN_BUFFER)
        if not result.ok:
            return
        if fresh:
            weight, rel_speed, abs_s, side = 1.0, 0.35, 0.08, 0.2
        else:
            weight, rel_speed, abs_s, side = (0.5 if total < 30 else 0.3), 0.08, 0.02, 0.05
        before = self.params
        self.params = blend_params(
            before, result.params, weight=weight, max_rel_speed=rel_speed, max_abs_s=abs_s, max_abs_side=side
        )
        self.profile.params = self.params
        self._log(
            f"走路模型更新（{result.used_runs} 段，剔除 {result.outlier_runs} 段）：步行 "
            f"{before.walk.speed * self.px_per_tile:.0f}→{self.params.walk.speed * self.px_per_tile:.0f}px/s、"
            f"滑行 {before.walk.glide_tiles() * self.px_per_tile:.0f}→"
            f"{self.params.walk.glide_tiles() * self.px_per_tile:.0f}px；奔跑 "
            f"{before.sprint.speed * self.px_per_tile:.0f}→{self.params.sprint.speed * self.px_per_tile:.0f}px/s。"
        )

    def _update_confidence(self) -> None:
        """Per gait, the better of: steady stretches (how many, how well their speeds agree), and start-to-stop runs
        (how many learned, how far off the model was on the latest)."""
        for gait in GAITS:
            self.profile.confidence[gait] = round(max(self._cruise_confidence(gait), self._run_confidence(gait)), 3)

    def _cruise_confidence(self, gait: Gait) -> float:
        speeds = self.profile.cruise_speeds(gait)
        coverage = min(1.0, CRUISE_CONFIDENCE_PER_STRETCH * len(speeds))
        spread = cruise_spread(speeds)
        if spread is None:
            return coverage
        quality = max(0.0, min(1.0, 1.0 - max(0.0, spread - CRUISE_SPREAD_FREE) / CRUISE_SPREAD_SPAN))
        return coverage * quality

    def _run_confidence(self, gait: Gait) -> float:
        runs = int(self.profile.runs.get(gait, 0))
        coverage = min(1.0, runs / FULL_COVERAGE_RUNS)
        stat = self.profile.errors.get(f"gait:{gait}")
        med = stat.median_rel(last=CONFIDENCE_WINDOW) if stat is not None else None
        if med is None:
            # Learned from, but never scored against a whole start-to-stop run yet.
            quality = 0.4 if runs else 0.0
        else:
            quality = max(0.0, min(1.0, 1.0 - max(0.0, med - CONFIDENCE_ERR_FREE) / CONFIDENCE_ERR_SPAN))
        return coverage * quality

    def _check_lattice(self) -> None:
        scale = self.position.lattice_scale
        if scale is None or self.mismatch_reason is not None:
            return
        old = self.profile.view.lattice_scale
        probe = ViewSignature(self.view.content_size, self.view.pitch, self.view.tile_px, scale)
        if old is not None and self.profile_loaded and len(self.position.lattice_ratios) >= 6:
            why = probe.mismatch(self.profile.view)
            if why is not None:
                self.mismatch_reason = f"走路标定档案与当前视角不一致（{why}），不复用旧标定"
                if self.mode == "calibration":
                    # Calibrating measures anew: go on from this session's data alone right away, so that the
                    # confidence the task waits for is that of the profile it saves.
                    self._log(f"{self.mismatch_reason}；改为只用本次标定的数据重新建立档案。")
                    self._rebuild_for_new_view()
                else:
                    self._log(f"{self.mismatch_reason}；本次结束后按新视角重新建立档案。")

    # -- releases -------------------------------------------------------------------------------------
    def _arm_releases(self, now: float) -> None:
        waiting = [(tag, rec) for tag, rec in self._releases.items() if rec.state == "waiting"]
        if not waiting:
            return
        if self._pending is not None and any(
            rec.ref_t is not None and rec.ref_t >= self._pending.t - RELEASE_FRAME_MATCH_S for _, rec in waiting
        ):
            self._flush_pending()
        run = self._run
        end = now
        if run is not None:
            motion_end = run.trace(self.params).motion_end
            if motion_end is not None:
                end = run.origin + motion_end
        for tag, rec in waiting:
            base = self._frame_at(rec.ref_t if rec.ref_t is not None else now)
            if base is None:
                self._drop_release(tag, rec, "找不到松键时的画面")
                continue
            ref_t = rec.ref_t if rec.ref_t is not None else now
            extra = 0.0
            if ref_t > base.t + RELEASE_FRAME_MATCH_S:
                extra = self._predicted_move(base.t, ref_t)[1]
            rec.ref_odo = base.odo + extra
            rec.ref_unmeasured = base.unmeasured
            rec.motion_end = end
            rec.state = "armed"

    def _frame_at(self, t: float) -> _FrameRec | None:
        best: _FrameRec | None = None
        for rec in self._frames:
            if rec.t <= t + RELEASE_FRAME_MATCH_S and (best is None or rec.t > best.t):
                best = rec
        return best

    def _resolve_releases(self, rec: _FrameRec) -> None:
        if not rec.time_known or self._held:
            return
        if self._run is not None and self._run.overrun_since is not None:
            return  # Still gliding past the model's stop: the stop point is not reached yet.
        for tag, release in self._releases.items():
            if release.state != "armed" or rec.t < release.motion_end + SETTLE_MARGIN_S:
                continue
            if rec.unmeasured != release.ref_unmeasured:
                self._drop_release(tag, release, "途中有画面未测出位移")
                continue
            measured_px = (rec.odo - release.ref_odo) * self.px_per_tile
            self._outcomes[tag] = (release.predicted_px, measured_px)
            release.state = "done"
            err = measured_px - release.predicted_px
            self.session_release_errors.setdefault(tag, ErrorStat()).add(err)
            self.profile.release_stat(tag).add(err)
            self._log(release_line(tag, predicted_px=release.predicted_px, measured_px=measured_px))

    def _drop_release(self, tag: str, release: _ReleaseRec, reason: str) -> None:
        """A noted release that can no longer be measured; `release_outcome` stays None for it."""
        release.state = "dropped"
        self._log(release_line(tag, predicted_px=release.predicted_px, measured_px=None, reason=reason))

    # -- reporting ------------------------------------------------------------------------------------
    def estimate(self) -> PositionEstimate:
        return self.position.estimate()

    def startup_line(self) -> str:
        """One line for the log when the patrol starts with the walk model on."""
        if self.profile_loaded:
            runs = sum(int(v) for v in self.profile.runs.values())
            state = (
                f"沿用已保存的档案（步行置信度 {self.gait_confidence('walk'):.2f}、"
                f"奔跑 {self.gait_confidence('sprint'):.2f}；匀速标定 步行 {len(self.profile.cruise_speeds('walk'))} 段、"
                f"奔跑 {len(self.profile.cruise_speeds('sprint'))} 段，已学 {runs} 段起停）"
            )
        else:
            state = f"{self.profile_note or '还没有走路标定档案'}，从默认模型开始"
        return f"走路标定（实验性）已开启：{state}；本次边走边学，只观察、不改动巡逻。"

    def finish_report(self) -> list[str]:
        """`finish`, then `summary_lines` for the log; never raises (but for `TaskStopped`)."""
        saved_path, save_ok = self.finish()
        try:
            return self.summary_lines(saved_path=saved_path, save_ok=save_ok)
        except TaskStopped:
            raise
        except Exception as exc:  # noqa: BLE001 - an experimental observer must never stop the patrol
            self._fail("summary_lines", exc)
            return self.summary_lines()

    def summary_lines(self, *, saved_path: Path | None = None, save_ok: bool | None = None) -> list[str]:
        if self.failed:
            return ["走路标定（实验性）本次因内部错误已停用，未保存。"]
        c = self.counts
        whole_tiles = (
            (c.ambiguous, "按预测取整格"),
            (c.led, "按匀速段速度取整格"),
            (c.restored, "匀速段求出速度后补齐整格"),
        )
        alias_parts = [f"{how} {n} 次" for n, how in whole_tiles if n]
        if alias_parts:
            alias_parts[0] = "地砖纹理重复、" + alias_parts[0]
        if c.realigned:
            alias_parts.append(f"按画面纠正整格 {c.realigned} 次")
        alias = f"（其中{'，'.join(alias_parts)}）" if alias_parts else ""
        unresolved = f"（其中匀速段内地砖纹理重复、整格未能确定 {c.unresolved} 次）" if c.unresolved else ""
        session: dict[str, list[tuple[float, float]]] = {g: [] for g in GAITS}
        for gait, seconds, tiles in self._session_cruise:
            session[gait].append((seconds, tiles))
        dropped = ""
        if c.cruise_dropped:
            dropped = f"，作废 {c.cruise_dropped} 段"
            if c.cruise_unresolved:
                dropped += f"（其中速度无法唯一确定 {c.cruise_unresolved} 段）"
        lines = [
            f"走路标定（实验性）本次：处理 {c.frames} 帧，地面位移测出 {c.measured} 次{alias}、未测出 {c.unmeasured} 次"
            f"{unresolved}；起停 {c.runs} 段（其中按住 W 超过 {LONG_HOLD_S:.1f}s 的直道 {c.long_holds} 段），可学习 "
            f"{c.learnable} 段，剔除异常 {c.outliers} 段，模型更新 {c.fits} 次。",
            f"本次匀速段：{cruise_text(session, px_per_tile=self.px_per_tile)}{dropped}。",
        ]
        if any(len(self.profile.cruise.get(g, [])) != len(session[g]) for g in GAITS):
            lines.append(
                f"档案里的匀速段（取中位数作匀速）：{cruise_text(self.profile.cruise, px_per_tile=self.px_per_tile)}。"
            )
        lines += [
            f"步行：{describe_gait(self.params.walk, px_per_tile=self.px_per_tile)}。",
            f"奔跑：{describe_gait(self.params.sprint, px_per_tile=self.px_per_tile)}。",
            f"置信度：{confidence_text(self.profile.confidence, ready=READY_CONFIDENCE)}。",
        ]
        if self.mismatch_reason is not None:
            lines.append(f"{self.mismatch_reason}。")
        elif self._rebuilt_for is not None:
            lines.append(f"{self._rebuilt_for}，已按新视角只用本次的数据重新建立档案。")
        lines.extend(error_lines(self.session_errors, self.session_release_errors))
        est = self.position.estimate()
        pos_parts = [
            f"沿线累计 {est.odometer:.1f} 格，当前格 {est.tile}（朝{est.heading_label}，沿线 σ {est.sigma_along:.2f} 格）",
            f"经过 {est.legs} 个拐点、记下 {est.anchors} 个锚点、回到已知锚点 {est.loop_closures} 次",
        ]
        if self.position.corner_snaps:
            snaps = self.position.corner_snaps
            pos_parts.append(f"拐点对齐平均修正 {sum(abs(v) for v in snaps) / len(snaps):.2f} 格")
        if self.position.anchor_drifts:
            drifts = self.position.anchor_drifts
            pos_parts.append(f"锚点回环平均漂移 {sum(drifts) / len(drifts):.2f} 格")
        if est.lap_tiles is not None:
            pos_parts.append(f"一圈约 {est.lap_tiles:.0f} 格")
        if self.position.lattice_scale is not None:
            pos_parts.append(f"格距比例 {self.position.lattice_scale:.3f}")
        lines.append("位置估计：" + "，".join(pos_parts) + "。")
        lines.append(view_line(self.view, lattice_scale=self.position.lattice_scale, cam_px_per_deg=self._ppd))
        lines.extend(self.pair_stats.summary_lines())
        if save_ok is True and saved_path is not None:
            lines.append(f"走路标定档案已保存：{saved_path}")
        elif save_ok is False:
            lines.append("走路标定档案保存失败，下次仍从上一次的档案开始。")
        return lines

    @_guarded((None, None))
    def finish(self) -> tuple[Path | None, bool | None]:
        """Close the session: last refit, statistics into the profile, save. `(path, saved)`; `(None, None)` if
        there was nothing worth saving."""
        if self._pending is not None:
            self._flush_pending()
        self._end_cruise()
        if self._run is not None and not self._run.held:
            self._close_run(settled=False)
        for windows in self._pending_cruise.values():
            for window in windows:
                self._drop_pending(window)
            windows.clear()
        if self._new_runs > 0 and len(self._buffer) >= 3:
            self._refit()
        if self.counts.learnable == 0 and not self._session_cruise and not self.profile_loaded:
            return (None, None)
        if self.mismatch_reason is not None:
            self._rebuild_for_new_view()
        scale = self.position.lattice_scale
        if scale is not None:
            self.profile.view = ViewSignature(self.view.content_size, self.view.pitch, self.view.tile_px, scale)
        if self._ppd is not None:
            self.profile.cam_px_per_deg = float(self._ppd)
        self.profile.sessions += 1
        self.profile.push_history(
            {
                "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "mode": self.mode,
                "runs": self.counts.learnable,
                "cruise": {g: self.cruise_count(g) for g in GAITS},
                "outliers": self.counts.outliers,
                "walk_px_s": round(self.params.walk.speed * self.px_per_tile, 1),
                "sprint_px_s": round(self.params.sprint.speed * self.px_per_tile, 1),
                "confidence": {g: self.gait_confidence(g) for g in GAITS},
                "odometer_tiles": round(self.position.odometer, 1),
            }
        )
        if self.store is None:
            return (None, None)
        ok = self.store.save(self.profile)
        return (self.store.path, ok)

    def _rebuild_for_new_view(self) -> None:
        """The view changed: start the profile over from this session's runs alone."""
        fresh = PondWalkProfile(view=self.view)
        for gait, seconds, tiles in self._session_cruise:
            fresh.add_cruise(gait, seconds, tiles)
        runs = list(self._buffer)
        params = _with_cruise_speeds(MotionParams(), fresh, GAITS)
        if len(runs) >= 3:
            result = fit_motion_params(runs, params, prior_scale=2.5, fixed_speeds=self._fixed_speeds(fresh))
            if result.ok:
                params = result.params
        fresh.params = params
        for run in runs:
            for gait in run.gaits:
                fresh.runs[gait] = int(fresh.runs.get(gait, 0)) + 1
        for key, stat in self.session_errors.items():
            fresh.errors[key] = ErrorStat(stat.count, stat.sum_signed, stat.sum_abs, list(stat.recent), list(stat.recent_rel))
        self.profile = fresh
        self.params = params
        self.profile_loaded = False
        self._rebuilt_for = self.mismatch_reason
        self.mismatch_reason = None
        self._update_confidence()


__all__ = ["MOVE_KEYS", "READY_CONFIDENCE", "PondWalkTracker", "TrackerMode"]

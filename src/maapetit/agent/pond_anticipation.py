"""Look-ahead for the pond white-line patrol (experimental): early braking, corner pre-turns and sprint hold.

The patrol acts on frames that are old by the time it acts on them: the character walks on while a frame is
captured, segmented and searched for fish, and a little longer before the game applies the key. These strategies
act on where the character will be instead of where the frame shows it:

- Early braking lets go of `W` before a target (a fish coming into cast range, a corner) so the slide ends there.
- A corner pre-turn turns part of a bend before reaching it and the rest on the next leg, without stopping;
  sprint cornering (「弯道快才是真的快」) keeps sprinting into bends. Off the line after one, the character walks back
  the way it came and takes that bend walking.
- Sprint hold keeps sprinting past fish that will not come into cast range, or not yet; a reason to leave sprint that
  one frame alone shows (a misread fish shadow, the line's angle jittering, a brief dropout) is checked on one more
  frame of sprinting first. Without a walk model to rely on it keeps the parts that need none: fish that will never
  come into cast range are passed, and the line's angle only on a frame with the line running on far ahead.

The walk model (走路标定, issue #768) gives the speed and how far the character slides after letting go; the camera
yaw profile (镜头旋转标定, `navigation.camera_yaw`, issue #769) gives the mouse counts for a turn of the view. A run
with a strategy switched on and a calibration it needs switched off or never made does not start (the fishing
action says where to add which calibration task); while one is still unsure, the strategies that need it leave the
patrol to its usual behaviour.
Pre-turns also check the profile: when the camera keeps turning further or shorter than it says, they stop for the
session and report it (`on_yaw_mismatch`). What is learned here is kept per game content size: the input latency on
top of the measured frame age, when the second turn of a pre-turn comes and how far it turns, and the margin sprint
hold keeps before a fish.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time
from typing import Literal, Protocol

from maapetit.agent.coastal_vision import PLAYER_SCREEN_CENTER, FishShadow
from maapetit.agent.inland_fishing_vision import (
    INLAND_LOWER_READY_MAX_DIST_PX,
    INLAND_LOWER_READY_MIN_Y,
    INLAND_READY_MAX_DIST_PX,
    INLAND_READY_MIN_Y,
    INLAND_SIDE_READY_MAX_DIST_PX,
    INLAND_SIDE_READY_MIN_Y,
)
from maapetit.agent.navigation.camera_yaw import GROUND_FORESHORTENING, leg_bearing_deg
from maapetit.agent.navigation.line_contour import (
    LineContour2DPlan,
    white_line_corner_ahead_px,
    white_line_corner_leg_slope,
)
from maapetit.agent.tree_chopping_vision import PLAYER_TILE_CENTER_XY

Gait = Literal["walk", "sprint"]
BendKind = Literal["90", "45", "oblique"]
Pace = Literal["keep", "walk"]
# Why a frame says leave sprint: a fish coming into cast range, the line ahead (its angle, the distance off it, a
# corner or its end), or the line not found.
SprintStopKind = Literal["fish", "line", "lost"]

GAITS: tuple[Gait, ...] = ("walk", "sprint")
BEND_KINDS: tuple[BendKind, ...] = ("90", "45", "oblique")

# The game takes a while longer than the measured frame age to apply a key: the screenshot pipeline and the game's
# own input lag. Learned per inference backend and gait from where the character actually stopped.
LATENCY_PRIOR_S: float = 0.05
LATENCY_MIN_S: float = -0.05
LATENCY_MAX_S: float = 0.35
# Below this speed a stop says little about the latency.
LATENCY_MIN_SPEED_PX_S: float = 80.0
# A frame older than this when acted on was held up (a popup, a pause): no look-ahead from it.
MAX_FRAME_AGE_S: float = 1.2
# Time between two patrol decisions while `W` stays held, until measured.
TICK_PRIOR_S: float = 0.30
TICK_MIN_S: float = 0.06
TICK_MAX_S: float = 0.80

# Early braking: aim this far into a fish's cast band (or half of it, when shorter), so a fish swimming a little or a
# stop a little short still leaves it in range.
BRAKE_ENTRY_MARGIN_PX: float = 35.0
# Standing short of a target by at most this much, take one measured tap there instead of walking on and braking.
BRAKE_TAP_MAX_PX: float = 140.0
BRAKE_TAP_MIN_PX: float = 12.0
BRAKE_TAP_MAX_S: float = 0.6
# Shortest tap: the walk model counts any shorter one as its minimum step, and the game may miss a much shorter one.
BRAKE_TAP_MIN_HOLD_S: float = 0.10
# Let the slide end before the next frame measures it.
BRAKE_SETTLE_S: float = 0.10
# The walk model reports a stop once the slide is over and a frame has come in; give up on one after this many.
BRAKE_OUTCOME_TICKS: int = 6

# Pre-turns take bends from about 30 deg (`line_contour.white_line_corner_leg_slope` at this slope) up to just past
# square. Tighter bends and U-turns stay with the usual turn in place.
PRETURN_MAX_SLOPE: float = 1.35
# A next leg read this level is a square corner (the usual `white_line_corner_leg_slope` limit, about 60-120 deg); a
# reading of any other bend needs a second frame agreeing within `BEND_SLOPE_AGREE`.
SQUARE_CORNER_MAX_SLOPE: float = 0.45
BEND_SLOPE_AGREE: float = 0.35
PRETURN_MIN_TURN_DEG: float = 28.0
PRETURN_MAX_TURN_DEG: float = 125.0
# Share of a bend turned before it (issue #770: about 45 deg of a square corner, 25 of a 45 deg bend).
PRETURN_RATIO_90: float = 0.5
PRETURN_RATIO_45: float = 25.0 / 45.0
PRETURN_RATIO_MIN: float = 0.25
PRETURN_RATIO_MAX: float = 0.75
# How far (ground px; a road is 100 wide with the line down its middle) the cut runs inside the bend.
PRETURN_CUT_PX: float = 30.0
# Past the bend by up to this much (screen px), still turn while walking; farther, turn in place as usual.
PRETURN_LATE_TOLERANCE_PX: float = 15.0
# Only from on the line, facing along it.
PRETURN_MAX_DIST_TO_LINE_PX: float = 60.0
PRETURN_MAX_WALKED_BEARING_DEG: float = 12.0
PRETURN_SETTLE_S: float = 0.05
# A pre-turn is judged on the frame after it, when that shows a straight leg ahead (bending at most this much).
PRETURN_ALIGN_MAX_BEND_DEG: float = 12.0
# A pre-turn that ends off the line or still needs a turn in place failed. This many failures among the last
# `PRETURN_FAIL_WINDOW` of a kind of bend turn that kind back to the usual way for the rest of the session.
PRETURN_FAIL_LIMIT: int = 2
PRETURN_FAIL_WINDOW: int = 4
PRETURN_FAIL_BEARING_DEG: float = 58.0
# Out of a pre-turn off the next leg toward the outside of the bend, with the line still in view, the second turn came
# too late (at sprint speed, say): next time it comes that much earlier, the cut that much shorter, never before the
# first turn; toward the inside, later. Learned per kind of bend and gait, within these bounds (s). Only running off
# the line moves the first turn earlier (sprint cornering, `SPRINT_CORNER_LEAD_UP_S`).
PRETURN_SECOND_LEAD_MIN_S: float = -0.20
PRETURN_SECOND_LEAD_MAX_S: float = 0.30
PRETURN_TURN_FIX_MAX_DEG: float = 25.0
# Each pre-turn also checks the camera yaw profile: how far the camera turned (the bend, less what was left of it
# after) over how far the profile said the counts sent would turn it. Over bends of `PRETURN_YAW_CHECK_MIN_DEG` or
# more, a median of `PRETURN_YAW_MIN_SAMPLES` or more off by over `PRETURN_YAW_MISMATCH` means the profile no longer
# fits (the in-game camera sensitivity changed, say): no more pre-turns this session, and none of this session's
# pre-turn learning is kept. Wider than the profile's own check on turns in place (8%): these are read on the move.
PRETURN_YAW_CHECK_MIN_DEG: float = 60.0
PRETURN_YAW_MIN_SAMPLES: int = 6
PRETURN_YAW_MISMATCH: float = 0.10
# Pre-turn learning holds for the profile it was learned with: it starts over when the counts a degree differ by
# more than this (refining the profile moves them by at most 1% a session).
PRETURN_YAW_RECALIBRATED: float = 0.05
# Keep sprinting toward a bend seen past the near look-ahead point only with room for a full pre-turn left at the
# next frame plus this much.
PRETURN_PACE_MARGIN_PX: float = 20.0
# Sprint cornering (`corner_style` "sprint", 「弯道快才是真的快」): keep sprinting into bends even without room for a full
# pre-turn, taking them late and tight. After running off the line, sprint pre-turns turn `SPRINT_CORNER_LEAD_UP_S`
# earlier (up to `SPRINT_CORNER_LEAD_MAX_S`), and `SPRINT_CORNER_LEAD_DOWN_S` later again after each that came out on
# the next leg (aiming at about one run-off in nine: a run-off costs a walk back). One still well short of the next leg
# leaves it as it is. Running off in `SPRINT_CORNER_FAIL_LIMIT` of the last `SPRINT_CORNER_FAIL_WINDOW` takes bends
# walking for the rest of the session.
SPRINT_CORNER_LEAD_UP_S: float = 0.04
SPRINT_CORNER_LEAD_DOWN_S: float = 0.005
SPRINT_CORNER_LEAD_MAX_S: float = 0.24
SPRINT_CORNER_FAIL_LIMIT: int = 2
SPRINT_CORNER_FAIL_WINDOW: int = 4
# Sprint cornering: still this far (deg) off the next leg on the frame after a pre-turn, turn onto it at once while
# sliding on with `W` held, instead of stopping to turn in place.
PRETURN_SLIDE_MIN_DEG: float = 10.0
PRETURN_SLIDE_MAX_DEG: float = 100.0
# Off the line after a pre-turn: walk back the way it came in pulses of `RETRACE_PULSE_S`, each stretch for its
# estimated length times `RETRACE_MARGIN` (at most `RETRACE_MAX_S`), until the line is back under the feet.
RETRACE_PULSE_S: float = 0.20
RETRACE_SETTLE_S: float = 0.06
RETRACE_MARGIN: float = 1.25
RETRACE_MAX_S: float = 1.5
RETRACE_FALLBACK_S: float = 0.6
RETRACE_DONE_LINE_DIST_PX: float = 55.0

# Sprint hold: leave sprint once a fish's cast band starts within the sprint stopping distance, one more frame of
# sprinting and this margin. Raised after fish came into range while still sprinting, lowered after slowing down
# for fish that were never cast at.
SPRINT_MARGIN_PRIOR_PX: float = 40.0
SPRINT_MARGIN_MIN_PX: float = 0.0
SPRINT_MARGIN_MAX_PX: float = 160.0
SPRINT_MARGIN_UP_PX: float = 15.0
SPRINT_MARGIN_DOWN_PX: float = 5.0
# A slowdown with no fish in cast range this many frames later was for nothing.
SPRINT_SLOWDOWN_TICKS: int = 8
# Sprint hold, leaving sprint on noise: a reason to leave sprint that one frame alone shows is let pass for one more
# frame of sprinting while that frame and the sprint slide still end `SPRINT_DEFER_MARGIN_PX` short of what it is for
# (never two frames in a row: shown again, it is real). Trouble in the `SPRINT_DEFER_WATCH_TICKS` frames after leaving
# sprint a frame late (the line lost past a brief dropout, a fish in cast range while still sprinting), in
# `SPRINT_DEFER_FAIL_LIMIT` of the last `SPRINT_DEFER_FAIL_WINDOW` times, leaves sprint at once again for the session.
SPRINT_DEFER_MARGIN_PX: float = 30.0
SPRINT_DEFER_WATCH_TICKS: int = 3
SPRINT_DEFER_FAIL_LIMIT: int = 2
SPRINT_DEFER_FAIL_WINDOW: int = 4
# Patrol side: only an off-line distance up to this far may be noise (the sprinting limit is 110 px).
SPRINT_DEFER_MAX_DIST_PX: float = 150.0
# Without a walk model to rely on for sprinting: what one more frame of sprinting and the slide after it are taken to
# cover (screen px; about what the walk model's starting values give at the usual frame period), in proportion on a
# slower one. Only the line's angle (`line`) is let pass then, with the line running on that far and the margin.
SPRINT_DEFER_FALLBACK_PX: float = 300.0

SAMPLE_WINDOW: int = 24
MIN_SAMPLES: int = 3
OUTLIER_MAD_K: float = 3.5
# This many outliers in a row mean the setup changed (another PC, another game setting): start over from them.
OUTLIER_RESTART_STREAK: int = 4
STORE_VERSION: int = 1

_CAST_BANDS: tuple[tuple[float, float], ...] = (
    (INLAND_READY_MIN_Y, INLAND_READY_MAX_DIST_PX),
    (INLAND_SIDE_READY_MIN_Y, INLAND_SIDE_READY_MAX_DIST_PX),
    (INLAND_LOWER_READY_MIN_Y, INLAND_LOWER_READY_MAX_DIST_PX),
)


class WalkModel(Protocol):
    """What the look-ahead reads from the walk model (`PondWalkTracker`, 走路标定).

    Distances are 1280x720 screen px along the screen's y axis (straight ahead), times `time.perf_counter` seconds.
    """

    @property
    def profile_loaded(self) -> bool: ...

    @property
    def profile_note(self) -> str: ...

    @property
    def model_ready(self) -> bool: ...

    @property
    def unavailable_reason(self) -> str | None: ...

    @property
    def last_frame_captured_at(self) -> float | None: ...

    def gait_ready(self, gait: Gait) -> bool: ...

    def speed_px_s(self) -> float: ...

    def stop_distance_px(self) -> float: ...

    def hold_distance_px(
        self, gait: Gait, hold_s: float, *, from_rest: bool = True, include_glide: bool = True
    ) -> float: ...

    def note_release(self, *, tag: str, predicted_stop_px: float, frame_captured_at: float | None = None) -> None: ...

    def release_outcome(self, tag: str) -> tuple[float, float] | None: ...


class YawModel(Protocol):
    """What the look-ahead reads from the camera yaw profile (`CameraYawProfile`, 旋转标定)."""

    def counts_for_deg(self, deg: float) -> int: ...


@dataclass(frozen=True)
class AnticipationOptions:
    """The experimental strategies switched on (all off by default) and the share of a bend turned before it."""

    early_brake: bool = False
    corner_preturn: bool = False
    sprint_hold: bool = False
    sprint_corners: bool = False
    preturn_ratio_90: float = PRETURN_RATIO_90
    preturn_ratio_45: float = PRETURN_RATIO_45

    @property
    def enabled(self) -> bool:
        return self.early_brake or self.corner_preturn or self.sprint_hold

    @classmethod
    def from_params(cls, params: Mapping[str, object]) -> AnticipationOptions:
        """Read the task parameters; each strategy needs the master switch `patrol_experiments` as well as its own.

        `corner_preturn_deg_90` / `corner_preturn_deg_45`: degrees turned before a square / 45 deg bend.
        `corner_style`: "sprint" keeps sprinting into bends (sprint cornering); anything else takes them walking when
        a full pre-turn does not fit at sprint.
        """
        if params.get("patrol_experiments") is not True:
            return cls()
        corner_preturn = params.get("corner_preturn") is True
        return cls(
            early_brake=params.get("early_brake") is True,
            corner_preturn=corner_preturn,
            sprint_hold=params.get("sprint_hold") is True,
            sprint_corners=corner_preturn and params.get("corner_style") == "sprint",
            preturn_ratio_90=_preturn_share(params.get("corner_preturn_deg_90"), 90.0, PRETURN_RATIO_90),
            preturn_ratio_45=_preturn_share(params.get("corner_preturn_deg_45"), 45.0, PRETURN_RATIO_45),
        )


def _preturn_share(raw: object, bend_deg: float, default: float) -> float:
    """Share of a `bend_deg` bend turned before it, from the degrees set for it; `default` unset or out of range."""
    if isinstance(raw, str):
        try:
            raw = float(raw.strip())
        except ValueError:
            return default
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return default
    share = float(raw) / float(bend_deg)
    if not math.isfinite(share) or not PRETURN_RATIO_MIN <= share <= PRETURN_RATIO_MAX:
        return default
    return share


def fish_band_advance(
    fish: FishShadow, *, player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER
) -> tuple[float, float] | None:
    """Screen px of walking straight on over which `fish` lies in cast range: `(start, end)`, `start >= 0`.

    Walking on scrolls the ground down the screen, so after `d` px a fish at `(cx, cy)` is at `(cx, cy + d)`. The
    range is that of `is_ready_to_cast_inland` (land barriers aside). `None` when the fish passes too far to the
    side ever to come into range, or has already gone past it.
    """
    px, py = float(player_xy[0]), float(player_xy[1])
    lateral = abs(float(fish.cx) - px)
    spans: list[tuple[float, float]] = []
    for min_y, max_dist in _CAST_BANDS:
        if lateral > max_dist:
            continue
        half = math.sqrt(max_dist * max_dist - lateral * lateral)
        lo = max(min_y, py - half) - float(fish.cy)
        hi = py + half - float(fish.cy)
        if hi >= max(lo, 0.0):
            spans.append((lo, hi))
    if not spans:
        return None
    spans.sort()
    merged: list[tuple[float, float]] = []
    for lo, hi in spans:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    for lo, hi in merged:
        if hi >= 0.0:
            return (max(0.0, lo), hi)
    return None


def brake_due(target_px: float, stop_px: float, tick_px: float) -> bool:
    """Let go of `W` now: holding it to the next frame would stop farther past the target than now stops short of it.

    `stop_px` is where letting go now stops (px past the frame acted on), `tick_px` how much farther one more frame
    of walking takes the character.
    """
    return float(stop_px) + 0.5 * max(0.0, float(tick_px)) >= float(target_px)


def bend_kind(turn_deg: float) -> BendKind:
    """Kind of bend, for learning each separately: square (75-105 deg), 45 (35-55 deg) or oblique."""
    t = abs(float(turn_deg))
    if 75.0 <= t <= 105.0:
        return "90"
    if 35.0 <= t <= 55.0:
        return "45"
    return "oblique"


def preturn_ratio(turn_deg: float, *, ratio_90: float = PRETURN_RATIO_90, ratio_45: float = PRETURN_RATIO_45) -> float:
    """Share of a bend turned before it: the 90 and 45 deg settings, in between and beyond along the line through them."""
    t = abs(float(turn_deg))
    ratio = ratio_45 + (ratio_90 - ratio_45) * (t - 45.0) / 45.0
    return max(PRETURN_RATIO_MIN, min(PRETURN_RATIO_MAX, ratio))


@dataclass(frozen=True)
class BendAhead:
    """A bend ahead: `ahead_px` straight on (screen px), the turn onto the next leg, `side` +1 right.

    `confirmed` is `False` for a single reading of a bend that is not square, to be read again before turning.
    """

    ahead_px: float
    turn_deg: float
    side: int
    kind: BendKind
    confirmed: bool = True


def read_bend(
    plan: LineContour2DPlan,
    *,
    leg_slope: float | None = None,
    player_xy: tuple[float, float] | None = None,
) -> BendAhead | None:
    """The bend ahead once both look-ahead points are on the next leg (`white_line_corner_leg_slope`, gentler too).

    `leg_slope` replaces this frame's reading of the next leg (a slope read over several frames).
    """
    slope = white_line_corner_leg_slope(plan, player_xy, max_slope=PRETURN_MAX_SLOPE)
    if slope is None:
        return None
    use = slope if leg_slope is None else float(leg_slope)
    ahead = white_line_corner_ahead_px(plan, player_xy, leg_slope=use, max_slope=PRETURN_MAX_SLOPE)
    if ahead is None:
        return None
    px = float(PLAYER_TILE_CENTER_XY[0]) if player_xy is None else float(player_xy[0])
    side = 1 if plan.target_xy[0] >= px else -1
    turn = abs(leg_bearing_deg(use, side))
    if not PRETURN_MIN_TURN_DEG <= turn <= PRETURN_MAX_TURN_DEG:
        return None
    return BendAhead(ahead_px=float(ahead), turn_deg=turn, side=side, kind=bend_kind(turn))


@dataclass(frozen=True)
class PreturnPlan:
    """Walk `wait_s`, turn `first_deg` toward the bend, walk `cut_s` across it, turn `second_deg` onto the next leg.

    `second_lead_s`: how much shorter than the geometry `cut_s` was made, for a second turn that comes late.
    """

    wait_s: float
    first_deg: float
    cut_s: float
    second_deg: float
    late: bool
    second_lead_s: float = 0.0


@dataclass(frozen=True)
class PreturnCheck:
    """The frame after a pre-turn: it `ran_off` the line, or the next leg is still `turn_deg` off (+ right).

    `sprint_corner`: the pre-turn was taken sprinting by sprint cornering, which sets the rest right on the move.
    """

    ran_off: bool = False
    turn_deg: float = 0.0
    sprint_corner: bool = False


@dataclass(frozen=True)
class PreturnTrace:
    """What a pre-turn did, to walk it back: its two turns (camera counts), its cut and the speed it went at.

    `ended_at` is when the second turn was done (the look-ahead's clock); the character walked on from there.
    """

    first_dx: int
    second_dx: int
    cut_px: float
    speed_px_s: float
    ended_at: float


def plan_preturn(
    *,
    ahead_px: float,
    turn_deg: float,
    ratio: float,
    speed_px_s: float,
    cut_px: float = PRETURN_CUT_PX,
    late_tolerance_px: float = PRETURN_LATE_TOLERANCE_PX,
) -> PreturnPlan | None:
    """Two turns that take a bend `ahead_px` (screen px, from where the character is now) on the move.

    The first turn (`ratio` of the bend) comes where a straight cut to the next leg runs `cut_px` (ground px) inside
    the bend; the second where the cut meets the next leg. Nearer than that, the first turn comes at once and aims
    at the same point on the next leg (`late`). `None` past the bend by more than `late_tolerance_px`, or when not
    moving.
    """
    v_ground = float(speed_px_s) / GROUND_FORESHORTENING
    theta = math.radians(abs(float(turn_deg)))
    if v_ground <= 1.0 or not 0.0 < theta < math.pi:
        return None
    if float(ahead_px) < -float(late_tolerance_px):
        return None
    first = theta * max(PRETURN_RATIO_MIN, min(PRETURN_RATIO_MAX, float(ratio)))
    second = theta - first
    lead = float(cut_px) / math.sin(first)  # ground px before the bend
    exit_px = float(cut_px) / math.sin(second)  # ground px past the bend, on the next leg
    c = max(0.0, float(ahead_px)) / GROUND_FORESHORTENING
    if c >= lead:
        cut = lead * math.sin(theta) / math.sin(second)
        return PreturnPlan(
            wait_s=(c - lead) / v_ground,
            first_deg=math.degrees(first),
            cut_s=cut / v_ground,
            second_deg=math.degrees(second),
            late=False,
        )
    late_first = math.atan2(exit_px * math.sin(theta), c + exit_px * math.cos(theta))
    cut = math.sqrt(c * c + exit_px * exit_px + 2.0 * c * exit_px * math.cos(theta))
    return PreturnPlan(
        wait_s=0.0,
        first_deg=math.degrees(late_first),
        cut_s=cut / v_ground,
        second_deg=math.degrees(theta - late_first),
        late=True,
    )


def leg_alignment(
    plan: LineContour2DPlan, *, player_xy: tuple[float, float] | None = None
) -> tuple[float, float] | None:
    """`(heading deg, offset ground px)` of a straight leg ahead, from its two look-ahead points.

    Heading is the leg's world yaw (+ right); offset is where the leg passes the feet (+ to the right of them).
    `None` unless the plan shows a straight leg running on ahead.
    """
    if not plan.found or plan.at_dead_end:
        return None
    if abs(float(plan.preview_bearing_deg) - float(plan.bearing_deg)) > PRETURN_ALIGN_MAX_BEND_DEG:
        return None
    px, py = (
        (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1]))
        if player_xy is None
        else (float(player_xy[0]), float(player_xy[1]))
    )
    tx, ty = plan.target_xy
    qx, qy = plan.preview_xy
    rise = float(ty) - float(qy)
    if rise < 40.0:
        return None
    heading = math.degrees(math.atan2(float(qx) - float(tx), rise / GROUND_FORESHORTENING))
    x_at_feet = float(tx) + (float(qx) - float(tx)) * (py - float(ty)) / (float(qy) - float(ty))
    return (heading, x_at_feet - px)


class RobustSeries:
    """Recent samples of a learned value; one far off the rest is set aside unless several in a row are."""

    def __init__(self, values: Iterable[float] = (), *, floor: float, window: int = SAMPLE_WINDOW) -> None:
        self._values: deque[float] = deque(maxlen=max(MIN_SAMPLES, int(window)))
        for v in values:
            if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v)):
                self._values.append(float(v))
        self._floor = float(floor)
        self._outlier_streak = 0

    def __len__(self) -> int:
        return len(self._values)

    @property
    def values(self) -> list[float]:
        return list(self._values)

    def add(self, value: float) -> bool:
        """Add a sample; `False` when set aside as an outlier."""
        v = float(value)
        if not math.isfinite(v):
            return False
        if len(self._values) >= 5:
            med = statistics.median(self._values)
            mad = statistics.median(abs(x - med) for x in self._values)
            if abs(v - med) > max(OUTLIER_MAD_K * 1.4826 * mad, self._floor):
                self._outlier_streak += 1
                if self._outlier_streak < OUTLIER_RESTART_STREAK:
                    return False
                self._values.clear()
        self._outlier_streak = 0
        self._values.append(v)
        return True

    def estimate(self) -> float | None:
        return statistics.median(self._values) if len(self._values) >= MIN_SAMPLES else None

    def spread(self) -> float | None:
        """Robust standard deviation (scaled MAD), or `None` with too few samples."""
        if len(self._values) < MIN_SAMPLES:
            return None
        med = statistics.median(self._values)
        return 1.4826 * statistics.median(abs(x - med) for x in self._values)


class AnticipationStore:
    """Learned look-ahead values for one game content size, kept between sessions (`config/pond_anticipation`)."""

    def __init__(self, content_size: tuple[int, int], *, path: Path | None = None) -> None:
        width, height = int(content_size[0]), int(content_size[1])
        if width <= 0 or height <= 0:
            raise ValueError("content size must be positive")
        self.content_size = (width, height)
        if path is None:
            from maapetit.agent.runtime_paths import data_directory
            from maapetit.paths import app_root

            path = data_directory(app_root()) / "config" / "pond_anticipation" / f"pond-{width}x{height}.json"
        self.path = Path(path)
        self.unreadable = False

    def load(self) -> tuple[dict[str, list[float]], dict[str, float]]:
        """`(series, scalars)`; empty when missing, unreadable or from another version or size."""
        self.unreadable = False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return ({}, {})
        except (OSError, ValueError, RecursionError):
            self.unreadable = True
            return ({}, {})
        if (
            not isinstance(data, dict)
            or data.get("version") != STORE_VERSION
            or data.get("content_size") != list(self.content_size)
        ):
            self.unreadable = True
            return ({}, {})
        series: dict[str, list[float]] = {}
        raw_series = data.get("series")
        if isinstance(raw_series, dict):
            for key, values in raw_series.items():
                if isinstance(key, str) and isinstance(values, list):
                    series[key] = [
                        float(v) for v in values
                        if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v))
                    ][-SAMPLE_WINDOW:]
        scalars: dict[str, float] = {}
        raw_scalars = data.get("scalars")
        if isinstance(raw_scalars, dict):
            for key, value in raw_scalars.items():
                if (
                    isinstance(key, str) and isinstance(value, int | float) and not isinstance(value, bool)
                    and math.isfinite(float(value))
                ):
                    scalars[key] = float(value)
        return (series, scalars)

    def save(self, series: Mapping[str, Sequence[float]], scalars: Mapping[str, float]) -> bool:
        payload = {
            "version": STORE_VERSION,
            "content_size": list(self.content_size),
            "series": {k: [round(float(v), 4) for v in vs] for k, vs in sorted(series.items()) if vs},
            "scalars": {k: round(float(v), 4) for k, v in sorted(scalars.items())},
        }
        tmp: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.path.parent, mode="w", encoding="utf-8", delete=False) as stream:
                tmp = Path(stream.name)
                json.dump(payload, stream, ensure_ascii=False, indent=1, allow_nan=False)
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


@dataclass(frozen=True)
class StopPrediction:
    """Where letting go of `W` now stops (px past the frame acted on) and what one more frame of walking adds."""

    stop_px: float
    tick_px: float
    speed_px_s: float
    frame_age_s: float
    latency_s: float
    gait: Gait


@dataclass(frozen=True)
class FishOutlook:
    """The fish to stop for (`target_px` of walking on, its cast band) and whether not to sprint for it.

    `slow_down` is what the patrol takes as a fish candidate: leave sprint (or do not start it) for this fish.
    `timed`: from the walk model's timing; without it any fish that can come into cast range slows the patrol, as
    usual, and nothing is aimed at or learned.
    """

    target_px: float | None
    band: tuple[float, float] | None
    slow_down: bool
    timed: bool = True


@dataclass
class _PendingBrake:
    gait: Gait
    speed_px_s: float
    latency_s: float
    ticks: int = 0


@dataclass
class _PendingPreturn:
    bend: BendAhead
    plan: PreturnPlan
    gait: Gait
    speed_px_s: float
    lead_s: float
    turn_fix_deg: float
    sprint_corner: bool = False


class PatrolAnticipation:
    """Per-session state of the experimental look-ahead strategies (see the module docstring)."""

    def __init__(
        self,
        options: AnticipationOptions,
        *,
        backend: str = "",
        walk_model: Callable[[], WalkModel | None] = lambda: None,
        yaw_model: Callable[[], YawModel | None] = lambda: None,
        on_yaw_mismatch: Callable[[float], None] | None = None,
        store: AnticipationStore | None = None,
        clock: Callable[[], float] = time.perf_counter,
        log: Callable[[str], None] | None = None,
    ) -> None:
        """`on_yaw_mismatch(turn_ratio)`: pre-turns found the camera yaw profile off (camera turn over planned)."""
        self.options = options
        self._backend = str(backend or "default")
        self._walk_model = walk_model
        self._yaw_model = yaw_model
        self._on_yaw_mismatch = on_yaw_mismatch
        self._store = store
        self._clock = clock
        self._log = log
        series, scalars = store.load() if store is not None else ({}, {})
        self.store_was_unreadable = store is not None and store.unreadable
        self._latency: dict[Gait, RobustSeries] = {
            g: RobustSeries(series.get(self._latency_key(g), ()), floor=0.04) for g in GAITS
        }
        self._preturn_second, self._preturn_turn = _preturn_learning(series)
        # Pre-turn learning as loaded and the profile's counts a degree it was learned with: what is saved again when
        # this session's pre-turns find the profile off.
        self._preturn_baseline: dict[str, list[float]] = {
            k: [float(v) for v in vs] for k, vs in series.items() if k.startswith(("preturn_second/", "preturn_turn/"))
        }
        learned_with = scalars.get("preturn_counts_per_deg")
        self._preturn_counts_per_deg: float | None = (
            float(learned_with) if learned_with is not None and 0.0 < learned_with < math.inf else None
        )
        self._preturn_baseline_counts_per_deg = self._preturn_counts_per_deg
        self._yaw_profile_checked = False
        self._yaw_ratios: list[float] = []
        self.yaw_mismatch_ratio: float | None = None
        self._brake_error: dict[Gait, RobustSeries] = {
            g: RobustSeries(series.get(f"brake_error/{g}", ()), floor=25.0) for g in GAITS
        }
        margin = scalars.get("sprint_margin_px", SPRINT_MARGIN_PRIOR_PX)
        self.sprint_margin_px = max(SPRINT_MARGIN_MIN_PX, min(SPRINT_MARGIN_MAX_PX, float(margin)))
        corner_lead = scalars.get("sprint_corner_lead_s", 0.0)
        self.sprint_corner_lead_s = max(0.0, min(SPRINT_CORNER_LEAD_MAX_S, float(corner_lead)))
        self._sprint_corner_lead_baseline = self.sprint_corner_lead_s
        self._sprint_corner_results: deque[bool] = deque(maxlen=SPRINT_CORNER_FAIL_WINDOW)
        self._sprint_corners_off = False
        self._totals: Counter[str] = Counter(
            {k: int(v) for k, v in scalars.items() if k.startswith("total_") and v >= 0}
        )
        self.stats: Counter[str] = Counter()
        self._tick_intervals: deque[float] = deque(maxlen=8)
        self._last_step_at: float | None = None
        self._frame_fresh = False
        self._pending_brakes: dict[str, _PendingBrake] = {}
        self._pending_preturn: _PendingPreturn | None = None
        self._preturn_results: dict[BendKind, deque[bool]] = {
            k: deque(maxlen=PRETURN_FAIL_WINDOW) for k in BEND_KINDS
        }
        self._preturn_off: set[BendKind] = set()
        self._bend_slopes: list[float] = []
        self._slowdown_ticks: int | None = None
        self._sprinted_past_fish = False
        # Sprint hold on noise: frames counted by `begin_tick`, the reason let pass and its frame, the frame up to
        # which to watch for trouble after leaving sprint a frame late, and how those ended.
        self._tick = 0
        self._fish_armed_tick: int | None = None
        self._sprint_defer: tuple[int, SprintStopKind] | None = None
        self._sprint_watch: tuple[int, SprintStopKind] | None = None
        self._sprint_defer_results: deque[bool] = deque(maxlen=SPRINT_DEFER_FAIL_WINDOW)
        self._sprint_defer_off = False

    def _latency_key(self, gait: Gait) -> str:
        return f"latency/{self._backend}/{gait}"

    def _note(self, text: str) -> None:
        if self._log is not None:
            self._log(text)

    # --- models -------------------------------------------------------------------------------------------------

    def walk(self, gait: Gait = "walk") -> WalkModel | None:
        """The walk model when it can be relied on for `gait`."""
        model = self._walk_model()
        if model is None or not model.model_ready:
            return None
        if gait == "sprint" and not model.gait_ready("sprint"):
            return None
        return model

    def yaw(self) -> YawModel | None:
        return self._yaw_model()

    def walk_unavailable_reason(self) -> str | None:
        model = self._walk_model()
        if model is None:
            return "未开启走路标定"
        if model.model_ready:
            return None
        return model.unavailable_reason or "走路标定置信度不足"

    def now(self) -> float:
        """The look-ahead's clock (the walk model's, `time.perf_counter`)."""
        return float(self._clock())

    @property
    def sprint_corners_active(self) -> bool:
        """Sprint cornering switched on and not given up for this session."""
        return self.options.sprint_corners and not self._sprint_corners_off

    # --- per frame ----------------------------------------------------------------------------------------------

    def begin_tick(self, *, fresh: bool) -> None:
        """Start of a patrol frame. `fresh`: the frame acted on is the one the walk model stamped on capture."""
        self._frame_fresh = bool(fresh)
        self._tick += 1
        self._resolve_sprint_defer()
        self._collect_brake_outcomes()
        if self._slowdown_ticks is not None:
            self._slowdown_ticks += 1
            if self._slowdown_ticks > SPRINT_SLOWDOWN_TICKS:
                # Slowed down for fish, and none came into cast range: sprinting on would have been fine.
                self._slowdown_ticks = None
                self.stats["sprint_early_exits"] += 1
                self.sprint_margin_px = max(SPRINT_MARGIN_MIN_PX, self.sprint_margin_px - SPRINT_MARGIN_DOWN_PX)

    def note_step(self, now: float, *, held: bool) -> None:
        """A patrol step at `now`; `held`: `W` stayed down since the step before (one decision period apart)."""
        last, self._last_step_at = self._last_step_at, float(now)
        if held and last is not None:
            interval = float(now) - last
            if TICK_MIN_S <= interval <= TICK_MAX_S:
                self._tick_intervals.append(interval)

    @property
    def tick_period_s(self) -> float:
        if len(self._tick_intervals) < MIN_SAMPLES:
            return TICK_PRIOR_S
        return float(statistics.median(self._tick_intervals))

    def latency_s(self, gait: Gait) -> float:
        est = self._latency[gait].estimate()
        return LATENCY_PRIOR_S if est is None else max(LATENCY_MIN_S, min(LATENCY_MAX_S, est))

    def predict_stop(self, gait: Gait) -> StopPrediction | None:
        """Where letting go of `W` now stops, counted from the frame acted on; `None` without a usable walk model."""
        model = self.walk(gait)
        if model is None or not self._frame_fresh:
            return None
        captured = model.last_frame_captured_at
        if captured is None:
            return None
        age = float(self._clock()) - float(captured)
        if not 0.0 <= age <= MAX_FRAME_AGE_S:
            return None
        speed = max(0.0, float(model.speed_px_s()))
        latency = self.latency_s(gait)
        stop = speed * max(0.0, age + latency) + max(0.0, float(model.stop_distance_px()))
        return StopPrediction(
            stop_px=stop,
            tick_px=speed * self.tick_period_s,
            speed_px_s=speed,
            frame_age_s=age,
            latency_s=latency,
            gait=gait,
        )

    # --- early braking ------------------------------------------------------------------------------------------

    def commit_brake(self, tag: str, prediction: StopPrediction) -> None:
        """Record a brake about to be made (call right before letting go of `W`) to learn from where it stops."""
        model = self.walk(prediction.gait)
        if model is None:
            return
        model.note_release(
            tag=tag, predicted_stop_px=prediction.stop_px, frame_captured_at=model.last_frame_captured_at
        )
        self._pending_brakes[tag] = _PendingBrake(prediction.gait, prediction.speed_px_s, prediction.latency_s)
        self.stats[f"brakes_{tag}"] += 1
        self._totals["total_brakes"] += 1

    def _collect_brake_outcomes(self) -> None:
        if not self._pending_brakes:
            return
        model = self._walk_model()
        for tag, pending in list(self._pending_brakes.items()):
            outcome = model.release_outcome(tag) if model is not None else None
            if outcome is None:
                pending.ticks += 1
                if model is None or pending.ticks > BRAKE_OUTCOME_TICKS:
                    del self._pending_brakes[tag]
                continue
            del self._pending_brakes[tag]
            predicted, measured = float(outcome[0]), float(outcome[1])
            error = measured - predicted
            if not math.isfinite(error):
                continue
            kept = self._brake_error[pending.gait].add(error)
            self.stats["brake_outcomes"] += 1
            self.stats["brake_abs_error_px"] += int(round(abs(error)))
            if kept and pending.speed_px_s >= LATENCY_MIN_SPEED_PX_S:
                sample = pending.latency_s + error / pending.speed_px_s
                self._latency[pending.gait].add(max(LATENCY_MIN_S, min(LATENCY_MAX_S, sample)))
            self._note(
                f"提前刹车实测停点 {measured:.0f}px，预测 {predicted:.0f}px（{'步行' if pending.gait == 'walk' else '疾跑'}，"
                f"误差 {error:+.0f}px{'' if kept else '，异常样本不计入'}）。"
            )

    def entry_margin_px(self, gait: Gait, band: tuple[float, float]) -> float:
        """How far into a cast band to aim: the usual margin, or twice the stop spread when that is wider."""
        spread = self._brake_error[gait].spread()
        margin = max(BRAKE_ENTRY_MARGIN_PX, 2.0 * spread) if spread is not None else BRAKE_ENTRY_MARGIN_PX
        return min(margin, 0.5 * max(0.0, band[1] - band[0]))

    def tap_hold_s(self, gait: Gait, distance_px: float) -> float | None:
        """Seconds to hold `W` from standing to cover `distance_px` with the slide, or `None` without a walk model.

        The shortest hold that gets there, never under `BRAKE_TAP_MIN_HOLD_S`.
        """
        model = self.walk(gait)
        target = float(distance_px)
        if model is None or target <= 0.0:
            return None
        lo, hi = 0.0, BRAKE_TAP_MAX_S
        if model.hold_distance_px(gait, hi, from_rest=True, include_glide=True) < target:
            return hi
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            if model.hold_distance_px(gait, mid, from_rest=True, include_glide=True) < target:
                lo = mid
            else:
                hi = mid
        return max(hi, BRAKE_TAP_MIN_HOLD_S)

    def fish_outlook(
        self,
        fishes: Sequence[FishShadow],
        *,
        separated: Callable[[FishShadow], bool],
        sprinting: bool,
    ) -> FishOutlook | None:
        """The first fish to stop for, and whether not to sprint for it.

        Fish that will never come into cast range walking on (too far to the side, behind, across land) are left
        out. Without sprint hold any other fish keeps the patrol from sprinting, as usual. With it, walking stays
        walking toward such a fish, and sprinting goes on until the fish's cast band starts within the sprint
        stopping distance, one more frame and the learned margin; with early braking on as well, sprinting goes on
        and the brake stops the slide in the band.

        Without a walk model to rely on (or a frame it timed), sprint hold only leaves out the fish that will never
        come into cast range (`timed=False`), and without sprint hold it is `None`: fish in view as usual.
        """
        gait: Gait = "sprint" if sprinting else "walk"
        prediction = self.predict_stop(gait)
        if prediction is None and not self.options.sprint_hold:
            return None
        reachable = [band for fish in fishes if (band := fish_band_advance(fish)) is not None and not separated(fish)]
        if prediction is None:
            if not reachable:
                return FishOutlook(None, None, False, timed=False)
            return FishOutlook(None, min(reachable), True, timed=False)
        best: tuple[float, tuple[float, float]] | None = None
        for band in reachable:
            target = band[0] + self.entry_margin_px(gait, band)
            if best is None or target < best[0]:
                best = (target, band)
        if best is None:
            return FishOutlook(None, None, False)
        target, band = best
        if not (self.options.sprint_hold and sprinting):
            slow = True
        elif self.options.early_brake:
            slow = False
        else:
            reach = prediction.stop_px + prediction.tick_px + self.sprint_margin_px
            slow = reach >= band[0]
            # A fish followed from a frame earlier (within one more frame then) is slowed for at once; one first seen
            # this close may be a misread shadow: one more frame of sprinting, if that still leaves room, to see.
            armed_before = self._fish_armed_tick is not None and self._fish_armed_tick == self._tick - 1
            if reach + prediction.tick_px >= band[0]:
                self._fish_armed_tick = self._tick
            if slow and self.defer_sprint_stop("fish", band[0], may_defer=not armed_before):
                slow = False
        return FishOutlook(target, band, slow)

    # --- sprint hold --------------------------------------------------------------------------------------------

    def note_sprint_choice(self, *, sprinting: bool, fish_in_view: bool, slow_down: bool) -> None:
        """Sprint hold's choice this frame: slowing for fish, or sprinting on with fish in view."""
        if slow_down and sprinting and self._slowdown_ticks is None:
            self._slowdown_ticks = 0
            self.stats["sprint_slowdowns"] += 1
        self._sprinted_past_fish = sprinting and fish_in_view and not slow_down

    def note_fish_in_range(self, *, sprinting: bool) -> None:
        """A fish came into cast range (the patrol stops for it)."""
        if sprinting:
            # Sprinted on for one more frame past a fish that was there after all, and came into range sprinting.
            self.note_sprint_trouble("鱼影进入抛竿范围时仍在疾跑", about=("fish",))
        if self._slowdown_ticks is not None:
            self._slowdown_ticks = None
        elif sprinting and self._sprinted_past_fish and not self.options.early_brake:
            # Sprinted on past fish in view that then came into range at sprint speed: slow down sooner next time.
            self.stats["sprint_late_exits"] += 1
            self.sprint_margin_px = min(SPRINT_MARGIN_MAX_PX, self.sprint_margin_px + SPRINT_MARGIN_UP_PX)
        self._sprinted_past_fish = False

    # --- sprint hold: leaving sprint on noise ------------------------------------------------------------------

    def defer_sprint_stop(self, kind: SprintStopKind, hazard_px: float, *, may_defer: bool = True) -> bool:
        """Sprinting, and this frame says leave sprint (`kind`): whether to sprint on for one more frame to see.

        `hazard_px`: how far ahead what it is for lies (a fish's cast band, the line's end or corner ahead; for
        `lost`, how far the line ran on in the frame before, a frame of sprinting ago). Only with sprint hold, never
        two frames in a row or for two reasons in one (it is real then: leave sprint), and only while one more frame
        of sprinting and the sprint slide end `SPRINT_DEFER_MARGIN_PX` short of it: as the walk model predicts them,
        or without one to rely on for sprinting, for the line's angle only, `SPRINT_DEFER_FALLBACK_PX` at the usual
        frame period. `may_defer=False`: the reason is known to be real; only the bookkeeping.
        """
        if not self.options.sprint_hold or self._sprint_defer_off:
            return False
        defer = self._sprint_defer
        if defer is not None:
            if self._tick - defer[0] == 1:
                # Shown again a frame later: real.
                self._confirm_sprint_stop()
            else:
                # Another reason on the frame one was let pass on: leave sprint now, so that one tells nothing.
                self._sprint_defer = None
            return False
        if not may_defer:
            return False
        prediction = self.predict_stop("sprint")
        if prediction is not None:
            ahead = float(hazard_px) - (prediction.tick_px if kind == "lost" else 0.0)
            room = prediction.stop_px + prediction.tick_px
        elif kind == "line":
            ahead = float(hazard_px)
            room = SPRINT_DEFER_FALLBACK_PX * max(1.0, self.tick_period_s / TICK_PRIOR_S)
        else:
            # A misread fish or a dropout needs the walk model's timing: where the slide ends, how far blind.
            return False
        if not ahead - room >= SPRINT_DEFER_MARGIN_PX:
            return False
        self._sprint_defer = (self._tick, kind)
        self.stats["sprint_stops_deferred"] += 1
        return True

    def note_sprint_trouble(self, reason: str, *, about: Iterable[SprintStopKind]) -> None:
        """Trouble (`reason`, for the log) right after sprinting on past a reason to leave sprint of a kind in
        `about`: the line lost past a brief dropout (`line`, `lost`), or a fish in cast range while still sprinting
        (`fish`). Repeated, sprint hold leaves sprint at once for the session."""
        kinds = set(about)
        defer = self._sprint_defer
        if defer is not None and defer[1] in kinds and self._tick - defer[0] <= 1:
            self._confirm_sprint_stop()
        watch = self._sprint_watch
        if watch is None or watch[1] not in kinds:
            return
        self._sprint_watch = None
        self._sprint_defer_results.append(False)
        self.stats["sprint_defer_troubles"] += 1
        self._note(f"疾跑保持：{_stop_kind_zh(watch[1])}这一停跑原因多跑一帧确认后，{reason}。")
        if self._sprint_defer_results.count(False) >= SPRINT_DEFER_FAIL_LIMIT and not self._sprint_defer_off:
            self._sprint_defer_off = True
            self._note("疾跑保持多次在多跑一帧确认后出问题，本次余下巡逻改回一出现停跑原因就退出疾跑。")

    def note_sprint_left(self) -> None:
        """The patrol leaves sprint on this frame, for whatever reason: one let pass on the frame before was real
        (a jitter that was the start of a bend, say); one let pass on this frame tells nothing."""
        defer = self._sprint_defer
        if defer is None:
            return
        if self._tick - defer[0] == 1:
            self._confirm_sprint_stop()
        else:
            self._sprint_defer = None

    def _confirm_sprint_stop(self) -> None:
        defer, self._sprint_defer = self._sprint_defer, None
        if defer is None:
            return
        self.stats["sprint_stops_confirmed"] += 1
        self._sprint_watch = (self._tick + SPRINT_DEFER_WATCH_TICKS, defer[1])

    def _resolve_sprint_defer(self) -> None:
        """At a new frame: a reason let pass and not shown again was noise; a late exit watched long enough was fine."""
        defer = self._sprint_defer
        if defer is not None and self._tick - defer[0] > 1:
            self._sprint_defer = None
            self.stats["sprint_noise_filtered"] += 1
            self.stats[f"sprint_noise_{defer[1]}"] += 1
        watch = self._sprint_watch
        if watch is not None and self._tick > watch[0]:
            self._sprint_watch = None
            self._sprint_defer_results.append(True)

    # --- corner pre-turns ---------------------------------------------------------------------------------------

    def preturn_ready(self) -> bool:
        return (
            self.options.corner_preturn
            and self.yaw_mismatch_ratio is None
            and self.yaw() is not None
            and self.walk() is not None
        )

    def reset_bend(self) -> None:
        self._bend_slopes = []

    def read_bend(self, plan: LineContour2DPlan, *, continuing: bool) -> BendAhead | None:
        """The bend ahead, its next leg's slope taken over this approach's frames (`read_bend`).

        `continuing`: the step before also walked on toward this bend without moving the camera, so its reading
        still holds. A square corner counts level once (most corners on the grid are square: a tilted reading is
        mostly pale ground beside the line pulling a look-ahead point off it, as in `_approach_corner`). Any other
        bend stays unconfirmed until two frames agree on it. `None` without a bend a pre-turn can take, or for a
        kind of bend switched back to the usual turn.
        """
        if not continuing:
            self._bend_slopes = []
        slope = white_line_corner_leg_slope(plan, max_slope=PRETURN_MAX_SLOPE)
        if slope is None:
            self._bend_slopes = []
            return None
        slopes = [*self._bend_slopes, slope][-6:]
        self._bend_slopes = slopes
        if all(abs(s) <= SQUARE_CORNER_MAX_SLOPE for s in slopes):
            use, confirmed = statistics.median([*slopes, 0.0]), True
        else:
            use = statistics.median(slopes)
            confirmed = len(slopes) >= 2 and max(slopes) - min(slopes) <= BEND_SLOPE_AGREE
        bend = read_bend(plan, leg_slope=use)
        if bend is None or bend.kind in self._preturn_off:
            return None
        return bend if confirmed else replace(bend, confirmed=False)

    def room_after_tick(self, bend: BendAhead, prediction: StopPrediction) -> float:
        """Screen px still short of `bend` when the next frame is acted on, walking on (negative: past it by then)."""
        moved = prediction.speed_px_s * max(0.0, prediction.frame_age_s + prediction.latency_s)
        return float(bend.ahead_px) - moved - prediction.tick_px

    def plan_preturn(self, bend: BendAhead, prediction: StopPrediction) -> tuple[PreturnPlan, float, float] | None:
        """The two turns for `bend` from where the character is now, with the learned corrections.

        Returns `(plan, lead_s, turn_fix_deg)`: the plan, how much earlier than the geometry it turns, and what it
        adds to the second turn.
        """
        self._check_yaw_profile()
        key = (bend.kind, prediction.gait)
        # The first turn comes earlier only after running off the line at sprint corners; a late second turn is
        # made up on the cut.
        lead = self.sprint_corner_lead_s if prediction.gait == "sprint" and self.sprint_corners_active else 0.0
        second_est = self._preturn_second[key].estimate()
        second_lead = (
            0.0
            if second_est is None
            else max(PRETURN_SECOND_LEAD_MIN_S, min(PRETURN_SECOND_LEAD_MAX_S, second_est))
        )
        fix_est = self._preturn_turn[key].estimate()
        fix = 0.0 if fix_est is None else max(-PRETURN_TURN_FIX_MAX_DEG, min(PRETURN_TURN_FIX_MAX_DEG, fix_est))
        moved = prediction.speed_px_s * max(0.0, prediction.frame_age_s + prediction.latency_s + lead)
        ratio = preturn_ratio(bend.turn_deg, ratio_90=self.options.preturn_ratio_90, ratio_45=self.options.preturn_ratio_45)
        plan = plan_preturn(
            ahead_px=bend.ahead_px - moved, turn_deg=bend.turn_deg, ratio=ratio, speed_px_s=prediction.speed_px_s
        )
        if plan is None:
            return None
        second = plan.second_deg + fix
        if second < 0.0:
            return None
        # Never before the first turn: at most both at once.
        second_lead = min(second_lead, plan.cut_s)
        return (
            PreturnPlan(plan.wait_s, plan.first_deg, plan.cut_s - second_lead, second, plan.late, second_lead),
            lead,
            fix,
        )

    def pace_before_bend(self, plan: LineContour2DPlan, *, sprinting: bool) -> Pace | None:
        """Walking toward a bend seen past the near look-ahead point: keep walking without pulses (`walk`), also
        keep sprinting while a full pre-turn still fits at the next frame, or always with sprint cornering (`keep`);
        `None` to leave it as usual."""
        if not self.preturn_ready() or not plan.found or plan.at_dead_end:
            return None
        if abs(float(plan.bearing_deg)) > PRETURN_MAX_WALKED_BEARING_DEG:
            return None
        if float(plan.dist_to_line_px) > PRETURN_MAX_DIST_TO_LINE_PX:
            return None
        if not sprinting or self._preturn_off:
            # A kind of bend back on the usual turn may be the one ahead: reach it no faster than walking.
            return "walk"
        prediction = self.predict_stop("sprint")
        if prediction is None:
            return "walk"
        if self.sprint_corners_active:
            return "keep"
        # The near point is still on the leg walked: the bend is at least that far ahead.
        ahead = float(PLAYER_TILE_CENTER_XY[1]) - float(plan.target_xy[1])
        moved = prediction.speed_px_s * (prediction.frame_age_s + prediction.latency_s + self.tick_period_s)
        lead_screen = PRETURN_CUT_PX / math.sin(math.radians(45.0)) * GROUND_FORESHORTENING
        return "keep" if ahead - moved >= lead_screen + PRETURN_PACE_MARGIN_PX else "walk"

    def start_preturn(self, bend: BendAhead, plan: PreturnPlan, prediction: StopPrediction, lead_s: float, fix: float) -> None:
        sprint_corner = prediction.gait == "sprint" and self.sprint_corners_active
        self._pending_preturn = _PendingPreturn(
            bend, plan, prediction.gait, prediction.speed_px_s, lead_s, fix, sprint_corner=sprint_corner
        )
        self._bend_slopes = []
        self.stats["preturns"] += 1
        self.stats[f"preturns_{bend.kind}"] += 1
        if sprint_corner:
            self.stats["sprint_corners"] += 1
        self._totals["total_preturns"] += 1

    @property
    def preturn_pending(self) -> bool:
        return self._pending_preturn is not None

    def observe_after_preturn(self, plan: LineContour2DPlan) -> PreturnCheck | None:
        """Judge the last pre-turn on the frame after it: learn its timing and second turn, or count a failure.

        Only that frame is a clean sample: the usual steering acts on it. The line lost (ran off it), or still so
        far round that the usual steering turns in place, is a failure. Returns what the frame shows for the patrol
        to act on (walk back, or with sprint cornering turn the rest on the move); `None` without a pre-turn.
        """
        pending = self._pending_preturn
        if pending is None:
            return None
        kind, side = pending.bend.kind, pending.bend.side
        sprint_corner = pending.sprint_corner
        if plan.at_dead_end:
            # The next leg ends right after the bend: nothing to judge it on.
            self._pending_preturn = None
            return PreturnCheck(sprint_corner=sprint_corner)
        if not plan.found:
            self._finish_preturn(ok=False, note="冲出白线", ran_off=True)
            return PreturnCheck(ran_off=True, sprint_corner=sprint_corner)
        if abs(float(plan.bearing_deg)) > PRETURN_FAIL_BEARING_DEG:
            # Sprint cornering turns the rest on the move; the usual steering turns in place.
            note = f"过弯后仍差 {float(plan.bearing_deg):+.0f}°" if sprint_corner else "仍需原地转向"
            self._finish_preturn(ok=False, note=note)
            return PreturnCheck(turn_deg=float(plan.bearing_deg), sprint_corner=sprint_corner)
        alignment = leg_alignment(plan)
        if alignment is None:
            # Another bend right after it: nothing clean to judge it on.
            self._pending_preturn = None
            return PreturnCheck(sprint_corner=sprint_corner)
        heading, offset = alignment
        # Still turned short of the next leg (+), and off it toward the outside of the bend (+): the second turn came
        # too late. Each second it is late carries the character that much farther along the cut, which crosses the
        # next leg at the second turn's angle.
        short = heading * side
        outside = offset * side
        planned_deg = pending.plan.first_deg + pending.plan.second_deg
        turn_ratio = (pending.bend.turn_deg - short) / planned_deg if planned_deg >= PRETURN_YAW_CHECK_MIN_DEG else None
        v_ground = pending.speed_px_s / GROUND_FORESHORTENING
        key = (kind, pending.gait)
        self._preturn_turn[key].add(pending.turn_fix_deg + short)
        if v_ground > 1.0:
            sine = max(0.3, math.sin(math.radians(pending.plan.second_deg)))
            self._preturn_second[key].add(
                max(
                    PRETURN_SECOND_LEAD_MIN_S,
                    min(PRETURN_SECOND_LEAD_MAX_S, pending.plan.second_lead_s + outside / (v_ground * sine)),
                )
            )
        self.stats["preturn_abs_offset_px"] += int(round(abs(offset)))
        self.stats["preturn_abs_heading_deg"] += int(round(abs(heading)))
        self._finish_preturn(ok=True, note=f"过弯后偏角 {short:+.1f}°，偏外 {outside:+.0f}px")
        if turn_ratio is not None:
            self._note_turn_ratio(turn_ratio)
        return PreturnCheck(turn_deg=float(heading), sprint_corner=sprint_corner)

    def _note_turn_ratio(self, ratio: float) -> None:
        """How far a pre-turn turned the camera over how far the profile said: judge the profile on enough of them."""
        if self.yaw_mismatch_ratio is not None or not 0.0 < ratio < math.inf:
            return
        self._yaw_ratios.append(float(ratio))
        if len(self._yaw_ratios) < PRETURN_YAW_MIN_SAMPLES:
            return
        median = float(statistics.median(self._yaw_ratios))
        if abs(median - 1.0) <= PRETURN_YAW_MISMATCH:
            return
        self.yaw_mismatch_ratio = median
        self._note(
            f"弯道预转向实测转角约为镜头旋转标定的 {median:.0%}（{len(self._yaw_ratios)} 次），"
            "本次余下巡逻改回原地转向，本次预转向学到的时机与修正角不保存。"
        )
        if self._on_yaw_mismatch is not None:
            self._on_yaw_mismatch(median)

    def _check_yaw_profile(self) -> None:
        """Before the first pre-turn of a session: start pre-turn learning over if the profile was replaced since."""
        if self._yaw_profile_checked:
            return
        yaw = self.yaw()
        if yaw is None:
            return
        self._yaw_profile_checked = True
        current = abs(float(yaw.counts_for_deg(90.0))) / 90.0
        if current <= 0.0:
            return
        learned_with, self._preturn_counts_per_deg = self._preturn_counts_per_deg, current
        if learned_with is None or abs(current / learned_with - 1.0) <= PRETURN_YAW_RECALIBRATED:
            return
        self._preturn_second, self._preturn_turn = _preturn_learning({})
        self._preturn_baseline = {}
        self._preturn_baseline_counts_per_deg = None
        self.sprint_corner_lead_s = self._sprint_corner_lead_baseline = 0.0
        self._note(
            f"镜头旋转标定已更换（每度 {learned_with:.2f} → {current:.2f} 计数），弯道预转向的时机与修正角重新学习。"
        )

    def _finish_preturn(self, *, ok: bool, note: str, ran_off: bool = False) -> None:
        pending = self._pending_preturn
        self._pending_preturn = None
        if pending is None:
            return
        kind = pending.bend.kind
        if pending.sprint_corner:
            self._finish_sprint_corner(kind, ok=ok, ran_off=ran_off, note=note)
            return
        results = self._preturn_results[kind]
        results.append(ok)
        if not ok:
            self.stats["preturn_failures"] += 1
        self._note(f"弯道预转向（{_kind_zh(kind)}，{'步行' if pending.gait == 'walk' else '疾跑'}）{note}。")
        if results.count(False) >= PRETURN_FAIL_LIMIT and kind not in self._preturn_off:
            self._preturn_off.add(kind)
            self._note(f"{_kind_zh(kind)}预转向连续出错，本次余下巡逻改回原地转向。")

    def _finish_sprint_corner(self, kind: BendKind, *, ok: bool, ran_off: bool, note: str) -> None:
        """A sprint-corner pre-turn: running off the line makes the next ones turn earlier, coming out on the next leg
        later again; it is walked back and retried walking rather than counted against the kind of bend. Still well
        short of the next leg (turned the rest on the move) says nothing about turning earlier or later."""
        results = self._sprint_corner_results
        results.append(not ran_off)
        if ran_off:
            self.stats["sprint_corner_runoffs"] += 1
            self.sprint_corner_lead_s = min(SPRINT_CORNER_LEAD_MAX_S, self.sprint_corner_lead_s + SPRINT_CORNER_LEAD_UP_S)
        elif ok:
            self.sprint_corner_lead_s = max(0.0, self.sprint_corner_lead_s - SPRINT_CORNER_LEAD_DOWN_S)
        self._note(f"疾跑过弯（{_kind_zh(kind)}）{note}，疾跑转向提前量 {self.sprint_corner_lead_s * 1000:.0f}ms。")
        if results.count(False) >= SPRINT_CORNER_FAIL_LIMIT and not self._sprint_corners_off:
            self._sprint_corners_off = True
            self._note("疾跑过弯连续冲出白线，本次余下巡逻改为走路过弯。")

    def retrace_holds(self, trace: PreturnTrace) -> tuple[float, float]:
        """Seconds to walk back over the stretch after a pre-turn's second turn, and over its cut.

        From the speed it went at and how long ago the second turn was, at the walk model's walking speed with a
        margin (the walk back stops as soon as the line is under the feet again).
        """
        model = self.walk("walk")
        if model is None:
            return (RETRACE_FALLBACK_S, RETRACE_FALLBACK_S)
        walk_speed = float(model.hold_distance_px("walk", 1.0, from_rest=False, include_glide=False))
        if not walk_speed > 1.0:
            return (RETRACE_FALLBACK_S, RETRACE_FALLBACK_S)
        after_px = trace.speed_px_s * max(0.0, self.now() - trace.ended_at) + max(0.0, float(model.stop_distance_px()))

        def _hold(px: float) -> float:
            return min(RETRACE_MAX_S, max(RETRACE_PULSE_S, RETRACE_MARGIN * max(0.0, px) / walk_speed))

        return (_hold(after_px), _hold(trace.cut_px))

    def abandon_preturn(self) -> None:
        """A pause (fishing, a popup) right after a pre-turn: its result says nothing about the pre-turn."""
        self._pending_preturn = None

    # --- reports ------------------------------------------------------------------------------------------------

    def startup_note(self) -> str:
        names = [
            name
            for name, on in (
                ("提前刹车", self.options.early_brake),
                ("弯道预转向（疾跑过弯）" if self.options.sprint_corners else "弯道预转向", self.options.corner_preturn),
                ("疾跑保持", self.options.sprint_hold),
            )
            if on
        ]
        text = f"鱼塘寻路实验已开启：{'、'.join(names)}。"
        reason = self.walk_unavailable_reason()
        if reason is not None:
            text += f"走路标定暂不可用（{reason}）"
            if self.options.sprint_hold:
                waiting = [
                    name
                    for name, on in (("提前刹车", self.options.early_brake), ("弯道预转向", self.options.corner_preturn))
                    if on
                ]
                text += (
                    "，疾跑保持先只做不靠它的部分：不为到不了抛竿范围的鱼影退出疾跑，"
                    "白线前方够长时白线走向只出现一帧的变化先多跑一帧确认"
                )
                text += f"；{'、'.join(waiting)}可用前按原有策略巡逻。" if waiting else "。"
            else:
                text += "，可用前按原有策略巡逻。"
            if self._walk_model() is not None:
                text += "巡逻中会边走边学，置信度够了自动生效；也可以在「实验性任务」中再运行一次「走路标定（鱼塘）」。"
        else:
            if self.walk("sprint") is None:
                text += (
                    f"奔跑模型置信度还不够，疾跑时先按原有策略{'（疾跑保持只做不靠它的部分）' if self.options.sprint_hold else ''}"
                    "，巡逻中会边走边学，置信度够了自动生效。"
                )
            if self.options.corner_preturn and self.yaw() is None:
                text += "镜头旋转标定暂不可用，弯道预转向可用前按原有策略转弯。"
        if self.store_was_unreadable:
            text += "已有的寻路实验学习数据无法读取，本次重新学习。"
        return text

    def summary(self) -> str:
        parts: list[str] = []
        brakes = sum(v for k, v in self.stats.items() if k.startswith("brakes_"))
        if self.options.early_brake:
            outcomes = self.stats["brake_outcomes"]
            err = f"，平均误差 {self.stats['brake_abs_error_px'] / outcomes:.0f}px" if outcomes else ""
            parts.append(
                f"提前刹车 {brakes} 次{err}，输入延迟 步行 {self.latency_s('walk') * 1000:.0f}ms / "
                f"疾跑 {self.latency_s('sprint') * 1000:.0f}ms"
            )
        if self.options.corner_preturn:
            n = self.stats["preturns"]
            text = f"弯道预转向 {n} 次，失败 {self.stats['preturn_failures']} 次"
            if self.yaw_mismatch_ratio is not None:
                text += f"，实测转角约为镜头旋转标定的 {self.yaw_mismatch_ratio:.0%}，已停用"
            if self.options.sprint_corners:
                text += (
                    f"；疾跑过弯 {self.stats['sprint_corners']} 次，冲出白线退回 {self.stats['sprint_corner_runoffs']} 次"
                    f"{'，已改为走路过弯' if self._sprint_corners_off else ''}"
                )
            parts.append(text)
        if self.options.sprint_hold:
            noise = self.stats["sprint_noise_filtered"]
            parts.append(
                f"疾跑保持：提前退出无鱼可钓 {self.stats['sprint_early_exits']} 次、"
                f"来不及退出 {self.stats['sprint_late_exits']} 次，余量 {self.sprint_margin_px:.0f}px，"
                f"只出现一帧的停跑原因滤掉 {noise} 次（鱼影 {self.stats['sprint_noise_fish']}、"
                f"白线走向 {self.stats['sprint_noise_line']}、白线丢失 {self.stats['sprint_noise_lost']}），"
                f"确认后才退出 {self.stats['sprint_stops_confirmed']} 次，其中出问题 {self.stats['sprint_defer_troubles']} 次"
                f"{'，已改回立即退出' if self._sprint_defer_off else ''}"
            )
        return "鱼塘寻路实验小结：" + "；".join(parts) + "。" if parts else ""

    def save(self) -> bool:
        if self._store is None:
            return False
        series: dict[str, list[float]] = {}
        for gait, s in self._latency.items():
            series[self._latency_key(gait)] = s.values
        learned_with = self._preturn_counts_per_deg
        corner_lead = self.sprint_corner_lead_s
        if self.yaw_mismatch_ratio is None:
            for (kind, gait), s in self._preturn_second.items():
                series[f"preturn_second/{kind}/{gait}"] = s.values
            for (kind, gait), s in self._preturn_turn.items():
                series[f"preturn_turn/{kind}/{gait}"] = s.values
        else:
            # Learned against a profile that did not fit: keep what there was before this session.
            series.update(self._preturn_baseline)
            learned_with = self._preturn_baseline_counts_per_deg
            corner_lead = self._sprint_corner_lead_baseline
        for gait, s in self._brake_error.items():
            series[f"brake_error/{gait}"] = s.values
        scalars: dict[str, float] = {"sprint_margin_px": self.sprint_margin_px, "sprint_corner_lead_s": corner_lead}
        if learned_with is not None:
            scalars["preturn_counts_per_deg"] = learned_with
        scalars.update({k: float(v) for k, v in self._totals.items()})
        return self._store.save(series, scalars)


def _preturn_learning(
    series: Mapping[str, Sequence[float]],
) -> tuple[dict[tuple[BendKind, Gait], RobustSeries], dict[tuple[BendKind, Gait], RobustSeries]]:
    """How much earlier the second turn comes (s) and its correction (deg), by kind of bend and gait, from `series`."""
    second = {
        (k, g): RobustSeries(series.get(f"preturn_second/{k}/{g}", ()), floor=0.03) for k in BEND_KINDS for g in GAITS
    }
    turn = {
        (k, g): RobustSeries(series.get(f"preturn_turn/{k}/{g}", ()), floor=4.0) for k in BEND_KINDS for g in GAITS
    }
    return second, turn


def _kind_zh(kind: BendKind) -> str:
    return {"90": "直角弯", "45": "45° 弯", "oblique": "斜向弯"}[kind]


def _stop_kind_zh(kind: SprintStopKind) -> str:
    return {"fish": "鱼影", "line": "白线走向", "lost": "白线丢失"}[kind]

"""Local grid position along the pond white line (issue #768).

The grid frame starts where patrol starts: the first straight leg runs along +y and its white line is the
column x = 0; x grows to the right. The route's legs follow the tile grid and turn at tile centers, so:

* the camera's heading is a multiple of 90 deg plus the planner's bearing to the line whenever a leg runs
  straight up the screen (this re-anchors the heading after every camera turn the tracker heard about, and
  tells which way a corner went when it did not);
* the character's offset from the line fixes its position across the leg on every such frame;
* a corner is a tile center: the first one fixes where tile centers lie along the first leg, every later one
  snaps the position along the leg to the nearest center (when it is close enough to trust), and a corner or
  route end seen again (a loop closed, or an out-and-back route walked back) puts the position back on it.

Between those, the position integrates the per-frame displacements the tracker measured (or predicted). On a
staircase (a shoreline glided diagonally) the heading is not a multiple of 90 deg: the 2D position is then
only as good as the camera turns integrated since the last straight leg, and is marked untrusted until one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import statistics
from typing import Literal

from maapetit.agent.navigation.line_contour import LineContour2DPlan
from maapetit.agent.pond_walk.vision import corner_ahead_px, signed_line_offset_px

AnchorKind = Literal["corner", "end"]

STRAIGHT_BEARING_DEG = 10.0
STRAIGHT_PREVIEW_DEG = 15.0
STRAIGHT_REACH_PX = 200.0
GRID_RESIDUAL_DEG = 20.0
SNAP_MAX_RESIDUAL = 0.4
SNAP_MAX_SIGMA = 0.45
ANCHOR_MATCH_TILES = 1.5
PIVOT_MIN_DX = 60
TRUSTED_SIGMA = 0.5
LATTICE_MIN_LEGS = 4
# Only short legs say anything about the tile size: on a long one a few percent of scale error is a whole tile.
LATTICE_MAX_LEG_TILES = 6.0
LATTICE_MAX_RESIDUAL = 0.3
# A corner read ahead of the feet lies on a tile center too: nudge the position along the leg toward that.
CORNER_AHEAD_MIN_TILES = 0.2
CORNER_AHEAD_MAX_TILES = 3.0
CORNER_AHEAD_GAIN = 0.3
CORNER_AHEAD_MAX_RESIDUAL = 0.35


def _wrap180(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


def _unit(heading_deg: float) -> tuple[float, float]:
    """Grid direction of a heading (0 = +y, clockwise)."""
    rad = math.radians(heading_deg)
    return (math.sin(rad), math.cos(rad))


@dataclass(frozen=True)
class LineReading:
    found: bool
    at_dead_end: bool
    bearing_deg: float
    preview_bearing_deg: float
    reach_px: float
    # The character's offset across the leg (tiles, + right of the line), when readable.
    lateral_tiles: float | None
    corner_ahead_tiles: float | None

    @property
    def straight(self) -> bool:
        return (
            self.found
            and not self.at_dead_end
            and abs(self.bearing_deg) <= STRAIGHT_BEARING_DEG
            and abs(self.preview_bearing_deg) <= STRAIGHT_PREVIEW_DEG
            and self.reach_px >= STRAIGHT_REACH_PX
        )

    @classmethod
    def from_plan(cls, plan: LineContour2DPlan, *, tile_px: tuple[float, float]) -> LineReading:
        offset = signed_line_offset_px(plan)
        ahead = corner_ahead_px(plan)
        return cls(
            found=bool(plan.found),
            at_dead_end=bool(plan.at_dead_end),
            bearing_deg=float(plan.bearing_deg),
            preview_bearing_deg=float(plan.preview_bearing_deg),
            reach_px=float(plan.reach_px),
            lateral_tiles=None if offset is None else offset / tile_px[0],
            corner_ahead_tiles=None if ahead is None else ahead / tile_px[1],
        )


@dataclass
class Anchor:
    kind: AnchorKind
    x: float
    y: float
    heading_in: int
    heading_out: int
    route_s: float
    visits: int = 1


@dataclass(frozen=True)
class PositionEstimate:
    x: float
    y: float
    tile: tuple[int, int]
    heading_q: int
    heading_deg: float | None
    heading_trusted: bool
    sigma_along: float
    route_s: float
    odometer: float
    lattice_locked: bool
    legs: int
    anchors: int
    loop_closures: int
    trusted: bool
    lap_tiles: float | None

    @property
    def heading_label(self) -> str:
        return ("北", "东", "南", "西")[self.heading_q % 4]


@dataclass
class GridPositionEstimator:
    x: float = 0.0
    y: float = 0.0
    heading_q: int = 0
    # Camera heading in the grid frame (deg, clockwise from +y); `None` while an unmeasured camera turn is pending.
    yaw: float | None = 0.0
    heading_trusted: bool = False
    established: bool = False
    sigma_along: float = 0.5
    route_s: float = 0.0
    direction: int = 1
    odometer: float = 0.0
    lattice_locked: bool = False
    legs: int = 0
    loop_closures: int = 0
    anchors: list[Anchor] = field(default_factory=list)
    corner_snaps: list[float] = field(default_factory=list)
    anchor_drifts: list[float] = field(default_factory=list)
    lattice_ratios: list[float] = field(default_factory=list)
    ppd_samples: list[float] = field(default_factory=list)
    lap_tiles: float | None = None
    # Line column (x for legs along y, y for legs along x) of the leg being walked.
    _leg_line: float = 0.0
    _leg_start_s: float = 0.0
    _leg_start_along: float = 0.0
    _turn_dx: float = 0.0
    _pivoted: bool = False
    _pivot_xy: tuple[float, float] | None = None
    _pivot_s: float = 0.0
    _since_pivot_forward: float = 0.0
    _snap_bearing: float = 0.0
    _turnaround_pending: bool = False
    _gap_since_snap: bool = False
    _last_fix_s: float = 0.0

    # -- inputs -----------------------------------------------------------------------------------------
    def advance(self, right: float, forward: float, sigma: float) -> None:
        """The character moved `(right, forward)` tiles in the camera frame; `sigma` is that step's error."""
        heading = self.yaw if self.yaw is not None else 90.0 * self.heading_q
        fx, fy = _unit(heading)
        rx, ry = _unit(heading + 90.0)
        self.x += forward * fx + right * rx
        self.y += forward * fy + right * ry
        self.route_s += self.direction * forward
        self.odometer += math.hypot(right, forward)
        if self._pivot_xy is not None:
            self._since_pivot_forward += forward
        self.sigma_along = math.sqrt(self.sigma_along**2 + max(0.0, sigma) ** 2)

    def camera_turn(self, dx: float, *, px_per_deg: float | None, standing: bool) -> None:
        if abs(dx) < 1e-6:
            return
        self._turn_dx += dx
        if standing and abs(dx) >= PIVOT_MIN_DX / 3 and self._pivot_xy is None:
            self._pivot_xy = (self.x, self.y)
            self._pivot_s = self.route_s
            self._since_pivot_forward = 0.0
        if standing and abs(self._turn_dx) >= PIVOT_MIN_DX:
            self._pivoted = True
        if self.yaw is not None and px_per_deg is not None and px_per_deg > 0.0:
            self.yaw += dx / px_per_deg
        elif abs(dx) > 8.0:
            self.yaw = None
        if self.yaw is not None and abs(_wrap180(self.yaw - 90.0 * self.heading_q)) > GRID_RESIDUAL_DEG:
            self.heading_trusted = False

    def turnaround(self) -> None:
        """The patrol turned round at a route end."""
        self._add_or_match_anchor("end", self.x, self.y, self.heading_q, (self.heading_q + 2) % 4)
        self._turnaround_pending = True
        self.direction = -self.direction
        if self._pivot_xy is None:
            self._pivot_xy = (self.x, self.y)
            self._pivot_s = self.route_s
            self._since_pivot_forward = 0.0

    def gap(self) -> None:
        """Something moved the camera or the character without the tracker seeing how (fishing, a popup)."""
        self.yaw = None
        self.heading_trusted = False
        self._gap_since_snap = True
        self.sigma_along = math.sqrt(self.sigma_along**2 + 0.3**2)

    def _corner_ahead_update(self, reading: LineReading) -> None:
        ahead = reading.corner_ahead_tiles
        if (
            ahead is None
            or not self.lattice_locked
            or not self.heading_trusted
            or not reading.found
            or abs(reading.bearing_deg) > STRAIGHT_BEARING_DEG
            or not CORNER_AHEAD_MIN_TILES <= ahead <= CORNER_AHEAD_MAX_TILES
        ):
            return
        axis = self._axis(self.heading_q)
        sign = 1.0 if self.heading_q in (0, 1) else -1.0
        along = self.y if axis == 0 else self.x
        corner = along + sign * ahead
        residual = corner - round(corner)
        if abs(residual) > CORNER_AHEAD_MAX_RESIDUAL:
            return
        self._shift_along(axis, -CORNER_AHEAD_GAIN * residual)

    def observe_line(self, reading: LineReading) -> None:
        self._corner_ahead_update(reading)
        if not reading.straight:
            return
        lateral = reading.lateral_tiles
        if not self.established:
            # The first straight leg defines the frame: it runs along +y and its line is the column x = 0.
            self.established = True
            self.heading_q = 0
            self.yaw = -reading.bearing_deg
            self.heading_trusted = True
            self.x = lateral if lateral is not None else 0.0
            self.y = 0.0
            self.route_s = 0.0
            self.odometer = 0.0
            self._leg_line = 0.0
            self._reset_turn(reading.bearing_deg)
            return
        if self.yaw is not None:
            line_dir = self.yaw + reading.bearing_deg
            k = int(round(line_dir / 90.0))
            if abs(line_dir - 90.0 * k) > GRID_RESIDUAL_DEG:
                # A diagonal stretch: not a grid leg, so nothing here to re-anchor on.
                self.heading_trusted = False
                return
        elif self._turnaround_pending:
            k = self.heading_q + 2
        elif self._pivoted and abs(self._turn_dx) >= PIVOT_MIN_DX and not self._gap_since_snap:
            k = self.heading_q + (1 if self._turn_dx > 0 else -1)
        else:
            # After a gap the camera turns since are not all known: take it to be the same leg.
            k = self.heading_q
        turn = (k - self.heading_q) % 4
        if turn == 2 and not self._turnaround_pending:
            # Turned round without a route end (the camera swung round): count it as one.
            self._add_or_match_anchor("end", self.x, self.y, self.heading_q, (self.heading_q + 2) % 4)
            self.direction = -self.direction
        if turn in (1, 3):
            self._corner(k)
        elif turn == 2:
            self._new_leg_after_turnaround(k)
        new_yaw = 90.0 * k - reading.bearing_deg
        if turn in (1, 3):
            self._learn_ppd(_wrap180((90.0 * k - reading.bearing_deg) - (90.0 * self.heading_q - self._snap_bearing)))
        self.heading_q = k % 4
        self.yaw = new_yaw
        self.heading_trusted = True
        if lateral is not None:
            # Across the leg the line column is known: put the character at its measured offset from it.
            rx, ry = _unit(90.0 * self.heading_q + 90.0)
            if self.heading_q % 2 == 0:
                self.x = self._leg_line + lateral * rx
            else:
                self.y = self._leg_line + lateral * ry
        self._reset_turn(reading.bearing_deg)

    # -- corners and anchors ----------------------------------------------------------------------------
    def _reset_turn(self, bearing: float) -> None:
        self._turn_dx = 0.0
        self._pivoted = False
        self._pivot_xy = None
        self._since_pivot_forward = 0.0
        self._snap_bearing = float(bearing)
        self._turnaround_pending = False
        self._gap_since_snap = False

    def _learn_ppd(self, turned_deg: float) -> None:
        if abs(turned_deg) < 45.0 or abs(self._turn_dx) < 100.0:
            return
        sample = self._turn_dx / turned_deg
        if 1.5 <= sample <= 60.0:
            self.ppd_samples = (self.ppd_samples + [sample])[-9:]

    @property
    def learned_px_per_deg(self) -> float | None:
        if len(self.ppd_samples) < 2:
            return None
        return float(statistics.median(self.ppd_samples))

    def _axis(self, heading_q: int) -> int:
        """0: the leg runs along y; 1: along x."""
        return heading_q % 2

    def _corner(self, k_new: int) -> None:
        px, py = self._pivot_xy if self._pivot_xy is not None else (self.x, self.y)
        old_axis = self._axis(self.heading_q)
        along = py if old_axis == 0 else px
        snapped = float(round(along))
        residual = along - snapped
        corrected = False
        if not self.lattice_locked:
            # The first corner tells where tile centers lie along the first leg: shift the frame onto them.
            self._shift_along(old_axis, -residual, anchors=True)
            self.lattice_locked = True
            corrected = True
            self.sigma_along = min(self.sigma_along, 0.25)
        elif abs(residual) <= SNAP_MAX_RESIDUAL and self.sigma_along <= SNAP_MAX_SIGMA:
            self._shift_along(old_axis, -residual)
            self.corner_snaps.append(residual)
            corrected = True
            self.sigma_along = min(self.sigma_along, 0.2)
        else:
            self.sigma_along = math.sqrt(self.sigma_along**2 + 0.3**2)
        if corrected and self.legs > 0 and abs(residual) <= LATTICE_MAX_RESIDUAL:
            leg_len = abs(along - self._leg_start_along)
            whole = abs(snapped - self._leg_start_along)
            if 2.0 <= whole <= LATTICE_MAX_LEG_TILES:
                self.lattice_ratios = (self.lattice_ratios + [leg_len / whole])[-12:]
        cx = self._leg_line if old_axis == 0 else (snapped if corrected else along)
        cy = (snapped if corrected else along) if old_axis == 0 else self._leg_line
        matched = self._add_or_match_anchor("corner", cx, cy, self.heading_q, k_new % 4)
        if matched is not None:
            cx, cy = matched.x, matched.y
        self.legs += 1
        new_axis = self._axis(k_new)
        self._leg_line = cx if new_axis == 0 else cy
        self._leg_start_along = cy if new_axis == 0 else cx
        self._leg_start_s = self._pivot_s
        # Re-place the character on the new leg, the forward distance walked since it turned.
        fx, fy = _unit(90.0 * k_new)
        self.x = cx + fx * self._since_pivot_forward
        self.y = cy + fy * self._since_pivot_forward

    def _new_leg_after_turnaround(self, k_new: int) -> None:
        axis = self._axis(k_new)
        self._leg_start_along = self.y if axis == 0 else self.x

    def _shift_along(self, axis: int, delta: float, *, anchors: bool = False) -> None:
        """Move the position (and with `anchors`, the whole frame) by `delta` tiles along one axis."""
        if axis == 0:
            self.y += delta
            if self._pivot_xy is not None:
                self._pivot_xy = (self._pivot_xy[0], self._pivot_xy[1] + delta)
        else:
            self.x += delta
            if self._pivot_xy is not None:
                self._pivot_xy = (self._pivot_xy[0] + delta, self._pivot_xy[1])
        if anchors:
            for anchor in self.anchors:
                if axis == 0:
                    anchor.y += delta
                else:
                    anchor.x += delta
            if axis == self._axis(self.heading_q):
                self._leg_start_along += delta

    def _add_or_match_anchor(
        self, kind: AnchorKind, ax: float, ay: float, heading_in: int, heading_out: int
    ) -> Anchor | None:
        """Match a corner or route end seen before (then put the position back on it), else remember it."""
        if not self.lattice_locked:
            self.anchors.append(Anchor(kind, ax, ay, heading_in, heading_out, self.route_s))
            return None
        best: Anchor | None = None
        best_d = ANCHOR_MATCH_TILES
        for anchor in self.anchors:
            if anchor.kind != kind:
                continue
            same = anchor.heading_in == heading_in and anchor.heading_out == heading_out
            reverse = anchor.heading_in == (heading_out + 2) % 4 and anchor.heading_out == (heading_in + 2) % 4
            if kind == "end":
                same = anchor.heading_in == heading_in
                reverse = False
            if not (same or reverse):
                continue
            d = math.hypot(anchor.x - ax, anchor.y - ay)
            if d <= best_d:
                best, best_d = anchor, d
        if best is None:
            self.anchors.append(Anchor(kind, ax, ay, heading_in, heading_out, self.route_s))
            return None
        dx, dy = best.x - ax, best.y - ay
        self.x += dx
        self.y += dy
        if self._pivot_xy is not None:
            self._pivot_xy = (self._pivot_xy[0] + dx, self._pivot_xy[1] + dy)
        self.anchor_drifts.append(math.hypot(dx, dy))
        if (
            self.lap_tiles is None
            and best.heading_in == heading_in
            and self.direction == 1
            and self.route_s - best.route_s >= 4.0
        ):
            self.lap_tiles = self.route_s - best.route_s
        best.visits += 1
        self.loop_closures += 1
        self.sigma_along = min(self.sigma_along, 0.15)
        self._last_fix_s = self.route_s
        return best

    # -- outputs ----------------------------------------------------------------------------------------
    @property
    def lattice_scale(self) -> float | None:
        """Measured over whole-tile legs: >1 means the legs read longer than their whole number of tiles."""
        if len(self.lattice_ratios) < LATTICE_MIN_LEGS:
            return None
        return float(statistics.median(self.lattice_ratios))

    def estimate(self) -> PositionEstimate:
        trusted = self.established and self.heading_trusted and self.sigma_along <= TRUSTED_SIGMA
        return PositionEstimate(
            x=self.x,
            y=self.y,
            tile=(int(round(self.x)), int(round(self.y))),
            heading_q=self.heading_q % 4,
            heading_deg=None if self.yaw is None else self.yaw % 360.0,
            heading_trusted=self.heading_trusted,
            sigma_along=self.sigma_along,
            route_s=self.route_s,
            odometer=self.odometer,
            lattice_locked=self.lattice_locked,
            legs=self.legs,
            anchors=len(self.anchors),
            loop_closures=self.loop_closures,
            trusted=trusted,
            lap_tiles=self.lap_tiles,
        )


__all__ = [
    "Anchor",
    "GridPositionEstimator",
    "LineReading",
    "PositionEstimate",
]

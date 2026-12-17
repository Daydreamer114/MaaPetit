"""Walk and sprint kinematics for the pond white-line patrol (issue #768).

Distances are in tiles. The tracker converts them to 1280x720 screen px with the view scale: one tile is
`GRID_STEP_Y` px along the screen's vertical axis (camera forward) and `GRID_STEP_X` px across it.

A press (one or more movement keys held together) moves the character only after a lag: `start_lag_s` from
rest, `stop_lag_s` (the input latency) while it is still moving, plus `turn_s_per_180` for each 180 deg it has
to turn first. The speed then ramps to the gait's cruise speed over `accel_s`. Letting go keeps the command
for `stop_lag_s`, then the speed ramps down over `decel_s` (the time it takes from cruise speed to rest). Once
the character starts, a press shorter than `min_hold_s` still moves as if it had been held that long (live
tree-chopping runs: any standing `W` tap moved ~35 px).

The speed profile is piecewise linear, so positions are integrated exactly between events.
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import heapq
import math
from typing import Literal

Gait = Literal["walk", "sprint"]
GAITS: tuple[Gait, ...] = ("walk", "sprint")
MotionState = Literal["stationary", "accelerating", "cruising", "stopping"]

GAIT_FIELDS: tuple[str, ...] = ("speed", "start_lag_s", "accel_s", "stop_lag_s", "decel_s", "min_hold_s")
SHARED_FIELDS: tuple[str, ...] = ("turn_s_per_180", "side_scale")
GAIT_BOUNDS: dict[str, tuple[float, float]] = {
    "speed": (1.0, 14.0),
    "start_lag_s": (0.0, 0.45),
    "accel_s": (0.01, 0.8),
    "stop_lag_s": (0.0, 0.3),
    "decel_s": (0.01, 0.8),
    "min_hold_s": (0.0, 0.35),
}
SHARED_BOUNDS: dict[str, tuple[float, float]] = {
    "turn_s_per_180": (0.0, 0.6),
    # Screen px per tile across the screen relative to `GRID_STEP_X`, as seen by sideways steps. Live
    # tree-chopping runs measured ~300 px/s both ways, so the nominal 100 x 75 px tile is not exact sideways.
    "side_scale": (0.4, 1.6),
}
_EPS_V = 1e-9


@dataclass(frozen=True)
class GaitParams:
    """One gait's kinematics; `speed` in tiles/s, the rest in seconds."""

    speed: float
    start_lag_s: float
    accel_s: float
    stop_lag_s: float
    decel_s: float
    min_hold_s: float

    @property
    def accel_rate(self) -> float:
        return self.speed / max(self.accel_s, 1e-3)

    @property
    def decel_rate(self) -> float:
        return self.speed / max(self.decel_s, 1e-3)

    def glide_tiles(self, speed: float | None = None) -> float:
        """How far the character still goes after letting go at `speed` (default: cruise speed)."""
        v = self.speed if speed is None else max(0.0, float(speed))
        return v * self.stop_lag_s + v * v / (2.0 * self.decel_rate)


# Priors from live tree-chopping runs (`tree_chopping.py`): ~300 px/s on screen (4 tiles/s at 75 px a tile),
# ~0.14 s dead time from rest, any standing tap ~35 px; sprint ~1.42x walk (`pose_fusion`'s 2.924 / 4.148 m/s).
DEFAULT_WALK = GaitParams(speed=4.0, start_lag_s=0.10, accel_s=0.08, stop_lag_s=0.04, decel_s=0.10, min_hold_s=0.10)
DEFAULT_SPRINT = GaitParams(speed=5.7, start_lag_s=0.10, accel_s=0.25, stop_lag_s=0.04, decel_s=0.14, min_hold_s=0.10)
DEFAULT_TURN_S_PER_180 = 0.12
DEFAULT_SIDE_SCALE = 1.0


@dataclass(frozen=True)
class MotionParams:
    walk: GaitParams = DEFAULT_WALK
    sprint: GaitParams = DEFAULT_SPRINT
    turn_s_per_180: float = DEFAULT_TURN_S_PER_180
    side_scale: float = DEFAULT_SIDE_SCALE

    def gait(self, gait: Gait) -> GaitParams:
        return self.sprint if gait == "sprint" else self.walk

    def to_vector(self) -> list[float]:
        out = [float(getattr(self.walk, name)) for name in GAIT_FIELDS]
        out += [float(getattr(self.sprint, name)) for name in GAIT_FIELDS]
        out += [float(self.turn_s_per_180), float(self.side_scale)]
        return out

    @classmethod
    def from_vector(cls, values: Sequence[float]) -> MotionParams:
        n = len(GAIT_FIELDS)
        if len(values) != 2 * n + len(SHARED_FIELDS):
            raise ValueError("motion parameter vector has the wrong length")
        walk = GaitParams(**{name: float(values[i]) for i, name in enumerate(GAIT_FIELDS)})
        sprint = GaitParams(**{name: float(values[n + i]) for i, name in enumerate(GAIT_FIELDS)})
        return cls(walk, sprint, float(values[2 * n]), float(values[2 * n + 1])).clamped()

    def clamped(self) -> MotionParams:
        def _gait(g: GaitParams) -> GaitParams:
            vals = {
                name: min(GAIT_BOUNDS[name][1], max(GAIT_BOUNDS[name][0], float(getattr(g, name))))
                for name in GAIT_FIELDS
            }
            return GaitParams(**vals)

        turn_lo, turn_hi = SHARED_BOUNDS["turn_s_per_180"]
        side_lo, side_hi = SHARED_BOUNDS["side_scale"]
        return MotionParams(
            _gait(self.walk),
            _gait(self.sprint),
            min(turn_hi, max(turn_lo, float(self.turn_s_per_180))),
            min(side_hi, max(side_lo, float(self.side_scale))),
        )

    def to_json(self) -> dict[str, object]:
        return {
            "walk": {name: round(float(getattr(self.walk, name)), 5) for name in GAIT_FIELDS},
            "sprint": {name: round(float(getattr(self.sprint, name)), 5) for name in GAIT_FIELDS},
            "turn_s_per_180": round(float(self.turn_s_per_180), 5),
            "side_scale": round(float(self.side_scale), 5),
        }

    @classmethod
    def from_json(cls, data: object) -> MotionParams | None:
        """Parse `to_json` output; `None` when anything is missing, not finite or out of bounds."""
        if not isinstance(data, Mapping):
            return None
        gaits: list[GaitParams] = []
        for key in GAITS:
            raw = data.get(key)
            if not isinstance(raw, Mapping):
                return None
            vals: dict[str, float] = {}
            for name in GAIT_FIELDS:
                value = _bounded(raw.get(name), GAIT_BOUNDS[name])
                if value is None:
                    return None
                vals[name] = value
            gaits.append(GaitParams(**vals))
        turn = _bounded(data.get("turn_s_per_180"), SHARED_BOUNDS["turn_s_per_180"])
        side = _bounded(data.get("side_scale", DEFAULT_SIDE_SCALE), SHARED_BOUNDS["side_scale"])
        if turn is None or side is None:
            return None
        return cls(gaits[0], gaits[1], turn, side)


def _bounded(value: object, bounds: tuple[float, float]) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    if not math.isfinite(out) or not bounds[0] <= out <= bounds[1]:
        return None
    return out


def vector_bounds() -> list[tuple[float, float]]:
    bounds = [GAIT_BOUNDS[name] for name in GAIT_FIELDS] * 2
    bounds += [SHARED_BOUNDS[name] for name in SHARED_FIELDS]
    return bounds


def vector_names() -> list[str]:
    names = [f"walk.{name}" for name in GAIT_FIELDS] + [f"sprint.{name}" for name in GAIT_FIELDS]
    return names + list(SHARED_FIELDS)


def with_gait(params: MotionParams, gait: Gait, **changes: float) -> MotionParams:
    """Copy of `params` with some fields of one gait replaced."""
    if gait == "sprint":
        return replace(params, sprint=replace(params.sprint, **changes))
    return replace(params, walk=replace(params.walk, **changes))


@dataclass(frozen=True)
class Press:
    """Movement keys held from `t_down` to `t_up` (`None`: still held); `turn_deg` the turn needed first."""

    t_down: float
    t_up: float | None = None
    turn_deg: float = 0.0


@dataclass(frozen=True)
class GaitSwitch:
    t: float
    gait: Gait


_PRESS, _ACTIVATE, _DEACTIVATE, _SWITCH = 0, 1, 2, 3


class KinematicTrace:
    """Exact speed and position profile of one key timeline (time 0 is the origin, position 0 there)."""

    def __init__(
        self,
        params: MotionParams,
        presses: Iterable[Press] = (),
        switches: Iterable[GaitSwitch] = (),
        *,
        gait0: Gait = "walk",
        v0: float = 0.0,
        held_until: float | None = None,
        horizon: float | None = None,
    ) -> None:
        """`held_until`: the keys were already held at time 0 (moving at `v0`) and let go then (`math.inf`: never).

        Without a `horizon` the profile runs on until the character comes to rest, or to the last event plus
        two seconds if it never lets go.
        """
        self.params = params
        self.presses: tuple[Press, ...] = tuple(sorted(presses, key=lambda p: p.t_down))
        self.switches: tuple[GaitSwitch, ...] = tuple(sorted(switches, key=lambda s: s.t))
        self.knots_t: list[float] = [0.0]
        self.knots_v: list[float] = [max(0.0, float(v0))]
        self.knots_x: list[float] = [0.0]
        # (time, commanding, gait) whenever either changes.
        self.modes: list[tuple[float, bool, Gait]] = []
        self._t = 0.0
        self._v = max(0.0, float(v0))
        self._x = 0.0
        self._gait: Gait = gait0
        self._active = False
        self._active_end = 0.0
        self._end_version = 0
        self._pending: list[float] | None = None  # [start, end] of an activation not reached yet
        self.motion_end: float | None = None
        events: list[tuple[float, int, int, tuple[float, ...]]] = []
        seq = 0
        if held_until is not None:
            self._active = True
            stop = float(held_until)
            self._active_end = math.inf if math.isinf(stop) else stop + params.gait(gait0).stop_lag_s
            if math.isfinite(self._active_end):
                events.append((self._active_end, _DEACTIVATE, seq, (float(self._end_version),)))
                seq += 1
        self.modes.append((0.0, self._active, self._gait))
        for idx, press in enumerate(self.presses):
            events.append((float(press.t_down), _PRESS, seq, (float(idx),)))
            seq += 1
        for switch in self.switches:
            events.append((float(switch.t), _SWITCH, seq, (1.0 if switch.gait == "sprint" else 0.0,)))
            seq += 1
        heapq.heapify(events)
        last_event_t = 0.0
        while events:
            t, kind, _, payload = heapq.heappop(events)
            t = max(t, self._t)
            last_event_t = max(last_event_t, t)
            if kind == _PRESS:
                self._advance(t)
                press = self.presses[int(payload[0])]
                g = params.gait(self._gait)
                at_rest = (not self._active) and self._v <= _EPS_V and self._pending is None
                lag = g.start_lag_s if at_rest else g.stop_lag_s
                start = t + lag + params.turn_s_per_180 * min(180.0, abs(float(press.turn_deg))) / 180.0
                end = math.inf if press.t_up is None else max(float(press.t_up) + g.stop_lag_s, start + g.min_hold_s)
                if self._active:
                    if end > self._active_end:
                        self._active_end = end
                        self._end_version += 1
                        if math.isfinite(end):
                            heapq.heappush(events, (end, _DEACTIVATE, seq, (float(self._end_version),)))
                            seq += 1
                elif self._pending is not None:
                    self._pending[1] = max(self._pending[1], end)
                else:
                    self._pending = [start, end]
                    heapq.heappush(events, (start, _ACTIVATE, seq, ()))
                    seq += 1
            elif kind == _ACTIVATE:
                if self._pending is None:
                    continue
                self._advance(t)
                start_end = self._pending[1]
                self._pending = None
                self._active = True
                self._active_end = start_end
                self._end_version += 1
                self.modes.append((t, True, self._gait))
                if math.isfinite(start_end):
                    heapq.heappush(events, (start_end, _DEACTIVATE, seq, (float(self._end_version),)))
                    seq += 1
            elif kind == _DEACTIVATE:
                if int(payload[0]) != self._end_version or not self._active:
                    continue
                self._advance(t)
                self._active = False
                self.modes.append((t, False, self._gait))
            else:
                self._advance(t)
                new_gait: Gait = "sprint" if payload[0] > 0.5 else "walk"
                if new_gait != self._gait:
                    self._gait = new_gait
                    self.modes.append((t, self._active, self._gait))
        if horizon is not None:
            self._advance(max(float(horizon), self._t))
        elif self._active and math.isinf(self._active_end):
            self._advance(last_event_t + 2.0)
        if not self._active and self._pending is None:
            self._settle()

    # -- construction -------------------------------------------------------------------------------------
    def _target(self) -> tuple[float, float]:
        g = self.params.gait(self._gait)
        target = g.speed if self._active else 0.0
        rate = g.accel_rate if self._v < target else g.decel_rate
        return target, rate

    def _knot(self, t: float, v: float) -> None:
        dt = t - self.knots_t[-1]
        if dt <= 0.0:
            self.knots_v[-1] = v
            return
        self._x += 0.5 * (self.knots_v[-1] + v) * dt
        self.knots_t.append(t)
        self.knots_v.append(v)
        self.knots_x.append(self._x)

    def _advance(self, t_end: float) -> None:
        if t_end <= self._t:
            return
        target, rate = self._target()
        if abs(self._v - target) > _EPS_V:
            t_reach = self._t + abs(target - self._v) / rate
            if t_reach < t_end:
                self._knot(t_reach, target)
                self._t, self._v = t_reach, target
        if t_end > self._t:
            if abs(self._v - target) <= _EPS_V:
                v_end = target
            else:
                v_end = self._v + math.copysign(rate * (t_end - self._t), target - self._v)
            self._knot(t_end, v_end)
            self._t, self._v = t_end, v_end

    def _settle(self) -> None:
        if self._v > _EPS_V:
            g = self.params.gait(self._gait)
            self._advance(self._t + self._v / g.decel_rate)
        self._v = 0.0
        self.knots_v[-1] = 0.0
        # The last instant the character moved: the final knot, or the last one with any speed.
        end = 0.0
        for i in range(len(self.knots_t) - 1, 0, -1):
            if self.knots_v[i - 1] > _EPS_V or self.knots_v[i] > _EPS_V:
                end = self.knots_t[i]
                break
        self.motion_end = end

    # -- queries ------------------------------------------------------------------------------------------
    def position(self, t: float) -> float:
        """Tiles moved from time 0 to `t` (0 before the origin)."""
        if t <= 0.0:
            return 0.0
        i = bisect_right(self.knots_t, t) - 1
        if i >= len(self.knots_t) - 1:
            return self.knots_x[-1] + self.knots_v[-1] * (t - self.knots_t[-1])
        t0, t1 = self.knots_t[i], self.knots_t[i + 1]
        v0, v1 = self.knots_v[i], self.knots_v[i + 1]
        tau = t - t0
        slope = (v1 - v0) / (t1 - t0) if t1 > t0 else 0.0
        return self.knots_x[i] + v0 * tau + 0.5 * slope * tau * tau

    def speed(self, t: float) -> float:
        if t <= 0.0:
            return self.knots_v[0]
        i = bisect_right(self.knots_t, t) - 1
        if i >= len(self.knots_t) - 1:
            return self.knots_v[-1]
        t0, t1 = self.knots_t[i], self.knots_t[i + 1]
        if t1 <= t0:
            return self.knots_v[i + 1]
        return self.knots_v[i] + (self.knots_v[i + 1] - self.knots_v[i]) * (t - t0) / (t1 - t0)

    @property
    def total(self) -> float:
        return self.knots_x[-1]

    def mode_at(self, t: float) -> tuple[bool, Gait]:
        idx = bisect_right([m[0] for m in self.modes], t) - 1
        _, active, gait = self.modes[max(0, idx)]
        return active, gait

    def held_at(self, t: float) -> bool:
        return any(p.t_down <= t and (p.t_up is None or t < p.t_up) for p in self.presses)

    def state(self, t: float) -> MotionState:
        v = self.speed(t)
        active, gait = self.mode_at(t)
        if active:
            cruise = self.params.gait(gait).speed
            return "cruising" if v >= cruise - 1e-3 else "accelerating"
        if v > 1e-3:
            return "stopping"
        if self.held_at(t):
            return "accelerating"
        return "stationary"


def hold_distance(
    params: MotionParams,
    gait: Gait,
    hold_s: float,
    *,
    from_rest: bool = True,
    include_glide: bool = True,
    turn_deg: float = 0.0,
) -> float:
    """Tiles covered holding the keys for `hold_s` (from rest, or already cruising), with or without the glide."""
    hold = max(0.0, float(hold_s))
    if from_rest:
        trace = KinematicTrace(params, [Press(0.0, hold, turn_deg)], gait0=gait)
    else:
        trace = KinematicTrace(params, gait0=gait, v0=params.gait(gait).speed, held_until=hold)
    return trace.total if include_glide else trace.position(hold)


def glide_distance(params: MotionParams, gait: Gait, speed: float | None = None) -> float:
    return params.gait(gait).glide_tiles(speed)


def params_from_mapping(values: Mapping[str, float], base: MotionParams | None = None) -> MotionParams:
    """`base` with the named fields (`"walk.speed"`, `"turn_s_per_180"`, ...) replaced."""
    vec = (base or MotionParams()).to_vector()
    names = vector_names()
    for key, value in values.items():
        vec[names.index(key)] = float(value)
    return MotionParams.from_vector(vec)


def describe_gait(g: GaitParams, *, px_per_tile: float) -> str:
    return (
        f"匀速 {g.speed * px_per_tile:.0f}px/s（{g.speed:.2f} 格/s），起步延迟 {g.start_lag_s * 1000:.0f}ms、"
        f"加速 {g.accel_s * 1000:.0f}ms，松键滑行 {g.glide_tiles() * px_per_tile:.0f}px，最短一步 "
        f"{g.min_hold_s * 1000:.0f}ms"
    )


__all__ = [
    "DEFAULT_SIDE_SCALE",
    "DEFAULT_SPRINT",
    "DEFAULT_TURN_S_PER_180",
    "DEFAULT_WALK",
    "GAITS",
    "GAIT_BOUNDS",
    "GAIT_FIELDS",
    "SHARED_BOUNDS",
    "SHARED_FIELDS",
    "Gait",
    "GaitParams",
    "GaitSwitch",
    "KinematicTrace",
    "MotionParams",
    "MotionState",
    "Press",
    "describe_gait",
    "glide_distance",
    "hold_distance",
    "params_from_mapping",
    "vector_bounds",
    "vector_names",
    "with_gait",
]

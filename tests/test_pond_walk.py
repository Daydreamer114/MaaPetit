"""Pond walk model, calibration task and patrol integration (issue #768)."""
from __future__ import annotations

from collections.abc import Callable
import contextlib
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from maapetit.agent.action import inland_lake_fishing as ilf
from maapetit.agent.action import pond_walk_calibration as pwc
from maapetit.agent.fishing_stats import FishingSessionTracker
from maapetit.agent.navigation.line_contour import LineContour2DPlan
from maapetit.agent.pond_walk import PondWalkTracker
from maapetit.agent.pond_walk.cruise import CruisePair, resolve_cruise
from maapetit.agent.pond_walk.fit import Increment, WalkRun, blend_params, fit_motion_params, relative_error
from maapetit.agent.pond_walk.model import (
    DEFAULT_WALK,
    GaitSwitch,
    KinematicTrace,
    MotionParams,
    Press,
    glide_distance,
    hold_distance,
    params_from_mapping,
    vector_names,
    with_gait,
)
from maapetit.agent.pond_walk.position import GridPositionEstimator, LineReading
from maapetit.agent.pond_walk.profile import (
    MODEL_TAG,
    ErrorStat,
    PondWalkProfile,
    PondWalkProfileStore,
    ViewSignature,
    clear_all_profiles,
    cruise_spread,
    list_profile_paths,
    profile_path,
)
from maapetit.agent.pond_walk.report import cruise_text, error_lines, profile_report_lines
from maapetit.agent.pond_walk.tracker import CRUISE_MIN_S, OVERRUN_POLL_S
from maapetit.agent.pond_walk.vision import ShiftDiagnostics, measure_ground_shift, prepare_frame
from maapetit.agent.task_control import TaskStopped

from .test_inland_lake_fishing import (
    _CornerWalk,
    _DummyCoastalVision,
    _DummyDialogueDetector,
    _DummyFishingVision,
    _DummyFoodVision,
    _DummyNetworkGuard,
)
from .test_tree_chopping import _VirtualTileWorld

ROOT = Path(__file__).resolve().parents[1]
TRUE_PARAMS = params_from_mapping(
    {
        "walk.speed": 4.4,
        "walk.start_lag_s": 0.07,
        "walk.accel_s": 0.12,
        "walk.stop_lag_s": 0.05,
        "walk.decel_s": 0.13,
        "walk.min_hold_s": 0.13,
        "sprint.speed": 6.3,
        "sprint.accel_s": 0.3,
    }
)
# A character that glides on far longer than the default model has it.
LONG_GLIDE_PARAMS = params_from_mapping({"walk.speed": 4.4, "walk.stop_lag_s": 0.15, "walk.decel_s": 0.35})


# -- a textured top-down world the tracker watches --------------------------------------------------------------
_TEX_PX = 40.0
_TEX_SIZE = 2400


@lru_cache(maxsize=1)
def _texture() -> np.ndarray:
    base = np.random.default_rng(7).random((_TEX_SIZE, _TEX_SIZE)).astype(np.float32)
    tex = sum(cv2.GaussianBlur(base, (0, 0), s) * w for s, w in ((1.2, 0.5), (3.0, 1.0), (8.0, 1.5)))
    return cv2.normalize(tex, None, 30, 220, cv2.NORM_MINMAX).astype(np.float32)


def _render(x: float, y: float, yaw_deg: float = 0.0, *, sx: float = 100.0, sy: float = 75.0) -> np.ndarray:
    """The ground around world tile `(x, y)` seen top-down with the camera heading `yaw_deg` (clockwise)."""
    t = _TEX_PX
    psi = math.radians(yaw_deg)
    fx, fy = math.sin(psi), math.cos(psi)
    rx, ry = math.cos(psi), -math.sin(psi)
    a, b = t * rx / sx, -t * fx / sy
    c = t * x - t * rx * 640.0 / sx + t * fx * 450.0 / sy + _TEX_SIZE / 2
    d, e = -t * ry / sx, t * fy / sy
    f = _TEX_SIZE / 2 - t * y + t * ry * 640.0 / sx - t * fy * 450.0 / sy
    m = np.array([[a, b, c % _TEX_SIZE], [d, e, f % _TEX_SIZE]], dtype=np.float64)
    g = cv2.warpAffine(
        _texture(), m, (1280, 720), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_WRAP
    )
    img = cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    img[300:470, 600:680] = (90, 60, 200)  # the character
    img[0:100, :] = (40, 40, 40)  # a HUD band
    return img


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class _SimWalker:
    """A character walking straight up the screen by `TRUE_PARAMS`, tracked by a `PondWalkTracker`.

    `render`: the view after walking so many tiles (default: ground of its own, `_render`).
    """

    def __init__(
        self,
        tracker_kwargs: dict[str, object] | None = None,
        *,
        true_params: MotionParams = TRUE_PARAMS,
        render: Callable[[float], np.ndarray] | None = None,
    ) -> None:
        self.true_params = true_params
        self.render = render if render is not None else (lambda y: _render(0.0, y))
        self.clock = _Clock()
        self.logs: list[str] = []
        self.tracker = PondWalkTracker(
            content_size=(1280, 720), clock=self.clock, log=self.logs.append, **(tracker_kwargs or {})
        )
        self.base_y = 0.0
        self.run: dict[str, object] | None = None
        self.gait = "walk"
        self.frame_y: dict[float, float] = {}

    def _trace(self) -> KinematicTrace | None:
        run = self.run
        if run is None:
            return None
        t0 = float(run["t0"])  # type: ignore[arg-type]
        presses = [Press(d - t0, None if u is None else u - t0) for d, u in run["presses"]]  # type: ignore[union-attr]
        switches = [GaitSwitch(t - t0, g) for t, g in run["switches"]]  # type: ignore[union-attr]
        return KinematicTrace(self.true_params, presses, switches, gait0=run["gait0"])  # type: ignore[arg-type]

    def y(self) -> float:
        trace = self._trace()
        if trace is None or self.run is None:
            return self.base_y
        return self.base_y + trace.position(self.clock() - float(self.run["t0"]))  # type: ignore[arg-type]

    def _moving(self) -> bool:
        trace = self._trace()
        if trace is None or self.run is None:
            return False
        end = trace.motion_end
        return end is None or self.clock() < float(self.run["t0"]) + end  # type: ignore[arg-type]

    def press(self) -> None:
        now = self.clock()
        if self.run is not None and not self._moving():
            self.base_y = self.y()
            self.run = None
        if self.run is None:
            self.run = {"t0": now, "presses": [], "switches": [], "gait0": self.gait}
        self.run["presses"].append([now, None])  # type: ignore[union-attr]
        self.tracker.note_forward(True)

    def release(self) -> None:
        for p in reversed(self.run["presses"]):  # type: ignore[index, union-attr]
            if p[1] is None:
                p[1] = self.clock()
                break
        self.tracker.note_forward(False)

    def sprint(self, want: bool) -> None:
        gait = "sprint" if want else "walk"
        if gait != self.gait:
            self.gait = gait
            if self.run is not None:
                self.run["switches"].append((self.clock(), gait))  # type: ignore[union-attr]
        self.tracker.note_sprint_toggle(want)

    def capture(self, *, probe: bool = False) -> np.ndarray:
        """A frame taken in 0.02 s and used 0.01 s on; a near frame (`probe`) is only noted, as the calibration
        task does."""
        self.clock.advance(0.02)
        frame = self.render(self.y())
        self.tracker.note_capture(frame, capture_s=0.02, probe=probe)
        self.frame_y[round(self.clock(), 6)] = self.y()
        self.clock.advance(0.01)
        if not probe:
            self.tracker.observe(frame)
        return frame


def _walk_session(walker: _SimWalker, runs: int, *, seed: int = 1) -> list[tuple[float, float]]:
    """Start-to-stop runs of random holds (every fifth with sprint); returns `(measured, true)` release stops."""
    rng = random.Random(seed)
    outcomes: list[tuple[float, float]] = []
    for i in range(runs):
        walker.capture()
        hold = rng.choice([0.05, 0.1, 0.18, 0.3, 0.5, 0.9, 1.4])
        sprint = i % 5 == 4
        if sprint:
            hold = 1.6
        walker.press()
        t0 = walker.clock()
        t_end = t0 + hold
        while walker.clock() < t_end - 0.03:
            walker.clock.advance(min(rng.uniform(0.2, 0.35), t_end - walker.clock()))
            if sprint and walker.gait == "walk" and walker.clock() - t0 > 0.4:
                walker.sprint(True)
            if walker.clock() < t_end - 0.05:
                walker.capture()
        if walker.clock() < t_end:
            walker.clock.advance(t_end - walker.clock())
        ref_t = walker.tracker.last_frame_captured_at
        if i % 3 == 0 and ref_t is not None:
            walker.tracker.note_release(tag="brake_fish", predicted_stop_px=50.0, frame_captured_at=ref_t)
        walker.release()
        if sprint:
            walker.sprint(False)
        walker.clock.advance(0.1)
        walker.capture()
        walker.clock.advance(0.3)
        walker.capture()
        if i % 3 == 0 and ref_t is not None:
            outcome = walker.tracker.release_outcome("brake_fish")
            if outcome is not None:
                truth = (walker.y() - walker.frame_y[round(ref_t, 6)]) * 75.0
                outcomes.append((outcome[1], truth))
    return outcomes


def _long_holds(walker: _SimWalker, holds: list[tuple[str, float]], *, seed: int = 3) -> None:
    """Holds of `W` from standing, frames every 0.1-0.2 s; a sprint hold taps `Shift` 0.5 s in."""
    rng = random.Random(seed)
    for gait, hold in holds:
        walker.capture()
        walker.press()
        t0 = walker.clock()
        while walker.clock() < t0 + hold:
            walker.clock.advance(rng.uniform(0.07, 0.16))
            if gait == "sprint" and walker.gait == "walk" and walker.clock() - t0 > 0.5:
                walker.sprint(True)
            walker.capture()
        walker.release()
        if gait == "sprint":
            walker.sprint(False)
        walker.clock.advance(0.1)
        walker.capture()
        walker.clock.advance(0.4)
        walker.capture()


def _straights(
    walker: _SimWalker, count: int, *, probes: int, seconds: float = 3.6, jitter_s: float = 0.0, seed: int = 6
) -> tuple[int, int]:
    """Straights walked from standing at the patrol's pace, a frame every 0.3 s (+/- `jitter_s`); before one, while
    the tracker wants them (`cruise_needs_frames`), `probes` more 0.08 s apart, as the calibration task takes them.
    `(probe frames, patrol frames while walking)`."""
    rng = random.Random(seed)
    taken = loops = 0
    for _ in range(count):
        walker.capture()
        walker.press()
        t0 = walker.clock()
        while walker.clock() < t0 + seconds:
            # A capture takes 0.03 s.
            walker.clock.advance(0.3 + rng.uniform(-jitter_s, jitter_s) - 0.03)
            n = probes if walker.tracker.cruise_needs_frames("walk") else 0
            for _ in range(n):
                walker.capture(probe=True)
                walker.clock.advance(0.05)  # The next 0.08 s after this one.
            walker.capture()
            taken += n
            loops += 1
        walker.release()
        walker.clock.advance(0.1)
        walker.capture()
        walker.clock.advance(0.4)
        walker.capture()
    return (taken, loops)


# -- model ------------------------------------------------------------------------------------------------------
class PondWalkModelTests(unittest.TestCase):
    def test_hold_distance_grows_with_the_hold_and_includes_the_glide(self) -> None:
        params = MotionParams()
        short = hold_distance(params, "walk", 0.02)
        longer = [hold_distance(params, "walk", h) for h in (0.2, 0.45, 1.0)]
        self.assertGreater(short, 0.0)  # Any tap moves at least its minimum step.
        self.assertTrue(all(a < b for a, b in zip([short, *longer], longer)))
        no_glide = hold_distance(params, "walk", 1.0, include_glide=False)
        self.assertAlmostEqual(longer[-1] - no_glide, glide_distance(params, "walk"), places=6)
        # Cruise is reached: another 0.5 s adds `speed * 0.5` tiles.
        self.assertAlmostEqual(
            hold_distance(params, "walk", 1.5) - hold_distance(params, "walk", 1.0), DEFAULT_WALK.speed * 0.5, places=4
        )

    def test_trace_follows_presses_gait_switches_and_glide(self) -> None:
        params = MotionParams()
        trace = KinematicTrace(params, (Press(0.1, 1.0), Press(1.05, 2.0)), (GaitSwitch(0.5, "sprint"),), gait0="walk")
        self.assertEqual(trace.state(0.05), "stationary")
        self.assertEqual(trace.state(0.12), "accelerating")  # Held, still in the start lag.
        self.assertEqual(trace.position(0.12), 0.0)
        self.assertEqual(trace.state(0.25), "accelerating")
        self.assertEqual(trace.state(0.45), "cruising")
        self.assertGreater(trace.speed(0.95), params.walk.speed)  # Sprinting by now.
        self.assertEqual(trace.state(2.06), "stopping")
        end = trace.motion_end
        assert end is not None
        self.assertAlmostEqual(trace.position(end + 1.0), trace.total, places=9)
        self.assertEqual(trace.state(end + 0.01), "stationary")
        held = KinematicTrace(params, (Press(0.0, None),), (), gait0="walk")
        self.assertIsNone(held.motion_end)

    def test_params_round_trip_and_reject_out_of_range_values(self) -> None:
        params = TRUE_PARAMS
        self.assertEqual(MotionParams.from_json(json.loads(json.dumps(params.to_json()))), params)
        broken = params.to_json()
        broken["walk"] = dict(broken["walk"], speed=float("nan"))  # type: ignore[call-overload]
        self.assertIsNone(MotionParams.from_json(broken))
        self.assertEqual(len(vector_names()), len(params.to_vector()))


# -- fit --------------------------------------------------------------------------------------------------------
def _synthetic_run(
    rng: random.Random,
    true: MotionParams,
    hold: float,
    *,
    sprint_at: float | None = None,
    direction: tuple[float, float] = (0.0, 1.0),
    turn: float = 0.0,
    blocked: bool = False,
) -> WalkRun:
    presses = (Press(0.05, 0.05 + hold, turn),)
    switches = (GaitSwitch(0.05 + sprint_at, "sprint"),) if sprint_at is not None else ()
    trace = KinematicTrace(true, presses, switches, gait0="walk")
    end = (trace.motion_end or 0.0) + 0.1
    times = [0.0]
    t = 0.05 + rng.uniform(0.05, 0.27)
    while t < end:
        times.append(t)
        t += rng.uniform(0.6, 1.4) * 0.27
    times.append(end + rng.uniform(0.0, 0.1))
    incs = []
    r, f = direction
    for a, b in zip(times, times[1:]):
        d = trace.position(b) - trace.position(a)
        if blocked:
            d *= 0.3
        incs.append(
            Increment(a, b, -r * d * 100 * true.side_scale + rng.gauss(0, 2), f * d * 75 + rng.gauss(0, 2), 2.5 + 3 * abs(d))
        )
    return WalkRun("patrol", "walk", presses, switches, direction, tuple(incs), settled=True)


class PondWalkFitTests(unittest.TestCase):
    def test_fit_recovers_the_model_and_drops_blocked_runs(self) -> None:
        true = params_from_mapping(
            {
                "walk.speed": 4.4,
                "walk.start_lag_s": 0.07,
                "walk.accel_s": 0.12,
                "walk.stop_lag_s": 0.05,
                "walk.decel_s": 0.13,
                "walk.min_hold_s": 0.13,
                "sprint.speed": 6.3,
                "sprint.accel_s": 0.3,
                "turn_s_per_180": 0.16,
                "side_scale": 0.8,
            }
        )
        rng = random.Random(3)
        runs = []
        for i in range(36):
            if i % 6 == 5:
                runs.append(_synthetic_run(rng, true, 1.6, sprint_at=0.4))
            elif i % 7 == 3:
                runs.append(_synthetic_run(rng, true, 0.3, direction=(-1.0, 0.0), turn=90.0))
            elif i in (4, 16):
                runs.append(_synthetic_run(rng, true, 0.9, blocked=True))  # Held up by the shore air-wall.
            else:
                runs.append(_synthetic_run(rng, true, rng.choice([0.05, 0.1, 0.18, 0.3, 0.5, 0.9, 1.4])))
        result = fit_motion_params(runs, MotionParams(), prior_scale=2.0)
        self.assertTrue(result.ok)
        self.assertEqual(set(result.outlier_indices), {4, 16})
        fitted = result.params
        self.assertAlmostEqual(fitted.walk.speed, 4.4, delta=0.1)
        self.assertAlmostEqual(fitted.sprint.speed, 6.3, delta=0.2)
        self.assertAlmostEqual(fitted.side_scale, 0.8, delta=0.06)
        self.assertAlmostEqual(fitted.walk.glide_tiles(), true.walk.glide_tiles(), delta=0.05)
        for hold in (0.05, 0.2, 0.5, 1.0):
            self.assertAlmostEqual(
                hold_distance(fitted, "walk", hold) * 75, hold_distance(true, "walk", hold) * 75, delta=6.0
            )

    def test_blend_moves_a_bounded_step(self) -> None:
        current = MotionParams()
        target = params_from_mapping({"walk.speed": 8.0, "walk.stop_lag_s": 0.25})
        blended = blend_params(current, target, weight=1.0, max_rel_speed=0.08, max_abs_s=0.02)
        self.assertAlmostEqual(blended.walk.speed, current.walk.speed * 1.08, places=6)
        self.assertAlmostEqual(blended.walk.stop_lag_s, current.walk.stop_lag_s + 0.02, places=6)
        self.assertAlmostEqual(relative_error(1.0, 0.9), 0.1, places=6)
        self.assertAlmostEqual(relative_error(0.1, 0.0), 0.2, places=6)  # Small runs: relative to half a tile.

    def test_a_cruise_speed_from_steady_stretches_stays_put(self) -> None:
        rng = random.Random(4)
        runs = [_synthetic_run(rng, TRUE_PARAMS, rng.choice([0.05, 0.1, 0.18, 0.3, 0.5, 0.9])) for _ in range(24)]
        start = with_gait(MotionParams(), "walk", speed=4.3)
        result = fit_motion_params(runs, start, prior_scale=2.0, fixed_speeds=("walk",))
        self.assertTrue(result.ok)
        self.assertEqual(result.params.walk.speed, 4.3)
        # The starts and stops are still fitted, around the speed held.
        self.assertNotEqual(result.params.walk.stop_lag_s, start.walk.stop_lag_s)
        for hold in (0.05, 0.2, 0.5):
            self.assertAlmostEqual(
                hold_distance(result.params, "walk", hold) * 75, hold_distance(TRUE_PARAMS, "walk", hold) * 75, delta=8.0
            )
        free = fit_motion_params(runs, start, prior_scale=2.0)
        self.assertAlmostEqual(free.params.walk.speed, 4.4, delta=0.1)

    def test_too_few_runs_do_not_fit(self) -> None:
        rng = random.Random(5)
        result = fit_motion_params([_synthetic_run(rng, TRUE_PARAMS, 0.3)], MotionParams())
        self.assertFalse(result.ok)
        self.assertEqual(result.params, MotionParams())


# -- steady stretches -------------------------------------------------------------------------------------------
_WALK_RANGE = (120.0, 750.0)


def _cruise_pairs(speed: float, dts: list[float], *, wrapped: bool, seed: int = 9) -> list[CruisePair]:
    """Pairs of a stretch cruising at `speed` (px/s), each read about 1 px off; `wrapped`: known only up to whole
    tiles (75 px)."""
    rng = random.Random(seed)
    pairs = []
    for dt in dts:
        px = speed * dt + rng.gauss(0.0, 1.0)
        pairs.append(CruisePair(dt, px % 75.0 if wrapped else px, wrapped))
    return pairs


class PondWalkCruiseTests(unittest.TestCase):
    def test_wrapped_pairs_of_one_length_leave_the_speed_open(self) -> None:
        # 0.3 s apart at 330 px/s the ground moves 99 px, read 24 px: 580 px/s explains that as well.
        fit = resolve_cruise(_cruise_pairs(330.0, [0.3] * 10, wrapped=True), period_px=75.0, speed_range=_WALK_RANGE)
        assert fit is not None
        self.assertFalse(fit.unique)

    def test_short_pairs_pin_the_speed_and_restore_the_whole_tiles(self) -> None:
        pairs = _cruise_pairs(330.0, [0.3] * 10, wrapped=True) + _cruise_pairs(330.0, [0.08] * 10, wrapped=False)
        fit = resolve_cruise(pairs, period_px=75.0, speed_range=_WALK_RANGE)
        assert fit is not None
        self.assertTrue(fit.unique)
        self.assertAlmostEqual(fit.speed_px_s, 330.0, delta=2.0)
        self.assertEqual(fit.tiles, (1,) * 10 + (0,) * 10)
        self.assertEqual((fit.pairs, fit.restored), (20, 10))
        self.assertAlmostEqual(fit.seconds, 3.8, places=6)

    def test_a_calibrated_speed_picks_among_whole_tile_speeds(self) -> None:
        pairs = _cruise_pairs(330.0, [0.3] * 10, wrapped=True)
        fit = resolve_cruise(pairs, period_px=75.0, speed_range=_WALK_RANGE, prior=(340.0, 17.0))
        assert fit is not None
        self.assertTrue(fit.unique)
        # The speed taken is the distance measured, not the one calibrated.
        self.assertAlmostEqual(fit.speed_px_s, 330.0, delta=2.0)

    def test_a_misread_pair_is_left_out(self) -> None:
        pairs = _cruise_pairs(330.0, [0.08] * 12, wrapped=False)
        pairs[5] = CruisePair(0.08, 60.0, False)
        fit = resolve_cruise(pairs, period_px=75.0, speed_range=_WALK_RANGE)
        assert fit is not None
        self.assertTrue(fit.unique)
        self.assertFalse(fit.inliers[5])
        self.assertEqual(fit.pairs, 11)
        others = [p for i, p in enumerate(pairs) if i != 5]
        self.assertAlmostEqual(fit.speed_px_s, sum(p.px for p in others) / sum(p.dt for p in others), places=6)
        self.assertAlmostEqual(fit.speed_px_s, 330.0, delta=10.0)
        self.assertIsNone(resolve_cruise([], period_px=75.0, speed_range=_WALK_RANGE))
        self.assertIsNone(resolve_cruise([CruisePair(0.0, 10.0, False)], period_px=75.0, speed_range=_WALK_RANGE))


# -- vision -----------------------------------------------------------------------------------------------------
@lru_cache(maxsize=2)
def _tiled_ground(marks: float) -> np.ndarray:
    """Floor tiles repeating every tile (100 x 75 px on screen), with `marks` (0..1) of ground of its own on top."""
    rng = np.random.default_rng(3)
    tile = cv2.GaussianBlur(rng.random((75, 100)).astype(np.float32), (0, 0), 2.0)
    ground = np.tile(cv2.normalize(tile, None, 60, 200, cv2.NORM_MINMAX), (24, 20))
    if marks > 0.0:
        noise = cv2.GaussianBlur(rng.random(ground.shape).astype(np.float32), (0, 0), 3.0)
        ground = ground + marks * 40.0 * cv2.normalize(noise, None, -1, 1, cv2.NORM_MINMAX)
        for _ in range(int(marks * 300)):
            x, y = rng.integers(0, ground.shape[1] - 30), rng.integers(0, ground.shape[0] - 30)
            cv2.circle(ground, (int(x), int(y)), int(rng.integers(4, 12)), float(rng.integers(0, 255)), -1)
    return np.clip(ground, 0, 255).astype(np.float32)


def _ground_frame(ground: np.ndarray, forward_px: float, *, yaw_deg: float = 0.0) -> np.ndarray:
    """`ground` after walking `forward_px` up the screen, the camera turned `yaw_deg` right about the character."""
    phi = math.radians(yaw_deg)
    k = 100.0 / 75.0
    inv = np.linalg.inv(np.array([[math.cos(phi), k * math.sin(phi)], [-math.sin(phi) / k, math.cos(phi)]]))
    center = np.array([640.0, 450.0])
    m = np.hstack([inv, np.zeros((2, 1))])
    m[:, 2] = np.array([300.0, 500.0]) + center - inv @ (center + np.array([0.0, forward_px]))
    g = cv2.warpAffine(ground, m, (1280, 720), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    img = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    img[300:470, 600:680] = (90, 60, 200)  # the character
    return img


def _tiled_view(forward_tiles: float) -> np.ndarray:
    """Floor tiles repeating every tile, `forward_tiles` walked up the screen: a whole tile on looks the same."""
    return _ground_frame(_tiled_ground(0.0), (forward_tiles * 75.0) % 75.0)


class PondWalkVisionTests(unittest.TestCase):
    def test_ground_shift_matches_the_walked_distance(self) -> None:
        prev = prepare_frame(_render(10.0, 10.0))
        assert prev is not None
        for forward, right, yaw in ((0.0, 0.0, 0.0), (1.2, 0.0, 0.0), (2.4, 0.0, 0.0), (0.0, 0.6, 0.0), (1.0, 0.3, 2.0)):
            with self.subTest(forward=forward, right=right, yaw=yaw):
                cur = prepare_frame(_render(10.0 + right, 10.0 + forward, yaw))
                assert cur is not None
                shift = measure_ground_shift(prev, cur, predicted=(0.0, forward * 60.0), search_px=60.0)
                assert shift is not None
                if yaw == 0.0:
                    self.assertAlmostEqual(shift.dx, -right * 100.0, delta=0.6)
                    self.assertAlmostEqual(shift.dy, forward * 75.0, delta=0.6)
                self.assertAlmostEqual(shift.rotation_deg, yaw, delta=0.3)
                self.assertGreaterEqual(shift.quality, 0.6)

    def test_repeating_floor_tiles_are_not_read_a_whole_tile_off(self) -> None:
        # Any shift a whole tile away matches repeating tiles as well: matched over the whole view, 60 / 75 / 90 px
        # walked read as -15 / 0 / 15 px. Taken near the expected shift instead, and said to be ambiguous.
        ground = _tiled_ground(0.0)
        prev = prepare_frame(_ground_frame(ground, 0.0))
        assert prev is not None
        for true, predicted in ((60.0, 55.0), (75.0, 80.0), (90.0, 84.0), (130.0, 124.0)):
            with self.subTest(true=true, predicted=predicted):
                cur = prepare_frame(_ground_frame(ground, true))
                assert cur is not None
                shift = measure_ground_shift(
                    prev, cur, predicted=(0.0, predicted), search_px=60.0, prediction_sigma_px=10.0
                )
                assert shift is not None
                self.assertAlmostEqual(shift.dy, true, delta=1.5)
                self.assertTrue(shift.ambiguous)
                self.assertFalse(shift.unresolved)
        # Unsure of the expected shift by more than a quarter tile: not measured rather than guessed.
        cur = prepare_frame(_ground_frame(ground, 90.0))
        assert cur is not None
        self.assertIsNone(
            measure_ground_shift(prev, cur, predicted=(0.0, 70.0), search_px=60.0, prediction_sigma_px=30.0)
        )
        # Kept on request (a steady stretch settles the whole tiles from all of its pairs): right up to whole tiles.
        shift = measure_ground_shift(
            prev, cur, predicted=(0.0, 70.0), search_px=60.0, prediction_sigma_px=30.0, keep_unresolved=True
        )
        assert shift is not None
        self.assertTrue(shift.ambiguous and shift.unresolved)
        self.assertAlmostEqual((shift.dy - 90.0 + 37.5) % 75.0 - 37.5, 0.0, delta=1.5)

    def test_ground_of_its_own_corrects_a_prediction_a_whole_tile_off(self) -> None:
        ground = _tiled_ground(0.5)
        prev = prepare_frame(_ground_frame(ground, 0.0))
        cur = prepare_frame(_ground_frame(ground, 40.0))
        assert prev is not None and cur is not None
        shift = measure_ground_shift(prev, cur, predicted=(0.0, 110.0), search_px=30.0, prediction_sigma_px=12.0)
        assert shift is not None
        self.assertAlmostEqual(shift.dy, 40.0, delta=1.5)
        self.assertTrue(shift.realigned)
        self.assertFalse(shift.ambiguous)

    def test_a_known_camera_turn_is_taken_out_before_matching(self) -> None:
        for marks in (0.0, 0.5):
            with self.subTest(marks=marks):
                ground = _tiled_ground(marks)
                prev = prepare_frame(_ground_frame(ground, 0.0))
                cur = prepare_frame(_ground_frame(ground, 90.0, yaw_deg=5.0))
                assert prev is not None and cur is not None
                shift = measure_ground_shift(
                    prev, cur, predicted=(0.0, 86.0), search_px=40.0, rotation_deg=5.0, prediction_sigma_px=10.0
                )
                assert shift is not None
                self.assertAlmostEqual(shift.dx, 0.0, delta=1.5)
                self.assertAlmostEqual(shift.dy, 90.0, delta=1.5)
                self.assertAlmostEqual(shift.rotation_deg, 5.0, delta=0.3)

    def test_a_pair_not_measured_says_why(self) -> None:
        flat = np.full((720, 1280, 3), 128, dtype=np.uint8)
        a, b = prepare_frame(flat), prepare_frame(flat)
        assert a is not None and b is not None
        diag = ShiftDiagnostics()
        self.assertIsNone(measure_ground_shift(a, b, predicted=(0.0, 0.0), search_px=40.0, diag=diag))
        self.assertEqual((diag.reason, diag.frame_diff), ("texture", 0.0))
        # Unrelated ground: every patch is accounted for, too few of them matched.
        prev = prepare_frame(_render(10.0, 10.0))
        other = prepare_frame(_render(40.0, 40.0))
        assert prev is not None and other is not None
        diag = ShiftDiagnostics()
        self.assertIsNone(measure_ground_shift(prev, other, predicted=(0.0, 30.0), search_px=40.0, diag=diag))
        self.assertEqual(diag.reason, "match")
        self.assertLess(diag.matched, 3)
        self.assertEqual(diag.patches, diag.matched + diag.low_score + diag.double_peak + diag.off_ground)
        self.assertGreater(diag.low_score, 0)
        assert diag.frame_diff is not None
        self.assertGreater(diag.frame_diff, 5.0)
        # Repeating tiles with the expected shift too unsure to pick the whole tiles.
        ground = _tiled_ground(0.0)
        prev, cur = prepare_frame(_ground_frame(ground, 0.0)), prepare_frame(_ground_frame(ground, 90.0))
        assert prev is not None and cur is not None
        diag = ShiftDiagnostics()
        self.assertIsNone(
            measure_ground_shift(
                prev, cur, predicted=(0.0, 70.0), search_px=60.0, prediction_sigma_px=30.0, diag=diag
            )
        )
        self.assertEqual(diag.reason, "unresolved")
        self.assertIsNotNone(diag.alias_scores)
        self.assertGreaterEqual(diag.alias_ties, 1)
        self.assertGreaterEqual(diag.matched, 3)
        # Measured: no reason, the patches that matched and how well.
        diag = ShiftDiagnostics()
        shift = measure_ground_shift(
            prev, cur, predicted=(0.0, 84.0), search_px=60.0, prediction_sigma_px=10.0, diag=diag
        )
        assert shift is not None and diag.median_score is not None
        self.assertIsNone(diag.reason)
        self.assertGreaterEqual(diag.matched, shift.patches)
        self.assertGreater(diag.median_score, 0.8)

    def test_featureless_or_missing_frames_are_not_measured(self) -> None:
        self.assertIsNone(prepare_frame(None))
        flat = np.full((720, 1280, 3), 128, dtype=np.uint8)
        a, b = prepare_frame(flat), prepare_frame(flat)
        assert a is not None and b is not None
        self.assertIsNone(measure_ground_shift(a, b, predicted=(0.0, 0.0), search_px=40.0))


# -- position ---------------------------------------------------------------------------------------------------
def _reading(*, bearing: float = 0.0, lateral: float | None = 0.0, ahead: float | None = None) -> LineReading:
    return LineReading(True, False, bearing, bearing, 320.0, lateral, ahead)


def _walk_leg(est: GridPositionEstimator, tiles: float, *, bias: float = 1.0, step: float = 0.25) -> None:
    done = 0.0
    while done < tiles - 1e-9:
        d = min(step, tiles - done)
        est.advance(0.0, d * bias, 0.02 + 0.03 * d)
        done += d
        est.observe_line(_reading())


def _turn(est: GridPositionEstimator, deg: float, *, ppd: float = 10.0) -> None:
    for _ in range(3):
        est.camera_turn(deg * ppd / 3.0, px_per_deg=ppd, standing=True)


class PondWalkPositionTests(unittest.TestCase):
    def test_loop_closes_on_the_first_corner(self) -> None:
        est = GridPositionEstimator()
        est.observe_line(_reading(lateral=0.1))
        self.assertTrue(est.established)
        self.assertAlmostEqual(est.x, 0.1)
        # A 4 x 3 loop turning right at every corner, walked with odometry reading 4% long.
        for _ in range(2):
            for leg in (4.0, 3.0, 4.0, 3.0):
                _walk_leg(est, leg, bias=1.04)
                _turn(est, 90.0)
                est.observe_line(_reading())
        out = est.estimate()
        self.assertEqual(out.legs, 8)
        self.assertGreaterEqual(out.loop_closures, 4)
        self.assertTrue(out.trusted)
        self.assertEqual(out.heading_q, 0)
        self.assertAlmostEqual(out.lap_tiles or 0.0, 14.0 * 1.04, delta=0.6)
        self.assertLess(abs(out.x), 0.3)
        self.assertLess(abs(out.y), 0.3)
        self.assertIsNotNone(est.lattice_scale)
        self.assertAlmostEqual(est.lattice_scale or 0.0, 1.04, delta=0.03)

    def test_turnaround_reverses_the_route_and_a_gap_distrusts_the_heading(self) -> None:
        est = GridPositionEstimator()
        est.observe_line(_reading())
        _walk_leg(est, 5.0)
        est.turnaround()
        _turn(est, 180.0)
        est.observe_line(_reading())
        self.assertEqual(est.heading_q, 2)
        _walk_leg(est, 2.0)
        self.assertAlmostEqual(est.route_s, 3.0, delta=0.05)
        self.assertAlmostEqual(est.y, 3.0, delta=0.05)
        est.gap()
        self.assertFalse(est.estimate().trusted)
        est.observe_line(_reading(bearing=3.0))
        self.assertEqual(est.heading_q, 2)
        self.assertTrue(est.estimate().heading_trusted)


# -- profile ----------------------------------------------------------------------------------------------------
class PondWalkProfileTests(unittest.TestCase):
    def test_save_load_and_view_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PondWalkProfileStore((1920, 1080), path=Path(tmp) / "pond.json")
            view = ViewSignature((1920, 1080), tile_px=(100.0, 75.0), lattice_scale=1.0)
            profile = PondWalkProfile(view=view, params=TRUE_PARAMS)
            profile.runs["walk"] = 12
            profile.confidence["walk"] = 0.8
            profile.stat("patrol").add(4.0, relative=0.05)
            self.assertTrue(store.save(profile))
            loaded, reason = store.load(view)
            assert loaded is not None, reason
            self.assertEqual(loaded.params, TRUE_PARAMS)
            self.assertEqual(loaded.runs["walk"], 12)
            self.assertEqual(loaded.errors["patrol"].count, 1)
            for other, why in (
                (ViewSignature((1280, 720)), "分辨率"),
                (ViewSignature((1920, 1080), pitch="other"), "俯仰"),
                (ViewSignature((1920, 1080), tile_px=(100.0, 70.0)), "画面比例"),
                (ViewSignature((1920, 1080), lattice_scale=1.2), "地砖"),
            ):
                with self.subTest(why=why):
                    none, reason = store.load(other)
                    self.assertIsNone(none)
                    self.assertIn(why, reason)
                    self.assertIn("不复用", reason)
            store.path.write_text("{", encoding="utf-8")
            self.assertEqual(store.load(view), (None, "走路标定档案已损坏"))
            store.path.write_text(json.dumps({"version": 99}), encoding="utf-8")
            self.assertIsNone(store.load(view)[0])
            self.assertTrue(store.reset())
            self.assertFalse(store.exists())

    def test_profiles_live_in_the_data_directory_and_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"MAAPETIT_DATA_DIR": tmp}):
            path = profile_path((1280, 720))
            self.assertEqual(path.parent, Path(tmp) / "config" / "pond_walk")
            store = PondWalkProfileStore((1280, 720))
            self.assertTrue(store.save(PondWalkProfile(view=ViewSignature((1280, 720)))))
            self.assertEqual(list_profile_paths(), [path])
            removed, failed = clear_all_profiles()
            self.assertEqual((removed, failed), ([path], []))
            self.assertEqual(list_profile_paths(), [])

    def test_profiles_of_an_older_model_are_not_reused(self) -> None:
        # Profiles learned with ground shifts read a whole tile off (v1) say nothing of the walk.
        with tempfile.TemporaryDirectory() as tmp:
            store = PondWalkProfileStore((1280, 720), path=Path(tmp) / "pond.json")
            self.assertTrue(store.save(PondWalkProfile(view=ViewSignature((1280, 720)), params=TRUE_PARAMS)))
            data = json.loads(store.path.read_text(encoding="utf-8"))
            self.assertEqual(data["model"], MODEL_TAG)
            data["model"] = "pond_walk_kinematics_v1"
            store.path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(
                store.load(ViewSignature((1280, 720))),
                (None, "走路标定档案不可用（旧版标定的档案，地面位移量错过整格，请重新运行走路标定）"),
            )
            tracker = PondWalkTracker(content_size=(1280, 720), store=store)
            self.assertFalse(tracker.profile_loaded)
            self.assertIn("请重新运行走路标定", tracker.profile_note)
            data["model"] = "pond_walk_kinematics_v9"
            store.path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(store.load(ViewSignature((1280, 720))), (None, "走路标定档案不可用（档案版本不同）"))

    def test_steady_stretches_round_trip_and_spread(self) -> None:
        profile = PondWalkProfile(view=ViewSignature((1280, 720)))
        for i in range(25):
            profile.add_cruise("walk", 1.0, 4.5 if i % 2 else 4.3)
        profile.add_cruise("sprint", 0.8, 5.04)
        self.assertEqual(len(profile.cruise["walk"]), 20)  # The latest 20 are kept.
        data = profile.to_json()
        cruise = data["cruise"]
        assert isinstance(cruise, dict)
        cruise["sprint"] += [[0.0, 3.0], "x", [0.5, 900.0]]  # Nonsense is left out.
        loaded, reason = PondWalkProfile.from_json(json.loads(json.dumps(data)))
        assert loaded is not None, reason
        self.assertEqual(loaded.cruise["walk"], profile.cruise["walk"])
        self.assertEqual(loaded.cruise_speeds("sprint"), [6.3])
        self.assertAlmostEqual(cruise_spread([4.3, 4.5, 4.3, 4.5]) or 0.0, 0.1 / 4.4, places=6)
        self.assertIsNone(cruise_spread([4.4]))
        text = cruise_text(loaded.cruise, px_per_tile=75.0)
        self.assertEqual(
            text,
            "步行 20 段（每段 1.0~1.0s，中位数 330px/s（4.40 格/s），离散 2.3%）、"
            "奔跑 1 段（每段 0.8~0.8s，中位数 472px/s（6.30 格/s））",
        )

    def test_recent_scores_drive_the_median(self) -> None:
        stat = ErrorStat()
        for rel in [0.9] * 15 + [0.05] * 15:
            stat.add(10.0, relative=rel)
        self.assertAlmostEqual(stat.median_rel() or 0.0, 0.475, places=3)
        self.assertAlmostEqual(stat.median_rel(last=15) or 0.0, 0.05, places=3)
        self.assertIsNone(ErrorStat().median_rel(last=15))

    def test_report_lines(self) -> None:
        stat = ErrorStat()
        for err in (-3.0, 5.0, 10.0):
            stat.add(err, relative=0.05)
        lines = error_lines({"patrol": stat}, {"brake_fish": stat})
        self.assertEqual(len(lines), 2)
        self.assertIn("沿线巡逻 3 段", lines[0])
        self.assertIn("见鱼刹车", lines[1])
        profile = PondWalkProfile(view=ViewSignature((1280, 720)), params=TRUE_PARAMS)
        report = profile_report_lines(profile, ready=0.5)
        self.assertTrue(report[0].startswith("走路标定档案（1280×720）"))
        self.assertEqual(report[1], "匀速段（取中位数作匀速）：步行 0 段、奔跑 0 段。")
        self.assertTrue(any("不足 0.50" in line for line in report))


# -- tracker ----------------------------------------------------------------------------------------------------
class PondWalkTrackerTests(unittest.TestCase):
    def test_learns_the_true_motion_and_measures_release_stops(self) -> None:
        walker = _SimWalker()
        outcomes = _walk_session(walker, 40)
        tracker = walker.tracker
        self.assertGreaterEqual(tracker.counts.learnable, 36)
        self.assertGreaterEqual(tracker.counts.fits, 3)
        self.assertEqual(tracker.counts.unmeasured, 0)
        self.assertAlmostEqual(tracker.params.walk.speed, 4.4, delta=0.1)
        self.assertAlmostEqual(tracker.params.sprint.speed, 6.3, delta=0.25)
        self.assertAlmostEqual(tracker.params.walk.glide_tiles(), TRUE_PARAMS.walk.glide_tiles(), delta=0.05)
        for hold in (0.2, 0.5, 1.0):
            self.assertAlmostEqual(
                tracker.hold_distance_px("walk", hold), hold_distance(TRUE_PARAMS, "walk", hold) * 75.0, delta=5.0
            )
        self.assertTrue(tracker.model_ready)
        self.assertIsNone(tracker.unavailable_reason)
        self.assertGreaterEqual(len(outcomes), 10)
        for measured, truth in outcomes:
            self.assertAlmostEqual(measured, truth, delta=2.0)
        self.assertEqual(tracker.motion_state(), "stationary")
        self.assertEqual(tracker.speed_px_s(), 0.0)
        lines = tracker.summary_lines()
        self.assertTrue(lines[0].startswith("走路标定（实验性）本次"))
        self.assertTrue(any("见鱼刹车" in line for line in lines))
        self.assertTrue(any(line.startswith("视角：游戏分辨率 1280×720") for line in lines))
        # The log file gets one record per run and per measured release stop.
        run_lines = [line for line in walker.logs if line.startswith("走路起停 #")]
        self.assertEqual(len(run_lines), tracker.counts.runs)
        self.assertTrue(run_lines[0].startswith("走路起停 #1（沿线巡逻，步行）：起于 +"))
        self.assertEqual(sum("已学习" in line for line in run_lines), tracker.counts.learnable)
        self.assertTrue(any("实测" in line and "预测" in line and "误差" in line for line in run_lines))
        self.assertTrue(any("（短按，未到匀速）" in line for line in run_lines))
        self.assertTrue(any("步行→奔跑" in line for line in run_lines))
        release_lines = [line for line in walker.logs if line.startswith("走路松键停点（见鱼刹车）") and "实测" in line]
        self.assertEqual(len(release_lines), tracker.session_release_errors["brake_fish"].count)
        self.assertIn("预测滑行 50px", release_lines[0])

    def test_steady_stretches_set_the_cruise_speeds(self) -> None:
        walker = _SimWalker(tracker_kwargs={"mode": "calibration"})
        tracker = walker.tracker
        _long_holds(walker, [("walk", 2.6)] * 2 + [("sprint", 2.6)] * 2)
        # One stretch per hold: from well under way to the release.
        self.assertEqual((tracker.cruise_count("walk"), tracker.cruise_count("sprint")), (2, 2))
        self.assertEqual(tracker.counts.long_holds, 4)
        # Only frames well into a hold and its gait count: no start, no ramp to sprint speed.
        self.assertAlmostEqual(tracker.params.walk.speed, 4.4, delta=0.02)
        self.assertAlmostEqual(tracker.params.sprint.speed, 6.3, delta=0.03)
        for _gait, seconds, tiles in tracker._session_cruise:
            self.assertGreaterEqual(seconds, CRUISE_MIN_S)
            self.assertLess(seconds, 2.6)
            self.assertGreater(tiles, 0.0)
        # Two straights of a gait whose speeds agree make it ready.
        self.assertTrue(tracker.gait_ready("walk") and tracker.gait_ready("sprint"))
        self.assertEqual(tracker.gait_confidence("walk"), 0.8)
        lines = [line for line in walker.logs if "匀速 #" in line]
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("步行匀速 #1："))
        self.assertTrue(lines[0].endswith("置信度 0.40（还需再测一段速度一致的直道）。"))
        self.assertIn("已作为步行匀速，置信度 0.80（可用）", lines[1])
        self.assertTrue(lines[2].startswith("奔跑匀速 #1："))
        summary = tracker.summary_lines()
        self.assertIn("起停 4 段（其中按住 W 超过 1.5s 的直道 4 段）", summary[0])
        self.assertTrue(summary[1].startswith("本次匀速段：步行 2 段（"))
        # A hold too short to settle and cruise half a second gives none.
        _long_holds(walker, [("walk", 0.9)])
        self.assertEqual(tracker.cruise_count("walk"), 2)

    def test_straights_on_repeating_tiles_give_a_stretch_each_with_probe_frames(self) -> None:
        # Floor tiles repeating every tile, frames 0.3 s apart as the patrol takes them: a pair moves more than a
        # tile, which tile is anyone's guess. A frame 0.08 s before each shows the shift outright and pins the speed.
        walker = _SimWalker(tracker_kwargs={"mode": "calibration"}, render=_tiled_view)
        tracker = walker.tracker
        self.assertFalse(tracker.cruise_needs_frames("walk"))
        taken, loops = _straights(walker, 2, probes=1, jitter_s=0.02)
        self.assertEqual(tracker.cruise_count("walk"), 2)
        # Only until a straight's speed is found: the patrol then goes on at its own pace.
        self.assertGreaterEqual(taken, 4)
        self.assertLess(taken, loops - 6)
        self.assertAlmostEqual(tracker.params.walk.speed, 4.4, delta=0.03)
        self.assertTrue(tracker.model_ready)
        self.assertGreater(tracker.counts.restored, 0)
        self.assertEqual(tracker.counts.cruise_dropped, 0)
        self.assertFalse(any("暂缓" in line for line in walker.logs))
        lines = [line for line in walker.logs if line.startswith("步行匀速 #")]
        self.assertIn("对地砖纹理重复、按求出的速度补齐整格", lines[0])
        self.assertIn(f"匀速段求出速度后补齐整格 {tracker.counts.restored} 次", tracker.summary_lines()[0])

    def test_a_straight_without_a_unique_speed_is_solved_with_the_next(self) -> None:
        walker = _SimWalker(tracker_kwargs={"mode": "calibration"}, render=_tiled_view)
        tracker = walker.tracker
        # Without probes, every pair 0.3 s: 330 and 580 px/s explain them as well.
        _straights(walker, 1, probes=0)
        self.assertEqual(tracker.cruise_count("walk"), 0)
        held = [line for line in walker.logs if line.startswith("步行匀速段暂缓（")]
        self.assertEqual(len(held), 1)
        # The speeds that explain it about as well, for the log.
        self.assertRegex(held[0], r"（最可能 \d+px/s，其次 \d+px/s，两者拟合差距 [\d.]+，12 以上才算唯一）")
        _straights(walker, 1, probes=1)
        lines = [line for line in walker.logs if line.startswith("步行匀速 #")]
        self.assertEqual(len(lines), 2)
        self.assertTrue(all("速度与另外 1 段直道一起求出" in line for line in lines))
        for _gait, seconds, tiles in tracker._session_cruise:
            self.assertAlmostEqual(tiles / seconds, 4.4, delta=0.05)
        self.assertTrue(tracker.model_ready)
        # One still left over at the end is dropped, and said why.
        walker = _SimWalker(tracker_kwargs={"mode": "calibration"}, render=_tiled_view)
        _straights(walker, 1, probes=0)
        walker.tracker.finish()
        self.assertEqual((walker.tracker.counts.cruise_dropped, walker.tracker.counts.cruise_unresolved), (1, 1))
        self.assertIn("作废 1 段（其中速度无法唯一确定 1 段）", walker.tracker.summary_lines()[1])
        self.assertTrue(
            any(line.startswith("步行匀速段不计（") and "（这段自己：最可能 " in line for line in walker.logs)
        )

    def test_calibrating_logs_every_frame_pair_and_why_one_was_not_measured(self) -> None:
        walker = _SimWalker(tracker_kwargs={"mode": "calibration"}, render=_tiled_view)
        tracker = walker.tracker
        _straights(walker, 1, probes=1)
        pairs = [line for line in walker.logs if line.startswith("画面对 #")]
        self.assertEqual(len(pairs), tracker.pair_stats.count)
        self.assertEqual(pairs[0][:6], "画面对 #1")
        # A near pair: 0.08 s from capture to capture, how long each took, the shift expected and found.
        near = [line for line in pairs if "（近帧→主帧）" in line]
        self.assertTrue(near)
        spacing = "：间隔 0.080s（截图耗时 20ms、20ms）；按住 W 步行，在步行匀速段内；预计前移 "
        self.assertTrue(all(spacing in line for line in near))
        self.assertTrue(any("；测得前移 " in line and " 块地面里 " in line for line in near))
        # Patrol pairs 0.3 s apart on repeating tiles: right up to whole tiles only, or not measured, saying why.
        self.assertTrue(any("（主帧→近帧）" in line for line in pairs))
        self.assertTrue(any("；整格待定：读作前移 " in line and "留给匀速段按速度补齐整格" in line for line in pairs))
        self.assertTrue(any("；未测出：整格不确定（地砖花纹重复：本格 " in line for line in pairs))
        summary = tracker.summary_lines()
        diagnosis = [line for line in summary if line.startswith("画面对诊断：近帧对 ")]
        self.assertEqual(len(diagnosis), 1)
        self.assertIn("间隔 0.080~0.080s，中位数 0.080s", diagnosis[0])
        self.assertIn("；主帧对 ", diagnosis[0])
        self.assertRegex(diagnosis[0], r"测出 \d+、整格待定 \d+、未测出 \d+")
        self.assertTrue(any(line.startswith("未测出的原因：") and "整格不确定 " in line for line in summary))
        self.assertTrue(any("截图耗时中位数 20ms、最长 20ms" in line for line in summary))

    def test_the_patrol_logs_only_the_summary_of_its_frame_pairs(self) -> None:
        walker = _SimWalker(render=_tiled_view)
        _straights(walker, 1, probes=0)
        self.assertFalse(any(line.startswith("画面对 #") for line in walker.logs))
        self.assertTrue(any(line.startswith("画面对诊断：主帧对 ") for line in walker.tracker.summary_lines()))

    def test_the_same_picture_twice_is_called_out(self) -> None:
        walker = _SimWalker(tracker_kwargs={"mode": "calibration"})
        frame = walker.render(0.0)
        for _ in range(2):
            walker.clock.advance(0.1)
            shot = frame.copy()
            walker.tracker.note_capture(shot, capture_s=0.02)
            walker.tracker.observe(shot)
        line = next(line for line in walker.logs if line.startswith("画面对 #1"))
        self.assertIn("两帧几乎一模一样（灰度平均差 0.00），截图可能没有更新", line)
        self.assertTrue(any("两帧几乎一模一样 1 次" in line for line in walker.tracker.summary_lines()))

    def test_a_calibrated_speed_keeps_patrol_pairs_on_repeating_tiles_measured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PondWalkProfileStore((1280, 720), path=Path(tmp) / "pond.json")
            walker = _SimWalker(tracker_kwargs={"mode": "calibration", "store": store}, render=_tiled_view)
            _straights(walker, 2, probes=1)
            self.assertTrue(walker.tracker.finish()[1])
            # Pond fishing after the calibration: no probes, the calibrated speed picks the whole tiles.
            walker.tracker = tracker = PondWalkTracker(
                content_size=(1280, 720), clock=walker.clock, log=walker.logs.append, store=store
            )
            self.assertTrue(tracker.profile_loaded and tracker.model_ready)
            _straights(walker, 1, probes=0, jitter_s=0.02)
        self.assertEqual(tracker.cruise_count("walk"), 1)
        self.assertGreater(tracker.counts.led, 5)
        self.assertEqual(tracker.counts.unresolved, 0)
        _gait, seconds, tiles = tracker._session_cruise[0]
        self.assertAlmostEqual(tiles / seconds, 4.4, delta=0.05)

    def test_a_stretch_read_in_the_wrong_gait_is_dropped(self) -> None:
        walker = _SimWalker()
        tracker = walker.tracker
        walker.capture()
        walker.press()
        last = walker.capture()
        for _ in range(14):
            walker.clock.advance(0.1)
            last = walker.capture()
        # The glow of the last frame shows sprint, with no toggle sent: the stretch up to it is not taken.
        tracker.note_sprint_state(True, frame=last)
        walker.clock.advance(0.1)
        walker.capture()
        self.assertEqual(tracker.cruise_count("walk"), 0)
        self.assertEqual(tracker.counts.cruise_dropped, 1)
        self.assertTrue(any(line.startswith("步行匀速段作废") for line in walker.logs))

    def test_runs_left_out_of_learning_say_why(self) -> None:
        walker = _SimWalker()
        tracker = walker.tracker
        walker.capture()
        walker.press()
        walker.clock.advance(0.4)
        walker.capture()
        tracker.note_blocked()  # The shore air-wall held the character up.
        walker.release()
        walker.clock.advance(0.1)
        walker.capture()
        walker.clock.advance(0.3)
        walker.capture()
        self.assertEqual(tracker.counts.runs, 1)
        line = walker.logs[-1]
        self.assertTrue(line.startswith("走路起停 #1（沿线巡逻，步行）：起于 +"))
        self.assertIn("按住 0.43s", line)  # 0.4 s plus the capture in between.
        self.assertTrue(line.endswith("；不计误差（被挡住）；不学习。"))

    def test_release_stops_that_cannot_be_measured_say_why(self) -> None:
        walker = _SimWalker()
        tracker = walker.tracker
        walker.capture()
        walker.press()
        walker.clock.advance(0.5)
        walker.capture()
        ref_t = tracker.last_frame_captured_at
        tracker.note_release(tag="brake_corner", predicted_stop_px=40.0, frame_captured_at=ref_t)
        tracker.note_release(tag="brake_corner", predicted_stop_px=42.0, frame_captured_at=ref_t)
        self.assertEqual(walker.logs[-1], "走路松键停点（拐点刹车）：预测滑行 40px，量不出（未结算就被下一次取代）。")
        walker.release()
        walker.clock.advance(0.02)
        walker.press()  # Walking on before the character stood still.
        self.assertEqual(walker.logs[-1], "走路松键停点（拐点刹车）：预测滑行 42px，量不出（停稳前又按了键）。")
        self.assertIsNone(tracker.release_outcome("brake_corner"))

    def test_motion_queries_while_walking(self) -> None:
        walker = _SimWalker()
        walker.capture()
        walker.press()
        walker.clock.advance(0.6)
        walker.capture()
        tracker = walker.tracker
        self.assertEqual(tracker.motion_state(), "cruising")
        self.assertAlmostEqual(tracker.speed_px_s(), tracker.cruise_speed_px_s("walk"), places=6)
        self.assertAlmostEqual(tracker.stop_distance_px(), tracker.glide_px("walk"), delta=0.5)
        self.assertEqual(tracker.settle_wait_s(), 0.0)  # Still held.
        walker.release()
        self.assertGreater(tracker.settle_wait_s(), 0.0)
        self.assertTrue(tracker.run_open)

    def test_profile_persists_and_is_reused_in_the_same_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pond.json"
            walker = _SimWalker({"store": PondWalkProfileStore((1280, 720), path=path)})
            self.assertFalse(walker.tracker.profile_loaded)
            self.assertIn("还没有", walker.tracker.startup_line())
            _walk_session(walker, 16)
            lines = walker.tracker.finish_report()
            self.assertTrue(path.is_file())
            self.assertTrue(any("已保存" in line for line in lines))
            again = PondWalkTracker(content_size=(1280, 720), store=PondWalkProfileStore((1280, 720), path=path))
            self.assertTrue(again.profile_loaded)
            for saved, learned in zip(again.params.to_vector(), walker.tracker.params.to_vector()):
                self.assertAlmostEqual(saved, learned, places=4)
            self.assertIn("沿用已保存的档案", again.startup_line())
            other = PondWalkTracker(
                content_size=(1280, 720),
                tile_px=(100.0, 60.0),
                store=PondWalkProfileStore((1280, 720), path=path),
            )
            self.assertFalse(other.profile_loaded)
            self.assertIn("不复用", other.profile_note)
            self.assertFalse(other.model_ready)

    def test_a_view_change_found_while_calibrating_starts_the_profile_over_at_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pond.json"
            saved = PondWalkProfile(
                view=ViewSignature((1280, 720), tile_px=(100.0, 75.0), lattice_scale=1.0), params=TRUE_PARAMS
            )
            for seconds in (2.0, 2.5, 3.0):
                saved.add_cruise("walk", seconds, 4.4 * seconds)
            self.assertTrue(PondWalkProfileStore((1280, 720), path=path).save(saved))
            for mode in ("patrol", "calibration"):
                with self.subTest(mode=mode):
                    logs: list[str] = []
                    tracker = PondWalkTracker(
                        content_size=(1280, 720),
                        store=PondWalkProfileStore((1280, 720), path=path),
                        mode=mode,
                        log=logs.append,
                    )
                    self.assertTrue(tracker.profile_loaded)
                    self.assertEqual(tracker.gait_confidence("walk"), 1.0)
                    # The tiles of this view are 20% farther apart than where the profile was learned.
                    tracker.position.lattice_ratios = [1.2] * 6
                    tracker._check_lattice()
                    self.assertEqual(len(logs), 1)
                    self.assertIn("走路标定档案与当前视角不一致（", logs[0])
                    if mode == "patrol":
                        # Pond fishing keeps the profile aside until the end and does not use it.
                        self.assertTrue(logs[0].endswith("本次结束后按新视角重新建立档案。"))
                        self.assertIsNotNone(tracker.mismatch_reason)
                        self.assertFalse(tracker.gait_ready("walk"))
                        self.assertEqual(tracker.gait_confidence("walk"), 1.0)
                        continue
                    # Calibrating goes on from its own data alone: the confidence it waits for is that it saves.
                    self.assertTrue(logs[0].endswith("改为只用本次标定的数据重新建立档案。"))
                    self.assertIsNone(tracker.mismatch_reason)
                    self.assertFalse(tracker.profile_loaded)
                    self.assertEqual(tracker.profile.cruise_speeds("walk"), [])
                    self.assertEqual(tracker.gait_confidence("walk"), 0.0)
                    tracker._check_lattice()
                    self.assertEqual(len(logs), 1)
                    self.assertTrue(
                        any(line.endswith("，已按新视角只用本次的数据重新建立档案。") for line in tracker.summary_lines())
                    )

    def test_nothing_to_save_without_learnable_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pond.json"
            tracker = PondWalkTracker(content_size=(1280, 720), store=PondWalkProfileStore((1280, 720), path=path))
            self.assertEqual(tracker.finish(), (None, None))
            self.assertFalse(path.exists())

    def test_an_internal_error_disables_the_tracker_but_not_the_caller(self) -> None:
        logs: list[str] = []
        tracker = PondWalkTracker(content_size=(1280, 720), log=logs.append)
        with patch.object(PondWalkTracker, "_process", side_effect=RuntimeError("boom")):
            tracker.observe(np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertTrue(tracker.failed)
        self.assertEqual(len(logs), 1)
        self.assertIn("本次停用", logs[0])
        self.assertFalse(tracker.model_ready)
        self.assertEqual(tracker.gait_confidence("walk"), 0.0)
        self.assertEqual(tracker.hold_distance_px("walk", 0.3), 0.0)
        tracker.note_forward(True)  # A no-op now.
        self.assertEqual(tracker.finish_report(), ["走路标定（实验性）本次因内部错误已停用，未保存。"])

    def test_task_stopped_is_never_swallowed(self) -> None:
        tracker = PondWalkTracker(content_size=(1280, 720))
        with patch.object(PondWalkTracker, "_process", side_effect=TaskStopped("stop")):
            with self.assertRaises(TaskStopped):
                tracker.observe(np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertFalse(tracker.failed)

    def test_sprint_reading_right_after_a_toggle_is_not_news(self) -> None:
        walker = _SimWalker()
        tracker = walker.tracker
        frame = walker.capture()
        walker.press()
        walker.clock.advance(0.3)
        walker.sprint(True)
        frame = walker.capture()
        tracker.note_sprint_state(False, frame=frame)  # The HUD has not caught up yet.
        self.assertEqual(tracker._gait, "sprint")
        walker.clock.advance(0.8)
        frame = walker.capture()
        tracker.note_sprint_state(False, frame=frame)  # Still off well after the toggle: it did not take.
        self.assertEqual(tracker._gait, "walk")
        run = tracker._run
        assert run is not None
        self.assertIn("gait", run.flags)

    def test_a_glide_longer_than_the_model_keeps_the_run_open(self) -> None:
        # The model (defaults) has the character stand well before it does: frames still showing it move keep the
        # run open, so the run is measured to the end and the next press does not start from a wrong standstill.
        walker = _SimWalker(true_params=LONG_GLIDE_PARAMS)
        tracker = walker.tracker
        walker.capture()
        walker.press()
        walker.clock.advance(0.5)
        walker.capture()
        walker.release()
        released_at = walker.clock()
        walker.clock.advance(tracker.settle_wait_s())
        walker.capture()
        self.assertTrue(tracker.run_open)
        self.assertEqual(tracker.settle_wait_s(), OVERRUN_POLL_S)
        frames = 0
        while tracker.run_open and frames < 12:
            walker.clock.advance(OVERRUN_POLL_S)
            walker.capture()
            frames += 1
        self.assertFalse(tracker.run_open)
        true_stop = released_at + LONG_GLIDE_PARAMS.walk.stop_lag_s + LONG_GLIDE_PARAMS.walk.decel_s
        self.assertGreater(tracker._rest_since, true_stop - 0.12)
        line = walker.logs[-1]
        self.assertTrue(line.startswith("走路起停 #1（沿线巡逻，步行）"))
        self.assertIn("起步朝向未知", line)
        self.assertTrue(line.endswith("；不计误差（起步前朝向未知）；已学习。"))

    def test_a_turned_start_is_scored_but_not_for_the_gait(self) -> None:
        walker = _SimWalker()
        tracker = walker.tracker
        for turn_px in (0.0, 0.0, 300.0):
            walker.capture()
            if turn_px:
                tracker.observe(walker.capture(), cam_px_per_deg=10.0)
                tracker.note_camera(turn_px, 0.0)  # Standing: the character now faces 30 deg off the camera.
                walker.clock.advance(0.05)
                walker.capture()
            walker.press()
            walker.clock.advance(0.4)
            walker.capture()
            walker.release()
            walker.clock.advance(0.3)
            walker.capture()
            walker.clock.advance(0.2)
            walker.capture()
        lines = [line for line in walker.logs if line.startswith("走路起停 #")]
        self.assertEqual(len(lines), 3)
        self.assertIn("不计误差（起步前朝向未知）", lines[0])
        self.assertIn("实测", lines[1])
        self.assertIn("起步先转身 30°", lines[2])
        self.assertIn("实测", lines[2])
        self.assertEqual(tracker.session_errors["patrol"].count, 2)
        self.assertEqual(tracker.session_errors["gait:walk"].count, 1)

    def test_a_sprint_toggle_while_gliding_lands_on_the_next_press(self) -> None:
        walker = _SimWalker()
        tracker = walker.tracker
        walker.capture()
        walker.press()
        walker.clock.advance(0.3)
        walker.sprint(True)
        walker.clock.advance(0.5)
        walker.capture()
        walker.release()
        walker.clock.advance(0.05)
        tracker.note_sprint_toggle(False)  # Gliding with no key held: the glide stays a sprint glide.
        run = tracker._run
        assert run is not None
        self.assertEqual([s.gait for s in run.switches], ["sprint"])
        walker.clock.advance(0.03)
        tracker.note_forward(True)  # Pressed again before it stood still: walking from here.
        self.assertEqual([s.gait for s in run.switches], ["sprint", "walk"])
        self.assertAlmostEqual(run.switches[-1].t, walker.clock(), places=6)

    def test_break_chain_drops_the_unobserved_frame(self) -> None:
        walker = _SimWalker()
        walker.capture()
        tracker = walker.tracker
        frames_before = tracker.counts.frames
        tracker.note_capture(_render(0.0, 3.0))
        tracker.break_chain()
        walker.capture()
        self.assertEqual(tracker.counts.frames, frames_before + 1)
        self.assertEqual(tracker.counts.measured, 0)


# -- patrol integration -----------------------------------------------------------------------------------------
def _blank() -> np.ndarray:
    return np.zeros((720, 1280, 3), dtype=np.uint8)


class PondWalkPatrolIntegrationTests(unittest.TestCase):
    def _corner_walk(self, *, tracked: bool) -> tuple[_CornerWalk, PondWalkTracker | None]:
        walk = _CornerWalk(330.0)
        tracker = None
        if tracked:
            tracker = PondWalkTracker(content_size=(1280, 720), clock=lambda: walk.t)
            walk.patrol.attach_walk_tracker(tracker)
        return walk, tracker

    def test_patrol_acts_the_same_with_the_tracker_attached(self) -> None:
        plain, _ = self._corner_walk(tracked=False)
        tracked, tracker = self._corner_walk(tracked=True)
        assert tracker is not None
        for walk in (plain, tracked):
            for i in range(12):
                if walk is tracked:
                    tracker.observe_capture(_blank())
                if i == 5:
                    walk.pause(1.5)
                walk.step()
        self.assertEqual(plain.steps, tracked.steps)
        self.assertEqual(plain.cam, tracked.cam)
        self.assertGreater(tracker.counts.frames, 0)
        self.assertEqual("forward" in tracker._held, tracked.patrol.walking)
        self.assertEqual(len(tracker._cam_events) > 0 or not tracked.cam, True)

    def test_camera_moves_reach_the_tracker(self) -> None:
        moves: list[tuple[int, int]] = []
        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, dx, dy=0: moves.append((dx, dy)))
        tracker = PondWalkTracker(content_size=(1280, 720))
        patrol.attach_walk_tracker(tracker)
        patrol._cam(None, 120, 0)
        patrol._cam(None, 0, 180)
        self.assertEqual(moves, [(120, 0), (0, 180)])
        self.assertEqual([(dx, dy) for _, dx, dy in tracker._cam_events], [(120.0, 0.0), (0.0, 180.0)])

    def test_fishing_waits_a_few_frames_for_a_glide_past_the_model(self) -> None:
        most = 1 + ilf.WALK_SETTLE_EXTRA_FRAMES
        for still_going, expected in ((0, 1), (1, 2), (9, most)):
            with self.subTest(still_going=still_going):
                readings = iter([True] * still_going + [False] * 9)
                captures: list[object] = []
                sleeps: list[float] = []
                model = SimpleNamespace(run_open=True, overrunning=False, settle_wait_s=lambda: 0.06)

                def _observe(frame: object, model: SimpleNamespace = model, readings=readings, captures=captures) -> None:
                    captures.append(frame)
                    model.overrunning = next(readings)

                model.observe_capture = _observe
                runtime = SimpleNamespace(stopped=False, sleep=sleeps.append, capture=lambda: "frame")
                ilf._settle_walk_tracker(runtime, model)  # type: ignore[arg-type]
                self.assertEqual(len(captures), expected)
                self.assertEqual(sleeps, [0.06] * expected)  # The model's wait first, then one per frame more.

    def test_shore_pulse_reports_keys(self) -> None:
        events: list[tuple[tuple[str, ...], bool, str | None]] = []
        tracker = SimpleNamespace(
            note_keys=lambda keys, *, down, category=None: events.append((tuple(keys), down, category))
        )
        adapter = SimpleNamespace(
            bindings=SimpleNamespace(get=lambda _name: SimpleNamespace(kind="key", code=0x41)),
            check=lambda: None,
            _down=lambda _b: None,
            release_key=lambda _code: None,
            wait=lambda _s, restore=False: None,
        )
        ilf._hold_keys_pulse(adapter, ("left", "forward"), 0.2, walk_tracker=tracker, category="shore")  # type: ignore[arg-type]
        self.assertEqual(events, [(("left", "forward"), True, "shore"), (("left", "forward"), False, None)])


def _line_world() -> _VirtualTileWorld:
    world = _VirtualTileWorld(
        {(0, y): "path" for y in range(0, -8, -1)},
        start_xy=(0.0, 0.0),
        axe_equipped=True,
        enable_camera_yaw=True,
        camera_yaw_deg=0.0,
        route_style="line",
    )
    world.frame_viewport = SimpleNamespace(content_size=(1280, 720))
    return world


def _record_log_targets(world: _VirtualTileWorld) -> list[tuple[str, bool]]:
    """`(message, file_only)` for every log line of `world` (whose own `log` drops `detail`)."""
    entries: list[tuple[str, bool]] = []
    log = world.log

    def _log(msg: str, detail: bool = False, **kwargs: object) -> None:
        entries.append((msg, bool(detail)))
        log(msg, detail=detail, **kwargs)

    world.log = _log  # type: ignore[method-assign]
    return entries


def _run_inland(world: _VirtualTileWorld, params: dict[str, object]) -> ilf.InlandLakeFishingResult:
    def _rot_cam(_ctrl, dx: int, dy: int = 0, **_kw):
        del dy
        if dx != 0:
            world.camera_yaw_deg += float(dx) / 17.2
        return True

    with tempfile.TemporaryDirectory() as tmpdir, contextlib.ExitStack() as stack:
        stack.enter_context(patch("maapetit.agent.navigation.controller.relative_camera", side_effect=_rot_cam))
        stack.enter_context(patch.object(ilf, "relative_camera", side_effect=_rot_cam))
        stack.enter_context(patch.object(ilf, "ensure_fishing_rod_equipped", return_value=True))
        stats = FishingSessionTracker("inland_lake", record_harvest=True, root=Path(tmpdir), min_flush_interval_s=999.0)
        return ilf.run_inland_lake_fishing(
            world,  # type: ignore[arg-type]
            world,  # type: ignore[arg-type]
            dict(params),
            fishing_vision=_DummyFishingVision(),  # type: ignore[arg-type]
            coastal_vision=_DummyCoastalVision(),  # type: ignore[arg-type]
            food_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            dialogue_detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
            network_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
            fish_detector_fn=lambda _frame: [],
            stats_tracker=stats,
        )


class PondWalkInlandRunTests(unittest.TestCase):
    PARAMS: dict[str, object] = {"route_end_mode": "stop", "max_grid_steps": 6, "no_catch_stop_minutes": 0}

    def test_switch_off_never_builds_a_tracker(self) -> None:
        for value in (False, "true"):
            with self.subTest(walk_model=value), tempfile.TemporaryDirectory() as data_dir:
                params = {**self.PARAMS, "walk_model": value}
                with (
                    patch.dict(os.environ, {"MAAPETIT_DATA_DIR": data_dir}),
                    patch.object(ilf.PondWalkTracker, "for_runtime", side_effect=AssertionError("built")),
                ):
                    _run_inland(_line_world(), params)

    def test_switch_on_patrols_the_same_and_reports_to_the_log_file_only(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir, patch.dict(os.environ, {"MAAPETIT_DATA_DIR": data_dir}):
            off_world, on_world = _line_world(), _line_world()
            off_entries, on_entries = _record_log_targets(off_world), _record_log_targets(on_world)
            off = _run_inland(off_world, {**self.PARAMS, "walk_model": False})
            on = _run_inland(on_world, {**self.PARAMS, "walk_model": True})
        self.assertEqual(
            (off.succeeded, off.stop_reason, off.grid_steps), (on.succeeded, on.stop_reason, on.grid_steps)
        )
        self.assertEqual(off_world.key_holds, on_world.key_holds)
        self.assertEqual(off_world.forward_yaws, on_world.forward_yaws)
        self.assertEqual((off_world.wx, off_world.wy), (on_world.wx, on_world.wy))
        self.assertFalse(any("走路" in msg for msg, _ in off_entries))
        # The run log shows exactly what it shows with the switch off; the walk model writes to the file only.
        self.assertEqual([m for m, f in off_entries if not f], [m for m, f in on_entries if not f])
        walk = [msg for msg, file_only in on_entries if "走路" in msg or msg.startswith("视角：")]
        self.assertTrue(walk)
        self.assertTrue(all(file_only for msg, file_only in on_entries if msg in walk))
        self.assertTrue(walk[0].startswith("走路标定（实验性）已开启"))
        self.assertTrue(any(msg.startswith("走路起停 #1（") for msg in walk))
        self.assertTrue(any(msg.startswith("走路标定（实验性）本次") for msg in walk))
        self.assertTrue(any(msg.startswith("视角：游戏分辨率 1280×720") for msg in walk))

    def test_a_tracker_that_fails_to_start_leaves_the_patrol_alone(self) -> None:
        with (
            tempfile.TemporaryDirectory() as data_dir,
            patch.dict(os.environ, {"MAAPETIT_DATA_DIR": data_dir}),
            patch.object(ilf.PondWalkTracker, "for_runtime", side_effect=OSError("disk")),
        ):
            world = _line_world()
            entries = _record_log_targets(world)
            result = _run_inland(world, {**self.PARAMS, "walk_model": True})
        self.assertIn(("走路标定（实验性）未能启动，本次照常巡逻：OSError: disk", True), entries)
        self.assertEqual(result.stop_reason, "max_steps_reached")


# -- calibration task -------------------------------------------------------------------------------------------
def _plan(*, bearing: float = 0.0, reach: float = 320.0, dist: float = 5.0, dead_end: bool = False) -> LineContour2DPlan:
    return LineContour2DPlan(
        found=True,
        at_dead_end=dead_end,
        bearing_deg=bearing,
        preview_bearing_deg=bearing,
        seed_xy=(640.0, 280.0),
        target_xy=(640.0, 265.0),
        preview_xy=(640.0, 165.0),
        dist_to_line_px=dist,
        reach_px=reach,
        rear_px=900,
        mask_px=9000,
    )


class _FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += max(0.0, float(dt))


class _SprintGame:
    """The game as the calibration loop meets it: `Shift` enters sprint only while the character moves."""

    def __init__(self, clock: _FakeClock, *, sprint_takes: bool = True, sprinting: bool = False) -> None:
        self.clock = clock
        self.sprint_takes = sprint_takes
        self.walking = False
        self.sprinting = sprinting
        self.taps: list[tuple[bool, bool]] = []  # (wanted sprint, walking) per `Shift` tap

    def tap(self, want: bool) -> None:
        self.taps.append((want, self.walking))
        if not want:
            self.sprinting = False
        elif self.walking and self.sprint_takes:
            self.sprinting = True


class _FakePatrol:
    """`_ContinuousLinePatrol` as the calibration loop drives it: straights of `STRAIGHT_STEPS` steps, standing at
    each corner to turn onto the next; `Shift` tapped to sprint from the third step of a straight."""

    STRAIGHT_STEPS = 10

    def __init__(self, game: _SprintGame) -> None:
        self.game = game
        self.walking = False
        self.straight_ticks = 0
        self.currently_sprinting = False
        self.last_sprint_toggle_at = -999.0
        self.last_sprint_stop_at = -999.0
        self.walk_seconds = 0.0
        self.preferred_side_sign = 0
        self.cam_px_per_deg = None

    def startup(self, *_a: object, **_kw: object) -> tuple[bool, None, None, None]:
        return (True, None, None, None)

    def attach_walk_tracker(self, _tracker: object) -> None:
        pass

    def start_walk(self, _adapter: object) -> None:
        self.walking = self.game.walking = True

    def stop_walk(self, _adapter: object) -> None:
        if not self.walking:
            return
        self.walking = self.game.walking = False
        # It stands still soon after: the game leaves sprint.
        self.game.sprinting = self.currently_sprinting = False

    def close(self, adapter: object) -> None:
        self.stop_walk(adapter)

    def sync_sprint(self, _runtime: object, _adapter: object, _frame: object, now: float, *, want: bool) -> bool:
        self.currently_sprinting = self.game.sprinting
        if self.game.sprinting == want:
            return False
        self.game.tap(want)
        self.last_sprint_toggle_at = now
        if not want:
            self.last_sprint_stop_at = now
        self.currently_sprinting = want
        return True

    def step(self, runtime: object, adapter: object, frame: object, _plan: object, *, now: float, **kw: object) -> tuple[str, float]:
        if self.walking and self.straight_ticks >= self.STRAIGHT_STEPS:
            self.stop_walk(adapter)
            self.straight_ticks = 0
            self.game.clock.advance(0.3)
            return ("pivoted", 0.0)
        self.start_walk(adapter)
        self.straight_ticks += 1
        want = bool(kw["enable_sprint"]) and (self.currently_sprinting or self.straight_ticks >= 3)
        self.sync_sprint(runtime, adapter, frame, now, want=want)
        self.game.clock.advance(0.1)
        return ("moved", 30.0)


class _FakeWalkModel:
    """The walk model as the calibration loop meets it: a straight ends where the character stands (a corner), with
    a steady stretch of each gait walked in for `frames_per_stretch` (per gait) patrol frames in a row, which wants
    extra frames until it has that many. The confidence of a gait is 0.4 a stretch (their speeds agree) unless
    `confidences` gives it, per gait, by how many stretches were taken."""

    def __init__(
        self,
        game: _SprintGame | None = None,
        *,
        frames_per_stretch: int = 3,
        sprint_frames_per_stretch: int = 3,
        confidences: dict[str, tuple[float, ...]] | None = None,
    ) -> None:
        self.game = game
        self.failed = False
        self.need = {"walk": frames_per_stretch, "sprint": sprint_frames_per_stretch}
        self.confidences = confidences or {}
        self.counts = SimpleNamespace(long_holds=0)
        self.stretches = {"walk": 0, "sprint": 0}
        self.sprint_readings: list[bool] = []
        self.observed = 0
        # Per patrol frame: (frames taken right before it for the walk model alone, walking, sprinting, walk
        # stretches so far, whether extra frames were wanted for walking and for sprinting).
        self.frames: list[tuple[int, bool, bool, int, bool, bool]] = []
        # Per frame noted: when its capture returned, how long it took, and whether it was a near frame.
        self.captures: list[tuple[float, float | None, bool]] = []
        self._probes = 0
        self._streak = 0
        self._streak_gait = "walk"
        self._on_straight = False

    def startup_line(self) -> str:
        return "走路标定（实验性）已开启"

    def finish_report(self) -> list[str]:
        return ["走路标定（实验性）本次"]

    def note_capture(self, _frame: object, *, capture_s: float | None = None, probe: bool = False) -> None:
        self.captures.append((self.game.clock() if self.game is not None else 0.0, capture_s, probe))
        self._probes += int(probe)

    def _end_streak(self) -> None:
        if self._streak >= self.need[self._streak_gait]:
            self.stretches[self._streak_gait] += 1
        self._streak = 0

    def observe(self, _frame: object, *, plan: object = None, **_kw: object) -> None:
        self.observed += 1
        game = self.game
        walking = game is not None and game.walking
        sprinting = game is not None and game.sprinting
        wanted = (self.cruise_needs_frames("walk"), self.cruise_needs_frames("sprint"))
        self.frames.append((self._probes, walking, sprinting, self.stretches["walk"], *wanted))
        self._probes = 0
        if not walking:
            self._end_streak()
            if self._on_straight:
                self._on_straight = False
                self.counts.long_holds += 1
            return
        self._on_straight = True
        gait = "sprint" if sprinting else "walk"
        if gait != self._streak_gait:
            self._end_streak()
            self._streak_gait = gait
        self._streak += 1

    def cruise_count(self, gait: str) -> int:
        return self.stretches[gait]

    def gait_confidence(self, gait: str) -> float:
        taken = self.stretches[gait]
        given = self.confidences.get(gait, ())
        return given[taken] if taken < len(given) else min(1.0, 0.4 * taken)

    def cruise_needs_frames(self, gait: str) -> bool:
        return self._on_straight and self._streak_gait == gait and 0 < self._streak < self.need[gait]

    def note_step(self, _status: str) -> None:
        pass

    def note_sprint_state(self, sprinting: bool, *, frame: object = None) -> None:
        del frame
        self.sprint_readings.append(sprinting)


def _calibration_harness(
    game: _SprintGame, model: _FakeWalkModel
) -> tuple[SimpleNamespace, SimpleNamespace, list[tuple[str, bool]], contextlib.ExitStack]:
    clock = game.clock
    logs: list[tuple[str, bool]] = []
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    def _capture() -> np.ndarray:
        clock.advance(0.02)
        return frame

    runtime = SimpleNamespace(
        stopped=False,
        capture=_capture,
        sleep=clock.advance,
        log=lambda text, detail=False, **_kw: logs.append((text, bool(detail))),
        display_profile=None,
        capture_horizontal_scale=1.0,
    )
    adapter = SimpleNamespace(wait=lambda s, restore=False: clock.advance(s), release=lambda: None)
    stack = contextlib.ExitStack()
    stack.enter_context(patch.object(pwc, "ensure_fishing_rod_equipped", return_value=True))
    stack.enter_context(patch.object(pwc, "_resolve_inland_segmenter", return_value=(None, "v3", None)))
    stack.enter_context(patch.object(pwc, "FishingVision", return_value=None))
    stack.enter_context(patch.object(pwc, "_ContinuousLinePatrol", return_value=_FakePatrol(game)))
    stack.enter_context(patch.object(pwc.PondWalkTracker, "for_runtime", return_value=model))
    stack.enter_context(patch.object(pwc, "plan_white_line_contour_2d", return_value=_plan()))
    stack.enter_context(patch.object(pwc, "_shows_sprint", side_effect=lambda _rt, _frame: game.sprinting))
    stack.enter_context(patch.object(pwc, "task_time", SimpleNamespace(monotonic=clock)))
    return runtime, adapter, logs, stack


class PondWalkCalibrationTaskTests(unittest.TestCase):
    def test_actions(self) -> None:
        self.assertEqual(pwc._normalize_action("VIEW"), "view")
        self.assertEqual(pwc._normalize_action("reset"), "reset")
        self.assertEqual(pwc._normalize_action(None), "calibrate")
        self.assertEqual(pwc._normalize_action("other"), "calibrate")

    def test_probe_frames_come_while_a_stretch_wants_them(self) -> None:
        patrol = SimpleNamespace(walking=False)
        wanted: set[str] = {"walk"}
        tracker = SimpleNamespace(cruise_needs_frames=lambda gait: gait in wanted)
        self.assertEqual(pwc._probes_due("walk", patrol, tracker), 0)  # type: ignore[arg-type]
        patrol.walking = True
        self.assertEqual(pwc._probes_due("walk", patrol, tracker), pwc.PROBES_WALK)  # type: ignore[arg-type]
        self.assertEqual(pwc._probes_due("sprint", patrol, tracker), 0)  # type: ignore[arg-type]
        wanted = {"sprint"}
        self.assertEqual(pwc._probes_due("sprint", patrol, tracker), pwc.PROBES_SPRINT)  # type: ignore[arg-type]
        self.assertEqual(pwc._probes_due("walk", patrol, tracker), 0)  # type: ignore[arg-type]

    def test_walks_two_straights_then_sprints_two(self) -> None:
        game = _SprintGame(_FakeClock(), sprinting=True)  # Still sprinting from before the task.
        model = _FakeWalkModel(game)
        runtime, adapter, logs, stack = _calibration_harness(game, model)
        with stack:
            self.assertTrue(pwc.run_pond_walk_calibration(runtime, adapter, {}))  # type: ignore[arg-type]
        n = pwc.STRETCHES_PER_GAIT
        self.assertEqual(model.stretches, {"walk": n, "sprint": n})
        self.assertEqual(model.counts.long_holds, 2 * n)
        # Every `Shift` tap went out while walking: one to leave sprint for the walking part, one to sprint on each
        # straight after (standing at a corner leaves sprint).
        self.assertEqual(game.taps, [(False, True)] + [(True, True)] * n)
        # Probe frames right before the patrol's while a stretch of the gait measured wants them, and only then.
        for probes, walking, _sprinting, walks, walk_wanted, sprint_wanted in model.frames:
            if walks < n:
                expected = pwc.PROBES_WALK if walking and walk_wanted else 0
            else:
                expected = pwc.PROBES_SPRINT if walking and sprint_wanted else 0
            self.assertEqual(probes, expected)
        counts = [probes for probes, *_ in model.frames]
        self.assertIn(pwc.PROBES_WALK, counts)
        self.assertIn(pwc.PROBES_SPRINT, counts)
        self.assertTrue(any(walking and probes == 0 for probes, walking, *_ in model.frames[2:]))
        # The glow of every frame reached the walk model.
        self.assertEqual(len(model.sprint_readings), model.observed)
        detail = [text for text, file_only in logs if file_only]
        self.assertIn(f"步行匀速已测 {n} 段直道（置信度 0.80），开始在直道上奔跑。", detail)
        shown = [text for text, file_only in logs if not file_only]
        self.assertEqual(len(shown), 2)
        self.assertTrue(
            shown[0].startswith(
                f"走路标定开始：沿白线巡逻，先步行走 {n} 段直道（走到拐角或终点为一段，转向或掉头后再走一段），"
                f"再在 {n} 段直道上奔跑，测量匀速"
            )
        )
        self.assertFalse(any("Shift" in text for text in shown))
        self.assertTrue(shown[-1].startswith("走路标定结束"))

    def test_near_frames_are_the_probe_interval_apart_capture_included(self) -> None:
        game = _SprintGame(_FakeClock())
        model = _FakeWalkModel(game)
        runtime, adapter, _logs, stack = _calibration_harness(game, model)
        with stack:
            self.assertTrue(pwc.run_pond_walk_calibration(runtime, adapter, {}))  # type: ignore[arg-type]
        # Every capture said how long it took (0.02 s here).
        for _at, took, _probe in model.captures:
            assert took is not None
            self.assertAlmostEqual(took, 0.02, places=9)
        gaps = [b[0] - a[0] for a, b in zip(model.captures, model.captures[1:]) if a[2]]
        self.assertGreater(len(gaps), 4)
        for gap in gaps:
            self.assertAlmostEqual(gap, pwc.PROBE_INTERVAL_S, places=9)
        # Near frames are only noted: the walk model processes each when the next frame comes.
        self.assertEqual(model.observed, sum(1 for *_, probe in model.captures if not probe))

    def test_sprinting_is_skipped_when_shift_never_takes(self) -> None:
        game = _SprintGame(_FakeClock(), sprint_takes=False)
        model = _FakeWalkModel(game)
        runtime, adapter, logs, stack = _calibration_harness(game, model)
        with stack:
            self.assertTrue(pwc.run_pond_walk_calibration(runtime, adapter, {}))  # type: ignore[arg-type]
        self.assertEqual(game.taps, [(True, True)] * (pwc.MAX_SPRINT_TOGGLES + 1))
        self.assertIn(("多次按 Shift 都没有进入奔跑，跳过奔跑的匀速标定。", False), logs)
        self.assertEqual(model.stretches, {"walk": pwc.STRETCHES_PER_GAIT, "sprint": 0})

    def test_a_gait_whose_stretches_disagree_walks_more_straights(self) -> None:
        n = pwc.STRETCHES_PER_GAIT
        game = _SprintGame(_FakeClock())
        # The first two walking stretches disagree (0.30 < 0.50); a third that agrees with one of them settles it.
        model = _FakeWalkModel(game, confidences={"walk": (0.0, 0.4, 0.3), "sprint": (0.0, 0.4, 0.3, 0.45)})
        runtime, adapter, logs, stack = _calibration_harness(game, model)
        with stack:
            self.assertTrue(pwc.run_pond_walk_calibration(runtime, adapter, {}))  # type: ignore[arg-type]
        self.assertEqual(model.stretches, {"walk": n + 1, "sprint": n + 2})
        self.assertEqual(model.counts.long_holds, 2 * n + 3)
        detail = [text for text, file_only in logs if file_only]
        self.assertIn(f"步行匀速已测 {n + 1} 段直道（置信度 1.00），开始在直道上奔跑。", detail)
        shown = [text for text, file_only in logs if not file_only]
        self.assertEqual(len(shown), 2)
        self.assertIn("（各段速度相差较大时多走几段）", shown[0])

    def test_a_gait_is_given_up_after_straights_without_its_stretches(self) -> None:
        limit, n = pwc.MAX_STRAIGHTS_PER_GAIT, pwc.STRETCHES_PER_GAIT
        game = _SprintGame(_FakeClock())
        model = _FakeWalkModel(game, frames_per_stretch=99)
        runtime, adapter, logs, stack = _calibration_harness(game, model)
        with stack:
            self.assertTrue(pwc.run_pond_walk_calibration(runtime, adapter, {}))  # type: ignore[arg-type]
        self.assertEqual(model.counts.long_holds, limit)
        self.assertIn(
            (
                f"走了 {limit} 段直道仍未测出 {n} 段步行匀速（测了 0 段），走路标定提前结束；{pwc.LOG_FILE_HINT}",
                False,
            ),
            logs,
        )
        self.assertEqual(game.taps, [])
        game = _SprintGame(_FakeClock())
        model = _FakeWalkModel(game, sprint_frames_per_stretch=99)
        runtime, adapter, logs, stack = _calibration_harness(game, model)
        with stack:
            self.assertTrue(pwc.run_pond_walk_calibration(runtime, adapter, {}))  # type: ignore[arg-type]
        self.assertEqual(model.counts.long_holds, n + limit)
        self.assertIn(
            (
                f"走了 {limit} 段直道仍未测出 {n} 段奔跑匀速（测了 0 段；直道太短跑不起来时常见），跳过奔跑的匀速标定。",
                False,
            ),
            logs,
        )

    def test_a_gait_is_given_up_after_straights_whose_speeds_keep_disagreeing(self) -> None:
        limit = pwc.MAX_STRAIGHTS_PER_GAIT
        low = (0.0, 0.4) + (0.3,) * 20
        for gait, then in (("walk", f"走路标定提前结束；{pwc.LOG_FILE_HINT}"), ("sprint", "不再继续测奔跑。")):
            with self.subTest(gait=gait):
                game = _SprintGame(_FakeClock())
                model = _FakeWalkModel(game, confidences={gait: low})
                runtime, adapter, logs, stack = _calibration_harness(game, model)
                with stack:
                    self.assertTrue(pwc.run_pond_walk_calibration(runtime, adapter, {}))  # type: ignore[arg-type]
                before = 0 if gait == "walk" else pwc.STRETCHES_PER_GAIT
                self.assertEqual(model.counts.long_holds, before + limit)
                label = "步行" if gait == "walk" else "奔跑"
                self.assertIn(
                    (
                        f"走了 {limit} 段直道，{label}匀速测了 {model.stretches[gait]} 段，各段速度相差较大"
                        f"（置信度 0.30，不足 0.50），{then}",
                        False,
                    ),
                    logs,
                )
                if gait == "walk":
                    self.assertEqual(game.taps, [])

    def test_the_time_limit_says_how_many_stretches_were_measured(self) -> None:
        game = _SprintGame(_FakeClock())
        model = _FakeWalkModel()  # Never sees a steady stretch, nor a straight.
        runtime, adapter, logs, stack = _calibration_harness(game, model)
        with stack:
            self.assertTrue(pwc.run_pond_walk_calibration(runtime, adapter, {"max_seconds": 1}))  # type: ignore[arg-type]
        self.assertGreaterEqual(game.clock(), pwc.MIN_MAX_SECONDS)
        n = pwc.STRETCHES_PER_GAIT
        self.assertIn(
            (
                f"走路标定达到时长上限：匀速测了步行 0 段（置信度 0.00）、奔跑 0 段（置信度 0.00）；每种步态至少 {n} 段、"
                "置信度达到 0.50 才算标定完。",
                False,
            ),
            logs,
        )

    def test_view_and_reset(self) -> None:
        logs: list[tuple[str, bool]] = []
        runtime = SimpleNamespace(log=lambda text, detail=False, **_kw: logs.append((text, bool(detail))))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"MAAPETIT_DATA_DIR": tmp}):
            self.assertTrue(pwc._view_profiles(runtime))  # type: ignore[arg-type]
            self.assertIn("还没有走路标定档案", logs[-1][0])
            self.assertFalse(logs[-1][1])
            self.assertTrue(pwc._reset_profiles(runtime))  # type: ignore[arg-type]
            self.assertIn("无需重置", logs[-1][0])
            store = PondWalkProfileStore((1280, 720))
            store.save(PondWalkProfile(view=ViewSignature((1280, 720)), params=TRUE_PARAMS))
            (store.path.parent / "pond-1920x1080.json").write_text("{", encoding="utf-8")
            old = PondWalkProfileStore((2560, 1440))
            old.save(PondWalkProfile(view=ViewSignature((2560, 1440)), params=TRUE_PARAMS))
            data = json.loads(old.path.read_text(encoding="utf-8"))
            old.path.write_text(json.dumps({**data, "model": "pond_walk_kinematics_v1"}), encoding="utf-8")
            logs.clear()
            self.assertTrue(pwc._view_profiles(runtime))  # type: ignore[arg-type]
            file_only = [text for text, detail in logs if detail]
            shown = [text for text, detail in logs if not detail]
            self.assertTrue(any(line.startswith("走路标定档案（1280×720）") for line in file_only))
            self.assertTrue(any(line.startswith("视角：游戏分辨率 1280×720") for line in file_only))
            self.assertTrue(any("已损坏" in line for line in file_only))
            self.assertTrue(any("旧版标定" in line and "pond-2560x1440" in line for line in file_only))
            self.assertEqual(
                shown,
                [
                    "已把 1 份走路标定档案写入日志文件，另有 2 份无法读取（其中 1 份是旧版标定，请重新运行走路标定）；"
                    "可在「设置 → 调试 → 导出日志」打包查看。"
                ],
            )
            logs.clear()
            self.assertTrue(pwc._reset_profiles(runtime))  # type: ignore[arg-type]
            self.assertIn("删除 3 个档案", logs[-1][0])
            self.assertFalse(logs[-1][1])
            self.assertEqual(list_profile_paths(), [])

    def test_task_option_pipeline_and_i18n_wiring(self) -> None:
        fishing = json.loads((ROOT / "tasks" / "Fishing.json").read_text(encoding="utf-8"))
        zh = json.loads((ROOT / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8"))
        en = json.loads((ROOT / "resource" / "i18n" / "en_us.json").read_text(encoding="utf-8"))
        pipeline = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8"))
        tasks = {t["name"]: t for t in fishing["task"]}
        options = fishing["option"]

        inland_options = tasks["fishing_inland_lake"]["option"]
        self.assertEqual(
            inland_options.index("InlandLakeFishing_WalkModel"), inland_options.index("InlandLakeFishing_EnableSprint") + 1
        )
        walk_opt = options["InlandLakeFishing_WalkModel"]
        self.assertEqual((walk_opt["type"], walk_opt["default_case"]), ("switch", "No"))
        cases = {c["name"]: c for c in walk_opt["cases"]}
        for name, value in (("Yes", True), ("No", False)):
            param = cases[name]["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]
            self.assertIs(param["walk_model"], value)
        self.assertIs(pipeline["MaaPetit_InlandLakeFishing"]["custom_action_param"]["walk_model"], False)

        task = tasks["pond_walk_calibration"]
        self.assertEqual(task["group"], ["experimental"])
        self.assertFalse(task["default_check"])
        self.assertEqual(task["entry"], "MaaPetit_PondWalkCalibration")
        self.assertEqual(task["option"], ["PondWalkCalibration_Action"])
        node = pipeline["MaaPetit_PondWalkCalibration"]
        self.assertEqual(node["custom_action"], "maapetit.pond_walk_calibration")
        self.assertEqual(node["custom_action_param"]["action"], "calibrate")
        self.assertEqual(node["custom_action_param"]["max_seconds"], pwc.DEFAULT_MAX_SECONDS)
        action_opt = options["PondWalkCalibration_Action"]
        self.assertEqual(action_opt["default_case"], "calibrate")
        names = []
        for case in action_opt["cases"]:
            names.append(case["name"])
            param = case["pipeline_override"]["MaaPetit_PondWalkCalibration"]["custom_action_param"]
            self.assertEqual(param["action"], case["name"])
            self.assertEqual(pwc._normalize_action(case["name"]), case["name"])
        self.assertEqual(names, ["calibrate", "view", "reset"])

        refs = [task["label"], task["description"], walk_opt["label"], walk_opt["description"]]
        refs += [action_opt["label"], action_opt["description"], *(c["label"] for c in action_opt["cases"])]
        for ref in refs:
            self.assertTrue(ref.startswith("$"))
            self.assertIn(ref[1:], zh)
            self.assertIn(ref[1:], en)

        main_src = (ROOT / "src" / "maapetit" / "agent" / "main.py").read_text(encoding="utf-8")
        self.assertIn("import maapetit.agent.action.pond_walk_calibration", main_src)


if __name__ == "__main__":
    unittest.main()

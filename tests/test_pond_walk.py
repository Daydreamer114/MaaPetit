"""Pond walk model, calibration task and patrol integration (issue #768)."""
from __future__ import annotations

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
)
from maapetit.agent.pond_walk.position import GridPositionEstimator, LineReading
from maapetit.agent.pond_walk.profile import (
    ErrorStat,
    PondWalkProfile,
    PondWalkProfileStore,
    ViewSignature,
    clear_all_profiles,
    list_profile_paths,
    profile_path,
)
from maapetit.agent.pond_walk.report import error_lines, profile_report_lines
from maapetit.agent.pond_walk.vision import measure_ground_shift, prepare_frame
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
    """A character walking straight up the screen by `TRUE_PARAMS`, tracked by a `PondWalkTracker`."""

    def __init__(self, tracker_kwargs: dict[str, object] | None = None) -> None:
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
        return KinematicTrace(TRUE_PARAMS, presses, switches, gait0=run["gait0"])  # type: ignore[arg-type]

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

    def capture(self) -> np.ndarray:
        self.clock.advance(0.02)
        frame = _render(0.0, self.y())
        self.tracker.note_capture(frame)
        self.frame_y[round(self.clock(), 6)] = self.y()
        self.clock.advance(0.01)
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

    def test_too_few_runs_do_not_fit(self) -> None:
        rng = random.Random(5)
        result = fit_motion_params([_synthetic_run(rng, TRUE_PARAMS, 0.3)], MotionParams())
        self.assertFalse(result.ok)
        self.assertEqual(result.params, MotionParams())


# -- vision -----------------------------------------------------------------------------------------------------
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


class PondWalkCalibrationTaskTests(unittest.TestCase):
    def test_actions(self) -> None:
        self.assertEqual(pwc._normalize_action("VIEW"), "view")
        self.assertEqual(pwc._normalize_action("reset"), "reset")
        self.assertEqual(pwc._normalize_action(None), "calibrate")
        self.assertEqual(pwc._normalize_action("other"), "calibrate")

    def test_trials_need_a_long_straight_line_ahead(self) -> None:
        self.assertTrue(pwc.trial_fits(_plan(), 150.0))
        self.assertFalse(pwc.trial_fits(_plan(reach=200.0), 150.0))
        self.assertFalse(pwc.trial_fits(_plan(bearing=9.0), 50.0))
        self.assertFalse(pwc.trial_fits(_plan(dist=60.0), 50.0))
        self.assertFalse(pwc.trial_fits(_plan(dead_end=True), 50.0))
        tracker = PondWalkTracker(content_size=(1280, 720))
        queue = pwc._trial_queue()
        self.assertEqual(queue[0].gait, "walk")
        self.assertEqual(queue[-1].gait, "sprint")
        short = pwc.pick_trial(queue, _plan(reach=130.0), tracker)
        assert short is not None
        self.assertEqual((short.gait, short.hold_s), ("walk", 0.05))
        self.assertIsNone(pwc.pick_trial(queue, _plan(reach=60.0), tracker))
        longest = max((t for t in queue if t.gait == "walk"), key=lambda t: t.hold_s)
        self.assertIsNotNone(pwc.pick_trial([longest], _plan(reach=330.0), tracker))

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
            logs.clear()
            self.assertTrue(pwc._view_profiles(runtime))  # type: ignore[arg-type]
            file_only = [text for text, detail in logs if detail]
            shown = [text for text, detail in logs if not detail]
            self.assertTrue(any(line.startswith("走路标定档案（1280×720）") for line in file_only))
            self.assertTrue(any(line.startswith("视角：游戏分辨率 1280×720") for line in file_only))
            self.assertTrue(any("已损坏" in line for line in file_only))
            self.assertEqual(
                shown, ["已把 1 份走路标定档案写入日志文件，另有 1 份无法读取；可在「设置 → 调试 → 导出日志」打包查看。"]
            )
            logs.clear()
            self.assertTrue(pwc._reset_profiles(runtime))  # type: ignore[arg-type]
            self.assertIn("删除 2 个档案", logs[-1][0])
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

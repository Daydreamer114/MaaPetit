from __future__ import annotations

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

from maapetit.agent.action import camera_yaw_calibration as cal
from maapetit.agent.navigation import camera_yaw as cy
from maapetit.agent.navigation import line_contour
from maapetit.agent.tree_chopping_line import current_line_light, set_line_light
from maapetit.agent.tree_chopping_vision import PLAYER_TILE_CENTER_XY

from .test_tree_chopping import _VirtualTileWorld

OX, OY = PLAYER_TILE_CENTER_XY


def _line_mask(ground_deg: float, *, k: float = 0.75, offset: float = 0.0, width: float = 16.0) -> np.ndarray:
    """White-line mask of a straight line at camera-relative ground yaw `ground_deg`, `offset` px right of the feet."""
    a = math.radians(ground_deg)
    u = np.array([math.sin(a), math.cos(a)])
    n = np.array([math.cos(a), -math.sin(a)])
    quad = [-u * 900 + n * (offset - width / 2), u * 900 + n * (offset - width / 2),
            u * 900 + n * (offset + width / 2), -u * 900 + n * (offset + width / 2)]
    pts = np.round(np.array([(OX + q[0], OY - q[1] * k) for q in quad])).astype(np.int32)
    mask = np.zeros((720, 1280), dtype=np.uint8)
    cv2.fillConvexPoly(mask, pts, 255)
    return mask


class _SpinWorld:
    """A camera turning `1 / counts_per_deg` deg per count over a straight white line under the feet."""

    def __init__(self, counts_per_deg: float = 18.25, *, k: float = 0.75, yaw: float = 17.0, noise: float = 0.0,
                 sign: int = 1, line: bool = True) -> None:
        self.counts_per_deg = counts_per_deg
        self.k = k
        self.yaw = yaw
        self.noise = noise
        self.sign = sign
        self.line = line
        self.rng = random.Random(7)
        self.stopped = False
        self.logs: list[str] = []
        self.controller = self
        self.resolution = (2560, 1440)
        self.frame_viewport = None
        self.moves: list[tuple[int, int]] = []

    def log(self, text: str, **_kw) -> None:
        self.logs.append(text)

    def sleep(self, _s: float) -> None:
        pass

    def capture(self) -> np.ndarray:
        mask = _line_mask(-self.yaw + self.rng.gauss(0.0, self.noise), k=self.k) if self.line else np.zeros(
            (720, 1280), np.uint8
        )
        return np.dstack([mask, mask, mask])

    def move(self, _controller, dx: int, dy: int) -> bool:
        self.moves.append((dx, dy))
        self.yaw += self.sign * dx / self.counts_per_deg
        return True


class _KeepLineLight(unittest.TestCase):
    """The calibration sets the white-line light for the hour: put back whatever the next test expects."""

    def setUp(self) -> None:
        light = current_line_light()
        self.addCleanup(set_line_light, light)


def _calibrate(world, tmp: str, **kw) -> cal.CameraYawCalibrationResult:
    store = cy.CameraYawStore((2560, 1440), path=Path(tmp) / "2560x1440.json")
    with (
        patch.object(cal, "current_pointer_settings", return_value=(10, False)),
        patch.object(cal, "game_hour_now", return_value=12.0),
    ):
        return cal.run_camera_yaw_calibration(
            world,
            SimpleNamespace(check=lambda: None),
            line_mask_fn=kw.pop("line_mask_fn", lambda frame: frame[..., 0]),
            camera_move_fn=world.move,
            store=store,
            **kw,
        )


class CameraYawGeometryTests(unittest.TestCase):
    def test_ground_bearing_matches_the_planner(self) -> None:
        rng = random.Random(3)
        for _ in range(200):
            tx, ty = rng.uniform(0, 1280), rng.uniform(0, 720)
            self.assertAlmostEqual(
                cy.ground_bearing_deg(tx - OX, ty - OY),
                line_contour._ground_bearing_deg(tx, ty, (OX, OY)),
                places=9,
            )

    def test_leg_bearing_of_level_rising_and_falling_legs(self) -> None:
        self.assertAlmostEqual(cy.leg_bearing_deg(0.0, 1), 90.0)
        self.assertAlmostEqual(cy.leg_bearing_deg(0.0, -1), -90.0)
        # Rising up the screen toward the side: ahead of it (under 90); falling toward the feet: behind it.
        self.assertLess(cy.leg_bearing_deg(-0.3, 1), 90.0)
        self.assertGreater(cy.leg_bearing_deg(0.3, 1), 90.0)
        self.assertGreater(cy.leg_bearing_deg(0.3, -1), -90.0)
        # Screen slope dy/dx of 0.75 on a level-pitched 45 deg leg reads 45 deg past the side on the ground.
        self.assertAlmostEqual(cy.leg_bearing_deg(-0.75, 1), 45.0)

    def test_screen_and_ground_axes_round_trip(self) -> None:
        for k in (0.75, 0.675):
            for g in np.arange(-90.0, 90.0, 3.7):
                s = cy.ground_axis_to_screen_deg(g, foreshortening=k)
                self.assertAlmostEqual(cy.wrap_axis_deg(cy.screen_axis_to_ground_deg(s, foreshortening=k) - g), 0.0)
        # Squashed vertically, a line looks more level on screen: 10 deg of ground yaw spans more than 10 deg of
        # screen angle near the vertical and less near the level.
        self.assertGreater(cy.ground_axis_to_screen_deg(20.0), 20.0)
        self.assertGreater(cy.ground_axis_to_screen_deg(10.0) - cy.ground_axis_to_screen_deg(0.0), 10.0)
        self.assertLess(90.0 - cy.ground_axis_to_screen_deg(80.0), 10.0)
        self.assertAlmostEqual(cy.reproject_bearing_deg(37.0, 0.75), 37.0)

    def test_profile_converts_counts_and_degrees_both_ways(self) -> None:
        p = cy.CameraYawProfile(counts_per_deg=18.25)
        self.assertEqual(p.counts_for_deg(90.0), 1642)
        self.assertEqual(p.counts_for_deg(-90.0), -1642)
        self.assertAlmostEqual(p.deg_for_counts(p.counts_for_deg(33.0)), 33.0, delta=0.05)
        self.assertEqual(p.counts_for_deg(0.0), 0)


class CameraYawStoreTests(unittest.TestCase):
    def _profile(self, **kw) -> cy.CameraYawProfile:
        base = dict(counts_per_deg=18.25, confidence=0.9, calibrated_counts_per_deg=18.25, pointer=(10, False),
                    checks={"+90": 0.2, "-90": -0.1}, calibrated_at="2026-12-17T10:00:00")
        base.update(kw)
        return cy.CameraYawProfile(**base)

    def test_round_trip_and_why_a_profile_cannot_be_used(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = cy.CameraYawStore((2560, 1440), path=Path(tmp) / "p.json")
            self.assertEqual(store.inspect(), (None, "missing"))
            self.assertTrue(store.save(self._profile()))
            loaded = store.load(pointer=(10, False))
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertAlmostEqual(loaded.counts_per_deg, 18.25)
            self.assertEqual(loaded.resolution, (2560, 1440))
            self.assertEqual(loaded.checks, {"+90": 0.2, "-90": -0.1})
            # Unknown pointer settings now: still used.
            self.assertEqual(store.inspect()[1], "ok")
            self.assertEqual(store.inspect(pointer=(12, False))[1], "pointer_changed")
            self.assertEqual(store.inspect(pointer=(10, True))[1], "pointer_changed")
            store.save(self._profile(confidence=0.3))
            self.assertEqual(store.inspect(pointer=(10, False))[1], "low_confidence")
            self.assertIsNone(store.load(pointer=(10, False)))

    def test_rejects_files_for_another_resolution_pitch_or_version_and_garbage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.json"
            store = cy.CameraYawStore((2560, 1440), path=path)
            good = cy.profile_to_json(self._profile(resolution=(2560, 1440)))
            for change in ({"resolution": [1920, 1080]}, {"pitch": "level"}, {"version": 2},
                           {"counts_per_deg": 0.5}, {"counts_per_deg": True}, {"foreshortening": 1.4}):
                path.write_text(json.dumps({**good, **change}), encoding="utf-8")
                self.assertEqual(store.inspect()[1], "invalid", change)
            path.write_text("{not json", encoding="utf-8")
            self.assertEqual(store.inspect()[1], "invalid")
            path.write_text(json.dumps(good), encoding="utf-8")
            self.assertEqual(store.inspect()[1], "ok")

    def test_clear_removes_every_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"MAAPETIT_DATA_DIR": tmp}):
            for res in ((2560, 1440), (1920, 1080)):
                self.assertTrue(cy.CameraYawStore(res).save(self._profile()))
            removed, failed = cy.clear_camera_yaw_files()
            self.assertEqual((len(removed), failed), (2, []))
            self.assertEqual(cy.clear_camera_yaw_files(), ([], []))
            self.assertEqual(cy.CameraYawStore((2560, 1440)).inspect()[1], "missing")


class CameraYawLearnerTests(unittest.TestCase):
    def _turn(self, learner: cy.CameraYawLearner, counts_per_deg: float, before: float = -40.0,
              dx: int = -500, dist: float = 10.0) -> bool:
        return learner.add(dx, before, before - dx / counts_per_deg, dist, dist)

    def test_only_turns_on_the_line_and_clear_of_the_edges_count(self) -> None:
        learner = cy.CameraYawLearner(cy.CameraYawProfile(counts_per_deg=18.25))
        self.assertTrue(self._turn(learner, 18.25))
        self.assertFalse(self._turn(learner, 18.25, dist=40.0))  # off the line: the look-ahead point moves
        self.assertFalse(learner.add(-500, -88.0, -60.6, 10.0, 10.0))  # near the side edge
        self.assertFalse(self._turn(learner, 18.25, dx=-30))  # too small
        self.assertFalse(learner.add(-100, -10.0, -8.0, 10.0, 10.0))  # turned under 4 deg
        self.assertFalse(learner.add(-500, -40.0, -50.0, 10.0, 10.0))  # the wrong way
        self.assertEqual(learner.count, 1)
        self.assertAlmostEqual(learner.median_ratio or 0.0, 1.0, places=6)

    def test_a_different_camera_is_a_mismatch_and_is_not_merged(self) -> None:
        learner = cy.CameraYawLearner(cy.CameraYawProfile(counts_per_deg=18.25))
        for _ in range(cy.MISMATCH_MIN_SAMPLES - 1):
            self._turn(learner, 22.0)
        self.assertFalse(learner.mismatch)
        self._turn(learner, 22.0)
        self.assertTrue(learner.mismatch)
        self.assertAlmostEqual(learner.session_counts_per_deg or 0.0, 22.0, delta=0.05)
        by = learner.mismatch_by
        assert by is not None
        self.assertEqual(by[0], "原地转向")
        self.assertAlmostEqual(by[1] or 0.0, 22.0, delta=0.05)
        self.assertIsNone(learner.merged())
        # Once found out, the profile stays out for the session even if later turns happen to agree.
        for _ in range(40):
            self._turn(learner, 18.25)
        self.assertTrue(learner.mismatch)
        self.assertIsNone(learner.merged())

    def test_another_reading_of_the_turns_can_find_the_profile_out(self) -> None:
        learner = cy.CameraYawLearner(cy.CameraYawProfile(counts_per_deg=19.6))
        for _ in range(cy.MERGE_MIN_SAMPLES):
            self._turn(learner, 19.6)
        self.assertIsNotNone(learner.merged())
        self.assertIsNone(learner.mismatch_by)
        # Bends turned while walking went 13% further than the counts sent should have: ~17.3 counts a degree.
        learner.mark_mismatch(source="弯道预转向", turn_ratio=1.13)
        self.assertTrue(learner.mismatch)
        by = learner.mismatch_by
        assert by is not None
        self.assertEqual(by[0], "弯道预转向")
        self.assertAlmostEqual(by[1] or 0.0, 19.6 / 1.13, places=6)
        self.assertIsNone(learner.merged())
        # The first verdict stands: neither a later one nor turns in place that disagree replace it.
        learner.mark_mismatch(source="别的读数", turn_ratio=0.8)
        for _ in range(2 * cy.MISMATCH_MIN_SAMPLES):
            self._turn(learner, 25.0)
        self.assertEqual(learner.mismatch_by, by)
        # A ratio that is no reading still drops the profile, just without a counts per degree to tell.
        for bad in (float("nan"), 0.0, -1.0):
            other = cy.CameraYawLearner(cy.CameraYawProfile(counts_per_deg=19.6))
            other.mark_mismatch(source="弯道预转向", turn_ratio=bad)
            self.assertEqual(other.mismatch_by, ("弯道预转向", None))
            self.assertIsNone(other.merged())

    def test_merge_is_robust_capped_and_anchored(self) -> None:
        profile = cy.CameraYawProfile(counts_per_deg=18.25, calibrated_counts_per_deg=18.25)
        learner = cy.CameraYawLearner(profile)
        for _ in range(7):
            self._turn(learner, 18.25 * 1.04)
        self.assertIsNone(learner.merged())  # too few turns
        for _ in range(200):
            self._turn(learner, 18.25 * 1.04)
        # Wild readings do not move it.
        for _ in range(20):
            self._turn(learner, 40.0)
        merged = learner.merged()
        assert merged is not None
        self.assertAlmostEqual(merged.counts_per_deg / 18.25, 1.0 + cy.MERGE_MAX_STEP, places=6)
        self.assertEqual((merged.refined_sessions, merged.refined_samples), (1, 207))
        # Session after session the same way: never more than MERGE_MAX_DRIFT off the calibration.
        for _ in range(10):
            learner = cy.CameraYawLearner(merged)
            for _ in range(200):
                self._turn(learner, 18.25 * 1.06)
            merged = learner.merged() or merged
        self.assertAlmostEqual(merged.counts_per_deg / 18.25, 1.0 + cy.MERGE_MAX_DRIFT, places=6)
        # A small session moves it only part of the way.
        learner = cy.CameraYawLearner(profile)
        for _ in range(8):
            self._turn(learner, 18.25 * 1.004)
        small = learner.merged()
        assert small is not None
        self.assertAlmostEqual(small.counts_per_deg / 18.25 - 1.0, 0.004 * 8 / 48, delta=1e-4)


class LineAxisTests(_KeepLineLight):
    def test_reads_the_line_under_the_feet_at_any_yaw(self) -> None:
        for k in (0.75, 0.675):
            for g in np.arange(-90.0, 90.0, 6.1):
                for offset in (0.0, 18.0, -35.0):
                    axis = cy.measure_line_axis(_line_mask(g, k=k, offset=offset))
                    assert axis is not None, (k, g, offset)
                    expected = cy.ground_axis_to_screen_deg(g, foreshortening=k)
                    self.assertLessEqual(abs(cy.wrap_axis_deg(axis.screen_deg - expected)), 0.4, (k, g, offset))

    def test_ignores_the_outfit_and_other_lines_and_rejects_fragments(self) -> None:
        mask = _line_mask(30.0)
        # A white hat above the head and a parallel line two tiles to the side.
        cv2.rectangle(mask, (OX - 60, OY - 170), (OX + 60, OY - 110), 255, cv2.FILLED)
        mask = np.maximum(mask, _line_mask(30.0, offset=200.0))
        axis = cy.measure_line_axis(mask)
        assert axis is not None
        self.assertLessEqual(abs(cy.wrap_axis_deg(axis.screen_deg - cy.ground_axis_to_screen_deg(30.0))), 0.4)
        self.assertLessEqual(abs(axis.offset_px), 3.0)
        self.assertIsNone(cy.measure_line_axis(np.zeros((720, 1280), np.uint8)))
        stub = np.zeros((720, 1280), np.uint8)
        cv2.rectangle(stub, (OX + 70, OY - 5), (OX + 95, OY + 5), 255, cv2.FILLED)
        self.assertIsNone(cy.measure_line_axis(stub))
        # Looking for it where it is not: nothing.
        self.assertIsNone(cy.measure_line_axis(_line_mask(30.0), expect_screen_deg=-60.0))

    def test_reads_the_game_colored_line_through_the_color_detector(self) -> None:
        from maapetit.agent.tree_chopping_line import LineLight, detect_route_line

        set_line_light(LineLight())

        cells = {(0, y): "path" for y in range(-7, 8)}
        for yaw in (0.0, 23.0, 61.0, 90.0, 137.0):
            world = _VirtualTileWorld(cells, start_xy=(0.0, 0.0), enable_camera_yaw=True, camera_yaw_deg=yaw,
                                      route_style="line")
            axis = cy.measure_line_axis(detect_route_line(world.capture()))
            assert axis is not None, yaw
            # The road runs along world y: `yaw` deg off straight ahead, turned against the camera.
            expected = cy.ground_axis_to_screen_deg(-yaw)
            self.assertLessEqual(abs(cy.wrap_axis_deg(axis.screen_deg - expected)), 1.0, yaw)


class CameraYawFitTests(unittest.TestCase):
    def _readings(self, c: float, k: float, counts: list[int], noise: float, seed: int = 1) -> list[cy.YawObservation]:
        rng = random.Random(seed)
        out, total = [], 0
        for dx in [0, *counts]:
            total += dx
            g = 12.0 - total / c
            out.append(cy.YawObservation(total, cy.ground_axis_to_screen_deg(g, foreshortening=k) + rng.gauss(0, noise)))
        return out

    def test_recovers_counts_per_degree_and_foreshortening(self) -> None:
        for c, k in ((18.25, 0.75), (8.0, 0.7), (42.0, 0.8)):
            obs = self._readings(c, k, [60] + [int(round(30 * c))] * 12, noise=0.15)
            fit = cy.fit_camera_yaw(obs, counts_per_deg_guess=c * 1.07)
            assert fit is not None
            self.assertAlmostEqual(fit.counts_per_deg / c, 1.0, delta=0.003)
            self.assertAlmostEqual(fit.foreshortening, k, delta=0.01)
            self.assertLess(fit.rel_err, 0.002)

    def test_drops_a_misread_and_needs_enough_readings(self) -> None:
        obs = self._readings(18.25, 0.75, [548] * 12, noise=0.1)
        obs[5] = cy.YawObservation(obs[5].counts, obs[5].screen_deg + 9.0)
        fit = cy.fit_camera_yaw(obs, counts_per_deg_guess=18.0)
        assert fit is not None
        self.assertTrue(math.isnan(fit.residuals[5]))
        self.assertEqual(fit.used, len(obs) - 1)
        self.assertAlmostEqual(fit.counts_per_deg, 18.25, delta=0.05)
        self.assertIsNone(cy.fit_camera_yaw(obs[:3], counts_per_deg_guess=18.0))

    def test_confidence_falls_with_the_error(self) -> None:
        self.assertAlmostEqual(cy.calibration_confidence(0.0, [0.0]), 1.0)
        self.assertAlmostEqual(cy.calibration_confidence(0.001, [0.3 / 90]), 1.0 - (0.3 / 90) / 0.03)
        self.assertEqual(cy.calibration_confidence(0.0, [-4.0 / 90]), 0.0)


class CameraYawCalibrationTaskTests(_KeepLineLight):
    def test_calibrates_cameras_of_any_sensitivity_and_turns_back(self) -> None:
        for c, k, noise in ((18.25, 0.75, 0.1), (8.0, 0.75, 0.1), (42.0, 0.75, 0.1), (18.25, 0.675, 0.1), (2.0, 0.75, 0.0)):
            with self.subTest(c=c, k=k), tempfile.TemporaryDirectory() as tmp:
                world = _SpinWorld(c, k=k, noise=noise)
                res = _calibrate(world, tmp)
                self.assertTrue(res.ok, world.logs[-1])
                p = res.profile
                assert p is not None
                self.assertAlmostEqual(p.counts_per_deg / c, 1.0, delta=0.005)
                self.assertAlmostEqual(p.foreshortening, k, delta=0.01)
                self.assertGreaterEqual(p.confidence, 0.8)
                self.assertEqual(set(p.checks), {"+90", "-90", "+180", "-180", "+360", "-360"})
                self.assertTrue(all(abs(v) <= 1.0 for v in p.checks.values()), p.checks)
                # Back where it started, and never a move larger than the patrol's measured turns use.
                self.assertLessEqual(abs(cy.wrap_deg(world.yaw - 17.0)), 0.6)
                self.assertTrue(all(abs(dx) <= cal.CALIB_PIECE_DX for dx, dy in world.moves if dy == 0))
                saved = cy.CameraYawStore((2560, 1440), path=Path(tmp) / "2560x1440.json").load(pointer=(10, False))
                assert saved is not None
                self.assertEqual(saved.resolution, (2560, 1440))
                self.assertEqual(saved.pointer, (10, False))
                self.assertIn("镜头旋转标定完成", world.logs[-1])

    def test_recalibrating_reports_the_previous_value(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(_calibrate(_SpinWorld(18.25), tmp).ok)
            world = _SpinWorld(20.0)
            self.assertTrue(_calibrate(world, tmp).ok)
            self.assertTrue(any("当前已有镜头旋转标定" in line for line in world.logs))
            self.assertIn("上次为每度 18.2", world.logs[-1])

    def test_fails_clearly_without_a_line_without_turning_or_turning_backwards(self) -> None:
        cases = (
            (_SpinWorld(line=False), "no_line", "未在角色脚下找到笔直的白线"),
            (_SpinWorld(1e6), "no_turn", "镜头几乎没有转动"),
            (_SpinWorld(18.25, sign=-1), "inverted", "镜头水平反转"),
            # Pitched well below the top-down view: the ground reads far more foreshortened.
            (_SpinWorld(18.25, k=0.5), "pitch", "最大俯视"),
        )
        for world, reason, text in cases:
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                res = _calibrate(world, tmp)
                self.assertEqual((res.ok, res.reason), (False, reason))
                self.assertTrue(any(text in line for line in world.logs), world.logs)
                self.assertFalse((Path(tmp) / "2560x1440.json").exists())

    def test_a_lost_line_midway_turns_back_and_saves_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            world = _SpinWorld(18.25)
            captures = {"n": 0}
            real_capture = world.capture

            def _capture() -> np.ndarray:
                captures["n"] += 1
                return real_capture() if captures["n"] < 20 else np.zeros((720, 1280, 3), np.uint8)

            world.capture = _capture
            res = _calibrate(world, tmp)
            self.assertEqual((res.ok, res.reason), (False, "lost_line"))
            self.assertLessEqual(abs(cy.wrap_deg(world.yaw - 17.0)), 3.0)
            self.assertFalse((Path(tmp) / "2560x1440.json").exists())

    def test_stops_at_once_when_the_task_is_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            world = _SpinWorld(18.25)
            real_move = world.move

            def _move(ctrl, dx: int, dy: int) -> bool:
                if len(world.moves) >= 15:
                    world.stopped = True
                return real_move(ctrl, dx, dy)

            world.move = _move
            res = _calibrate(world, tmp)
            self.assertEqual((res.ok, res.reason), (False, "stopped"))
            self.assertFalse((Path(tmp) / "2560x1440.json").exists())

    def test_closed_loop_on_the_game_colored_line(self) -> None:
        from maapetit.agent.tree_chopping_line import detect_route_line

        world = _VirtualTileWorld({(0, y): "path" for y in range(-7, 8)}, start_xy=(0.0, 0.0), enable_camera_yaw=True,
                                  camera_yaw_deg=8.0, route_style="line")
        world.resolution = (1280, 720)

        def _move(_ctrl, dx: int, dy: int) -> bool:
            world.camera_moves.append((dx, dy))
            world.camera_yaw_deg += dx / 17.2
            return True

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cal, "current_pointer_settings", return_value=None),
            patch.object(cal, "game_hour_now", return_value=12.0),
        ):
            res = cal.run_camera_yaw_calibration(
                world, world, line_mask_fn=detect_route_line, camera_move_fn=_move,
                store=cy.CameraYawStore((1280, 720), path=Path(tmp) / "p.json"),
            )
        self.assertTrue(res.ok, world.logs[-3:])
        assert res.profile is not None
        self.assertAlmostEqual(res.profile.counts_per_deg, 17.2, delta=0.1)
        self.assertAlmostEqual(res.profile.foreshortening, 0.75, delta=0.015)
        self.assertLessEqual(abs(cy.wrap_deg(world.camera_yaw_deg - 8.0)), 1.0)


if __name__ == "__main__":
    unittest.main()

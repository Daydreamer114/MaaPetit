"""Pond patrol look-ahead experiments (issue #770): early braking, corner pre-turns and sprint hold."""
from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from collections.abc import Callable
from unittest.mock import patch

import numpy as np

from maapetit.agent.action import inland_lake_fishing as ilf
from maapetit.agent.coastal_vision import PLAYER_SCREEN_CENTER, FishShadow
from maapetit.agent.inland_fishing_vision import is_ready_to_cast_inland
from maapetit.agent.navigation.camera_yaw import GROUND_FORESHORTENING, CameraYawProfile
from maapetit.agent.navigation.line_contour import LineContour2DPlan, white_line_corner_ahead_px
from maapetit.agent.pond_anticipation import (
    BRAKE_OUTCOME_TICKS,
    BRAKE_TAP_MIN_HOLD_S,
    LATENCY_PRIOR_S,
    MAX_FRAME_AGE_S,
    OUTLIER_RESTART_STREAK,
    PRETURN_CUT_PX,
    PRETURN_FAIL_LIMIT,
    PRETURN_RATIO_45,
    PRETURN_RATIO_90,
    PRETURN_YAW_MIN_SAMPLES,
    RETRACE_FALLBACK_S,
    RETRACE_MARGIN,
    RETRACE_MAX_S,
    RETRACE_PULSE_S,
    MIN_SAMPLES,
    SPRINT_CORNER_LEAD_DOWN_S,
    SPRINT_CORNER_LEAD_UP_S,
    SPRINT_DEFER_FALLBACK_PX,
    SPRINT_DEFER_MARGIN_PX,
    SPRINT_MARGIN_DOWN_PX,
    SPRINT_MARGIN_PRIOR_PX,
    SPRINT_MARGIN_UP_PX,
    SPRINT_SLOWDOWN_TICKS,
    TICK_PRIOR_S,
    AnticipationOptions,
    AnticipationStore,
    BendAhead,
    PatrolAnticipation,
    PreturnCheck,
    PreturnPlan,
    PreturnTrace,
    RobustSeries,
    bend_kind,
    brake_due,
    fish_band_advance,
    leg_alignment,
    plan_preturn,
    preturn_ratio,
    read_bend,
)
from maapetit.agent.tree_chopping_vision import PLAYER_TILE_CENTER_XY

from .test_inland_lake_fishing import _corner_plan, _CornerWalk

ROOT = Path(__file__).resolve().parents[1]
OX, OY = PLAYER_TILE_CENTER_XY
ALL_ON = AnticipationOptions(early_brake=True, corner_preturn=True, sprint_hold=True)
SPRINT_CORNERS = AnticipationOptions(corner_preturn=True, sprint_corners=True)


def _fish(cx: float, cy: float) -> FishShadow:
    return FishShadow(
        cx=float(cx),
        cy=float(cy),
        area_px=300,
        peak_contrast=1.0,
        box=(int(cx) - 10, int(cy) - 10, 20, 20),
        dist_to_player=math.hypot(float(cx) - PLAYER_SCREEN_CENTER[0], float(cy) - PLAYER_SCREEN_CENTER[1]),
    )


def _leg_plan(near: tuple[float, float], far: tuple[float, float], *, found: bool = True) -> LineContour2DPlan:
    def _bearing(xy: tuple[float, float]) -> float:
        return math.degrees(math.atan2(xy[0] - OX, (OY - xy[1]) / GROUND_FORESHORTENING))

    return LineContour2DPlan(
        found=found,
        at_dead_end=False,
        bearing_deg=_bearing(near),
        preview_bearing_deg=_bearing(far),
        seed_xy=(float(OX), float(OY) - 24.0),
        target_xy=near,
        preview_xy=far,
        dist_to_line_px=8.0,
        reach_px=500.0,
        rear_px=1200,
        mask_px=12000,
    )


def _straight_leg(offset: float, heading_deg: float) -> LineContour2DPlan:
    """A straight leg ahead passing `offset` px right of the feet, running `heading_deg` right of straight up."""
    h = math.radians(heading_deg)

    def _at(rise: float) -> tuple[float, float]:
        along = rise / (GROUND_FORESHORTENING * math.cos(h))
        return (float(OX) + offset + along * math.sin(h), float(OY) - rise)

    return _leg_plan(_at(209.0), _at(309.0))


def _bend_plan(ahead: float, *, slope: float, side: int) -> LineContour2DPlan:
    """Both look-ahead points on a next leg at `slope` (screen dy/dx) toward `side`, a bend `ahead` px up."""
    vy = float(OY) - float(ahead)
    near = (float(OX) + side * 100.0, vy + side * 100.0 * slope)
    far = (float(OX) + side * 200.0, vy + side * 200.0 * slope)
    return _leg_plan(near, far)


class _FakeWalk:
    """The walk model's side of the look-ahead: steady speed, a fixed slide, releases and their outcomes."""

    def __init__(self, *, speed: float = 300.0, stop: float = 12.0, ready: bool = True, sprint_ready: bool = True):
        self.speed = float(speed)
        self.stop = float(stop)
        self.ready = ready
        self.sprint_ready = sprint_ready
        self.captured_at: float | None = 9.85
        self.reason: str | None = None
        self.profile_loaded = True
        self.profile_note = ""
        self.releases: list[tuple[str, float, float | None]] = []
        self.outcomes: dict[str, tuple[float, float]] = {}

    @property
    def model_ready(self) -> bool:
        return self.ready

    @property
    def unavailable_reason(self) -> str | None:
        return self.reason

    @property
    def last_frame_captured_at(self) -> float | None:
        return self.captured_at

    def gait_ready(self, gait: str) -> bool:
        return self.ready if gait == "walk" else self.sprint_ready

    def speed_px_s(self) -> float:
        return self.speed

    def stop_distance_px(self) -> float:
        return self.stop

    def hold_distance_px(self, gait: str, hold_s: float, *, from_rest: bool = True, include_glide: bool = True) -> float:
        del gait, from_rest
        return self.speed * float(hold_s) + (self.stop if include_glide else 0.0)

    def note_release(self, *, tag: str, predicted_stop_px: float, frame_captured_at: float | None = None) -> None:
        self.releases.append((tag, round(float(predicted_stop_px), 6), frame_captured_at))

    def release_outcome(self, tag: str) -> tuple[float, float] | None:
        return self.outcomes.pop(tag, None)


class _FakeYaw:
    px_per_deg = 18.25

    def counts_for_deg(self, deg: float) -> int:
        return int(round(self.px_per_deg * float(deg)))


def _look(
    options: AnticipationOptions = ALL_ON,
    *,
    walk: _FakeWalk | None = None,
    yaw: _FakeYaw | None = None,
    store: AnticipationStore | None = None,
    now: float = 10.0,
    on_yaw_mismatch: Callable[[float], None] | None = None,
) -> tuple[PatrolAnticipation, list[float]]:
    clock = [now]
    look = PatrolAnticipation(
        options,
        backend="cpu",
        walk_model=lambda: walk,
        yaw_model=lambda: yaw,
        on_yaw_mismatch=on_yaw_mismatch,
        store=store,
        clock=lambda: clock[0],
    )
    return look, clock


def _take_square_corners(look: PatrolAnticipation, *, scale: float, times: int, side: int = -1) -> list[float]:
    """Pre-turn `times` square corners, the camera turning `scale` times what the profile says; the fixes used."""
    look.begin_tick(fresh=True)
    prediction = look.predict_stop("walk")
    assert prediction is not None
    bend = BendAhead(ahead_px=150.0, turn_deg=90.0, side=side, kind="90")
    fixes: list[float] = []
    for _ in range(times):
        planned = look.plan_preturn(bend, prediction)
        assert planned is not None
        turns, lead, fix = planned
        fixes.append(fix)
        look.start_preturn(bend, turns, prediction, lead, fix)
        left = bend.turn_deg - scale * (turns.first_deg + turns.second_deg)
        look.observe_after_preturn(_straight_leg(0.0, left * side))
    return fixes


def _log_keys(walk: _CornerWalk) -> list[tuple[str, object]]:
    """Tell `walk`'s movement and sprint keys apart, and log key presses, releases and camera moves in order."""
    events: list[tuple[str, object]] = []
    keys = {
        name: SimpleNamespace(kind="key", code=code)
        for name, code in (("forward", 0x57), ("backward", 0x53), ("sprint", 0xA0))
    }
    names = {b.code: name for name, b in keys.items()}
    down, up = walk.adapter._down, walk.adapter.release_key

    def _down(binding: SimpleNamespace) -> None:
        events.append(("down", names[binding.code]))
        if binding.code != 0xA0:
            down(binding)

    def _up(code: int) -> None:
        events.append(("up", names[code]))
        if code != 0xA0:
            up(code)

    def _cam(_c: object, dx: int, _dy: int = 0) -> None:
        walk.cam.append(int(dx))
        events.append(("cam", int(dx)))

    walk.adapter.bindings = SimpleNamespace(get=lambda name: keys[name])
    walk.adapter._down, walk.adapter.release_key = _down, _up
    walk.patrol._cam = _cam
    return events


class _LookWalk(_CornerWalk):
    """`_CornerWalk` with the look-ahead switched on: the walk model knows the walk's speed and slide.

    Frames are acted on `lag_px` of walking after they are taken (0.15 s at the default 300 px/s), which is what
    the walk model measures as their age. `brake_target` is passed on to the patrol as a fish ahead.
    """

    def __init__(
        self,
        ahead: float,
        *,
        options: AnticipationOptions,
        ready: bool = True,
        yaw: bool = True,
        walking: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(ahead, **kwargs)
        self.model = _FakeWalk(speed=self.px_per_s, stop=self.glide_px, ready=ready, sprint_ready=ready)
        self.yaw = _FakeYaw() if yaw else None
        self.now = 0.0
        self.look = PatrolAnticipation(
            options, walk_model=lambda: self.model, yaw_model=lambda: self.yaw, clock=lambda: self.now
        )
        self.patrol.anticipation = self.look
        self.brake_target: float | None = None
        self.releases = 0
        release = self.adapter.release_key

        def _release(code: int) -> None:
            if self.held:
                self.releases += 1
            release(code)

        self.adapter.release_key = _release
        if walking:
            self.patrol.walking = True
            self.held = True
            self.moved_held = True

    def step(self) -> str:
        self.model.captured_at = self.t
        self.now = self.t + self.lag_px / self.px_per_s
        self.look.begin_tick(fresh=True)
        plan = _corner_plan(self.ahead)
        held = self.held
        if held:
            self.ahead -= self.lag_px
            self.moved_held = True
        self._walked_s = 0.0
        sent = len(self.cam)
        status, _ = self.patrol.step(
            self.runtime,
            self.adapter,
            np.zeros((720, 1280, 3), dtype=np.uint8),
            plan,
            now=self.t,
            align_camera=True,
            loop_at_end=True,
            has_fish_candidate=False,
            enable_sprint=False,
            brake_target_px=self.brake_target,
        )
        self.t += 0.33
        self.steps.append((held, white_line_corner_ahead_px(plan), self._walked_s, len(self.cam) - sent, status))
        return status


def _patrol_step(walk: _LookWalk, plan: LineContour2DPlan, events: list[tuple[str, object]]) -> tuple[str, list[tuple[str, object]]]:
    """One sprint-enabled patrol step on `plan` with a fresh frame, stamped 0.15 s before it is acted on; the step's
    status and the keys it pressed and let go (steering moves the camera on the move as usual)."""
    walk.model.captured_at, walk.now = walk.t, walk.t + 0.15
    walk.look.begin_tick(fresh=True)
    sent = len(events)
    status, _ = walk.patrol.step(
        walk.runtime,
        walk.adapter,
        np.zeros((720, 1280, 3), dtype=np.uint8),
        plan,
        now=walk.t,
        align_camera=True,
        loop_at_end=True,
        has_fish_candidate=False,
        enable_sprint=True,
    )
    walk.t += 0.33
    return status, [e for e in events[sent:] if e[0] != "cam"]


class PondAnticipationGeometryTests(unittest.TestCase):
    def test_fish_band_is_where_walking_on_brings_the_fish_into_cast_range(self) -> None:
        for cx, cy in ((640.0, 120.0), (900.0, 150.0), (420.0, 200.0), (1000.0, 380.0), (700.0, 300.0)):
            with self.subTest(fish=(cx, cy)):
                band = fish_band_advance(_fish(cx, cy))
                assert band is not None
                start, end = band

                def ready(d: float, cx: float = cx, cy: float = cy) -> bool:
                    return is_ready_to_cast_inland(_fish(cx, cy + d))

                self.assertTrue(ready(start + 0.5))
                self.assertTrue(ready((start + end) / 2.0))
                self.assertTrue(ready(end - 0.5))
                self.assertFalse(ready(end + 0.5))
                if start > 0.0:
                    self.assertFalse(ready(start - 0.5))
        # Too far to the side ever to come into range, and already gone past it.
        self.assertIsNone(fish_band_advance(_fish(640.0 + 530.0, 300.0)))
        self.assertIsNone(fish_band_advance(_fish(640.0, 950.0)))

    def test_brake_when_holding_on_would_overshoot_more_than_letting_go_falls_short(self) -> None:
        self.assertTrue(brake_due(100.0, 60.0, 90.0))
        self.assertFalse(brake_due(120.0, 60.0, 90.0))
        self.assertTrue(brake_due(50.0, 60.0, 0.0))

    def test_bend_kinds_and_pre_turn_shares(self) -> None:
        self.assertEqual(bend_kind(88.0), "90")
        self.assertEqual(bend_kind(-47.0), "45")
        self.assertEqual(bend_kind(65.0), "oblique")
        self.assertAlmostEqual(preturn_ratio(90.0), PRETURN_RATIO_90)
        self.assertAlmostEqual(preturn_ratio(45.0), PRETURN_RATIO_45)
        self.assertAlmostEqual(preturn_ratio(90.0, ratio_90=0.6, ratio_45=0.4), 0.6)
        self.assertAlmostEqual(preturn_ratio(10.0, ratio_90=0.6, ratio_45=0.4), 0.25)

    def test_pre_turn_ends_on_the_next_leg_facing_along_it(self) -> None:
        speed = 300.0
        v_ground = speed / GROUND_FORESHORTENING
        for turn in (90.0, 45.0, 60.0, 110.0):
            for side in (1, -1):
                for ahead in (150.0, 60.0, 10.0, 0.0, -10.0):
                    with self.subTest(turn=turn, side=side, ahead=ahead):
                        plan = plan_preturn(ahead_px=ahead, turn_deg=turn, ratio=preturn_ratio(turn), speed_px_s=speed)
                        assert plan is not None
                        self.assertGreaterEqual(plan.wait_s, 0.0)
                        self.assertGreaterEqual(plan.second_deg, -1e-9)
                        self.assertAlmostEqual(plan.first_deg + plan.second_deg, turn)
                        # Walk it on the ground: from `ahead` short of the bend at the origin, heading up (+y).
                        x, y = 0.0, -max(0.0, ahead) / GROUND_FORESHORTENING
                        y += v_ground * plan.wait_s
                        heading = math.radians(side * plan.first_deg)
                        x += v_ground * plan.cut_s * math.sin(heading)
                        y += v_ground * plan.cut_s * math.cos(heading)
                        leg = (side * math.sin(math.radians(turn)), math.cos(math.radians(turn)))
                        self.assertAlmostEqual(x * leg[1] - y * leg[0], 0.0, places=6)  # On the next leg,
                        self.assertGreater(x * leg[0] + y * leg[1], 0.0)  # past the bend,
                        exit_px = PRETURN_CUT_PX / math.sin(math.radians(turn - preturn_ratio(turn) * turn))
                        self.assertAlmostEqual(math.hypot(x, y), exit_px, places=6)  # where the cut meets it.
                        if not plan.late:
                            # The cut passes `PRETURN_CUT_PX` inside the bend.
                            px, py = 0.0, -max(0.0, ahead) / GROUND_FORESHORTENING + v_ground * plan.wait_s
                            inside = abs(px * y - py * x) / math.hypot(x - px, y - py)
                            self.assertAlmostEqual(inside, PRETURN_CUT_PX, places=6)
        self.assertIsNone(plan_preturn(ahead_px=-40.0, turn_deg=90.0, ratio=0.5, speed_px_s=speed))
        self.assertIsNone(plan_preturn(ahead_px=100.0, turn_deg=90.0, ratio=0.5, speed_px_s=0.0))
        far = plan_preturn(ahead_px=150.0, turn_deg=90.0, ratio=0.5, speed_px_s=speed)
        assert far is not None
        self.assertFalse(far.late)
        self.assertAlmostEqual(far.first_deg, 45.0)
        self.assertAlmostEqual(far.second_deg, 45.0)
        near = plan_preturn(ahead_px=0.0, turn_deg=90.0, ratio=0.5, speed_px_s=speed)
        assert near is not None
        self.assertTrue(near.late)
        self.assertEqual(near.wait_s, 0.0)
        self.assertAlmostEqual(near.first_deg, 90.0)

    def test_bend_read_from_both_look_ahead_points_on_the_next_leg(self) -> None:
        square = read_bend(_corner_plan(120.0))
        assert square is not None
        self.assertEqual((square.side, square.kind), (-1, "90"))
        self.assertAlmostEqual(square.turn_deg, 90.0)
        self.assertAlmostEqual(square.ahead_px, 120.0)
        bend45 = read_bend(_bend_plan(140.0, slope=-0.75, side=1))
        assert bend45 is not None
        self.assertEqual((bend45.side, bend45.kind), (1, "45"))
        self.assertAlmostEqual(bend45.turn_deg, 45.0)
        self.assertAlmostEqual(bend45.ahead_px, 140.0)
        # Still on the leg walked, or a bend too gentle to tell from a wobble.
        self.assertIsNone(read_bend(_corner_plan(400.0)))
        self.assertIsNone(read_bend(_bend_plan(140.0, slope=-2.0, side=1)))

    def test_leg_alignment_gives_heading_and_side_offset(self) -> None:
        straight = leg_alignment(_leg_plan((OX + 20.0, OY - 209.0), (OX + 20.0, OY - 309.0)))
        assert straight is not None
        self.assertAlmostEqual(straight[0], 0.0)
        self.assertAlmostEqual(straight[1], 20.0)
        tilted = leg_alignment(_leg_plan((float(OX), OY - 200.0), (OX + 60.0, OY - 300.0)))
        assert tilted is not None
        self.assertAlmostEqual(tilted[0], math.degrees(math.atan2(60.0, 100.0 / GROUND_FORESHORTENING)))
        self.assertAlmostEqual(tilted[1], -120.0)
        self.assertIsNone(leg_alignment(_corner_plan(120.0)))  # Still bending.


class PondAnticipationLearningTests(unittest.TestCase):
    def test_robust_series_sets_outliers_aside_until_they_keep_coming(self) -> None:
        series = RobustSeries(floor=0.04)
        for value in (0.10, 0.11, 0.09, 0.10, 0.12):
            self.assertTrue(series.add(value))
        self.assertFalse(series.add(0.60))
        self.assertAlmostEqual(series.estimate() or 0.0, 0.10)
        for _ in range(OUTLIER_RESTART_STREAK - 2):
            self.assertFalse(series.add(0.60))
        self.assertTrue(series.add(0.60))
        self.assertEqual(series.values, [0.60])
        self.assertIsNone(series.estimate())

    def test_store_round_trip_and_unreadable_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "pond-1280x720.json"
            store = AnticipationStore((1280, 720), path=path)
            self.assertEqual(store.load(), ({}, {}))
            self.assertFalse(store.unreadable)
            self.assertTrue(store.save({"latency/cpu/walk": [0.1, 0.12], "empty": []}, {"sprint_margin_px": 55.0}))
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["content_size"], [1280, 720])
            series, scalars = AnticipationStore((1280, 720), path=path).load()
            self.assertEqual(series, {"latency/cpu/walk": [0.1, 0.12]})
            self.assertEqual(scalars, {"sprint_margin_px": 55.0})
            other = AnticipationStore((1920, 1080), path=path)
            self.assertEqual(other.load(), ({}, {}))
            self.assertTrue(other.unreadable)
            path.write_text("{", encoding="utf-8")
            broken = AnticipationStore((1280, 720), path=path)
            self.assertEqual(broken.load(), ({}, {}))
            self.assertTrue(broken.unreadable)
        with tempfile.TemporaryDirectory() as data_dir, patch.dict(os.environ, {"MAAPETIT_DATA_DIR": data_dir}):
            default = AnticipationStore((1280, 720))
            self.assertEqual(default.path, Path(data_dir) / "config" / "pond_anticipation" / "pond-1280x720.json")

    def test_options_need_the_master_switch_and_read_angles(self) -> None:
        self.assertFalse(AnticipationOptions.from_params({}).enabled)
        self.assertFalse(
            AnticipationOptions.from_params({"early_brake": True, "corner_preturn": True, "sprint_hold": True}).enabled
        )
        self.assertFalse(AnticipationOptions.from_params({"patrol_experiments": "true", "early_brake": True}).enabled)
        self.assertFalse(AnticipationOptions.from_params({"patrol_experiments": True}).enabled)
        only_brake = AnticipationOptions.from_params({"patrol_experiments": True, "early_brake": True})
        self.assertEqual((only_brake.early_brake, only_brake.corner_preturn, only_brake.sprint_hold), (True, False, False))
        angles = AnticipationOptions.from_params(
            {"patrol_experiments": True, "corner_preturn": True, "corner_preturn_deg_90": 54, "corner_preturn_deg_45": "18"}
        )
        self.assertAlmostEqual(angles.preturn_ratio_90, 0.6)
        self.assertAlmostEqual(angles.preturn_ratio_45, 0.4)
        bad = AnticipationOptions.from_params(
            {"patrol_experiments": True, "corner_preturn_deg_90": 80, "corner_preturn_deg_45": "x"}
        )
        self.assertEqual((bad.preturn_ratio_90, bad.preturn_ratio_45), (PRETURN_RATIO_90, PRETURN_RATIO_45))
        # Sprint cornering is a way of taking bends with the pre-turn: walking through them unless asked for.
        self.assertFalse(angles.sprint_corners)
        for params, sprint_corners in (
            ({"corner_preturn": True, "corner_style": "sprint"}, True),
            ({"corner_preturn": True, "corner_style": "walk"}, False),
            ({"corner_style": "sprint"}, False),
        ):
            parsed = AnticipationOptions.from_params({"patrol_experiments": True, **params})
            self.assertIs(parsed.sprint_corners, sprint_corners)
        self.assertFalse(AnticipationOptions.from_params({"corner_preturn": True, "corner_style": "sprint"}).enabled)

    def test_stop_prediction_needs_a_fresh_frame_and_a_ready_walk_model(self) -> None:
        walk = _FakeWalk(speed=300.0, stop=12.0)
        look, clock = _look(walk=walk)
        self.assertIsNone(look.predict_stop("walk"))  # No frame stamped yet.
        look.begin_tick(fresh=True)
        prediction = look.predict_stop("walk")
        assert prediction is not None
        self.assertAlmostEqual(prediction.frame_age_s, 0.15)
        self.assertAlmostEqual(prediction.stop_px, 300.0 * (0.15 + LATENCY_PRIOR_S) + 12.0)
        self.assertAlmostEqual(prediction.tick_px, 300.0 * TICK_PRIOR_S)
        look.begin_tick(fresh=False)  # Taken again after a popup.
        self.assertIsNone(look.predict_stop("walk"))
        look.begin_tick(fresh=True)
        clock[0] = 9.85 + MAX_FRAME_AGE_S + 0.1
        self.assertIsNone(look.predict_stop("walk"))
        clock[0] = 10.0
        walk.sprint_ready = False
        self.assertIsNone(look.predict_stop("sprint"))
        self.assertIsNotNone(look.predict_stop("walk"))
        walk.ready = False
        self.assertIsNone(look.predict_stop("walk"))
        self.assertIsNone(_look(walk=None)[0].predict_stop("walk"))

    def test_early_braking_learns_the_input_latency_from_where_it_stopped(self) -> None:
        walk = _FakeWalk(speed=300.0, stop=12.0)
        look, _ = _look(AnticipationOptions(early_brake=True), walk=walk)
        for measured in (87.0, 86.0, 88.0, 87.0, 87.0):
            look.begin_tick(fresh=True)
            prediction = look.predict_stop("walk")
            assert prediction is not None
            look.commit_brake("brake_fish", prediction)
            self.assertEqual(walk.releases[-1][0], "brake_fish")
            self.assertEqual(walk.releases[-1][2], 9.85)
            walk.outcomes["brake_fish"] = (prediction.stop_px, measured)
        look.begin_tick(fresh=True)
        self.assertAlmostEqual(look.latency_s("walk"), 0.10, places=2)
        learned = look.predict_stop("walk")
        assert learned is not None
        self.assertAlmostEqual(learned.stop_px, 87.0, delta=1.0)
        # A stop far off the rest (held up by something) does not move the latency.
        look.commit_brake("brake_fish", learned)
        walk.outcomes["brake_fish"] = (learned.stop_px, 400.0)
        look.begin_tick(fresh=True)
        self.assertAlmostEqual(look.latency_s("walk"), 0.10, places=2)
        self.assertEqual(look.stats["brake_outcomes"], 6)
        # An outcome that never comes is given up on.
        look.commit_brake("brake_corner", learned)
        for _ in range(BRAKE_OUTCOME_TICKS + 1):
            look.begin_tick(fresh=True)
        walk.outcomes["brake_corner"] = (80.0, 80.0)
        look.begin_tick(fresh=True)
        self.assertEqual(look.stats["brake_outcomes"], 6)
        self.assertIn("提前刹车 7 次", look.summary())

    def test_early_brake_tap_covers_a_short_way_with_the_slide(self) -> None:
        walk = _FakeWalk(speed=300.0, stop=12.0)
        look, _ = _look(walk=walk)
        held = look.tap_hold_s("walk", 60.0)
        assert held is not None
        self.assertAlmostEqual(walk.hold_distance_px("walk", held), 60.0, delta=0.5)
        # The slide alone goes further: still one tap the game registers, the walk model's minimum step.
        self.assertEqual(look.tap_hold_s("walk", 10.0), BRAKE_TAP_MIN_HOLD_S)
        self.assertIsNone(_look(walk=None)[0].tap_hold_s("walk", 60.0))

    def test_sprint_hold_slows_down_only_for_fish_coming_into_range(self) -> None:
        walk = _FakeWalk(speed=150.0, stop=10.0)
        look, _ = _look(AnticipationOptions(sprint_hold=True), walk=walk)
        look.begin_tick(fresh=True)
        far, near = _fish(640.0, 115.0), _fish(640.0, 200.0)
        aside, behind_land = _fish(640.0 + 530.0, 300.0), _fish(700.0, 150.0)
        separated = lambda fish: fish is behind_land  # noqa: E731
        # Sprinting: stop 150 * 0.2 + 10 = 40 px, one more frame 45 px, margin 40 px: bands from 125 px on can wait.
        out = look.fish_outlook([far], separated=separated, sprinting=True)
        assert out is not None
        self.assertFalse(out.slow_down)
        self.assertEqual(out.band and round(out.band[0]), 140)
        out = look.fish_outlook([near, far], separated=separated, sprinting=True)
        assert out is not None
        self.assertTrue(out.slow_down)
        self.assertEqual(out.band and round(out.band[0]), 55)
        # Walking stays walking toward a fish that comes into range; fish that never do are no reason to.
        out = look.fish_outlook([far], separated=separated, sprinting=False)
        assert out is not None
        self.assertTrue(out.slow_down)
        out = look.fish_outlook([aside, behind_land], separated=separated, sprinting=True)
        assert out is not None
        self.assertEqual((out.target_px, out.band, out.slow_down), (None, None, False))
        # With early braking too, sprinting goes on and the brake stops in the band.
        both, _ = _look(AnticipationOptions(early_brake=True, sprint_hold=True), walk=walk)
        both.begin_tick(fresh=True)
        out = both.fish_outlook([near], separated=separated, sprinting=True)
        assert out is not None
        self.assertFalse(out.slow_down)
        self.assertIsNotNone(out.target_px)
        # Without a walk model to rely on: no outlook without sprint hold (fish in view slow the patrol as usual).
        no_hold, _ = _look(AnticipationOptions(early_brake=True), walk=None)
        self.assertIsNone(no_hold.fish_outlook([near], separated=separated, sprinting=True))

    def test_sprint_hold_learns_its_margin_from_early_and_late_exits(self) -> None:
        walk = _FakeWalk(speed=150.0, stop=10.0)
        look, _ = _look(AnticipationOptions(sprint_hold=True), walk=walk)
        look.note_sprint_choice(sprinting=True, fish_in_view=True, slow_down=True)
        for _ in range(SPRINT_SLOWDOWN_TICKS + 1):
            look.begin_tick(fresh=True)
        self.assertEqual(look.stats["sprint_early_exits"], 1)
        self.assertAlmostEqual(look.sprint_margin_px, SPRINT_MARGIN_PRIOR_PX - SPRINT_MARGIN_DOWN_PX)
        # A slowdown followed by a fish in range was right.
        look.note_sprint_choice(sprinting=True, fish_in_view=True, slow_down=True)
        look.begin_tick(fresh=True)
        look.note_fish_in_range(sprinting=False)
        for _ in range(SPRINT_SLOWDOWN_TICKS + 2):
            look.begin_tick(fresh=True)
        self.assertEqual(look.stats["sprint_early_exits"], 1)
        # Sprinting on past a fish that then came into range at sprint speed: slow down sooner next time.
        look.note_sprint_choice(sprinting=True, fish_in_view=True, slow_down=False)
        look.note_fish_in_range(sprinting=True)
        self.assertEqual(look.stats["sprint_late_exits"], 1)
        self.assertAlmostEqual(
            look.sprint_margin_px, SPRINT_MARGIN_PRIOR_PX - SPRINT_MARGIN_DOWN_PX + SPRINT_MARGIN_UP_PX
        )
        # A fish that came into view already in range is not a late exit.
        look.note_sprint_choice(sprinting=True, fish_in_view=False, slow_down=False)
        look.note_fish_in_range(sprinting=True)
        self.assertEqual(look.stats["sprint_late_exits"], 1)

    def test_sprint_hold_checks_a_fish_first_seen_close_on_one_more_frame(self) -> None:
        # Sprinting: stop 40 px, one more frame 45 px, margin 40 px: slow down for bands from 125 px in, follow them
        # from 170 px in; one more frame to see fits for bands from 40 + 45 + 30 = 115 px on.
        def _band_at(start: float) -> FishShadow:
            return _fish(640.0, 255.0 - start)

        def _outlook(look: PatrolAnticipation, *fish: FishShadow) -> bool:
            out = look.fish_outlook(list(fish), separated=lambda _f: False, sprinting=True)
            assert out is not None
            return out.slow_down

        options = AnticipationOptions(sprint_hold=True)
        look, _ = _look(options, walk=_FakeWalk(speed=150.0, stop=10.0))
        # Seen on one frame only: sprinting on was right.
        look.begin_tick(fresh=True)
        self.assertFalse(_outlook(look, _band_at(120.0)))
        look.begin_tick(fresh=True)
        look.begin_tick(fresh=True)
        self.assertEqual((look.stats["sprint_noise_filtered"], look.stats["sprint_noise_fish"]), (1, 1))
        # Seen again a frame later, a frame of sprinting nearer: slow down then.
        self.assertFalse(_outlook(look, _band_at(120.0)))
        look.begin_tick(fresh=True)
        self.assertTrue(_outlook(look, _band_at(75.0)))
        self.assertEqual(look.stats["sprint_stops_confirmed"], 1)
        self.assertEqual(look.stats["sprint_noise_filtered"], 1)
        # Came into range sprinting all the same: trouble.
        look.note_fish_in_range(sprinting=True)
        self.assertEqual(look.stats["sprint_defer_troubles"], 1)
        # Followed from a frame earlier, or first seen with no room for one more frame: slowed for at once.
        for frames in (((150.0,), (105.0,)), ((100.0,),)):
            with self.subTest(bands=frames):
                again, _ = _look(options, walk=_FakeWalk(speed=150.0, stop=10.0))
                slowed = []
                for starts in frames:
                    again.begin_tick(fresh=True)
                    slowed.append(_outlook(again, *(_band_at(start) for start in starts)))
                self.assertEqual(slowed[-1], True)
                self.assertEqual(again.stats["sprint_stops_deferred"], 0)

    def test_sprint_hold_lets_one_frame_pass_only_with_room_and_gives_up_on_trouble(self) -> None:
        walk = _FakeWalk(speed=150.0, stop=10.0)
        # Stop 40 px and one more frame 45 px: a corner or line end from 40 + 45 + 30 = 115 px on can wait a frame;
        # the line seen a frame (45 px) ago, from 160 px on.
        for kind, hazard, deferred in (("line", 114.0, False), ("line", 116.0, True), ("lost", 159.0, False), ("lost", 161.0, True)):
            with self.subTest(kind=kind, hazard=hazard):
                look, _ = _look(AnticipationOptions(sprint_hold=True), walk=walk)
                look.begin_tick(fresh=True)
                self.assertIs(look.defer_sprint_stop(kind, hazard), deferred)
        # Not without sprint hold.
        look, _ = _look(AnticipationOptions(early_brake=True, corner_preturn=True), walk=walk)
        look.begin_tick(fresh=True)
        self.assertFalse(look.defer_sprint_stop("line", 1000.0))
        look, _ = _look(AnticipationOptions(sprint_hold=True), walk=walk)
        # Two reasons on one frame: leave sprint, and the one let pass tells nothing.
        look.begin_tick(fresh=True)
        self.assertTrue(look.defer_sprint_stop("line", 1000.0))
        self.assertFalse(look.defer_sprint_stop("fish", 1000.0))
        look.begin_tick(fresh=True)
        look.begin_tick(fresh=True)
        self.assertEqual((look.stats["sprint_noise_filtered"], look.stats["sprint_stops_confirmed"]), (0, 0))
        # Never two frames in a row; a late exit watched long enough without trouble is fine.
        self.assertTrue(look.defer_sprint_stop("line", 1000.0))
        look.begin_tick(fresh=True)
        self.assertFalse(look.defer_sprint_stop("line", 1000.0))
        self.assertEqual(look.stats["sprint_stops_confirmed"], 1)
        for _ in range(4):
            look.begin_tick(fresh=True)
        look.note_sprint_trouble("白线连续 3 帧没有找回", about=("line", "lost"))
        self.assertEqual(look.stats["sprint_defer_troubles"], 0)
        # Trouble after two of them: leave sprint at once for the rest of the patrol.
        for _ in range(2):
            look.begin_tick(fresh=True)
            self.assertTrue(look.defer_sprint_stop("lost", 1000.0))
            look.begin_tick(fresh=True)
            self.assertFalse(look.defer_sprint_stop("lost", 1000.0))
            look.begin_tick(fresh=True)
            look.note_sprint_trouble("白线连续 3 帧没有找回", about=("line", "lost"))
        self.assertEqual(look.stats["sprint_defer_troubles"], 2)
        look.begin_tick(fresh=True)
        self.assertFalse(look.defer_sprint_stop("line", 1000.0))
        self.assertIn("已改回立即退出", look.summary())

    def test_sprint_hold_without_a_sure_walk_model_keeps_what_needs_none(self) -> None:
        options = AnticipationOptions(sprint_hold=True)
        near, far = _fish(640.0, 200.0), _fish(640.0, 115.0)
        aside, behind_land = _fish(640.0 + 530.0, 300.0), _fish(700.0, 150.0)
        separated = lambda fish: fish is behind_land  # noqa: E731
        for model, fresh in ((None, True), (_FakeWalk(ready=False), True), (_FakeWalk(sprint_ready=False), True), (_FakeWalk(), False)):
            with self.subTest(walk_model=model is not None, fresh=fresh):
                look, _ = _look(options, walk=model)
                look.begin_tick(fresh=fresh)
                # Fish that never come into cast range are no reason to leave sprint; any other is, as usual.
                out = look.fish_outlook([aside, behind_land], separated=separated, sprinting=True)
                assert out is not None
                self.assertEqual((out.target_px, out.band, out.slow_down, out.timed), (None, None, False, False))
                out = look.fish_outlook([far, aside], separated=separated, sprinting=True)
                assert out is not None
                self.assertEqual((out.target_px, out.slow_down, out.timed), (None, True, False))
                # Nothing is learned from it: the margin is the walk model's.
                self.assertEqual(
                    ilf._anticipate_fish(look, [near, far], water_mask=None, sprinting=True), (True, None)
                )
                for _ in range(SPRINT_SLOWDOWN_TICKS + 1):
                    look.begin_tick(fresh=fresh)
                self.assertEqual((look.stats["sprint_slowdowns"], look.stats["sprint_early_exits"]), (0, 0))
                self.assertEqual(ilf._anticipate_fish(look, [aside], water_mask=None, sprinting=True), (False, None))
                # The line's angle only, with the line running on past a frame of sprinting and the slide at the
                # usual frame period; a misread fish or a dropout needs the walk model's timing.
                look.begin_tick(fresh=fresh)
                room = SPRINT_DEFER_FALLBACK_PX + SPRINT_DEFER_MARGIN_PX
                self.assertFalse(look.defer_sprint_stop("line", room - 1.0))
                self.assertFalse(look.defer_sprint_stop("fish", 1000.0))
                self.assertFalse(look.defer_sprint_stop("lost", 1000.0))
                self.assertTrue(look.defer_sprint_stop("line", room + 1.0))
        # On a slower PC, in proportion.
        slow, _ = _look(options, walk=None)
        for at in range(MIN_SAMPLES + 1):
            slow.note_step(10.0 + 0.6 * at, held=True)
        slow.begin_tick(fresh=True)
        self.assertAlmostEqual(slow.tick_period_s, 0.6)
        self.assertFalse(slow.defer_sprint_stop("line", 2.0 * SPRINT_DEFER_FALLBACK_PX + SPRINT_DEFER_MARGIN_PX - 1.0))
        self.assertTrue(slow.defer_sprint_stop("line", 2.0 * SPRINT_DEFER_FALLBACK_PX + SPRINT_DEFER_MARGIN_PX + 1.0))

    def test_pre_turn_reads_square_corners_at_once_and_other_bends_twice(self) -> None:
        look, _ = _look(walk=_FakeWalk(), yaw=_FakeYaw())
        self.assertTrue(look.preturn_ready())
        square = look.read_bend(_corner_plan(120.0), continuing=False)
        assert square is not None
        self.assertTrue(square.confirmed)
        # A look-ahead point pulled off the line tilts the reading a little: still a square corner, counted level once.
        tilted = look.read_bend(_corner_plan(120.0, slope=0.3), continuing=False)
        assert tilted is not None
        self.assertEqual(tilted.kind, "90")
        first = look.read_bend(_bend_plan(160.0, slope=-0.75, side=1), continuing=False)
        assert first is not None
        self.assertFalse(first.confirmed)
        second = look.read_bend(_bend_plan(110.0, slope=-0.70, side=1), continuing=True)
        assert second is not None
        self.assertTrue(second.confirmed)
        self.assertEqual(second.kind, "45")
        # Not walked on toward it since: start over.
        again = look.read_bend(_bend_plan(110.0, slope=-0.70, side=1), continuing=False)
        assert again is not None
        self.assertFalse(again.confirmed)
        self.assertFalse(_look(walk=_FakeWalk(), yaw=None)[0].preturn_ready())
        self.assertFalse(_look(AnticipationOptions(early_brake=True), walk=_FakeWalk(), yaw=_FakeYaw())[0].preturn_ready())

    def test_pre_turn_learns_its_second_turn_and_gives_up_on_failing_bends(self) -> None:
        walk = _FakeWalk(speed=300.0, stop=12.0)
        look, _ = _look(walk=walk, yaw=_FakeYaw())
        look.begin_tick(fresh=True)
        prediction = look.predict_stop("walk")
        assert prediction is not None
        bend = BendAhead(ahead_px=150.0, turn_deg=90.0, side=-1, kind="90")
        planned = look.plan_preturn(bend, prediction)
        assert planned is not None
        base, lead, fix = planned
        self.assertEqual((lead, fix, base.second_lead_s), (0.0, 0.0, 0.0))
        # Ending up turned 5 deg too far left and 10 px inside the next leg, three times over.
        for _ in range(3):
            look.start_preturn(bend, base, prediction, lead, fix)
            self.assertTrue(look.preturn_pending)
            look.observe_after_preturn(_straight_leg(10.0, 5.0))
            self.assertFalse(look.preturn_pending)
        planned = look.plan_preturn(bend, prediction)
        assert planned is not None
        learned, lead, fix = planned
        self.assertAlmostEqual(fix, -5.0, places=6)
        self.assertAlmostEqual(learned.second_deg, base.second_deg - 5.0, places=6)
        # The second turn came early: it comes that much later on the cut (10 px across the next leg, crossed at the
        # second turn's angle). The first turn stays where the geometry puts it.
        early = 10.0 / (300.0 / GROUND_FORESHORTENING * math.sin(math.radians(base.second_deg)))
        self.assertAlmostEqual(learned.second_lead_s, -early, places=6)
        self.assertAlmostEqual(learned.cut_s, base.cut_s + early, places=6)
        self.assertEqual((lead, learned.wait_s, learned.first_deg), (0.0, base.wait_s, base.first_deg))
        # Failures: off the line, still needing a turn in place.
        look.start_preturn(bend, base, prediction, lead, fix)
        look.observe_after_preturn(_leg_plan((OX, OY - 209.0), (OX, OY - 309.0), found=False))
        self.assertIsNotNone(look.read_bend(_corner_plan(120.0), continuing=False))
        look.start_preturn(bend, base, prediction, lead, fix)
        look.observe_after_preturn(_corner_plan(40.0))  # The line still far round.
        self.assertEqual(look.stats["preturn_failures"], PRETURN_FAIL_LIMIT)
        self.assertIsNone(look.read_bend(_corner_plan(120.0), continuing=False))
        self.assertIsNotNone(look.read_bend(_bend_plan(160.0, slope=-0.75, side=1), continuing=False))
        # Fishing or a popup right after a pre-turn: nothing to judge it on.
        look.start_preturn(bend, base, prediction, lead, fix)
        look.abandon_preturn()
        self.assertFalse(look.preturn_pending)

    def test_pre_turn_coming_out_past_the_next_leg_turns_the_second_time_sooner(self) -> None:
        # A square corner taken 45 + 45 deg overshoots when the second 45 deg comes late at the corner: that turn
        # comes sooner, not the whole pre-turn (only running off the line moves the first turn, sprint cornering).
        walk = _FakeWalk(speed=300.0, stop=12.0)
        bend = BendAhead(ahead_px=150.0, turn_deg=90.0, side=1, kind="90")

        def _learned(outside_px: float) -> tuple[PreturnPlan, PreturnPlan, float]:
            look, _ = _look(walk=walk, yaw=_FakeYaw())
            look.begin_tick(fresh=True)
            prediction = look.predict_stop("walk")
            assert prediction is not None
            planned = look.plan_preturn(bend, prediction)
            assert planned is not None
            base = planned[0]
            for _ in range(3):
                look.start_preturn(bend, base, prediction, 0.0, 0.0)
                look.observe_after_preturn(_straight_leg(outside_px, 0.0))
            self.assertEqual(look.stats["preturn_failures"], 0)
            planned = look.plan_preturn(bend, prediction)
            assert planned is not None
            return base, planned[0], planned[1]

        base, sooner, lead = _learned(20.0)
        late = 20.0 / (300.0 / GROUND_FORESHORTENING * math.sin(math.radians(base.second_deg)))
        self.assertAlmostEqual(sooner.second_lead_s, late, places=6)
        self.assertAlmostEqual(sooner.cut_s, base.cut_s - late, places=6)
        self.assertEqual((lead, sooner.wait_s, sooner.first_deg), (0.0, base.wait_s, base.first_deg))
        self.assertEqual(sooner.second_deg, base.second_deg)
        # Far past it: at the soonest right after the first turn, never before it.
        base, both, lead = _learned(100.0)
        self.assertEqual(both.cut_s, 0.0)
        self.assertAlmostEqual(both.second_lead_s, base.cut_s, places=6)
        self.assertEqual((lead, both.wait_s, both.first_deg), (0.0, base.wait_s, base.first_deg))

    def test_pace_before_a_bend_keeps_sprinting_only_with_room_for_a_pre_turn(self) -> None:
        straight_with_bend_far_ahead = _corner_plan(213.0)
        slow = _FakeWalk(speed=150.0)
        look, _ = _look(walk=slow, yaw=_FakeYaw())
        look.begin_tick(fresh=True)
        self.assertEqual(look.pace_before_bend(straight_with_bend_far_ahead, sprinting=False), "walk")
        self.assertEqual(look.pace_before_bend(straight_with_bend_far_ahead, sprinting=True), "keep")
        fast, _ = _look(walk=_FakeWalk(speed=500.0), yaw=_FakeYaw())
        fast.begin_tick(fresh=True)
        self.assertEqual(fast.pace_before_bend(straight_with_bend_far_ahead, sprinting=True), "walk")
        self.assertIsNone(_look(walk=slow, yaw=None)[0].pace_before_bend(straight_with_bend_far_ahead, sprinting=False))
        # Sprint cornering keeps sprinting into the bend all the same; walking stays walking.
        racing, _ = _look(SPRINT_CORNERS, walk=_FakeWalk(speed=500.0), yaw=_FakeYaw())
        racing.begin_tick(fresh=True)
        self.assertEqual(racing.pace_before_bend(straight_with_bend_far_ahead, sprinting=True), "keep")
        self.assertEqual(racing.pace_before_bend(straight_with_bend_far_ahead, sprinting=False), "walk")

    def test_sprint_cornering_turns_earlier_after_running_off_and_walks_after_repeats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pond-1280x720.json"
            model = _FakeWalk()
            look, _ = _look(SPRINT_CORNERS, walk=model, yaw=_FakeYaw(), store=AnticipationStore((1280, 720), path=path))
            look.begin_tick(fresh=True)
            sprint, walk = look.predict_stop("sprint"), look.predict_stop("walk")
            assert sprint is not None and walk is not None
            bend = BendAhead(ahead_px=150.0, turn_deg=90.0, side=-1, kind="90")
            lost = _leg_plan((float(OX), float(OY) - 209.0), (float(OX), float(OY) - 309.0), found=False)

            def _take(after: LineContour2DPlan) -> PreturnCheck:
                planned = look.plan_preturn(bend, sprint)
                assert planned is not None
                turns, lead, fix = planned
                look.start_preturn(bend, turns, sprint, lead, fix)
                check = look.observe_after_preturn(after)
                assert check is not None
                return check

            check = _take(lost)
            self.assertTrue(check.ran_off and check.sprint_corner)
            self.assertAlmostEqual(look.sprint_corner_lead_s, SPRINT_CORNER_LEAD_UP_S)
            # Walked back and taken walking: not held against square corners.
            self.assertEqual(look.stats["preturn_failures"], 0)
            self.assertTrue(look.sprint_corners_active)
            # Sprint corners now turn that much earlier; walking ones do not.
            sprint_plan, walk_plan = look.plan_preturn(bend, sprint), look.plan_preturn(bend, walk)
            assert sprint_plan is not None and walk_plan is not None
            self.assertAlmostEqual(sprint_plan[1], SPRINT_CORNER_LEAD_UP_S)
            self.assertEqual(walk_plan[1], 0.0)
            # Still well short of the next leg (the rest turned on the move): no reason to turn earlier or later.
            check = _take(_straight_leg(0.0, -70.0))
            self.assertFalse(check.ran_off)
            self.assertAlmostEqual(check.turn_deg, -70.0, places=3)
            self.assertAlmostEqual(look.sprint_corner_lead_s, SPRINT_CORNER_LEAD_UP_S)
            # Out on the next leg: a little later again.
            check = _take(_straight_leg(0.0, 0.0))
            self.assertFalse(check.ran_off)
            self.assertAlmostEqual(look.sprint_corner_lead_s, SPRINT_CORNER_LEAD_UP_S - SPRINT_CORNER_LEAD_DOWN_S)
            # A second run-off in four: bends are taken walking for the rest of the patrol.
            self.assertTrue(_take(lost).ran_off)
            self.assertFalse(look.sprint_corners_active)
            self.assertEqual((look.stats["sprint_corners"], look.stats["sprint_corner_runoffs"]), (4, 2))
            self.assertIn("已改为走路过弯", look.summary())
            # Sprinting on toward a bend only with room for a full pre-turn again (none at this speed).
            model.speed = 500.0
            self.assertEqual(look.pace_before_bend(_corner_plan(213.0), sprinting=True), "walk")
            model.speed = 300.0
            planned = look.plan_preturn(bend, sprint)
            assert planned is not None
            turns, lead, fix = planned
            look.start_preturn(bend, turns, sprint, lead, fix)
            self.assertEqual(look.stats["sprint_corners"], 4)
            look.abandon_preturn()
            # The earlier turn is kept for the next patrol.
            lead = look.sprint_corner_lead_s
            self.assertAlmostEqual(lead, 2 * SPRINT_CORNER_LEAD_UP_S - SPRINT_CORNER_LEAD_DOWN_S)
            self.assertTrue(look.save())
            again, _ = _look(
                SPRINT_CORNERS, walk=_FakeWalk(), yaw=_FakeYaw(), store=AnticipationStore((1280, 720), path=path)
            )
            self.assertAlmostEqual(again.sprint_corner_lead_s, lead, places=3)
            self.assertTrue(again.sprint_corners_active)

    def test_walking_back_covers_the_stretches_the_pre_turn_took(self) -> None:
        look, clock = _look(walk=_FakeWalk(speed=300.0, stop=12.0), yaw=_FakeYaw())
        trace = PreturnTrace(first_dx=-821, second_dx=-821, cut_px=150.0, speed_px_s=450.0, ended_at=clock[0] - 0.2)
        after_s, cut_s = look.retrace_holds(trace)
        # 0.2 s on at 450 px/s and the 12 px slide, then the 150 px cut, at walking speed with the margin.
        self.assertAlmostEqual(after_s, RETRACE_MARGIN * (450.0 * 0.2 + 12.0) / 300.0)
        self.assertAlmostEqual(cut_s, RETRACE_MARGIN * 150.0 / 300.0)
        short = PreturnTrace(first_dx=-1, second_dx=-1, cut_px=0.0, speed_px_s=0.0, ended_at=clock[0])
        far = PreturnTrace(first_dx=-1, second_dx=-1, cut_px=5000.0, speed_px_s=450.0, ended_at=clock[0] - 10.0)
        self.assertEqual(look.retrace_holds(short), (RETRACE_PULSE_S, RETRACE_PULSE_S))
        self.assertEqual(look.retrace_holds(far), (RETRACE_MAX_S, RETRACE_MAX_S))
        self.assertEqual(_look(walk=None)[0].retrace_holds(trace), (RETRACE_FALLBACK_S, RETRACE_FALLBACK_S))

    def test_learning_is_kept_between_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pond-1280x720.json"
            walk = _FakeWalk(speed=300.0, stop=12.0)
            options = AnticipationOptions(sprint_hold=True)
            look, _ = _look(options, walk=walk, store=AnticipationStore((1280, 720), path=path))
            for _ in range(3):
                look.begin_tick(fresh=True)
                prediction = look.predict_stop("walk")
                assert prediction is not None
                look.commit_brake("brake_fish", prediction)
                walk.outcomes["brake_fish"] = (prediction.stop_px, prediction.stop_px + 30.0)
            look.begin_tick(fresh=True)
            look.note_sprint_choice(sprinting=True, fish_in_view=True, slow_down=False)
            look.note_fish_in_range(sprinting=True)
            self.assertTrue(look.save())
            again, _ = _look(options, walk=walk, store=AnticipationStore((1280, 720), path=path))
            self.assertAlmostEqual(again.latency_s("walk"), look.latency_s("walk"))
            self.assertGreater(again.latency_s("walk"), LATENCY_PRIOR_S)
            self.assertAlmostEqual(again.latency_s("sprint"), LATENCY_PRIOR_S)
            self.assertAlmostEqual(again.sprint_margin_px, SPRINT_MARGIN_PRIOR_PX + SPRINT_MARGIN_UP_PX)
            self.assertFalse(again.store_was_unreadable)

    def test_startup_note_says_what_falls_back(self) -> None:
        self.assertIn("未开启走路标定", _look(walk=None)[0].startup_note())
        unsure = _FakeWalk(ready=False)
        unsure.reason = "置信度不足"
        self.assertIn("置信度不足", _look(walk=unsure)[0].startup_note())
        self.assertIn("镜头旋转标定暂不可用", _look(walk=_FakeWalk(), yaw=None)[0].startup_note())
        note = _look(AnticipationOptions(sprint_hold=True), walk=_FakeWalk(), yaw=None)[0].startup_note()
        self.assertIn("疾跑保持", note)
        self.assertNotIn("镜头旋转标定", note)
        # Still learning: says what works meanwhile and how it gets there.
        note = _look(ALL_ON, walk=unsure, yaw=_FakeYaw())[0].startup_note()
        self.assertIn("疾跑保持先只做不靠它的部分", note)
        self.assertIn("提前刹车、弯道预转向可用前按原有策略巡逻", note)
        self.assertIn("边走边学", note)
        self.assertIn("「走路标定（鱼塘）」", note)
        note = _look(AnticipationOptions(early_brake=True), walk=unsure)[0].startup_note()
        self.assertIn("可用前按原有策略巡逻", note)
        self.assertNotIn("疾跑保持", note)
        # Walking sure, sprinting not yet.
        note = _look(ALL_ON, walk=_FakeWalk(sprint_ready=False), yaw=_FakeYaw())[0].startup_note()
        self.assertIn("奔跑模型置信度还不够，疾跑时先按原有策略（疾跑保持只做不靠它的部分）", note)
        self.assertNotIn("走路标定暂不可用", note)
        self.assertNotIn("奔跑模型", _look(ALL_ON, walk=_FakeWalk(), yaw=_FakeYaw())[0].startup_note())

    def test_missing_calibrations_stop_the_run_saying_where_to_add_which_task(self) -> None:
        add_walk = "在「添加任务」的「实验性任务」分组里添加「走路标定（鱼塘）」任务"
        add_yaw = "在「添加任务」的「实验性任务」分组里添加「镜头旋转标定」任务"
        ready, unsure, unsaved = _FakeWalk(), _FakeWalk(ready=False), _FakeWalk()
        unsaved.profile_loaded, unsaved.profile_note = False, "未保存档案"

        def _gaps(
            options: AnticipationOptions = ALL_ON,
            *,
            walk_on: bool = True,
            walk: _FakeWalk | None = ready,
            yaw_on: bool = True,
            yaw_gap: str | None = None,
        ) -> list[str]:
            return ilf._patrol_experiment_gaps(options, walk_on=walk_on, walk=walk, yaw_on=yaw_on, yaw_gap=yaw_gap)

        # Everything there, or a walk model still learning: the run starts.
        self.assertEqual(_gaps(), [])
        self.assertEqual(_gaps(walk=unsure), [])
        self.assertEqual(_gaps(AnticipationOptions(), walk_on=False, walk=None, yaw_on=False), [])
        # The camera yaw profile only for corner pre-turns.
        self.assertEqual(_gaps(AnticipationOptions(early_brake=True, sprint_hold=True), yaw_on=False), [])
        all_three = "巡逻寻路实验的「提前刹车」「弯道预转向」「疾跑保持」需要走路标定"
        yaw_gap = "游戏分辨率 1280×720 还没有镜头旋转标定；请在「实验性任务」中添加并运行「镜头旋转标定」。"
        for case, lines, needles in (
            (
                "walk model off",
                _gaps(walk_on=False, walk=None),
                (all_three, "「走路标定（实验性）」没有开启", "鱼塘自动钓鱼的设置里开启它", add_walk),
            ),
            ("walk model failed to start", _gaps(walk=None), (all_three, "未能启动", "导出日志")),
            ("no walk profile", _gaps(walk=unsaved), (all_three, "没有可用的走路标定档案（未保存档案）", add_walk)),
            (
                "camera yaw off",
                _gaps(yaw_on=False),
                ("「弯道预转向」还需要镜头旋转标定", "「镜头旋转标定（实验）」没有开启", add_yaw),
            ),
            ("no camera yaw profile", _gaps(yaw_gap=yaw_gap), (f"「弯道预转向」还需要镜头旋转标定，但{yaw_gap}",)),
        ):
            with self.subTest(case=case):
                self.assertEqual(len(lines), 2)
                for needle in needles:
                    self.assertIn(needle, lines[0])
                self.assertIn("鱼塘自动钓鱼没有开始", lines[1])
        # Both missing: one line each, then how to go on.
        lines = _gaps(AnticipationOptions(corner_preturn=True), walk_on=False, walk=None, yaw_on=False)
        self.assertEqual(len(lines), 3)
        self.assertIn("巡逻寻路实验的「弯道预转向」需要走路标定", lines[0])
        self.assertIn(add_yaw, lines[1])


class PondAnticipationPatrolTests(unittest.TestCase):
    def test_experiments_without_calibrations_walk_to_the_corner_as_before(self) -> None:
        for options, ready, yaw in (
            (ALL_ON, False, False),
            (ALL_ON, False, True),
            (AnticipationOptions(corner_preturn=True), True, False),
        ):
            with self.subTest(options=options, walk_model=ready, camera_yaw=yaw):
                plain = _CornerWalk(330.0)
                look = _LookWalk(330.0, options=options, ready=ready, yaw=yaw)
                for _ in range(6):
                    plain.step()
                    look.step()
                self.assertEqual(look.steps, plain.steps)
                self.assertEqual(look.cam, plain.cam)

    def test_corner_pre_turn_takes_a_square_corner_without_stopping(self) -> None:
        walk = _LookWalk(330.0, options=AnticipationOptions(corner_preturn=True))
        statuses = [walk.step() for _ in range(4)]
        self.assertEqual(statuses, ["moved"] * 4)
        # Walked on into the bend without pulses or a stop, and took it in two turns to the left on the move.
        self.assertEqual(walk.releases, 0)
        self.assertTrue(walk.held)
        self.assertEqual([s[3] for s in walk.steps[:3]], [0, 0, 0])
        counts = _FakeYaw().counts_for_deg(45.0)
        self.assertTrue(all(dx < 0 for dx in walk.cam))
        self.assertEqual(sum(walk.cam), -2 * counts)
        self.assertTrue(walk.look.preturn_pending)
        self.assertEqual(walk.look.stats["preturns_90"], 1)
        # Without the camera yaw profile the same walk pulses up to the corner and stops there as usual.
        usual = _LookWalk(330.0, options=AnticipationOptions(corner_preturn=True), yaw=False)
        for _ in range(4):
            usual.step()
        self.assertGreater(usual.releases, 0)

    def test_sprint_cornering_turns_the_rest_on_the_move(self) -> None:
        walk = _LookWalk(330.0, options=SPRINT_CORNERS, walking=True)
        logs: list[str] = []
        walk.runtime.log = lambda text, **_kw: logs.append(text)
        look = walk.look
        walk.model.captured_at, walk.now = walk.t, walk.t + 0.15
        look.begin_tick(fresh=True)
        sprint = look.predict_stop("sprint")
        assert sprint is not None
        bend = BendAhead(ahead_px=150.0, turn_deg=90.0, side=-1, kind="90")
        planned = look.plan_preturn(bend, sprint)
        assert planned is not None
        turns, lead, fix = planned
        look.start_preturn(bend, turns, sprint, lead, fix)
        walk.patrol._preturn_trace = PreturnTrace(
            first_dx=-821, second_dx=-821, cut_px=60.0, speed_px_s=sprint.speed_px_s, ended_at=walk.now
        )
        # The frame after it: the next leg still 30 deg to the left.
        status, _ = walk.patrol.step(
            walk.runtime,
            walk.adapter,
            np.zeros((720, 1280, 3), dtype=np.uint8),
            _straight_leg(0.0, -30.0),
            now=walk.t,
            align_camera=True,
            loop_at_end=True,
            has_fish_candidate=False,
            enable_sprint=False,
        )
        self.assertEqual(status, "moved")
        self.assertTrue(any("边跑边补转" in text for text in logs))
        self.assertLessEqual(abs(sum(walk.cam) - _FakeYaw().counts_for_deg(-30.0)), 1)
        self.assertTrue(all(dx < 0 for dx in walk.cam))
        # Turned with `W` held and walked on, without stopping.
        self.assertTrue(walk.held)
        self.assertEqual(walk.releases, 0)
        self.assertGreater(walk._walked_s, 0.0)
        self.assertFalse(look.preturn_pending)

    def test_pre_turn_off_the_line_walks_back_the_way_it_came(self) -> None:
        for back_on in ("after", "cut"):
            with self.subTest(line_back_under_the_feet=back_on):
                walk = _LookWalk(330.0, options=AnticipationOptions(corner_preturn=True))
                for _ in range(4):
                    walk.step()
                self.assertTrue(walk.look.preturn_pending)
                trace = walk.patrol._preturn_trace
                assert trace is not None
                self.assertEqual(sum(walk.cam), trace.first_dx + trace.second_dx)
                events = _log_keys(walk)
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                walk.runtime.capture = lambda frame=frame: frame
                on_line = _straight_leg(0.0, 0.0)
                lost = _leg_plan(on_line.target_xy, on_line.preview_xy, found=False)

                def _plan(_frame: object, events=events, back_on=back_on) -> LineContour2DPlan:
                    # Back under the feet at once, or only once the second turn is undone and the cut walked back.
                    turned_back = any(kind == "cam" for kind, _ in events)
                    return on_line if back_on == "after" or turned_back else lost

                walk.patrol._plan_fn = _plan
                status, _ = walk.patrol.step(
                    walk.runtime,
                    walk.adapter,
                    frame,
                    lost,
                    now=walk.t,
                    align_camera=True,
                    loop_at_end=True,
                    has_fish_candidate=False,
                    enable_sprint=False,
                )
                self.assertEqual(status, "pivoted")
                self.assertEqual(events[0], ("up", "forward"))
                self.assertFalse(walk.held)
                self.assertNotIn(("down", "forward"), events)
                self.assertNotIn(("down", "sprint"), events)
                self.assertEqual(walk.look.stats["preturn_failures"], 1)
                presses = [i for i, e in enumerate(events) if e == ("down", "backward")]
                turns = [i for i, e in enumerate(events) if e[0] == "cam"]
                if back_on == "after":
                    self.assertEqual(len(presses), 1)
                    self.assertEqual(turns, [])
                    self.assertEqual(sum(walk.cam), trace.first_dx + trace.second_dx)
                else:
                    # Back over the stretch after the second turn, that turn undone, back along the cut (the line
                    # turns up at once), the first turn undone: facing along the leg walked again.
                    self.assertGreater(len(presses), 1)
                    undone = [dx for kind, dx in events if kind == "cam"]
                    self.assertEqual(sum(walk.cam), 0)
                    self.assertTrue(all(dx > 0 for dx in undone))
                    last_press = presses[-1]
                    self.assertTrue(any(i < last_press for i in turns))
                    self.assertTrue(any(i > last_press for i in turns))
                    self.assertTrue(all(i > presses[-2] for i in turns))
                self.assertIsNone(walk.patrol._preturn_trace)

    def test_walking_back_leaves_sprint_before_letting_go_of_w(self) -> None:
        # Standing, the sprint key does nothing, and the walk back would go at sprint.
        walk = _LookWalk(330.0, options=AnticipationOptions(corner_preturn=True))
        for _ in range(4):
            walk.step()
        self.assertTrue(walk.look.preturn_pending)
        events = _log_keys(walk)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        walk.runtime.capture = lambda frame=frame: frame
        on_line = _straight_leg(0.0, 0.0)
        walk.patrol._plan_fn = lambda _frame: on_line
        lost = _leg_plan(on_line.target_xy, on_line.preview_xy, found=False)
        with patch.object(ilf, "_safe_is_sprinting", return_value=True):
            status, _ = walk.patrol.step(
                walk.runtime,
                walk.adapter,
                frame,
                lost,
                now=walk.t,
                align_camera=True,
                loop_at_end=True,
                has_fish_candidate=False,
                enable_sprint=True,
            )
        self.assertEqual(status, "pivoted")
        self.assertEqual(events[:4], [("down", "sprint"), ("up", "sprint"), ("up", "forward"), ("down", "backward")])
        self.assertFalse(walk.patrol.currently_sprinting)

    def test_sprint_hold_sprints_on_over_a_frame_of_noise(self) -> None:
        straight = _straight_leg(0.0, 0.0)
        lost = _leg_plan(straight.target_xy, straight.preview_xy, found=False)
        jitter = _straight_leg(0.0, 17.0)  # Past the 15 deg the sprint is held to, short of a careful walk.
        walk = _LookWalk(900.0, options=AnticipationOptions(sprint_hold=True), walking=True)
        events = _log_keys(walk)
        walk.patrol.currently_sprinting = True
        with patch.object(ilf, "_safe_is_sprinting", return_value=True):
            self.assertEqual(_patrol_step(walk, straight, events), ("moved", []))
            # The line drops out of one frame on a long straight: sprint on over it, `W` held.
            self.assertEqual(_patrol_step(walk, lost, events), ("moved", []))
            self.assertEqual(_patrol_step(walk, straight, events), ("moved", []))
            # The line's angle off the sprinting range on one frame: the same.
            self.assertEqual(_patrol_step(walk, jitter, events), ("moved", []))
            self.assertEqual(_patrol_step(walk, straight, events), ("moved", []))
            self.assertEqual(walk.look.stats["sprint_noise_lost"], 1)
            # Two frames in a row: real, leave sprint.
            self.assertEqual(_patrol_step(walk, jitter, events), ("moved", []))
            status, keys = _patrol_step(walk, jitter, events)
            self.assertEqual(status, "moved")
            self.assertEqual(keys, [("down", "sprint"), ("up", "sprint")])
            self.assertEqual(walk.look.stats["sprint_noise_line"], 1)
            self.assertEqual(walk.look.stats["sprint_stops_confirmed"], 1)
        self.assertTrue(walk.held)
        # Without sprint hold the first frame of noise leaves sprint, as before.
        plain = _LookWalk(900.0, options=AnticipationOptions(early_brake=True), walking=True)
        plain_events = _log_keys(plain)
        plain.patrol.currently_sprinting = True
        with patch.object(ilf, "_safe_is_sprinting", return_value=True):
            self.assertEqual(_patrol_step(plain, straight, plain_events), ("moved", []))
            self.assertEqual(_patrol_step(plain, jitter, plain_events), ("moved", [("down", "sprint"), ("up", "sprint")]))

    def test_sprint_hold_without_a_sure_walk_model_takes_only_a_frame_of_jitter_on_a_long_straight(self) -> None:
        straight = _straight_leg(0.0, 0.0)
        lost = _leg_plan(straight.target_xy, straight.preview_xy, found=False)
        jitter = _straight_leg(0.0, 17.0)
        shift = [("down", "sprint"), ("up", "sprint")]

        def _sprinting_walk() -> tuple[_LookWalk, list[tuple[str, object]]]:
            walk = _LookWalk(900.0, options=AnticipationOptions(sprint_hold=True), walking=True, ready=False)
            events = _log_keys(walk)
            walk.patrol.currently_sprinting = True
            return walk, events

        walk, events = _sprinting_walk()
        with patch.object(ilf, "_safe_is_sprinting", return_value=True):
            self.assertEqual(_patrol_step(walk, straight, events), ("moved", []))
            # The line runs on far ahead: one frame of its angle off the sprinting range is let pass.
            self.assertEqual(_patrol_step(walk, jitter, events), ("moved", []))
            self.assertEqual(walk.look.stats["sprint_stops_deferred"], 1)
            self.assertEqual(_patrol_step(walk, straight, events), ("moved", []))
            # Not with the line ending nearer than a frame of sprinting and the slide could carry the character.
            near_end = replace(jitter, reach_px=SPRINT_DEFER_FALLBACK_PX + SPRINT_DEFER_MARGIN_PX - 10.0)
            self.assertEqual(_patrol_step(walk, near_end, events), ("moved", shift))
        self.assertEqual((walk.look.stats["sprint_noise_line"], walk.look.stats["sprint_stops_deferred"]), (1, 1))
        # A dropout needs the walk model's timing: leave sprint at once, as before.
        walk, events = _sprinting_walk()
        with patch.object(ilf, "_safe_is_sprinting", return_value=True):
            self.assertEqual(_patrol_step(walk, straight, events), ("moved", []))
            status, keys = _patrol_step(walk, lost, events)
        self.assertEqual((status, keys[:2]), ("moved", shift))
        self.assertEqual(walk.look.stats["sprint_stops_deferred"], 0)

    def test_sprint_hold_leaves_sprint_when_the_line_stays_lost(self) -> None:
        straight = _straight_leg(0.0, 0.0)
        lost = _leg_plan(straight.target_xy, straight.preview_xy, found=False)
        walk = _LookWalk(900.0, options=AnticipationOptions(sprint_hold=True), walking=True)
        events = _log_keys(walk)
        walk.patrol.currently_sprinting = True
        with patch.object(ilf, "_safe_is_sprinting", return_value=True):
            _patrol_step(walk, straight, events)
            self.assertEqual(_patrol_step(walk, lost, events), ("moved", []))
            # Gone again: leave sprint, and walk on blind in a pulse as usual.
            status, keys = _patrol_step(walk, lost, events)
            self.assertEqual(status, "moved")
            self.assertEqual(keys[:2], [("down", "sprint"), ("up", "sprint")])
            self.assertEqual(keys[-1], ("up", "forward"))
            self.assertEqual(walk.look.stats["sprint_stops_confirmed"], 1)
            # Still gone past the blind steps: sprinting on over the first frame did no good.
            _patrol_step(walk, lost, events)
        self.assertEqual(walk.look.stats["sprint_defer_troubles"], 1)
        self.assertEqual(walk.look.stats["sprint_noise_filtered"], 0)

    def test_sprint_hold_takes_a_frame_of_jitter_before_a_sharper_bend_for_real(self) -> None:
        walk = _LookWalk(900.0, options=AnticipationOptions(sprint_hold=True), walking=True)
        events = _log_keys(walk)
        walk.patrol.currently_sprinting = True
        with patch.object(ilf, "_safe_is_sprinting", return_value=True):
            _patrol_step(walk, _straight_leg(0.0, 0.0), events)
            self.assertEqual(_patrol_step(walk, _straight_leg(0.0, 17.0), events), ("moved", []))
            # The frame after it the line bends off far enough to walk on carefully: that leaves sprint anyway, and
            # the frame of jitter was the start of it.
            _, keys = _patrol_step(walk, _straight_leg(0.0, 70.0), events)
        self.assertEqual(keys[:2], [("down", "sprint"), ("up", "sprint")])
        self.assertEqual((walk.look.stats["sprint_stops_confirmed"], walk.look.stats["sprint_noise_filtered"]), (1, 0))
        # A fish in cast range while sprinting is no trouble of the line's.
        walk.look.note_fish_in_range(sprinting=True)
        self.assertEqual(walk.look.stats["sprint_defer_troubles"], 0)
        walk.look.note_sprint_trouble("白线连续 3 帧没有找回", about=("line", "lost"))
        self.assertEqual(walk.look.stats["sprint_defer_troubles"], 1)

    def test_early_brake_lets_go_before_the_corner_so_the_slide_ends_at_it(self) -> None:
        walk = _LookWalk(160.0, options=AnticipationOptions(early_brake=True), walking=True)
        self.assertEqual(walk.step(), "moved")  # 72 + 45 px is short of 160: hold on.
        self.assertTrue(walk.held)
        self.assertEqual(walk.model.releases, [])
        self.assertEqual(walk.step(), "moved")  # Now it is due: let go.
        self.assertFalse(walk.held)
        self.assertEqual(walk.model.releases, [("brake_corner", 72.0, 0.33)])
        self.assertLessEqual(walk.ahead, 25.0)
        self.assertEqual(walk.step(), "pivoted")  # At the corner: turn there, no tap needed.
        # Off, the same walk stops at once and taps on.
        plain = _CornerWalk(160.0)
        plain.patrol.walking = plain.held = plain.moved_held = True
        plain.step()
        self.assertFalse(plain.held)

    def test_early_brake_stops_for_a_fish_coming_into_range(self) -> None:
        walk = _LookWalk(2000.0, options=AnticipationOptions(early_brake=True), walking=True)
        walk.brake_target = 300.0
        self.assertEqual(walk.step(), "moved")
        self.assertTrue(walk.held)  # Not due yet: walk on as usual.
        walk.brake_target = 100.0
        self.assertEqual(walk.step(), "moved")
        self.assertFalse(walk.held)
        self.assertEqual([r[0] for r in walk.model.releases], ["brake_fish"])
        # Standing a little short: one measured tap.
        walk.brake_target = 60.0
        before = walk.ahead
        self.assertEqual(walk.step(), "moved")
        self.assertFalse(walk.held)
        self.assertAlmostEqual(before - walk.ahead, 60.0, delta=1.0)
        # Farther than a tap: walk on as usual.
        walk.brake_target = 200.0
        walk.step()
        self.assertTrue(walk.held)

    def test_anticipated_fish_set_the_sprint_and_the_brake_target(self) -> None:
        walk = _FakeWalk(speed=150.0, stop=10.0)
        far, near, aside = _fish(640.0, 115.0), _fish(640.0, 200.0), _fish(640.0 + 530.0, 300.0)
        hold, _ = _look(AnticipationOptions(sprint_hold=True), walk=walk)
        hold.begin_tick(fresh=True)
        self.assertEqual(ilf._anticipate_fish(hold, [far], water_mask=None, sprinting=True), (False, None))
        self.assertEqual(ilf._anticipate_fish(hold, [near], water_mask=None, sprinting=True), (True, None))
        self.assertEqual(ilf._anticipate_fish(hold, [aside], water_mask=None, sprinting=False), (False, None))
        self.assertEqual(ilf._anticipate_fish(hold, [], water_mask=None, sprinting=True), (False, None))
        brake, _ = _look(AnticipationOptions(early_brake=True), walk=walk)
        brake.begin_tick(fresh=True)
        candidate, target = ilf._anticipate_fish(brake, [near], water_mask=None, sprinting=False)
        self.assertTrue(candidate)
        self.assertIsNotNone(target)
        assert target is not None
        self.assertAlmostEqual(target, 55.0 + 35.0)
        # Without a walk model: nothing brakes early and fish in view slow the patrol as usual, but for those sprint
        # hold sees will never come into cast range.
        blind, _ = _look(AnticipationOptions(early_brake=True, corner_preturn=True), walk=None)
        self.assertEqual(ilf._anticipate_fish(blind, [aside], water_mask=None, sprinting=True), (True, None))
        self.assertEqual(ilf._anticipate_fish(blind, [], water_mask=None, sprinting=True), (False, None))
        blind, _ = _look(walk=None)
        self.assertEqual(ilf._anticipate_fish(blind, [aside], water_mask=None, sprinting=True), (False, None))
        self.assertEqual(ilf._anticipate_fish(blind, [near, aside], water_mask=None, sprinting=True), (True, None))

    def test_pre_turns_turning_off_the_camera_yaw_profile_stop_for_the_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pond-1280x720.json"
            walk, yaw = _FakeWalk(), _FakeYaw()
            # 5% short of the profile: within what pre-turns put up with, the second turn learns to make up for it.
            first, _ = _look(walk=walk, yaw=yaw, store=AnticipationStore((1280, 720), path=path))
            fixes = _take_square_corners(first, scale=0.95, times=PRETURN_YAW_MIN_SAMPLES + 2)
            self.assertTrue(first.preturn_ready())
            self.assertIsNone(first.yaw_mismatch_ratio)
            self.assertGreater(fixes[-1], 4.0)
            self.assertTrue(first.save())
            # The in-game sensitivity was lowered since: the camera turns 20% short of the profile.
            reported: list[float] = []
            second, _ = _look(
                walk=walk, yaw=yaw, store=AnticipationStore((1280, 720), path=path), on_yaw_mismatch=reported.append
            )
            self.assertAlmostEqual(_take_square_corners(second, scale=0.8, times=1)[0], fixes[-1], places=3)
            _take_square_corners(second, scale=0.8, times=PRETURN_YAW_MIN_SAMPLES - 2)
            self.assertTrue(second.preturn_ready())
            self.assertEqual(reported, [])
            _take_square_corners(second, scale=0.8, times=3)
            self.assertFalse(second.preturn_ready())
            self.assertEqual(len(reported), 1)
            self.assertAlmostEqual(reported[0], 0.8, places=6)
            self.assertIn("实测转角约为镜头旋转标定的 80%，已停用", second.summary())
            # Learned against a profile that did not fit: what there was before is kept.
            self.assertTrue(second.save())
            third, _ = _look(walk=walk, yaw=yaw, store=AnticipationStore((1280, 720), path=path))
            self.assertAlmostEqual(_take_square_corners(third, scale=1.0, times=1)[0], fixes[-1], places=3)

    def test_pre_turn_learning_starts_over_with_another_camera_yaw_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pond-1280x720.json"
            walk = _FakeWalk()
            first, _ = _look(walk=walk, yaw=_FakeYaw(), store=AnticipationStore((1280, 720), path=path))
            learned = _take_square_corners(first, scale=0.95, times=4)[-1]
            self.assertGreater(learned, 4.0)
            self.assertTrue(first.save())
            # Refined by a percent or two since: still the same profile.
            refined = _FakeYaw()
            refined.px_per_deg = 18.25 * 1.02
            again, _ = _look(walk=walk, yaw=refined, store=AnticipationStore((1280, 720), path=path))
            self.assertAlmostEqual(_take_square_corners(again, scale=1.0, times=1)[0], learned, places=3)
            # Calibrated again after the sensitivity changed: what was learned with the old one is dropped.
            recalibrated = _FakeYaw()
            recalibrated.px_per_deg = 21.0
            fresh, _ = _look(walk=walk, yaw=recalibrated, store=AnticipationStore((1280, 720), path=path))
            self.assertEqual(_take_square_corners(fresh, scale=1.0, times=1), [0.0])
            self.assertTrue(fresh.save())
            with path.open(encoding="utf-8") as stream:
                saved = json.load(stream)
            self.assertAlmostEqual(saved["scalars"]["preturn_counts_per_deg"], 21.0, places=2)

    def test_pre_turns_off_the_profile_drop_it_for_the_rest_of_the_patrol(self) -> None:
        profile = CameraYawProfile(counts_per_deg=19.6, calibrated_counts_per_deg=19.6)
        patrol = ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, _dx, _dy=0: None, camera_yaw=profile)
        walk = _FakeWalk()
        look = PatrolAnticipation(
            ALL_ON,
            walk_model=lambda: walk,
            yaw_model=lambda: patrol.camera_yaw,
            on_yaw_mismatch=lambda turn_ratio: ilf._reject_camera_yaw(patrol, turn_ratio),
            clock=lambda: 10.0,
        )
        self.assertTrue(look.preturn_ready())
        _take_square_corners(look, scale=1.15, times=PRETURN_YAW_MIN_SAMPLES)
        self.assertIsNone(patrol.camera_yaw)
        self.assertFalse(look.preturn_ready())
        notice = patrol.take_camera_yaw_notice()
        assert notice is not None
        self.assertIn("鱼塘巡逻的弯道预转向与镜头旋转标定不符（标定每度 19.6 计数，本次弯道预转向实测约每度 17.0 计数）", notice)
        self.assertIsNone(patrol.take_camera_yaw_notice())
        # Without a calibration there is no profile to drop.
        ilf._reject_camera_yaw(ilf._ContinuousLinePatrol(camera_move_fn=lambda _c, _dx, _dy=0: None), 1.15)

    def test_learning_store_follows_the_game_view_size(self) -> None:
        def _runtime(size: object) -> SimpleNamespace:
            return SimpleNamespace(frame_viewport=SimpleNamespace(content_size=size))

        with tempfile.TemporaryDirectory() as data_dir, patch.dict(os.environ, {"MAAPETIT_DATA_DIR": data_dir}):
            store = ilf._anticipation_store(_runtime((1280, 720)))
            assert store is not None
            self.assertEqual(store.path, Path(data_dir) / "config" / "pond_anticipation" / "pond-1280x720.json")
        self.assertIsNone(ilf._anticipation_store(SimpleNamespace()))
        self.assertIsNone(ilf._anticipation_store(_runtime(None)))
        self.assertIsNone(ilf._anticipation_store(_runtime((0, 720))))

    def test_task_options_are_off_by_default_and_translated(self) -> None:
        fishing_cfg = json.loads((ROOT / "tasks" / "Fishing.json").read_text(encoding="utf-8"))
        zh_i18n = json.loads((ROOT / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8"))
        en_i18n = json.loads((ROOT / "resource" / "i18n" / "en_us.json").read_text(encoding="utf-8"))
        task = next(t for t in fishing_cfg["task"] if t["name"] == "fishing_inland_lake")
        self.assertIn("InlandLakeFishing_PatrolExperiments", task["option"])
        options = fishing_cfg["option"]
        master = options["InlandLakeFishing_PatrolExperiments"]
        self.assertEqual(master["default_case"], "No")
        cases = {c["name"]: c for c in master["cases"]}
        self.assertEqual(
            cases["Yes"]["option"],
            ["InlandLakeFishing_EarlyBrake", "InlandLakeFishing_CornerPreturn", "InlandLakeFishing_SprintHold"],
        )
        refs = [master["label"], master["description"]]
        for name, param in (
            ("InlandLakeFishing_PatrolExperiments", "patrol_experiments"),
            ("InlandLakeFishing_EarlyBrake", "early_brake"),
            ("InlandLakeFishing_CornerPreturn", "corner_preturn"),
            ("InlandLakeFishing_SprintHold", "sprint_hold"),
        ):
            opt = options[name]
            self.assertEqual(opt["type"], "switch")
            self.assertEqual(opt["default_case"], "No")
            by_case = {c["name"]: c for c in opt["cases"]}
            for case, value in (("Yes", True), ("No", False)):
                override = by_case[case]["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]
                self.assertIs(override[param], value)
            refs += [opt["label"], opt["description"]]
        angles = options["InlandLakeFishing_CornerPreturnAngles"]
        self.assertEqual(
            {c["name"]: c.get("option") for c in options["InlandLakeFishing_CornerPreturn"]["cases"]}["Yes"],
            ["InlandLakeFishing_CornerPreturnAngles", "InlandLakeFishing_CornerStyle"],
        )
        style = options["InlandLakeFishing_CornerStyle"]
        self.assertEqual((style["type"], style["default_case"]), ("select", "walk"))
        self.assertEqual([c["name"] for c in style["cases"]], ["walk", "sprint"])
        for case in style["cases"]:
            override = case["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]
            self.assertEqual(override, {"corner_style": case["name"]})
            parsed = AnticipationOptions.from_params({"patrol_experiments": True, "corner_preturn": True, **override})
            self.assertIs(parsed.sprint_corners, case["name"] == "sprint")
            refs.append(case["label"])
        refs += [style["label"], style["description"]]
        override = angles["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]
        self.assertEqual(override, {"corner_preturn_deg_90": "{preturn_deg_90}", "corner_preturn_deg_45": "{preturn_deg_45}"})
        import re

        params: dict[str, object] = {"patrol_experiments": True, "corner_preturn": True}
        for field in angles["inputs"]:
            self.assertEqual(field["pipeline_type"], "int")
            self.assertRegex(field["default"], field["verify"])
            for bad in ("0", "100", "4.5", ""):
                self.assertIsNone(re.fullmatch(field["verify"], bad))
            params[f"corner_{field['name']}"] = int(field["default"])
            refs += [field["label"], field["pattern_msg"]]
        refs += [angles["label"], angles["description"]]
        parsed = AnticipationOptions.from_params(params)
        self.assertAlmostEqual(parsed.preturn_ratio_90, PRETURN_RATIO_90)
        self.assertAlmostEqual(parsed.preturn_ratio_45, PRETURN_RATIO_45)
        for ref in refs:
            self.assertTrue(ref.startswith("$"))
            self.assertIn(ref[1:], zh_i18n)
            self.assertIn(ref[1:], en_i18n)
        # Unset (an older config) means off.
        common = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8"))
        self.assertFalse(
            AnticipationOptions.from_params(common["MaaPetit_InlandLakeFishing"]["custom_action_param"]).enabled
        )


if __name__ == "__main__":
    unittest.main()

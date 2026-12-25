"""「完成砍树后，回头拾取掉落物」: at the end of a white line every route walks it back its own way and picks up drops."""

from __future__ import annotations

import math
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from maapetit.agent.action import tree_chopping as tc
from maapetit.agent.action import tree_chopping_low_angle as low
from maapetit.agent.action import tree_chopping_side as side
from maapetit.agent.action.tree_chopping import TreeChoppingResult, run_tree_chopping_loop
from maapetit.agent.daily.exploration import Exploration, PickupHit
from maapetit.agent.img_types import OCRHit
from maapetit.agent.navigation.line_contour import LineContour2DPlan, smooth_white_line_turnaround
from maapetit.agent.navigation.line_route import END_PROBE_S
from maapetit.agent.tree_chopping.low_angle import LOWANGLE_FEET_X, LOWANGLE_FEET_Y, analyze_low_angle_masks
from maapetit.agent.tree_chopping.viewgen_ai import (
    ViewGenSegResult,
    build_low_angle_chop_roi_mask,
    build_low_angle_line_roi_mask,
)
from maapetit.agent.tree_chopping.vision import GRID_STEP_X, GRID_STEP_Y, PLAYER_TILE_CENTER_XY, TreeChoppingVision

from .test_tree_chopping import _install_swing_recorder, _VirtualTileWorld
from .test_tree_chopping_line import _patched_camera
from .test_tree_chopping_side import _side_sim

Cell = tuple[int, int]
BACK_LOG = "开始往回走"
W, A, S, D = (ord(k) for k in "WASD")


_GROUND = cv2.GaussianBlur(np.random.default_rng(7).normal(0.0, 1.0, (1024, 1024)).astype(np.float32), (0, 0), 3.0)
_GROUND *= 4.0 / float(_GROUND.std())


class _DropWorld(_VirtualTileWorld):
    """Drops lie on the ground: close to one the game offers `[F] 拾取`, and holding F walks the character onto it.

    `stuck_drops`: they cannot be picked up, the prompt stays. "pull": holding F still walks the character there.
    `loose_drops`: these can be picked up all the same.
    """

    REACH = 1.3

    def __init__(self, cells, spurs, drops, *, stuck_drops: bool | str = False, loose_drops=(), **kwargs) -> None:
        super().__init__(
            {**cells, **{spot: "chop" for spot in spurs}},
            axe_equipped=True,
            tree_cells=set(spurs.values()),
            route_style="line",
            enable_camera_yaw=True,
            pickup_walks_onto_spur=True,
            **kwargs,
        )
        self.drops = [(float(x), float(y)) for x, y in [*drops, *loose_drops]]
        self.stuck_drops = stuck_drops
        self.loose_drops = [(float(x), float(y)) for x, y in loose_drops]
        self.picked: list[tuple[float, float]] = []
        self.looks: list[tuple[float, float]] = []  # Where the character stood at every look for the prompt.
        self.looks_at_turn = 0
        self.key_holds_at_turn = 0
        self.blocked_on_the_way_back = False
        self.fetched_facing: int | None = None
        self.ready = True  # This world is its own pickup detector.

    @property
    def going_back(self) -> bool:
        return any(BACK_LOG in m for m in self.logs)

    def log(self, msg: str, detail: bool = False, **kwargs) -> None:
        if BACK_LOG in msg:
            self.looks_at_turn = len(self.looks)
            self.key_holds_at_turn = len(self.key_holds)
        super().log(msg, detail, **kwargs)

    def _drop_here(self) -> tuple[float, float] | None:
        near = [d for d in self.drops if math.dist(d, (self.wx, self.wy)) <= self.REACH]
        return min(near, key=lambda d: math.dist(d, (self.wx, self.wy)), default=None)

    def probe(self, frame, runtime, **kwargs):
        del frame, runtime, kwargs
        assert not self._active_key_codes, "looked for the prompt with a key held"
        assert len(self.looks) < 600, "never ends"
        self.looks.append((self.wx, self.wy))
        return PickupHit("template", "拾取") if self._drop_here() is not None else None

    def _walk_onto_adjacent_spur(self) -> None:
        drop = self._drop_here()
        stuck = self.stuck_drops if drop not in self.loose_drops else False
        if drop is None or stuck is True:
            return
        if not stuck:
            self.drops.remove(drop)
            self.picked.append(drop)
        rad = math.radians(self.camera_yaw_deg)
        dx, dy = drop[0] - self.wx, drop[1] - self.wy
        right, down = dx * math.cos(rad) + dy * math.sin(rad), dy * math.cos(rad) - dx * math.sin(rad)
        self.fetched_facing = (D if right > 0 else A) if abs(right) > abs(down) else (S if down > 0 else W)
        self.wx, self.wy = drop

    def wait(self, seconds: float, restore: bool = False) -> None:
        self.fetched_facing = None
        super().wait(seconds, restore)
        if self.fetched_facing is not None:
            self._facing = self.fetched_facing  # It walked there, so walking back begins with turning round.

    def _draw_line_route(self, frame: np.ndarray, project, night: bool) -> None:
        """The ground has a texture of its own, as in the game: how far it moved between two frames can be measured."""
        super()._draw_line_route(frame, project, night)
        rad, px = math.radians(self.camera_yaw_deg), 100.0
        c, s = math.cos(rad) * px, math.sin(rad) * px
        ox, oy = PLAYER_TILE_CENTER_XY
        to_ground = np.array([
            [c / GRID_STEP_X, -s / GRID_STEP_Y, self.wx * px - c * ox / GRID_STEP_X + s * oy / GRID_STEP_Y],
            [s / GRID_STEP_X, c / GRID_STEP_Y, self.wy * px - s * ox / GRID_STEP_X - c * oy / GRID_STEP_Y],
        ])
        ground = cv2.warpAffine(
            _GROUND, to_ground, (1280, 720), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_WRAP
        )
        cv2.add(frame, cv2.merge([ground] * 3), dst=frame, dtype=cv2.CV_8U)

    def _move(self, dxs: float, dys: float) -> None:
        if not (self.blocked_on_the_way_back and self.going_back):
            super()._move(dxs, dys)

    def holds_back(self, *codes: int) -> list[float]:
        """How long the given keys were held on the way back."""
        return [s for code, s in self.key_holds[self.key_holds_at_turn:] if code in codes]


class _GameDropWorld(_DropWorld):
    """Holding F takes the drops in the 3x3 cells around the one offered, and the character stays where it is. The game
    offers one a little ahead, not beside or behind, with its name above it, and none until the character has got up."""

    GET_UP_S = 1.2
    AHEAD = 1  # Up the screen, or down it (-1).
    CELL_X = 100.0

    clock = 100.0
    ready_at = 0.0

    def _on_screen(self, drop: tuple[float, float]) -> tuple[float, float]:
        """How many cells right of the character and ahead of it."""
        rad = math.radians(self.camera_yaw_deg)
        dx, dy = drop[0] - self.wx, drop[1] - self.wy
        return dx * math.cos(rad) + dy * math.sin(rad), self.AHEAD * (dx * math.sin(rad) - dy * math.cos(rad))

    def _drop_here(self) -> tuple[float, float] | None:
        if self.clock < self.ready_at:
            return None
        near = [d for d in self.drops if self._on_screen(d)[1] >= 0.5 and math.dist(d, (self.wx, self.wy)) <= 1.7]
        return min(near, key=lambda d: (math.dist(d, (self.wx, self.wy)), d), default=None)

    def ocr(self, roi=None, frame=None, anchor="auto"):
        del roi, frame, anchor
        drop = self._drop_here() or self.offered
        x = PLAYER_TILE_CENTER_XY[0] + self._on_screen(drop)[0] * self.CELL_X
        return [OCRHit("苹果", (int(x) + 18 - 42, 320, 42, 25), 1.0)]

    def _walk_onto_adjacent_spur(self) -> None:
        self.offered = drop = self._drop_here()
        if drop is not None:
            taken = [d for d in self.drops if max(abs(d[0] - drop[0]), abs(d[1] - drop[1])) <= 1.5]
            self.drops = [d for d in self.drops if d not in taken]
            self.picked += taken
            self.ready_at = self.clock + self.GET_UP_S

    def sleep(self, seconds: float) -> None:
        self.clock += seconds

    def capture(self) -> np.ndarray:
        self.clock += 0.07  # Taking and reading it.
        return super().capture()

    def wait(self, seconds: float, restore: bool = False) -> None:
        self.clock += seconds
        super().wait(seconds, restore)


def _forward(world: _DropWorld, **kwargs) -> TreeChoppingResult:
    kwargs.setdefault("max_steps_without_tree", 200)
    kwargs.setdefault("pickup_hold_s", None)
    with _patched_camera(world):
        return run_tree_chopping_loop(
            world, world, TreeChoppingVision(), route_style="line", line_detector="cv", chop_hold_s=2.0,
            walk_step_s=0.22, pickup_detector=world, **{"pickup_return": True, **kwargs},
        )


def _sideways(world: _DropWorld, tree_side: str = "left", **kwargs) -> TreeChoppingResult:
    kwargs.setdefault("max_steps_without_tree", 200)
    kwargs.setdefault("pickup_hold_s", None)
    with _side_sim(world):
        return run_tree_chopping_loop(
            world, world, TreeChoppingVision(), route_style="line", line_walk="side", tree_side=tree_side,
            line_detector="cv", chop_hits=3, pickup_detector=world, **{"pickup_return": True, **kwargs},
        )


class _LowCamera:
    """The ground below the feet as the low camera's segmenter reports it: a flat projection of the world.

    A cell is as large as the route's own constants make it at 4 cells/s: 440 px/s sideways, 62 px per 0.22 s of `S`.
    """

    CELL_X, CELL_Y = 110.0, 70.0
    ready = True
    backend = "sim"

    def __init__(self, world: _DropWorld) -> None:
        self.world = world
        self.line_roi = build_low_angle_line_roi_mask(720, 1280) > 0
        self.chop_roi = build_low_angle_chop_roi_mask(720, 1280) > 0

    def _fill(self, mask: np.ndarray, gx: float, gy: float, hx: float, hy: float) -> None:
        rad = math.radians(self.world.camera_yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        pts = []
        for x, y in ((gx - hx, gy - hy), (gx + hx, gy - hy), (gx + hx, gy + hy), (gx - hx, gy + hy)):
            rx, ry = x - self.world.wx, y - self.world.wy
            pts.append((LOWANGLE_FEET_X + (rx * c + ry * s) * self.CELL_X, LOWANGLE_FEET_Y + (ry * c - rx * s) * self.CELL_Y))
        cv2.fillConvexPoly(mask, np.round(pts).astype(np.int32), 255)

    def segment(self, bgr, *, low_angle_roi: bool = True) -> ViewGenSegResult:
        del bgr, low_angle_roi
        line, soil, chop = (np.zeros((720, 1280), np.uint8) for _ in range(3))
        paths = {c for c, kind in self.world.cells.items() if kind == "path"}
        for (x, y), kind in self.world.cells.items():
            self._fill(soil if kind == "path" else chop, x, y, *((0.5, 0.5) if kind == "path" else (0.42, 0.42)))
        for x, y in paths:
            self._fill(line, x, y, 0.1, 0.1)
            for nx, ny in ((x + 1, y), (x, y + 1)):
                if (nx, ny) in paths:
                    self._fill(line, (x + nx) / 2, (y + ny) / 2, 0.5 if nx != x else 0.1, 0.5 if ny != y else 0.1)
        line[~self.line_roi] = 0
        soil[~self.line_roi | (line > 0)] = 0
        chop[~self.chop_roi | (line > 0)] = 0
        px = [int(np.count_nonzero(m)) for m in (line, soil, chop)]
        return ViewGenSegResult(line, soil, chop, np.zeros_like(line), px[0], px[1], px[2], 0)


def _backwards(world: _DropWorld, **kwargs) -> tuple[TreeChoppingResult, list[tuple[float, float]]]:
    """The low-angle route; its chop (tested on its own) only records where the character stood."""
    kwargs.setdefault("max_steps_without_tree", 200)
    kwargs.setdefault("pickup_hold_s", None)
    chops: list[tuple[float, float]] = []

    def _turn(_controller, dx: int, dy: int, **_kwargs) -> bool:
        assert dy == 0, "the low camera's pitch was moved"
        world.camera_yaw_deg += float(dx) * 90.0 / low._QUARTER_TURN_TOTAL_DX
        return True

    def _chop(*_args, **_kwargs):
        chops.append((world.wx, world.wy))
        return "ok", 0, None

    with (
        patch.object(low, "relative_camera", side_effect=_turn),
        patch.object(low, "_execute_side_chop", side_effect=_chop),
    ):
        result = low.run_low_angle_backward_route(
            world, world, TreeChoppingVision(), pitch_u=0.0, segmenter=_LowCamera(world), pickup_detector=world,
            sample_collector=SimpleNamespace(submit=lambda *a, **k: True, maybe_capture_lighting_shift=lambda f: False),
            **{"pickup_return": True, **kwargs},
        )
    return result, chops


class _RouteTests(unittest.TestCase):
    def _assert_walked_back(
        self, res: TreeChoppingResult, world: _DropWorld, *, trees: int, drops: int, end: tuple[float, float] = (0, 0)
    ) -> None:
        tail = "\n".join(world.logs[-12:])
        self.assertTrue(res.succeeded, tail)
        self.assertEqual((res.stop_reason, res.trees_chopped), ("route_end", trees), tail)
        self.assertEqual(sum(BACK_LOG in m for m in world.logs), 1)
        self.assertEqual(world.drops, [], f"left lying: {world.drops}\n{tail}")
        self.assertEqual(len(world.picked), drops)
        self.assertTrue(any(f"回头拾取完成（长按拾取 {drops} 次）" in m for m in world.logs), tail)
        self.assertFalse(any("捡不起来" in m for m in world.logs), tail)
        self._assert_reached(world, end)

    def _assert_reached(self, world: _DropWorld, end: tuple[float, float] = (0, 0)) -> None:
        """The way back went on to the line's other end and stopped there (fetching a last drop may leave it)."""
        nearest = min(math.dist(p, end) for p in world.looks[world.looks_at_turn:])
        at = (round(world.wx, 2), round(world.wy, 2))
        self.assertLessEqual(nearest, 0.75, f"got no closer than {nearest:.2f}, stopped at {at}")
        self.assertLessEqual(math.dist(at, end), 0.75 + world.REACH)

    def _assert_looked_everywhere(self, world: _DropWorld, step_cells: float) -> None:
        """No stretch of the way back longer than one step went by without a look for the prompt."""
        looks = world.looks[world.looks_at_turn:]
        gaps = [math.dist(a, b) for a, b in zip(looks, looks[1:])]
        self.assertLessEqual(max(gaps), step_cells, [round(g, 2) for g in gaps])


class ForwardReturnTests(_RouteTests):
    """Facing forward: turn round at the line's end, `W` back along it."""

    SPURS = {(-1, -2): (-2, -2), (1, -4): (2, -4), (-1, -7): (-2, -7)}
    ROAD = {(0, y): "path" for y in range(0, -10, -1)}
    DROPS = [(1, -9), (-1, -7), (1, -4), (0.2, -5.6), (-1.1, -2.2), (0.9, 0.2)]

    def test_turns_round_and_picks_up_every_drop_down_to_the_other_end(self) -> None:
        for lighting in ("day", "night"):
            with self.subTest(lighting=lighting):
                world = _DropWorld(self.ROAD, self.SPURS, self.DROPS, lighting=lighting)
                records = _install_swing_recorder(world)
                res = _forward(world)
                self._assert_walked_back(res, world, trees=3, drops=len(self.DROPS))
                self.assertAlmostEqual(world.camera_yaw_deg % 360.0, 180.0, delta=6.0)
                self.assertEqual(world.interact_holds, [Exploration.PICKUP_HOLD_SECONDS] * len(self.DROPS))
                self.assertEqual(len(records), 3 * 3, "chopped again on the way back")
                # One step at a time, no long strides; only the look past the line's end takes a longer one.
                self.assertLessEqual(max(world.holds_back(W)), END_PROBE_S)
                self._assert_looked_everywhere(world, 1.8)

    def test_comes_back_round_a_corner(self) -> None:
        road = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 8)}}
        spurs = {(-1, -2): (-2, -2), (3, -7): (3, -8), (5, -5): (5, -4)}
        drops = [(7, -5), (5, -5), (3, -7), (1, -5), (-1, -6), (-1, -2), (1, 0)]
        world = _DropWorld(road, spurs, drops)
        self._assert_walked_back(_forward(world), world, trees=3, drops=len(drops))
        self.assertAlmostEqual(world.camera_yaw_deg % 360.0, 180.0, delta=6.0)

    def test_a_drop_past_a_corner_or_past_the_end_does_not_lose_the_line(self) -> None:
        road = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 8)}}
        for drops in ([(-0.9, -6), (0, 1.1)], [(-0.6, -6.7), (0.8, 0.8)],
                      # Two fetched in a row: the corner seen before them is not where it was any more.
                      [(-1.1, -6), (0, -6)], [(-0.7, -6.3), (0.5, -5.9), (1.2, -5.4)]):
            with self.subTest(drops=drops):
                world = _DropWorld(road, {(-1, -2): (-2, -2), (3, -7): (3, -8)}, drops)
                self._assert_walked_back(_forward(world), world, trees=2, drops=len(drops))

    def test_drops_lead_from_one_corner_to_the_next_on_the_same_side(self) -> None:
        # From one row over to the next: fetching goes the whole way across, hardly a step of it is walked.
        road = {**{(x, y): "path" for x in (0, 3) for y in range(0, -7, -1)}, (1, -6): "path", (2, -6): "path"}
        drops = [(1.9, -6.3), (0.8, -6.2), (0.2, -6.7), (-0.7, -2)]
        world = _DropWorld(road, {(-1, -3): (-2, -3), (4, -3): (5, -3)}, drops)
        self._assert_walked_back(_forward(world), world, trees=2, drops=len(drops))

    def test_a_drop_past_a_corner_with_another_row_further_on_does_not_lose_the_line(self) -> None:
        # Past the corner the first row shows ahead, across the screen: not the line it was on, nor the next corner.
        road = [(0, y) for y in range(0, -7, -1)] + [(x, -6) for x in range(-1, -6, -1)]
        road += [(-5, y) for y in range(-5, 0)] + [(x, -1) for x in range(-6, -10, -1)]
        world = _DropWorld(dict.fromkeys(road, "path"), {(1, -3): (2, -3)}, [(-4.0, -1.3)])
        self._assert_walked_back(_forward(world), world, trees=1, drops=1)

    def test_a_short_leg_past_a_z_bend_is_walked_too(self) -> None:
        # The bend comes last on the way back: two tiles of the line are left past it.
        road = [(0, 0), (0, -1), (0, -2), *((1, y) for y in range(-2, -8, -1))]
        for mirror, drops in (
            (1, []),
            (-1, [(1.9, -2.4), (0.2, -1.4)]),
            (1, [(1, -3.2), (0.3, -2.1)]),  # Carried over the bend: the leg it came from is no corner to turn at.
            (-1, [(1.8, -1.6), (0.9, -0.9)]),
        ):
            with self.subTest(mirror=mirror, drops=drops):
                world = _DropWorld(
                    {(mirror * x, y): "path" for x, y in road}, {(2 * mirror, -5): (3 * mirror, -5)},
                    [(mirror * x, y) for x, y in drops],
                )
                self._assert_walked_back(_forward(world), world, trees=1, drops=len(drops))

    def test_started_half_way_it_still_walks_the_whole_line_back(self) -> None:
        # Paused after the first trees and started again there: the run knows nothing of the stretch before.
        world = _DropWorld(self.ROAD, {(-1, -7): (-2, -7)}, self.DROPS, start_xy=(0.0, -5.0))
        self._assert_walked_back(_forward(world), world, trees=1, drops=len(self.DROPS))

    def test_the_way_back_has_no_step_limit_and_never_eats(self) -> None:
        road = {(0, y): "path" for y in range(0, -26, -1)}
        spurs = {(-1, y): (-2, y) for y in range(-2, -26, -4)}
        world = _DropWorld(road, spurs, [(1, -1)])
        steps_back: list[int] = []
        real = tc._ensure_stamina

        def _stamina(*args, **kwargs):
            self.assertFalse(world.going_back, "checked the stamina on the way back")
            return real(*args, **kwargs)

        with patch.object(tc, "_ensure_stamina", side_effect=_stamina):
            res = _forward(world, max_steps_without_tree=20)
        steps_back.append(len(world.looks) - world.looks_at_turn)
        self._assert_walked_back(res, world, trees=6, drops=1)
        self.assertGreater(steps_back[0], 40)

    def test_picks_up_a_whole_pile_before_it_walks_on(self) -> None:
        pile = [(0.9, -4.6), (0.7, -5.4), (1.1, -5.0), (-0.8, -5.2), (-0.6, -4.8)]
        world = _DropWorld(self.ROAD, self.SPURS, [*pile, (0.9, -1)])
        self._assert_walked_back(_forward(world), world, trees=3, drops=6)

    def test_a_drop_that_stays_is_tried_a_few_times_and_walked_past(self) -> None:
        world = _DropWorld(self.ROAD, self.SPURS, [(1, -5)], stuck_drops=True, loose_drops=[(-1, -2)])
        res = _forward(world)
        self.assertTrue(res.succeeded, world.logs[-6:])
        self.assertEqual(res.stop_reason, "route_end")
        self._assert_reached(world)
        self.assertEqual(world.picked, [(-1.0, -2.0)])  # Picks up again as soon as that one is out of reach.
        self.assertLessEqual(len(world.interact_holds), 1 + 6)

    def test_drops_that_cannot_be_picked_up_do_not_hold_it_back_forever(self) -> None:
        # Holding F walks the character back to such a drop from every step it makes away from it.
        corner = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 8)}}
        for road, spurs, drops in (
            (self.ROAD, self.SPURS, [(1, -5), (0.8, 0.9)]),
            # A few steps past one of them the next draws it back again: every time it has to walk on for longer.
            (corner, {(-1, -2): (-2, -2), (3, -7): (3, -8)}, [(-1.1, 1.2), (-0.6, -1), (0.5, 0.6)]),
        ):
            with self.subTest(drops=drops):
                world = _DropWorld(road, spurs, drops, stuck_drops="pull")
                res = _forward(world)
                self.assertEqual((res.succeeded, res.stop_reason), (True, "route_end"), world.logs[-6:])
                self._assert_reached(world)
                self.assertLessEqual(len(world.interact_holds), 16)
                self.assertTrue(any("捡不起来" in m for m in world.logs))

    def test_stops_when_blocked_on_the_way_back(self) -> None:
        world = _DropWorld(self.ROAD, self.SPURS, [])
        world.blocked_on_the_way_back = True
        res = _forward(world)
        self.assertEqual((res.succeeded, res.stop_reason, res.trees_chopped), (False, "blocked", 3))
        self.assertTrue(any("回头拾取时" in m and "几乎没往前走" in m for m in world.logs), world.logs[-3:])

    def test_switched_off_the_run_ends_at_the_line_end_as_before(self) -> None:
        for kwargs in ({"pickup_return": False}, {"pickup_return": True, "max_trees": 3}):
            with self.subTest(**kwargs):
                world = _DropWorld(self.ROAD, self.SPURS, self.DROPS)
                res = _forward(world, **kwargs)
                self.assertTrue(res.succeeded, world.logs[-6:])
                self.assertEqual(res.stop_reason, "max_trees_reached" if "max_trees" in kwargs else "route_end")
                self.assertFalse(world.going_back)
                self.assertEqual((world.looks, world.interact_holds), ([], []))
                self.assertLess(world.wy, -6.0)

    def test_without_the_prompt_detector_it_says_so_and_only_chops(self) -> None:
        world = _DropWorld(self.ROAD, self.SPURS, self.DROPS)
        world.ready = False
        res = _forward(world)
        self.assertEqual((res.succeeded, res.stop_reason, res.trees_chopped), (True, "route_end", 3))
        self.assertTrue(any("拾取检测器不可用" in m for m in world.logs))
        self.assertFalse(world.going_back)

    def test_adds_to_the_pickup_after_every_tree(self) -> None:
        world = _DropWorld(self.ROAD, self.SPURS, self.DROPS)
        res = _forward(world, pickup_hold_s=1.0)
        self.assertTrue(res.succeeded, world.logs[-6:])
        self.assertEqual(world.drops, [])
        self.assertIn(1.0, world.interact_holds)
        self.assertIn(Exploration.PICKUP_HOLD_SECONDS, world.interact_holds)


class SidewaysReturnTests(_RouteTests):
    """Sideways: the camera stays on the trees, the opposite key walks the road back."""

    def _road(self, sx: int) -> tuple[dict, dict, list]:
        road = {(0, y): "path" for y in range(0, -12, -1)}
        spurs = {(sx, y): (2 * sx, y) for y in (-2, -4, -6, -8, -10)}
        drops = [(sx, -10), (-sx, -9), (sx, -6), (-0.3 * sx, -4.5), (sx, -2), (-sx, 0)]
        return road, spurs, drops

    def test_walks_the_other_way_and_picks_up_every_drop(self) -> None:
        for tree_side, sx, out_key, back_key in (("left", -1, D, A), ("right", 1, A, D)):
            with self.subTest(tree_side=tree_side):
                road, spurs, drops = self._road(sx)
                world = _DropWorld(road, spurs, drops)
                records = _install_swing_recorder(world)
                res = _sideways(world, tree_side)
                self._assert_walked_back(res, world, trees=5, drops=len(drops))
                self.assertEqual(len(records), 5 * 3, "chopped again on the way back")
                self.assertGreater(sum(world.holds_back(back_key)), 3 * sum(world.holds_back(out_key)))
                self.assertAlmostEqual(world.camera_yaw_deg % 360.0, records[0][2] % 360.0, delta=6.0)
                self._assert_looked_everywhere(world, 2.0)

    def test_comes_back_round_corners_both_ways(self) -> None:
        # North, east, north again: an outer and an inner corner, trees on the walker's left all along.
        road = {
            **{(0, y): "path" for y in range(0, -7, -1)},
            **{(x, -6): "path" for x in range(1, 8)},
            **{(7, y): "path" for y in range(-7, -14, -1)},
        }
        spurs = {(-1, -2): (-2, -2), (-1, -4): (-2, -4), (2, -7): (2, -8), (4, -7): (4, -8), (6, -10): (5, -10), (6, -12): (5, -12)}
        drops = [(6, -12), (8, -9), (7, -5), (4, -7), (1, -5), (-1, -4), (1, -1)]
        world = _DropWorld(road, spurs, drops)
        self._assert_walked_back(_sideways(world), world, trees=6, drops=len(drops))
        self.assertEqual(sum("个拐角：" in m for m in world.logs), 4)

    def test_a_drop_far_along_the_road_or_past_a_corner_or_the_end_does_not_lose_the_line(self) -> None:
        # Fetching it moves the character along the road as well, by a cell or more.
        road = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 9)}}
        spurs = {(-1, -2): (-2, -2), (-1, -4): (-2, -4), (3, -7): (3, -8), (5, -7): (5, -8), (7, -7): (7, -8)}
        for drops in ([(3.2, -6.3), (-1.1, -6), (0, 0.9)], [(1.4, -5.6), (0.6, 0.7)], [(0.3, -6.2), (0.2, -4.2)], [(-0.9, -5.2)]):
            with self.subTest(drops=drops):
                world = _DropWorld(road, spurs, drops)
                self._assert_walked_back(_sideways(world), world, trees=5, drops=len(drops))

    def test_a_drop_toward_the_next_row_leads_back_to_the_row_it_was_seen_from(self) -> None:
        # Too far below the road to see it, on the far side from the trees and on the leg past the corner: straight on
        # down lies the first row.
        road = [(0, y) for y in range(0, -7, -1)] + [(-1, -6), (-2, -6)] + [(-3, y) for y in range(-6, 0)]
        spurs = {(1, -2): (2, -2), (1, -4): (2, -4), (-4, -1): (-5, -1)}
        drops = [(-1.8, -3), (-1.8, -5.9), (0.6, -3)]
        world = _DropWorld(dict.fromkeys(road, "path"), spurs, drops)
        self._assert_walked_back(_sideways(world, "right"), world, trees=3, drops=len(drops))
        self.assertEqual(sum("个拐角：" in m for m in world.logs), 4)

    def test_picks_up_a_whole_pile_before_it_walks_on(self) -> None:
        # Each hold moves the character only a little, and along the road, where all looks the same: not to be taken for
        # a drop that stays.
        road, spurs, _ = self._road(-1)
        pile = [(0.1, -6), (0, -5.7), (0, -5.4), (0, -5.1), (0, -4.8), (0, -4.5), (0, -4.2), (0.8, -3.9), (-0.7, -3.7)]
        world = _DropWorld(road, spurs, pile)
        self._assert_walked_back(_sideways(world), world, trees=5, drops=len(pile))

    def test_started_half_way_it_still_walks_the_whole_line_back(self) -> None:
        road, _, drops = self._road(-1)
        world = _DropWorld(road, {(-1, y): (-2, y) for y in (-8, -10)}, drops, start_xy=(0.0, -6.0))
        self._assert_walked_back(_sideways(world), world, trees=2, drops=len(drops))

    def test_the_way_back_has_no_step_limit_and_never_eats(self) -> None:
        road = {(0, y): "path" for y in range(0, -26, -1)}
        world = _DropWorld(road, {(-1, y): (-2, y) for y in range(-2, -26, -3)}, [(1, -1)])
        real = tc._ensure_stamina

        def _stamina(*args, **kwargs):
            self.assertFalse(world.going_back, "checked the stamina on the way back")
            return real(*args, **kwargs)

        with patch.object(tc, "_ensure_stamina", side_effect=_stamina):
            res = _sideways(world, max_steps_without_tree=16)
        self._assert_walked_back(res, world, trees=8, drops=1)
        self.assertGreater(len(world.looks) - world.looks_at_turn, 20)

    def test_drops_that_cannot_be_picked_up_do_not_hold_it_back_forever(self) -> None:
        road = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 9)}}
        spurs = {(-1, -2): (-2, -2), (-1, -4): (-2, -4), (3, -7): (3, -8), (5, -7): (5, -8), (7, -7): (7, -8)}
        world = _DropWorld(road, spurs, [(4, -5.2), (-1, -6), (0.5, 1)], stuck_drops="pull")
        res = _sideways(world)
        self.assertEqual((res.succeeded, res.stop_reason), (True, "route_end"), world.logs[-6:])
        self._assert_reached(world)
        self.assertLessEqual(len(world.interact_holds), 24)

    def test_stops_when_blocked_on_the_way_back(self) -> None:
        road, spurs, _ = self._road(-1)
        world = _DropWorld(road, spurs, [])
        world.blocked_on_the_way_back = True
        res = _sideways(world)
        self.assertEqual((res.succeeded, res.stop_reason, res.trees_chopped), (False, "blocked", 5), world.logs[-4:])

    def test_switched_off_the_run_ends_at_the_road_end_as_before(self) -> None:
        road, spurs, drops = self._road(-1)
        world = _DropWorld(road, spurs, drops)
        res = _sideways(world, pickup_return=False)
        self.assertEqual((res.succeeded, res.stop_reason, res.trees_chopped), (True, "route_end", 5), world.logs[-4:])
        self.assertFalse(world.going_back)
        self.assertEqual((world.looks, world.interact_holds), ([], []))

    def test_after_a_long_stretch_without_trees_it_goes_back_too(self) -> None:
        route = object.__new__(side._SideRoute)
        logs: list[str] = []
        route.runtime = SimpleNamespace(stopped=False, log=lambda text, detail=False: logs.append(text), sleep=lambda s: None)
        route.back = tc.PickupReturn(route.runtime, None, SimpleNamespace(ready=True), enabled=True)
        route.trees = 4
        route.ahead = 1
        route.corners = 2
        route.mover = SimpleNamespace(ahead=1)
        route.no_tile_px = 3250.0
        route._route_done("no_more_trees", "message")
        self.assertTrue(route.back.active)
        self.assertEqual((route.ahead, route.mover.ahead, route.track.ahead), (-1, -1, -1))
        self.assertEqual(route.no_tile_px, -3250.0)  # The same stretch comes again first.
        with self.assertRaises(side._Stop) as stop:
            route._route_done("no_more_trees", "message", "往回走了 33 格都没看到砍树点，按路线走完处理")
        self.assertEqual((stop.exception.ok, stop.exception.reason), (True, "no_more_trees"))
        self.assertIn("往回走了 33 格都没看到砍树点", stop.exception.message)


class LowAngleReturnTests(_RouteTests):
    """Low camera, walking backwards: turn round at the line's end and walk it back backwards as well."""

    SPURS = {(-1, 2): (-2, 2), (1, 4): (2, 4), (-1, 7): (-2, 7)}
    ROAD = {(0, y): "path" for y in range(0, 11)}
    # It walks up to half a cell beside the line: drops closer to it are always within reach.
    DROPS = [(0.7, 9), (-0.7, 7), (0.7, 4), (0.2, 5.6), (-0.7, 2.2), (0.6, -0.2)]

    def _world(self, *args, **kwargs) -> _DropWorld:
        return _DropWorld(*args, speed_cells_s=4.0, turn_dead_s=0.09, **kwargs)

    def test_turns_round_and_picks_up_every_drop_walking_backwards(self) -> None:
        world = self._world(self.ROAD, self.SPURS, self.DROPS)
        res, chops = _backwards(world)
        self._assert_walked_back(res, world, trees=3, drops=len(self.DROPS))
        self.assertEqual(len(chops), 3)
        self.assertAlmostEqual(world.camera_yaw_deg % 360.0, 180.0, delta=12.0)
        # Forward only to see the line again after the drop beside its very end.
        self.assertLessEqual(sum(world.holds_back(W)), 4 * low._BACK_FROM_DROP_STEP_S)
        self.assertGreater(sum(world.holds_back(S)), 2 * sum(world.holds_back(W)))
        self._assert_looked_everywhere(world, 2.2)

    def test_comes_back_round_a_corner(self) -> None:
        road = {**{(0, y): "path" for y in range(0, 8)}, **{(x, 7): "path" for x in range(1, 9)}}
        spurs = {(-1, 2): (-2, 2), (4, 8): (4, 9)}
        drops = [(7, 6.3), (4, 7.7), (2, 6.3), (-0.7, 5), (-0.7, 2)]
        for mirror in (1, -1):
            with self.subTest(mirror=mirror):
                world = self._world(
                    {(mirror * x, y): kind for (x, y), kind in road.items()},
                    {(mirror * x, y): (mirror * tx, ty) for (x, y), (tx, ty) in spurs.items()},
                    [(mirror * x, y) for x, y in drops],
                )
                res, chops = _backwards(world)
                self._assert_walked_back(res, world, trees=2, drops=len(drops))
                self.assertEqual(len(chops), 2)

    def test_two_corners_close_together_are_both_turned_the_right_way(self) -> None:
        # Two turns the same way and two opposite ones, with the drops lying between them.
        for corners, spurs, drops in (
            ([(0, 0), (0, 8), (3, 8), (3, 0)], {(-1, 3): (-2, 3), (4, 3): (5, 3)}, [(2.37, 6.99), (1.65, 7.72)]),
            ([(0, 0), (0, 4), (5, 4), (5, 12)], {(-1, 2): (-2, 2), (6, 9): (7, 9)}, [(3.93, 4.44)]),
        ):
            road = {
                (x, y)
                for (ax, ay), (bx, by) in zip(corners, corners[1:])
                for x in range(min(ax, bx), max(ax, bx) + 1)
                for y in range(min(ay, by), max(ay, by) + 1)
            }
            for mirror in (1, -1):
                with self.subTest(corners=corners, mirror=mirror):
                    world = self._world(
                        {(mirror * x, y): "path" for x, y in road},
                        {(mirror * x, y): (mirror * tx, ty) for (x, y), (tx, ty) in spurs.items()},
                        [(mirror * x, y) for x, y in drops],
                    )
                    res, _ = _backwards(world, max_trees=9)  # A cap, or going round and round would never end.
                    self._assert_walked_back(res, world, trees=2, drops=len(drops))

    def test_picks_up_a_whole_pile_before_it_turns_at_the_corner_in_sight(self) -> None:
        road = {**{(0, y): "path" for y in range(0, 8)}, **{(x, 7): "path" for x in range(1, 9)}}
        pile = [(1.4, 7.1), (1.6, 7.6), (2.1, 6.5), (2.3, 7.3), (1.5, 6.3)]
        world = self._world(road, {(-1, 2): (-2, 2), (4, 8): (4, 9)}, pile)
        res, _ = _backwards(world)
        self._assert_walked_back(res, world, trees=2, drops=len(pile))

    def test_a_drop_past_a_corner_or_past_the_end_does_not_lose_the_line(self) -> None:
        # Only the ground below the feet is read: past the corner nothing of the line shows.
        road = {**{(0, y): "path" for y in range(0, 8)}, **{(x, 7): "path" for x in range(1, 9)}}
        for drops in ([(-1.1, 7)], [(-0.6, 7.7)], [(0, -1.1)], [(0.6, -0.8)], [(0.8, -0.2)], [(-0.8, 1.2), (-0.8, 0.2)],
                      # From drop to drop round the corner: seen from half way up the next leg it would lead either way.
                      [(0.6, 6.9), (0.5, 5.9), (0.5, 4.9), (0.5, 3.9), (0.5, 2.9)]):
            with self.subTest(drops=drops):
                world = self._world(road, {(-1, 2): (-2, 2), (4, 8): (4, 9)}, drops)
                res, _ = _backwards(world)
                self._assert_walked_back(res, world, trees=2, drops=len(drops))

    def test_started_half_way_it_still_walks_the_whole_line_back(self) -> None:
        world = self._world(self.ROAD, {(-1, 7): (-2, 7)}, self.DROPS, start_xy=(0.0, 5.0))
        res, _ = _backwards(world)
        self._assert_walked_back(res, world, trees=1, drops=len(self.DROPS))

    def test_the_way_back_has_no_step_limit_and_never_eats(self) -> None:
        world = self._world(
            {(0, y): "path" for y in range(0, 31)}, {(-1, y): (-2, y) for y in range(2, 30, 4)}, [(0.7, 1)]
        )
        real = low._ensure_stamina

        def _stamina(*args, **kwargs):
            self.assertFalse(world.going_back, "checked the stamina on the way back")
            return real(*args, **kwargs)

        with patch.object(low, "_ensure_stamina", side_effect=_stamina):
            res, _ = _backwards(world, max_steps_without_tree=12)
        self._assert_walked_back(res, world, trees=7, drops=1)
        self.assertGreater(len(world.looks) - world.looks_at_turn, 24)

    def test_drops_that_cannot_be_picked_up_do_not_hold_it_back_forever(self) -> None:
        road = {**{(0, y): "path" for y in range(0, 8)}, **{(x, 7): "path" for x in range(1, 9)}}
        for drops in ([(5, 6.3), (-1, 7), (0.5, -1)], [(0, -1.1), (0.1, 1), (0.9, 0.6)]):
            with self.subTest(drops=drops):
                world = self._world(road, {(-1, 2): (-2, 2), (4, 8): (4, 9)}, drops, stuck_drops="pull")
                res, _ = _backwards(world)
                self.assertEqual((res.succeeded, res.stop_reason), (True, "route_end"), world.logs[-6:])
                self._assert_reached(world)
                self.assertLessEqual(len(world.interact_holds), 24)

    def test_stops_when_blocked_on_the_way_back(self) -> None:
        world = self._world(self.ROAD, self.SPURS, [])
        world.blocked_on_the_way_back = True
        res, _ = _backwards(world)
        self.assertEqual((res.succeeded, res.stop_reason, res.trees_chopped), (False, "blocked", 3), world.logs[-4:])

    def test_switched_off_the_run_ends_at_the_line_end_as_before(self) -> None:
        world = self._world(self.ROAD, self.SPURS, self.DROPS)
        res, _ = _backwards(world, pickup_return=False)
        self.assertEqual((res.succeeded, res.stop_reason, res.trees_chopped), (True, "route_end", 3), world.logs[-4:])
        self.assertFalse(world.going_back)
        self.assertEqual((world.looks, world.interact_holds), ([], []))
        self.assertAlmostEqual(world.camera_yaw_deg, 0.0, delta=6.0)

    def test_another_row_beside_either_end_is_no_corner(self) -> None:
        for mirror in (1, -1):
            with self.subTest(mirror=mirror):
                road = [(0, y) for y in range(8)] + [(x, 7) for x in range(1, 4)] + [(4, y) for y in range(7, -1, -1)]
                drops = [(4.6, 1), (3.0, 3.1), (0.7, 5), (-0.6, 1)]
                world = self._world(
                    {(mirror * x, y): "path" for x, y in road},
                    {(-mirror, 3): (-2 * mirror, 3), (5 * mirror, 3): (6 * mirror, 3)},
                    [(mirror * x, y) for x, y in drops],
                )
                res, _ = _backwards(world, max_trees=9)  # A cap, or going round and round would never end.
                self._assert_walked_back(res, world, trees=res.trees_chopped, drops=len(drops))
                turned = world.looks[world.looks_at_turn]
                self.assertLessEqual(math.dist(turned, (4 * mirror, 0)), 1.6, "turned back before the line's end")

    def test_after_a_drop_it_steps_toward_where_the_line_is(self) -> None:
        line, soil, chop = (np.zeros((720, 1280), np.uint8) for _ in range(3))
        line[600:716, 500:520] = 255
        line[600:716, 830:850] = 255  # Between two rows: the nearer line is the one it came from.
        far = analyze_low_angle_masks(line, soil, chop)
        self.assertIsNone(far.rail_x)
        self.assertAlmostEqual(far.line_x, 519.0, delta=1.0)
        near = analyze_low_angle_masks(np.roll(line, 130, axis=1), soil, chop)
        self.assertAlmostEqual(near.rail_x, 639.5, delta=1.0)
        nothing = analyze_low_angle_masks(np.zeros_like(line), soil, chop)
        bar = np.zeros_like(line)
        bar[566:580, 200:540] = 255
        corner = analyze_low_angle_masks(bar, soil, chop)
        self.assertEqual((corner.rail_x, corner.branch_side), (None, "left"))
        above = analyze_low_angle_masks(np.roll(bar, -66, axis=0), soil, chop)  # Past the corner: the leg is behind.
        self.assertTrue(above.has_line and not above.at_corner)
        slanted = cv2.line(np.zeros_like(line), (480, 588), (1170, 624), 255, 14)
        beside = analyze_low_angle_masks(slanted, soil, chop)  # Its ends pass for a rail that lies across.
        self.assertGreater(abs(beside.rail_angle_deg), 60.0)
        runtime = SimpleNamespace(stopped=False, sleep=lambda s: None, capture=lambda: np.zeros((720, 1280, 3), np.uint8))
        for views, want in (
            ([far, near], ["left"]),
            ([nothing, nothing, corner], ["forward"] * 2),  # Behind the character; the corner is turned from there.
            ([nothing] * 5, ["forward"] * 4),
            ([above, near], ["forward"]),
            ([beside], []),
        ):
            keys: list[str] = []
            with (
                patch.object(low, "observe_low_angle_route", side_effect=views),
                patch.object(low, "_hold_binding_timed", side_effect=lambda _a, key, _s: keys.append(key)),
            ):
                low._return_to_rail(runtime, None, None, None)
            self.assertEqual(keys, want)


class OtherSideTests(unittest.TestCase):
    """A drop beside the line leaves the ones on the other side: look for those as well, but wait nowhere else."""

    DROPS = [(-1, 4), (1, 4), (0, 2)]  # From two trees that face each other across the line.

    def test_takes_the_drops_on_both_sides_forward_and_backward(self) -> None:
        for low_camera in (False, True):
            with self.subTest(low_camera=low_camera):
                sign = 1 if low_camera else -1
                world = _GameDropWorld(
                    {(0, sign * y): "path" for y in range(0, 7)}, {(-1, sign * 2): (-2, sign * 2)},
                    [(x, sign * y) for x, y in self.DROPS],
                    **({"speed_cells_s": 4.0, "turn_dead_s": 0.09} if low_camera else {}),
                )
                if low_camera:
                    world.AHEAD, world.CELL_X = -1, _LowCamera.CELL_X
                clock = SimpleNamespace(monotonic=lambda: world.clock, perf_counter=time.perf_counter)
                with patch.object(tc, "time", clock):
                    res = _backwards(world)[0] if low_camera else _forward(world)
                self.assertEqual((res.succeeded, res.stop_reason), (True, "route_end"), world.logs[-6:])
                self.assertEqual(world.drops, [], world.logs[-12:])
                self.assertEqual(len(world.interact_holds), 3)

    def _looks(self, offers: list[float | None], **kwargs) -> list[tuple[bool, float]]:
        """`offers`: where the drop offered at each look lies beside the line (px), `None`: no prompt, `nan`: no name.
        Returns for every step whether `F` was held and how long it waited for a prompt."""
        now = [50.0]
        left = iter(offers)
        offered: list[float | None] = [None]

        def _probe(*_args, **_kwargs):
            offered[0] = next(left, None)
            return None if offered[0] is None else PickupHit("template", "拾取")

        def _ocr(**_kwargs):
            x = offered[0]
            return [] if x is None or math.isnan(x) else [OCRHit("碎木", (int(640 + x + 18 - 42), 340, 42, 24), 1.0)]

        runtime = SimpleNamespace(
            stopped=False, log=lambda *a, **k: None, capture=lambda: np.zeros((720, 1280, 3), np.uint8), ocr=_ocr,
            sleep=lambda s: now.__setitem__(0, now[0] + s),
        )
        adapter = SimpleNamespace(generation=0, foreground=lambda: True)
        back = tc.PickupReturn(runtime, adapter, SimpleNamespace(ready=True, probe=_probe), enabled=True, **kwargs)
        steps = []
        with (
            patch.object(tc, "time", SimpleNamespace(monotonic=lambda: now[0])),
            patch.object(tc, "_hold_binding_timed"),
            patch.object(back, "_drop_stays", return_value=False),
        ):
            for _ in range(4):
                start = now[0]
                held = back.pick(runtime.capture(), 1.0)
                steps.append((held, round(now[0] - start - tc.PICKUP_RETURN_SETTLE_S * held, 2)))
        return steps

    def test_waits_only_after_a_drop_beside_the_line_and_only_once(self) -> None:
        no_wait = [(True, 0.0), (False, 0.0), (False, 0.0), (False, 0.0)]
        longest = round(tc.PICKUP_RETURN_PROMPT_BACK_S - tc.PICKUP_RETURN_SETTLE_S, 2)
        for name, offers, steps in (
            ("on the line", [12.0], no_wait),
            ("its name is not shown", [math.nan], no_wait),
            ("nothing on the other side", [-90.0], [(True, 0.0), (False, longest), (False, 0.0), (False, 0.0)]),
            # Offered at the third look while waiting; then both sides are done.
            ("one on the other side", [-90.0, None, None, None, 95.0], [(True, 0.0), (True, 0.36), (False, 0.0), (False, 0.0)]),
            ("offered at once", [90.0, -95.0], [(True, 0.0), (True, 0.0), (False, 0.0), (False, 0.0)]),
        ):
            with self.subTest(name):
                self.assertEqual(self._looks(offers), steps)
        self.assertEqual(self._looks([-90.0], trees_both_sides=False), no_wait)  # Sideways: trees on one side only.


class BlockedTests(unittest.TestCase):
    def test_blocked_only_when_the_walk_hardly_gets_on(self) -> None:
        view = np.random.default_rng(3).integers(0, 255, (720, 1280, 3), np.uint8)
        drop = None
        for name, moves, gone, blocked in (
            ("walks on", True, [0.4], False),
            ("slowly round a corner", True, [0.0, 0.0, 0.4], False),
            ("from drop to drop", True, [drop, 0.4, 0.15], False),
            ("steps against a tree", False, [0.4], True),  # Reckoned to have got on, but the view stays the same.
            ("turns left and right on the spot", True, [0.0], True),
            ("steps across and back", True, [0.4, -0.4], True),
            ("steps away from a drop that draws it back", True, [drop, 0.4, 0.0], True),
        ):
            with self.subTest(name), patch.object(tc.PickupReturn, "_drop_stays", return_value=False):
                back = tc.PickupReturn(None, None, SimpleNamespace(ready=True), enabled=True)
                steps = [gone[i % len(gone)] for i in range(tc.PICKUP_RETURN_BLOCKED_LOOKS * len(gone))]
                for i, cells in enumerate(steps):
                    with patch.object(back, "_hold", return_value=cells is drop):
                        held = back.pick(np.roll(view, 40 * i, axis=0) if moves else view, cells or 0.0)
                    self.assertEqual(held, cells is drop)
                    self.assertFalse(back.blocked and i + 1 < tc.PICKUP_RETURN_BLOCKED_LOOKS, i)
                self.assertEqual(back.blocked, blocked)


class SpotTests(unittest.TestCase):
    def test_tells_a_character_that_stands_still_from_one_that_moved_a_little(self) -> None:
        world = _DropWorld(ForwardReturnTests.ROAD, ForwardReturnTests.SPURS, [])

        def look(x: float, y: float, notices: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
            world.wx, world.wy = x, y
            frame = world.capture()
            for top in range(300, 300 + 48 * notices, 48):  # They stay put on the screen, wherever the character is.
                cv2.rectangle(frame, (150, top), (400, top + 40), (40, 30, 30), -1)
                cv2.putText(frame, "Wood x1", (180, top + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            return tc._ground_detail(frame)

        spot = look(0.6, -5.2)
        self.assertTrue(tc._same_spot(spot, look(0.6, -5.2), tc.SPOT_STILL_PX))
        self.assertTrue(tc._same_spot(spot, look(0.7, -5.3), tc.SPOT_NEAR_PX))
        for x, y in ((0.75, -5.2), (0.6, -5.4), (0.9, -5.2), (0.6, -4.2)):
            self.assertFalse(tc._same_spot(spot, look(x, y), tc.SPOT_STILL_PX), (x, y))
        self.assertFalse(tc._same_spot(spot, look(0.2, -5.8), tc.SPOT_NEAR_PX))
        self.assertTrue(tc._same_spot(spot, look(0.6, -5.2, notices=3), tc.SPOT_STILL_PX))
        self.assertFalse(tc._same_spot(look(0.6, -5.2, notices=3), look(0.2, -4.6, notices=3), tc.SPOT_NEAR_PX))
        for yaw in (0.0, 90.0):  # The road runs up the screen, or across it: along itself it looks the same everywhere.
            world.camera_yaw_deg = yaw
            on_the_road = look(0.0, -5.0)
            self.assertTrue(tc._same_spot(on_the_road, look(0.0, -5.0), tc.SPOT_STILL_PX))
            for y in (-5.1, -4.8, -4.5, -4.0, -3.0):
                self.assertFalse(tc._same_spot(on_the_road, look(0.0, y), tc.SPOT_STILL_PX), (yaw, y))
                if abs(y + 5.0) > 0.25:
                    self.assertFalse(tc._same_spot(on_the_road, look(0.0, y), tc.SPOT_NEAR_PX), (yaw, y))


class TurnaroundTests(unittest.TestCase):
    def test_the_turn_can_leave_the_camera_pitch_alone(self) -> None:
        runtime = SimpleNamespace(stopped=False, controller=None, sleep=lambda s: None, capture=lambda: np.zeros((2, 2, 3), np.uint8))
        adapter = SimpleNamespace(check=lambda: None)
        for restore, pitched in ((True, True), (False, False)):
            moves: list[tuple[int, int]] = []
            done = smooth_white_line_turnaround(
                runtime, adapter, plan_fn=lambda f: LineContour2DPlan(True, False, bearing_deg=0.0, reach_px=200.0),
                camera_move_fn=lambda _c, dx, dy=0: moves.append((dx, dy)), px_per_deg=10.0, restore_pitch=restore,
            )
            self.assertTrue(done)
            self.assertEqual(any(dy for _, dy in moves), pitched)
            self.assertGreaterEqual(sum(dx for dx, _ in moves), 1350)


if __name__ == "__main__":
    unittest.main()

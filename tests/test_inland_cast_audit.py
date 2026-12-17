"""Pond "fish seen but no cast" audit (#745): shared decision reasons, dedup, rate limit, wiring."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from maapetit.agent import inland_fishing_vision as ifv
from maapetit.agent.action import inland_lake_fishing as ilf
from maapetit.agent.coastal_vision import FishShadow, RouteRecast, select_fish_shadows
from maapetit.agent.fishing_stats import FishingSessionTracker
from maapetit.agent.inland_cast_audit import (
    AUDIT_RATE_MAX_LINES,
    AUDIT_RATE_WINDOW_S,
    AUDIT_TRACK_TTL_S,
    InlandCastAudit,
)
from maapetit.agent.inland_fishing_vision import (
    SkipZone,
    filter_castable_inland_fishes,
    inland_ready_reject_reason,
    is_fish_separated_by_land_barrier,
    is_ready_to_cast_inland,
    screen_inland_candidates,
    split_ready_inland,
)

from .test_inland_lake_fishing import (
    _DummyCoastalVision,
    _DummyDialogueDetector,
    _DummyFishingVision,
    _DummyFoodVision,
    _DummyNetworkGuard,
)
from .test_tree_chopping import _VirtualTileWorld


def _fish(
    cx: float,
    cy: float,
    dist: float | None = None,
    *,
    gold: bool = False,
    source: str = "ai_fish",
    contrast: float = 41.0,
) -> FishShadow:
    return FishShadow(
        cx=cx,
        cy=cy,
        area_px=900,
        peak_contrast=contrast,
        box=(int(cx) - 20, int(cy) - 15, 40, 30),
        dist_to_player=math.hypot(cx - 640.0, cy - 450.0) if dist is None else dist,
        is_gold=gold,
        source=source,
    )


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def _legacy_filter(
    fishes: Sequence[FishShadow], *, target_quality: str, skip_zones: Iterable[SkipZone], now: float
) -> list[FishShadow]:
    """`filter_castable_inland_fishes` as it was before #745, kept verbatim as the oracle."""
    active_zones = [(zx, zy) for zx, zy, exp in skip_zones if exp > now]
    ranked = select_fish_shadows(list(fishes), target_quality=target_quality)
    out: list[FishShadow] = []
    for fish in ranked:
        if not (fish.cy >= ifv.INLAND_FISH_MIN_Y and fish.dist_to_player <= ifv.INLAND_FISH_MAX_DIST_PX):
            continue
        if any(math.hypot(fish.cx - zx, fish.cy - zy) <= ifv.SKIP_ZONE_RADIUS_PX for zx, zy in active_zones):
            continue
        out.append(fish)
    prioritize_gold = str(target_quality or "all").strip().lower() == "gold_priority"

    def _key(f: FishShadow) -> tuple[int, float, float]:
        tier = 0 if (prioritize_gold and f.is_gold) else 1
        score = float(f.dist_to_player) - float(f.cy) * ifv.INLAND_BOTTOM_FIRST_Y_WEIGHT
        return (tier, score, float(f.dist_to_player))

    out.sort(key=_key)
    return out


def _legacy_ready(fish: FishShadow, water_mask: np.ndarray | None) -> bool:
    """`is_ready_to_cast_inland` as it was before #745."""
    if is_fish_separated_by_land_barrier(fish, water_mask):
        return False
    if fish.cy >= ifv.INLAND_READY_MIN_Y and fish.dist_to_player <= ifv.INLAND_READY_MAX_DIST_PX:
        return True
    if fish.cy >= ifv.INLAND_SIDE_READY_MIN_Y and fish.dist_to_player <= ifv.INLAND_SIDE_READY_MAX_DIST_PX:
        return True
    return fish.cy >= ifv.INLAND_LOWER_READY_MIN_Y and fish.dist_to_player <= ifv.INLAND_LOWER_READY_MAX_DIST_PX


def _bridge_mask() -> np.ndarray:
    """Water on both sides of a horizontal grass bridge at y=300..340."""
    mask = np.full((720, 1280), 255, dtype=np.uint8)
    mask[300:341, :] = 0
    return mask


def _fields(line: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in line.split("｜", 1)[1].split())


class SharedDecisionTests(unittest.TestCase):
    """The audited reasons come from the very functions the cast decision uses."""

    def test_screen_matches_the_legacy_filter_and_explains_every_dropped_fish(self) -> None:
        rng = random.Random(745)
        edge_y = (ifv.INLAND_FISH_MIN_Y, ifv.INLAND_READY_MIN_Y, ifv.INLAND_SIDE_READY_MIN_Y, ifv.INLAND_LOWER_READY_MIN_Y)
        edge_d = (
            ifv.INLAND_READY_MAX_DIST_PX,
            ifv.INLAND_SIDE_READY_MAX_DIST_PX,
            ifv.INLAND_LOWER_READY_MAX_DIST_PX,
            ifv.INLAND_FISH_MAX_DIST_PX,
        )
        masks: tuple[np.ndarray | None, ...] = (None, np.full((720, 1280), 255, dtype=np.uint8), _bridge_mask())
        for _ in range(400):
            fishes = [
                _fish(
                    rng.uniform(0.0, 1280.0),
                    rng.choice(edge_y) if rng.random() < 0.2 else rng.uniform(0.0, 720.0),
                    rng.choice(edge_d) if rng.random() < 0.2 else rng.uniform(0.0, 700.0),
                    gold=rng.random() < 0.3,
                )
                for _ in range(rng.randint(0, 7))
            ]
            now = rng.uniform(0.0, 20.0)
            zones = [
                (rng.uniform(0.0, 1280.0), rng.uniform(0.0, 720.0), now + rng.uniform(-5.0, 10.0))
                for _ in range(rng.randint(0, 3))
            ]
            quality = rng.choice(("all", "gold_priority", "gold_only"))

            screen = screen_inland_candidates(fishes, target_quality=quality, skip_zones=zones, now=now)
            legacy = _legacy_filter(fishes, target_quality=quality, skip_zones=zones, now=now)
            self.assertEqual([id(f) for f in screen.castable], [id(f) for f in legacy])
            self.assertEqual(
                [id(f) for f in filter_castable_inland_fishes(fishes, target_quality=quality, skip_zones=zones, now=now)],
                [id(f) for f in legacy],
            )
            seen = [id(f) for f in screen.castable] + [id(rej.fish) for rej in screen.rejected]
            self.assertCountEqual(seen, [id(f) for f in fishes])

            for rej in screen.rejected:
                fish = rej.fish
                covering = [
                    exp - now
                    for zx, zy, exp in zones
                    if exp > now and math.hypot(fish.cx - zx, fish.cy - zy) <= ifv.SKIP_ZONE_RADIUS_PX
                ]
                if rej.reason == "quality":
                    self.assertEqual((quality, fish.is_gold), ("gold_only", False))
                elif rej.reason == "min_y":
                    self.assertLess(fish.cy, ifv.INLAND_FISH_MIN_Y)
                elif rej.reason == "max_dist":
                    self.assertGreaterEqual(fish.cy, ifv.INLAND_FISH_MIN_Y)
                    self.assertGreater(fish.dist_to_player, ifv.INLAND_FISH_MAX_DIST_PX)
                else:
                    self.assertEqual(rej.reason, "skip_zone")
                    self.assertAlmostEqual(rej.skip_left_s or 0.0, max(covering))

            mask = rng.choice(masks)
            ready, not_ready = split_ready_inland(screen.castable, water_mask=mask)
            self.assertEqual([id(f) for f in ready], [id(f) for f in screen.castable if _legacy_ready(f, mask)])
            for rej in not_ready:
                self.assertFalse(is_ready_to_cast_inland(rej.fish, water_mask=mask))
                expected = "land_barrier" if is_fish_separated_by_land_barrier(rej.fish, mask) else "ready_band"
                self.assertEqual(rej.reason, expected)

    def test_ready_reason_names_the_failed_condition(self) -> None:
        in_band = _fish(820.0, 340.0, 260.0)
        self.assertIsNone(inland_ready_reject_reason(in_band))
        self.assertEqual(inland_ready_reject_reason(_fish(900.0, 200.0, 300.0)), "ready_band")
        across_bridge = _fish(640.0, 200.0, 250.0)
        self.assertEqual(inland_ready_reject_reason(across_bridge, water_mask=_bridge_mask()), "land_barrier")


class AuditRecorderTests(unittest.TestCase):
    def _audit(self, quality: str = "all") -> tuple[InlandCastAudit, list[str], _Clock]:
        lines: list[str] = []
        clock = _Clock()
        return InlandCastAudit(lines.append, target_quality=quality, clock=clock), lines, clock

    def test_same_fish_same_reason_is_logged_once_and_a_new_reason_is_logged_again(self) -> None:
        audit, lines, clock = self._audit()
        for step in range(8):
            # The fish drifts 20 px per frame while the patrol walks on: still the same fish.
            fish = _fish(600.0, 200.0 + 20.0 * step, 500.0)
            screen = screen_inland_candidates([fish])
            ready, not_ready = split_ready_inland(screen.castable)
            audit.scan("patrol", detected=1, screen=screen, not_ready=not_ready, ready=ready)
            clock.t += 0.2
        self.assertEqual(len(lines), 1)
        first = _fields(lines[0])
        self.assertTrue(lines[0].startswith("[鱼塘候选] 未抛竿·就绪判定：不在抛竿带"))
        self.assertEqual(
            {k: first[k] for k in ("stage", "reason", "ctx", "x", "y", "dist", "gold", "conf", "src", "quality", "frame")},
            {
                "stage": "ready",
                "reason": "ready_band",
                "ctx": "patrol",
                "x": "600",
                "y": "200",
                "dist": "500",
                "gold": "0",
                "conf": "0.41",
                "src": "ai_fish",
                "quality": "all",
                "frame": "det1/cast1/ready0",
            },
        )

        # The fish now sits where a cast was just cancelled: a new reason is logged at once.
        fish = _fish(600.0, 360.0, 300.0)
        screen = screen_inland_candidates([fish], skip_zones=[(610.0, 350.0, 12.0)], now=3.5)
        audit.scan("patrol", detected=1, screen=screen)
        self.assertEqual(len(lines), 2)
        self.assertEqual(_fields(lines[1])["reason"], "skip_zone")
        self.assertEqual(_fields(lines[1])["skip_left"], "8.5")
        self.assertIn("剩余 8.5s", lines[1])

        # Out of sight for longer than the track lifetime: seeing it again logs it again.
        clock.t += AUDIT_TRACK_TTL_S + 0.1
        audit.scan("patrol", detected=1, screen=screen)
        self.assertEqual(len(lines), 3)

    def test_nearby_fish_with_a_different_gold_mark_is_a_different_fish(self) -> None:
        audit, lines, _clock = self._audit()
        plain = _fish(600.0, 200.0, 300.0)
        gold = _fish(630.0, 210.0, 300.0, gold=True, source="ai_gold")
        screen = screen_inland_candidates([plain, gold])
        ready, not_ready = split_ready_inland(screen.castable)
        audit.scan("patrol", detected=2, screen=screen, not_ready=not_ready, ready=ready)
        self.assertEqual(sorted(_fields(line)["gold"] for line in lines), ["0", "1"])

    def test_every_coarse_filter_reason_is_logged(self) -> None:
        audit, lines, _clock = self._audit("gold_only")
        fishes = [
            _fish(100.0, 400.0, 300.0),  # not gold under gold_only
            _fish(400.0, 90.0, 300.0, gold=True),  # above the coarse y limit
            _fish(800.0, 600.0, 600.0, gold=True),  # beyond the coarse distance limit
        ]
        audit.scan("patrol", detected=3, screen=screen_inland_candidates(fishes, target_quality="gold_only"))
        self.assertEqual([_fields(line)["reason"] for line in lines], ["quality", "min_y", "max_dist"])
        self.assertIn("品质过滤（仅钓金边）", lines[0])
        self.assertIn("y=90 < 115", lines[1])
        self.assertIn("600px > 560px", lines[2])

    def test_outranked_ready_fish_names_the_selected_target(self) -> None:
        audit, lines, _clock = self._audit()
        near_bottom = _fish(700.0, 420.0)
        higher = _fish(560.0, 300.0)
        screen = screen_inland_candidates([higher, near_bottom])
        ready, not_ready = split_ready_inland(screen.castable)
        self.assertEqual(ready, [near_bottom, higher])
        audit.scan("patrol", detected=2, screen=screen, not_ready=not_ready, ready=ready)
        self.assertEqual(len(lines), 1)
        fields = _fields(lines[0])
        self.assertEqual((fields["reason"], fields["x"], fields["y"]), ("lower_priority", "560", "300"))
        self.assertEqual((fields["selected"], fields["rank"]), ("700,420", "2"))
        self.assertIn("优先级低于当前目标（700,420）", lines[0])
        self.assertLess(float(fields["selected_prio"].split(":")[1]), float(fields["prio"].split(":")[1]))

    def test_out_of_range_retry_only_allows_the_original_target(self) -> None:
        audit, lines, _clock = self._audit()
        target = _fish(500.0, 300.0)
        other = _fish(900.0, 360.0)
        retry = RouteRecast(target, start_walk=1.0, started_at=10.0)
        screen = screen_inland_candidates([target, other])
        audit.scan(
            "patrol",
            detected=2,
            screen=screen,
            recast=retry,
            recast_dropped=[target, other],
            now=11.5,
            walk_s=1.4,
        )
        by_reason = {_fields(line)["reason"]: _fields(line) for line in lines}
        self.assertEqual(set(by_reason), {"recast_waiting", "recast_exclusive"})
        self.assertEqual(by_reason["recast_exclusive"]["target"], "500,300")
        self.assertEqual((by_reason["recast_waiting"]["tracked"], by_reason["recast_waiting"]["walked"]), ("1.5", "0.4"))

        audit2, lines2, _clock2 = self._audit()
        audit2.scan("patrol", detected=1, screen=screen, recast=retry, recast_dropped=[other], recast_expired=True)
        self.assertEqual(_fields(lines2[0])["reason"], "recast_expired")

    def test_confirm_failure_names_the_mismatch(self) -> None:
        cand = _fish(700.0, 330.0)
        cases: list[tuple[list[FishShadow] | None, list[SkipZone], str, dict[str, str]]] = [
            (None, [], "confirm_capture_failed", {}),
            ([], [], "confirm_no_detection", {}),
            ([_fish(705.0, 335.0)], [(700.0, 330.0, 50.0)], "confirm_filtered", {"nearest_reason": "skip_zone"}),
            ([_fish(850.0, 330.0)], [], "confirm_match_distance", {"gap": "150", "limit": "95"}),
            ([_fish(720.0, 330.0, gold=True, source="ai_gold")], [], "confirm_gold_mismatch", {"gap": "20"}),
            ([_fish(1000.0, 330.0, gold=True, source="ai_gold")], [], "confirm_match_distance", {"limit": "95"}),
        ]
        for detected, zones, reason, extra in cases:
            with self.subTest(reason=reason, extra=extra):
                audit, lines, _clock = self._audit()
                screen = None if detected is None else screen_inland_candidates(detected, skip_zones=zones, now=0.0)
                audit.confirm_failed("chain", cand, detected=detected, screen=screen, match_px=95.0)
                fields = _fields(lines[0])
                self.assertEqual((fields["stage"], fields["reason"], fields["ctx"]), ("confirm", reason, "chain"))
                self.assertEqual({k: fields[k] for k in extra}, extra)
                self.assertEqual((fields["x"], fields["y"]), ("700", "330"))

    def test_repeated_confirm_failures_on_one_fish_are_logged_once(self) -> None:
        audit, lines, clock = self._audit()
        for _ in range(10):
            audit.confirm_failed(
                "patrol", _fish(700.0, 330.0), detected=[], screen=screen_inland_candidates([]), match_px=95.0
            )
            clock.t += 0.3
        self.assertEqual(len(lines), 1)
        self.assertEqual(_fields(lines[0])["reason"], "confirm_no_detection")

    def test_scan_pause_and_busy_are_logged_once_per_episode(self) -> None:
        audit, lines, _clock = self._audit()
        audit.note_scan_pause(12.4, "cancel:no_reticle")
        for now in (11.0, 11.3, 12.0):
            audit.scan_paused(until=12.4, now=now)
        self.assertEqual(len(lines), 1)
        self.assertIn("扫描冷却 1.4s（瞄准取消 no_reticle）", lines[0])
        self.assertEqual(_fields(lines[0])["cause"], "cancel:no_reticle")

        for _ in range(3):
            audit.busy("dialogue")
        self.assertEqual(len(lines), 2)
        self.assertIn("任务忙碌（处理对话框）", lines[1])
        audit.scan("patrol", detected=0, screen=screen_inland_candidates([]))
        audit.busy("dialogue")
        self.assertEqual(len(lines), 3)

        audit.scan_paused(until=30.0, now=29.0)
        self.assertEqual(_fields(lines[3])["cause"], "unknown")

    def test_rate_limit_counts_dropped_lines_and_reports_them(self) -> None:
        audit, lines, clock = self._audit()
        # Every fish of one scan is its own track, so a crowd above the y limit floods the window.
        crowd = [_fish(40.0 * i, 50.0, 300.0) for i in range(AUDIT_RATE_MAX_LINES + 5)]
        audit.scan("patrol", detected=len(crowd), screen=screen_inland_candidates(crowd))
        self.assertEqual(len(lines), AUDIT_RATE_MAX_LINES)

        clock.t += AUDIT_RATE_WINDOW_S
        audit.scan("patrol", detected=1, screen=screen_inland_candidates([_fish(1200.0, 700.0, 600.0)]))
        self.assertEqual(len(lines), AUDIT_RATE_MAX_LINES + 1)
        self.assertEqual(_fields(lines[-1])["dropped"], "5")
        self.assertIn("此前限流省略 5 条", lines[-1])

        audit.close()
        self.assertEqual(len(lines), AUDIT_RATE_MAX_LINES + 1)
        for i in range(AUDIT_RATE_MAX_LINES + 2):
            audit.busy("hud" if i % 2 else "dialogue")
        audit.close()
        self.assertEqual(lines[-1], "[鱼塘候选] 限流省略 3 条记录｜reason=rate_limited dropped=3")


class PondWiringTests(unittest.TestCase):
    def test_confirm_reports_why_the_second_frame_failed(self) -> None:
        from ._fishing_fakes import FakeRuntime

        lines: list[str] = []
        audit = InlandCastAudit(lines.append, target_quality="all", clock=_Clock())
        cand = _fish(700.0, 330.0)
        missing = ilf._confirm_inland_fish(
            FakeRuntime(), cand, lambda _f: [], target_quality="all", skip_zones=[], audit=audit, audit_ctx="chain"
        )
        self.assertIsNone(missing)
        self.assertEqual(len(lines), 1)
        self.assertEqual(
            (_fields(lines[0])["reason"], _fields(lines[0])["ctx"]), ("confirm_no_detection", "chain")
        )

        moved = _fish(712.0, 336.0)
        found = ilf._confirm_inland_fish(
            FakeRuntime(), cand, lambda _f: [moved], target_quality="all", skip_zones=[], audit=audit
        )
        self.assertIsNotNone(found)
        self.assertIs(found[0] if found else None, moved)
        self.assertEqual(len(lines), 1)

    def test_guard_names_what_skipped_the_frame(self) -> None:
        from ._fishing_fakes import FakeForegroundInput, FakeRuntime, make_blank_frame

        state = ilf._PatrolPopupState()
        status, _ = ilf._guard_patrol_frame(
            FakeRuntime(),
            FakeForegroundInput(),
            ilf._ContinuousLinePatrol(),
            make_blank_frame(),
            f_vision=_DummyFishingVision(),
            fd_vision=_DummyFoodVision(),
            detector=SimpleNamespace(detect=lambda _f: SimpleNamespace(kind="dialogue")),
            net_guard=_DummyNetworkGuard(),
            counters=ilf._SessionCounters(),
            skip_zones=[],
            auto_eat=True,
            popup_state=state,
        )
        self.assertEqual((status, state.continue_cause), ("continue", "dialogue"))

    def test_patrol_logs_a_fish_outside_the_cast_band_once_and_never_aims(self) -> None:
        cells = {(0, y): "path" for y in range(0, -6, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        too_high = _fish(900.0, 200.0, 300.0)

        def _rot_cam(_ctrl, dx: int, dy: int = 0, **_kw) -> bool:
            del dy
            world.camera_yaw_deg += float(dx) / 17.2
            return True

        def _no_aim(*_a, **_kw):
            raise AssertionError("a fish outside the cast band must not be aimed at")

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=_rot_cam),
            patch.object(ilf, "relative_camera", side_effect=_rot_cam),
            patch.object(ilf, "ensure_fishing_rod_equipped", return_value=True),
            patch.object(ilf, "aim_and_cast_reticle", side_effect=_no_aim),
        ):
            tracker = FishingSessionTracker(
                "inland_lake", record_harvest=True, root=Path(tmpdir), min_flush_interval_s=999.0
            )
            result = ilf.run_inland_lake_fishing(
                world,
                world,
                {"route_end_mode": "stop", "max_grid_steps": 50, "no_catch_stop_minutes": 0},
                fishing_vision=_DummyFishingVision(),
                coastal_vision=_DummyCoastalVision(),
                food_vision=_DummyFoodVision(),
                dialogue_detector=_DummyDialogueDetector(),
                network_guard=_DummyNetworkGuard(),
                fish_detector_fn=lambda _frame: [too_high],
                stats_tracker=tracker,
            )
        self.assertEqual(result.casts, 0)
        self.assertGreater(result.grid_steps, 1)
        audit_lines = [line for line in world.logs if line.startswith("[鱼塘候选]")]
        self.assertEqual(len(audit_lines), 1, audit_lines)
        fields = _fields(audit_lines[0])
        self.assertEqual(
            (fields["reason"], fields["ctx"], fields["x"], fields["y"], fields["frame"]),
            ("ready_band", "patrol", "900", "200", "det1/cast1/ready0"),
        )


if __name__ == "__main__":
    unittest.main()

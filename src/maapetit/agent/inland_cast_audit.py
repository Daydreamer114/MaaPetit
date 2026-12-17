"""Explain pond (inland lake) fish shadows that were detected but never started a cast.

The cast decision itself lives in `inland_fishing_vision`; callers hand this recorder the
rejections that decision already produced. It writes one line per tracked fish and reason to
the file-only detail log, stays quiet while a fish keeps the same reason, and caps the rate so
a flickering detector cannot flood the log. Registration-free and unit-testable.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time
from typing import Literal, assert_never

from maapetit.agent.coastal_vision import FishShadow, RouteRecast
from maapetit.agent.inland_fishing_vision import (
    INLAND_FISH_MAX_DIST_PX,
    INLAND_FISH_MIN_Y,
    InlandCandidateScreen,
    InlandRejection,
    InlandRejectReason,
    inland_cast_priority_key,
)

AuditContext = Literal["patrol", "chain", "switch"]
BusyCause = Literal["guard", "network", "dialogue", "call", "hud", "retract", "footprints"]

# A fish keeps its identity while it stays this close to where it was last reported.
AUDIT_TRACK_MATCH_PX: float = 110.0
AUDIT_TRACK_TTL_S: float = 3.0
AUDIT_RATE_WINDOW_S: float = 10.0
AUDIT_RATE_MAX_LINES: int = 20

_PREFIX = "[鱼塘候选]"
_QUALITY_ZH = {"all": "全部鱼影", "gold_priority": "优先金边", "gold_only": "仅钓金边"}
_REASON_ZH: dict[InlandRejectReason, str] = {
    "quality": "品质过滤",
    "min_y": "位置过高",
    "max_dist": "距离过远",
    "skip_zone": "失败跳过区",
    "land_barrier": "隔着陆地",
    "ready_band": "不在抛竿带",
}
_BUSY_ZH: dict[BusyCause, str] = {
    "guard": "巡逻前界面检查",
    "network": "网络重连恢复",
    "dialogue": "处理对话框",
    "call": "挂断友邻来电",
    "hud": "界面遮挡复查",
    "retract": "收回残留鱼线",
    "footprints": "领取足迹",
}


@dataclass(frozen=True)
class _FishRecord:
    fish: FishShadow
    stage: str
    reason: str
    summary: str
    extra: tuple[tuple[str, str], ...] = ()

    @property
    def key(self) -> str:
        return f"{self.stage}:{self.reason}"


@dataclass
class _Track:
    x: float
    y: float
    is_gold: bool
    key: str
    seen_at: float


def _xy(fish: FishShadow) -> str:
    return f"{fish.cx:.0f},{fish.cy:.0f}"


def _gap(a: FishShadow, b: FishShadow) -> float:
    return math.hypot(a.cx - b.cx, a.cy - b.cy)


def _fish_fields(fish: FishShadow) -> list[tuple[str, str]]:
    fields = [
        ("x", f"{fish.cx:.0f}"),
        ("y", f"{fish.cy:.0f}"),
        ("dist", f"{fish.dist_to_player:.0f}"),
        ("gold", "1" if fish.is_gold else "0"),
    ]
    if fish.source.startswith("ai_"):
        # The AI detectors store confidence x100 in `peak_contrast`.
        fields.append(("conf", f"{fish.peak_contrast / 100.0:.2f}"))
    fields.append(("src", fish.source))
    return fields


def _priority(fish: FishShadow, target_quality: str) -> str:
    tier, score, _dist = inland_cast_priority_key(fish, target_quality=target_quality)
    return f"{tier}:{score:.1f}"


def _pause_cause_zh(cause: str) -> str:
    if cause == "miss":
        return "本竿未钓到"
    if cause == "approach":
        return "靠岸后放弃目标"
    if cause.startswith("cancel:"):
        return f"瞄准取消 {cause.removeprefix('cancel:')}"
    return "起因未记录"


class InlandCastAudit:
    """Record why detected pond fish did not start a cast: anomalies only, deduplicated, rate-limited."""

    def __init__(
        self,
        log: Callable[[str], None],
        *,
        target_quality: str,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._log = log
        self._quality = target_quality
        self._clock = clock
        self._tracks: list[_Track] = []
        self._gate: str | None = None
        self._pause: tuple[float, str] | None = None
        self._window_start = -math.inf
        self._window_lines = 0
        self._dropped = 0

    def scan(
        self,
        ctx: AuditContext,
        *,
        detected: int,
        screen: InlandCandidateScreen,
        not_ready: Sequence[InlandRejection] = (),
        ready: Sequence[FishShadow] = (),
        recast: RouteRecast | None = None,
        recast_dropped: Sequence[FishShadow] = (),
        recast_expired: bool = False,
        now: float = 0.0,
        walk_s: float = 0.0,
    ) -> None:
        """Record every fish one candidate scan dropped; `ready[0]` is the fish the scan goes on with.

        `now` and `walk_s` are the task clock and patrol walk time of the scan, used only to
        report how long an out-of-range retry has been tracking its target.
        """
        self._gate = None
        records = [self._rejection(rej) for rej in (*screen.rejected, *not_ready)]
        if recast is not None:
            records += self._recast_records(
                recast, recast_dropped, expired=recast_expired, now=now, walk_s=walk_s
            )
        if ready:
            selected = ready[0]
            records += [
                self._outranked(fish, selected, rank) for rank, fish in enumerate(ready[1:], start=2)
            ]
        frame = f"det{detected}/cast{len(screen.castable)}/ready{len(ready)}"
        self._emit_fish(ctx, records, frame)

    def confirm_failed(
        self,
        ctx: AuditContext,
        candidate: FishShadow,
        *,
        detected: Sequence[FishShadow] | None,
        screen: InlandCandidateScreen | None,
        match_px: float,
    ) -> None:
        """Record why the confirmation frame did not match `candidate` (`detected` None: no frame)."""
        extra: tuple[tuple[str, str], ...] = ()
        if detected is None or screen is None:
            reason, summary = "confirm_capture_failed", "二次确认失败：没有取得第二帧画面"
        elif not detected:
            reason, summary = "confirm_no_detection", "二次确认失败：第二帧未检测到鱼影"
        elif not screen.castable:
            reason = "confirm_filtered"
            summary = f"二次确认失败：第二帧检测到 {len(detected)} 条鱼影但都被过滤"
            nearest = min(screen.rejected, key=lambda rej: _gap(rej.fish, candidate), default=None)
            if nearest is not None:
                gap = _gap(nearest.fish, candidate)
                summary += f"（离原位置最近的一条：{_REASON_ZH[nearest.reason]}，相距 {gap:.0f}px）"
                extra = (("nearest_reason", nearest.reason), ("gap", f"{gap:.0f}"))
        else:
            same = [_gap(f, candidate) for f in screen.castable if f.is_gold == candidate.is_gold]
            other = [_gap(f, candidate) for f in screen.castable if f.is_gold != candidate.is_gold]
            if other and min(other) <= match_px:
                reason = "confirm_gold_mismatch"
                summary = "二次确认失败：第二帧原位置附近的鱼影金边标记与原目标不一致"
                extra = (("gap", f"{min(other):.0f}"),)
            elif same:
                reason = "confirm_match_distance"
                summary = (
                    f"二次确认失败：第二帧最近的同类鱼影离原位置 {min(same):.0f}px，"
                    f"超出 {match_px:.0f}px"
                )
                extra = (("gap", f"{min(same):.0f}"), ("limit", f"{match_px:.0f}"))
            else:
                reason = "confirm_match_distance"
                summary = "二次确认失败：第二帧没有与原目标同类的鱼影"
                extra = (("limit", f"{match_px:.0f}"),)
        frame = (
            None if detected is None or screen is None else f"det{len(detected)}/cast{len(screen.castable)}"
        )
        self._emit_fish(ctx, [_FishRecord(candidate, "confirm", reason, summary, extra)], frame)

    def approach_failed(self, target: FishShadow, *, lost: bool) -> None:
        """Record that a confirmed fish was given up after walking to the shoreline air-wall."""
        if lost:
            record = _FishRecord(target, "approach", "approach_lost", "未抛竿·靠岸后：没有重新找到目标鱼影")
        else:
            record = _FishRecord(
                target, "approach", "approach_land_barrier", "未抛竿·靠岸后：目标与角色之间隔着陆地"
            )
        self._emit_fish("patrol", [record], None)

    def note_scan_pause(self, until: float, cause: str) -> None:
        """Remember why candidate scans pause until `until` (`miss`, `approach` or `cancel:<reason>`)."""
        self._pause = (until, cause)

    def scan_paused(self, *, until: float, now: float) -> None:
        """Record once per pause that the patrol skips fish detection while it lasts."""
        key = f"cooldown:{until!r}"
        if self._gate == key:
            return
        self._gate = key
        cause = self._pause[1] if self._pause is not None and self._pause[0] == until else ""
        left = max(0.0, until - now)
        self._write(
            f"扫描冷却 {left:.1f}s（{_pause_cause_zh(cause)}），期间不检测鱼影",
            [
                ("stage", "gate"),
                ("reason", "scan_cooldown"),
                ("ctx", "patrol"),
                ("left", f"{left:.1f}"),
                ("cause", cause or "unknown"),
            ],
        )

    def busy(self, cause: BusyCause) -> None:
        """Record once per busy streak that the patrol skipped this frame's candidate scan."""
        key = f"busy:{cause}"
        if self._gate == key:
            return
        self._gate = key
        self._write(
            f"任务忙碌（{_BUSY_ZH[cause]}），本帧未进入候选扫描",
            [("stage", "gate"), ("reason", "busy"), ("ctx", "patrol"), ("cause", cause)],
        )

    def close(self) -> None:
        """Report rate-limited records that no later line has mentioned yet."""
        if self._dropped:
            self._log(f"{_PREFIX} 限流省略 {self._dropped} 条记录｜reason=rate_limited dropped={self._dropped}")
            self._dropped = 0

    def _rejection(self, rejection: InlandRejection) -> _FishRecord:
        fish = rejection.fish
        match rejection.reason:
            case "quality":
                quality = _QUALITY_ZH.get(self._quality, self._quality)
                return _FishRecord(fish, "filter", "quality", f"未抛竿·粗筛：品质过滤（{quality}）")
            case "min_y":
                return _FishRecord(
                    fish, "filter", "min_y", f"未抛竿·粗筛：位置过高（y={fish.cy:.0f} < {INLAND_FISH_MIN_Y:.0f}）"
                )
            case "max_dist":
                return _FishRecord(
                    fish,
                    "filter",
                    "max_dist",
                    f"未抛竿·粗筛：距离过远（{fish.dist_to_player:.0f}px > {INLAND_FISH_MAX_DIST_PX:.0f}px）",
                )
            case "skip_zone":
                left = rejection.skip_left_s or 0.0
                return _FishRecord(
                    fish,
                    "filter",
                    "skip_zone",
                    f"未抛竿·粗筛：位于失败跳过区（剩余 {left:.1f}s）",
                    (("skip_left", f"{left:.1f}"),),
                )
            case "land_barrier":
                return _FishRecord(fish, "ready", "land_barrier", "未抛竿·就绪判定：与角色之间隔着陆地")
            case "ready_band":
                return _FishRecord(
                    fish,
                    "ready",
                    "ready_band",
                    f"未抛竿·就绪判定：不在抛竿带（y={fish.cy:.0f}，距 {fish.dist_to_player:.0f}px）",
                )
            case _ as unreachable:
                assert_never(unreachable)

    def _recast_records(
        self,
        recast: RouteRecast,
        dropped: Sequence[FishShadow],
        *,
        expired: bool,
        now: float,
        walk_s: float,
    ) -> list[_FishRecord]:
        tracked = (
            ("tracked", f"{max(0.0, now - recast.started_at):.1f}"),
            ("walked", f"{max(0.0, walk_s - recast.start_walk):.1f}"),
        )
        target = recast.target
        records: list[_FishRecord] = []
        for fish in dropped:
            if expired:
                records.append(
                    _FishRecord(fish, "recast", "recast_expired", "未抛竿·越界追踪：追踪结束的这一帧不抛竿", tracked)
                )
            elif fish is target:
                records.append(
                    _FishRecord(
                        fish,
                        "recast",
                        "recast_waiting",
                        f"未抛竿·越界追踪：原目标还没走近（起始距 {recast.start_distance:.0f}px）",
                        (("start_dist", f"{recast.start_distance:.0f}"), *tracked),
                    )
                )
            else:
                records.append(
                    _FishRecord(
                        fish,
                        "recast",
                        "recast_exclusive",
                        f"未抛竿·越界追踪：只允许原目标（{_xy(target)}）",
                        (("target", _xy(target)), *tracked),
                    )
                )
        return records

    def _outranked(self, fish: FishShadow, selected: FishShadow, rank: int) -> _FishRecord:
        return _FishRecord(
            fish,
            "select",
            "lower_priority",
            f"未抛竿·候选排序：优先级低于当前目标（{_xy(selected)}）",
            (
                ("selected", _xy(selected)),
                ("rank", str(rank)),
                ("prio", _priority(fish, self._quality)),
                ("selected_prio", _priority(selected, self._quality)),
            ),
        )

    def _emit_fish(self, ctx: AuditContext, records: Sequence[_FishRecord], frame: str | None) -> None:
        for record in self._fresh(records):
            fields = [
                ("stage", record.stage),
                ("reason", record.reason),
                ("ctx", ctx),
                *_fish_fields(record.fish),
                ("quality", self._quality),
            ]
            if frame is not None:
                fields.append(("frame", frame))
            fields.extend(record.extra)
            self._write(record.summary, fields)

    def _fresh(self, records: Sequence[_FishRecord]) -> list[_FishRecord]:
        """Match records to tracked fish and keep those whose fish is new or whose reason changed."""
        now = self._clock()
        self._tracks = [t for t in self._tracks if now - t.seen_at <= AUDIT_TRACK_TTL_S]
        claimed: set[int] = set()
        fresh: list[_FishRecord] = []
        for record in records:
            fish = record.fish
            best: int | None = None
            best_gap = AUDIT_TRACK_MATCH_PX
            for idx, track in enumerate(self._tracks):
                if idx in claimed or track.is_gold != fish.is_gold:
                    continue
                gap = math.hypot(track.x - fish.cx, track.y - fish.cy)
                if gap <= best_gap:
                    best, best_gap = idx, gap
            if best is None:
                self._tracks.append(_Track(fish.cx, fish.cy, fish.is_gold, record.key, now))
                claimed.add(len(self._tracks) - 1)
                fresh.append(record)
                continue
            claimed.add(best)
            track = self._tracks[best]
            track.x, track.y, track.seen_at = fish.cx, fish.cy, now
            if track.key != record.key:
                track.key = record.key
                fresh.append(record)
        return fresh

    def _write(self, summary: str, fields: Sequence[tuple[str, str]]) -> None:
        now = self._clock()
        if now - self._window_start >= AUDIT_RATE_WINDOW_S:
            self._window_start = now
            self._window_lines = 0
        if self._window_lines >= AUDIT_RATE_MAX_LINES:
            self._dropped += 1
            return
        self._window_lines += 1
        tail = list(fields)
        if self._dropped:
            summary = f"{summary}（此前限流省略 {self._dropped} 条）"
            tail.append(("dropped", str(self._dropped)))
            self._dropped = 0
        kv = " ".join(f"{key}={value}" for key, value in tail)
        self._log(f"{_PREFIX} {summary}｜{kv}")

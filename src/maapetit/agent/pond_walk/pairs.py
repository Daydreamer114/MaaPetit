"""Frame-pair diagnostics for the walk model's log (#768): what came of each pair of consecutive frames, how far
apart they were taken, how well the ground matched, and why a pair was not measured.

A frame is a "near" frame (`probe`) when the calibration task took it for the walk model alone, close before the
patrol's own frame; a pair starting at one is a near pair, the rest are patrol pairs.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import statistics
from typing import Literal

from maapetit.agent.pond_walk.model import Gait
from maapetit.agent.pond_walk.report import GAIT_LABELS
from maapetit.agent.pond_walk.vision import GroundShift, ShiftDiagnostics, ShiftFailure

PairOutcome = Literal["measured", "wrapped", "unmeasured"]
# Why a pair was not measured: the ground (`ShiftFailure`), a shift too poor or turning more than the camera was
# heard to, or a camera turn or pitch change between the frames too large to follow.
PairFailure = Literal["texture", "match", "unresolved", "neighbour", "quality", "rotation", "turn", "pitch"]
# Mean gray-level difference (0-255) of two frames' ground under which they show the same picture.
SAME_FRAME_DIFF = 0.5
# Patch score and quality limits the log quotes (`vision._MIN_SCORE`, `tracker.MIN_SHIFT_QUALITY`).
MIN_PATCH_SCORE = 0.62
MIN_PATCHES = 3
# Samples kept for the medians of the summary.
_KEEP = 4096


@dataclass
class PairNote:
    """One frame pair: when each frame was captured (`t_a`, `t_b`; `capture_*`: how long the capture took, when
    the caller said), whether each was a near frame, the keys and gait, the steady stretch it belongs to, the
    shift expected (forward px) and how sure, and what came of it."""

    t_a: float
    t_b: float
    probe_a: bool
    probe_b: bool
    capture_a: float | None
    capture_b: float | None
    held: bool
    gait: Gait
    paused: bool = False
    steady: Gait | None = None
    pred_px: float | None = None
    sigma_px: float | None = None
    alias_limit_px: float | None = None
    led: bool = False
    shift: GroundShift | None = None
    diag: ShiftDiagnostics | None = None
    outcome: PairOutcome = "unmeasured"
    reason: PairFailure | None = None
    turn: tuple[float, bool] | None = None  # camera turn heard between the frames, and whether in degrees
    rotation: tuple[float, float] | None = None  # the ground's swing and the camera turn heard (deg)

    @property
    def near(self) -> bool:
        return self.probe_a

    @property
    def dt(self) -> float:
        return self.t_b - self.t_a

    @property
    def same_picture(self) -> bool:
        diag = self.diag
        return diag is not None and diag.frame_diff is not None and diag.frame_diff < SAME_FRAME_DIFF


def _ms(seconds: float | None) -> str:
    return "?" if seconds is None else f"{seconds * 1000.0:.0f}ms"


def _match_text(diag: ShiftDiagnostics) -> str:
    return f"{diag.patches} 块地面里 {diag.matched} 块对上" + (
        f"，分数中位数 {diag.median_score:.2f}" if diag.median_score is not None else ""
    )


def _missed_text(diag: ShiftDiagnostics) -> str:
    """The patches that did not match, by why."""
    parts = []
    if diag.low_score:
        parts.append(f"分数低于 {MIN_PATCH_SCORE:.2f} 的 {diag.low_score} 块")
    if diag.double_peak:
        parts.append(f"搜索窗口里有两个差不多高的峰（一格之内花纹重复）的 {diag.double_peak} 块")
    if diag.off_ground:
        parts.append(f"落到可用地面以外的 {diag.off_ground} 块")
    return "；没对上的：" + "，".join(parts) if parts else ""


def match_cause(diag: ShiftDiagnostics | None) -> str:
    """Of the patches that did not match, the main cause: `"low"`, `"double"`, `"off"`, or `"inconsistent"`
    (enough matched, but their shifts disagree)."""
    if diag is None:
        return "low"
    if diag.matched >= MIN_PATCHES:
        return "inconsistent"
    counts = {"low": diag.low_score, "double": diag.double_peak, "off": diag.off_ground}
    return max(counts, key=lambda key: counts[key])


def _alias_pair(diag: ShiftDiagnostics | None) -> str:
    if diag is None or diag.alias_scores is None:
        return ""
    here, other = diag.alias_scores
    return f"本格 {here:.2f}、相邻整格 {other:.2f}"


def _failure_text(note: PairNote) -> str:
    diag = note.diag
    reason = note.reason
    if reason == "texture" and diag is not None:
        return f"地面纹理不足（有纹理的地面块只有 {diag.patches} 块，至少要 {MIN_PATCHES} 块）"
    if reason == "match" and diag is not None:
        if diag.matched >= MIN_PATCHES:
            return f"对上的地面块位移彼此不一致（{_match_text(diag)}）"
        return f"匹配质量不足（{_match_text(diag)}，至少要 {MIN_PATCHES} 块{_missed_text(diag)}）"
    if reason == "unresolved":
        scores = _alias_pair(diag)
        return f"整格不确定（地砖花纹重复{'：' + scores if scores else ''}；预计不够准，不能按预计取整格）"
    if reason == "neighbour":
        return "换到相邻整格重新匹配时没对上"
    if reason == "quality" and note.shift is not None:
        shift = note.shift
        return f"匹配质量 {shift.quality:.2f} 低于 0.35（{shift.patches} 块对上）"
    if reason == "rotation" and note.rotation is not None:
        swing, heard = note.rotation
        return f"地面转了 {swing:.1f}°，听到的镜头转动是 {heard:.1f}°，对不上"
    if reason == "turn" and note.turn is not None:
        amount, in_deg = note.turn
        return f"两帧之间镜头转了 {amount:.1f}°，超过 6°" if in_deg else f"两帧之间镜头转了 {amount:.0f}px，超过 60px"
    if reason == "pitch":
        return "两帧之间镜头俯仰变了"
    return "原因不明"


def _measured_text(note: PairNote) -> str:
    shift = note.shift
    diag = note.diag
    if shift is None:
        return ""
    match = f"匹配质量 {shift.quality:.2f}" + (f"（{_match_text(diag)}）" if diag is not None else "")
    scores = _alias_pair(diag)
    if note.outcome == "wrapped":
        return (
            f"整格待定：读作前移 {shift.dy:.0f}px（横向 {abs(shift.dx):.0f}px，离预计最近的一个；地砖花纹重复，"
            f"相差整格的同样对得上{'：' + scores if scores else ''}），{match}，留给匀速段按速度补齐整格"
        )
    text = f"前移 {shift.dy:.0f}px（横向 {abs(shift.dx):.0f}px），{match}"
    if shift.realigned:
        text += f"；相邻整格明显更像（{scores}），按画面挪了一整格"
    elif shift.ambiguous:
        by = "匀速" if note.led else "预计"
        text += f"；相邻整格同样对得上（{scores}，地砖花纹重复），按{by}取整格"
    elif scores:
        text += f"；相邻整格对不上（{scores}），整格由画面定"
    return "测得" + text


def pair_line(index: int, note: PairNote) -> str:
    """One log line for a frame pair."""
    kind = f"{'近帧' if note.probe_a else '主帧'}→{'近帧' if note.probe_b else '主帧'}"
    capture = ""
    if note.capture_a is not None or note.capture_b is not None:
        capture = f"（截图耗时 {_ms(note.capture_a)}、{_ms(note.capture_b)}）"
    label = GAIT_LABELS[note.gait]
    if note.held:
        state = f"按住 W {label}" + (f"，在{GAIT_LABELS[note.steady]}匀速段内" if note.steady is not None else "")
    else:
        state = "没按 W"
    if note.paused:
        state += "，其间任务暂停过"
    parts = [f"画面对 #{index}（{kind}）：间隔 {note.dt:.3f}s{capture}", state]
    if note.pred_px is not None and note.sigma_px is not None:
        expect = f"预计前移 {note.pred_px:.0f}px（{'按匀速，' if note.led else ''}±{note.sigma_px:.0f}px"
        if note.alias_limit_px is not None:
            ok = note.sigma_px <= note.alias_limit_px
            expect += (
                f"，{'不超过' if ok else '超过'} {note.alias_limit_px:.0f}px：地砖重复时{'能' if ok else '不能'}按预计取整格"
            )
        parts.append(expect + "）")
    parts.append(_measured_text(note) if note.outcome != "unmeasured" else f"未测出：{_failure_text(note)}")
    line = "；".join(parts)
    if note.same_picture and note.diag is not None and note.diag.frame_diff is not None:
        line += f"；两帧几乎一模一样（灰度平均差 {note.diag.frame_diff:.2f}），截图可能没有更新"
    return line + "。"


# Summary wording of the reasons a pair was not measured, in the order listed.
_REASON_LABELS: dict[str, str] = {
    "match:low": "匹配质量不足",
    "match:double": "一格之内花纹重复（窗口里两个峰）",
    "match:off": "落到可用地面以外",
    "match:inconsistent": "对上的块位移不一致",
    "unresolved": "整格不确定",
    "texture": "地面纹理不足",
    "quality": "匹配质量低于 0.35",
    "rotation": "地面转动与镜头不符",
    "turn": "镜头转动过大",
    "pitch": "镜头俯仰变化",
    "neighbour": "换邻格后没对上",
}


def _samples() -> deque[float]:
    return deque(maxlen=_KEEP)


@dataclass
class _KindStats:
    """Near or patrol pairs: how many, what came of them, their spacing and the quality of the shifts found."""

    pairs: int = 0
    measured: int = 0
    wrapped: int = 0
    unmeasured: int = 0
    dts: deque[float] = field(default_factory=_samples)
    qualities: deque[float] = field(default_factory=_samples)


class PairStats:
    """The session's frame pairs, near and patrol, for the summary."""

    def __init__(self) -> None:
        self.count = 0
        self.kinds = {"near": _KindStats(), "patrol": _KindStats()}
        self.reasons: Counter[str] = Counter()
        self.same_pictures = 0
        self.captures: deque[float] = _samples()

    def add_capture(self, capture_s: float | None) -> None:
        if capture_s is not None and capture_s >= 0.0:
            self.captures.append(float(capture_s))

    def add(self, note: PairNote) -> int:
        """Count `note`; its number in the session."""
        self.count += 1
        kind = self.kinds["near" if note.near else "patrol"]
        kind.pairs += 1
        kind.dts.append(note.dt)
        if note.outcome == "measured":
            kind.measured += 1
        elif note.outcome == "wrapped":
            kind.wrapped += 1
        else:
            kind.unmeasured += 1
            reason = note.reason or "match"
            self.reasons[f"match:{match_cause(note.diag)}" if reason == "match" else reason] += 1
        if note.outcome != "unmeasured" and note.shift is not None:
            kind.qualities.append(note.shift.quality)
        self.same_pictures += int(note.same_picture)
        return self.count

    def summary_lines(self) -> list[str]:
        if self.count == 0:
            return []
        parts = []
        for key, name in (("near", "近帧对"), ("patrol", "主帧对")):
            k = self.kinds[key]
            if not k.pairs:
                continue
            dts = sorted(k.dts)
            spacing = f"间隔中位数 {statistics.median(dts):.3f}s"
            if key == "near":
                spacing = f"间隔 {dts[0]:.3f}~{dts[-1]:.3f}s，中位数 {statistics.median(dts):.3f}s"
            text = f"{name} {k.pairs} 对（{spacing}），测出 {k.measured}、只知不足一格 {k.wrapped}、未测出 {k.unmeasured}"
            if k.qualities:
                text += f"，测出的匹配质量中位数 {statistics.median(k.qualities):.2f}"
            parts.append(text)
        lines = ["画面对诊断：" + "；".join(parts) + "。"]
        tail = []
        reasons = [f"{label} {self.reasons[key]}" for key, label in _REASON_LABELS.items() if self.reasons[key]]
        if reasons:
            tail.append("未测出的原因：" + "、".join(reasons))
        if self.same_pictures:
            tail.append(f"两帧几乎一模一样 {self.same_pictures} 次")
        if self.captures:
            caps = sorted(self.captures)
            tail.append(
                f"截图耗时中位数 {_ms(statistics.median(caps))}、最长 {_ms(caps[-1])}（{len(caps)} 帧）"
            )
        if tail:
            lines.append("；".join(tail) + "。")
        return lines


__all__ = ["SAME_FRAME_DIFF", "PairFailure", "PairNote", "PairOutcome", "PairStats", "match_cause", "pair_line"]

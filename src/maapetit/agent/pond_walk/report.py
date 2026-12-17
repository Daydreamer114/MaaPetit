"""Log lines for the pond walk model (issue #768): per-run records, error statistics and a saved profile.

All of it goes to the log file only (`runtime.log(..., detail=True)`), for testers tuning the model.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
import statistics

from maapetit.agent.pond_walk.model import GAITS, describe_gait
from maapetit.agent.pond_walk.profile import CATEGORY_LABELS, ErrorStat, PondWalkProfile, ViewSignature, cruise_spread

# Release-to-stop feedback tags reported through `PondWalkTracker.note_release`.
RELEASE_LABELS: dict[str, str] = {
    "brake_fish": "见鱼刹车",
    "brake_corner": "拐点刹车",
}
GAIT_LABELS: dict[str, str] = {"walk": "步行", "sprint": "奔跑"}
# A first press turning the character at least this far (deg) is noted in its run line.
TURN_NOTE_DEG = 10.0
# Why a start-to-stop run was not scored or learned from (`_Run.flags` in the tracker).
FLAG_LABELS: dict[str, str] = {
    "timeline": "按键时间线不完整",
    "gait": "中途切换步态",
    "direction": "中途改变方向",
    "pause": "任务暂停",
    "external": "钓鱼等外部动作",
    "blocked": "被挡住",
}


def run_line(
    index: int,
    *,
    category: str,
    gaits: Sequence[str],
    presses: int,
    hold_s: float,
    short: bool,
    start_s: float,
    turn_deg: float | None = 0.0,
    frames: int | None = None,
    measured_px: float | None,
    predicted_px: float | None,
    relative: float | None,
    not_scored: str | None,
    learned: bool,
) -> str:
    """One start-to-stop run: what was pressed, how far it went against the model, and whether it was learned.

    `turn_deg`: how far the first press had to turn the character (`None`: not known); `frames`: ground shifts
    measured during the run.
    """
    label = CATEGORY_LABELS.get(category, category)
    gait = "→".join(GAIT_LABELS.get(g, g) for g in gaits)
    hold = f"按住 {hold_s:.2f}s" if presses <= 1 else f"按 {presses} 次共 {hold_s:.2f}s"
    if short:
        hold += "（短按，未到匀速）"
    if turn_deg is None:
        hold += "，起步朝向未知"
    elif turn_deg >= TURN_NOTE_DEG:
        hold += f"，起步先转身 {turn_deg:.0f}°"
    if frames is not None:
        hold += f"，测得 {frames} 段地面位移"
    if measured_px is not None and predicted_px is not None:
        outcome = f"实测 {measured_px:.0f}px，预测 {predicted_px:.0f}px，误差 {measured_px - predicted_px:+.0f}px"
        if relative is not None:
            outcome += f"（相对 {relative * 100:.0f}%）"
    else:
        outcome = f"不计误差（{not_scored or '未测出'}）"
    return f"走路起停 #{index}（{label}，{gait}）：起于 +{start_s:.2f}s，{hold}；{outcome}；{'已学习' if learned else '不学习'}。"


def cruise_sample_line(
    index: int,
    gait: str,
    *,
    seconds: float,
    tiles: float,
    pairs: int,
    restored: int,
    px_per_tile: float,
    kept: int,
    median_speed: float,
    confidence: float,
    ready: float,
    together: int = 0,
) -> str:
    """One steady stretch taken: how long, how far, how fast, and where the gait's cruise speed stands now.

    `restored`: pairs whose whole tiles the speed found restored; `together`: other stretches whose pairs that
    speed was found with (stretches left over for want of a unique speed of their own).
    """
    label = GAIT_LABELS.get(gait, gait)
    speed = tiles / seconds if seconds > 0 else 0.0
    measured = f"测得 {pairs} 对画面位移"
    if restored:
        measured += f"，其中 {restored} 对地砖纹理重复、按求出的速度补齐整格"
    if together:
        measured += f"；速度与另外 {together} 段直道一起求出"
    if confidence >= ready:
        state = "可用"
    elif kept < 2:
        state = "还需再测一段速度一致的直道"
    else:
        state = "各段速度相差较大，需要再多测几段"
    return (
        f"{label}匀速 #{index}：{seconds:.2f}s 走了 {tiles * px_per_tile:.0f}px（{tiles:.2f} 格，{measured}），"
        f"速度 {speed * px_per_tile:.0f}px/s（{speed:.2f} 格/s）；档案里{label}匀速段共 {kept} 段，中位数 "
        f"{median_speed * px_per_tile:.0f}px/s（{median_speed:.2f} 格/s），已作为{label}匀速，置信度 {confidence:.2f}"
        f"（{state}）。"
    )


def cruise_text(samples: Mapping[str, Sequence[tuple[float, float]]], *, px_per_tile: float) -> str:
    """Steady stretches `(seconds, tiles)` per gait: how many, how long, their median speed and spread."""
    parts = []
    for gait in GAITS:
        label = GAIT_LABELS[gait]
        kept = [(s, t) for s, t in samples.get(gait, ()) if s > 0]
        if not kept:
            parts.append(f"{label} 0 段")
            continue
        speeds = [t / s for s, t in kept]
        mid = statistics.median(speeds)
        lengths = [s for s, _ in kept]
        detail = f"每段 {min(lengths):.1f}~{max(lengths):.1f}s，中位数 {mid * px_per_tile:.0f}px/s（{mid:.2f} 格/s）"
        spread = cruise_spread(speeds)
        if spread is not None:
            detail += f"，离散 {spread * 100:.1f}%"
        parts.append(f"{label} {len(kept)} 段（{detail}）")
    return "、".join(parts)


def release_line(tag: str, *, predicted_px: float, measured_px: float | None, reason: str | None = None) -> str:
    """One release-to-stop measurement (#770's brakes): the predicted glide against the measured one."""
    label = RELEASE_LABELS.get(tag, tag)
    if measured_px is None:
        return f"走路松键停点（{label}）：预测滑行 {predicted_px:.0f}px，量不出（{reason or '原因未知'}）。"
    return (
        f"走路松键停点（{label}）：预测滑行 {predicted_px:.0f}px，实测 {measured_px:.0f}px，"
        f"误差 {measured_px - predicted_px:+.0f}px。"
    )


def flag_text(flags: Iterable[str]) -> str:
    return "、".join(FLAG_LABELS[f] for f in sorted(flags) if f in FLAG_LABELS)


def view_line(view: ViewSignature, *, lattice_scale: float | None, cam_px_per_deg: float | None) -> str:
    width, height = view.content_size
    parts = [f"游戏分辨率 {width}×{height}", "镜头俯视到底", f"地砖 {view.tile_px[0]:.0f}×{view.tile_px[1]:.0f}px"]
    if lattice_scale is not None:
        parts.append(f"实测格距比例 {lattice_scale:.3f}")
    if cam_px_per_deg is not None:
        parts.append(f"转镜头 {cam_px_per_deg:.1f}px/度")
    return "视角：" + "，".join(parts) + "。"


def error_lines(errors: Mapping[str, ErrorStat], release_errors: Mapping[str, ErrorStat]) -> list[str]:
    """Start-to-stop errors by run category, then release-to-stop errors by tag."""
    lines: list[str] = []
    parts = []
    for key, label in CATEGORY_LABELS.items():
        stat = errors.get(key)
        if stat is None or stat.count == 0:
            continue
        parts.append(f"{label} {stat.count} 段、平均 {stat.mean:+.0f}px、90% 在 ±{stat.recent_p90_abs:.0f}px 内")
    if parts:
        lines.append("起停位移误差（实测 − 预测）：" + "；".join(parts) + "。")
    for tag, stat in sorted(release_errors.items()):
        if stat.count == 0:
            continue
        label = RELEASE_LABELS.get(tag, tag)
        lines.append(f"松键停点（{label}）：{stat.count} 次，平均误差 {stat.mean:+.0f}px，平均绝对误差 {stat.mae:.0f}px。")
    return lines


def confidence_text(confidence: Mapping[str, float], *, ready: float) -> str:
    parts = []
    for gait in GAITS:
        value = float(confidence.get(gait, 0.0))
        state = "可用" if value >= ready else f"不足 {ready:.2f}，暂不使用"
        parts.append(f"{GAIT_LABELS[gait]} {value:.2f}（{state}）")
    return "、".join(parts)


def profile_report_lines(profile: PondWalkProfile, *, ready: float, path: Path | None = None) -> list[str]:
    """What a saved profile holds, for the calibration task's view action."""
    view = profile.view
    width, height = view.content_size
    per_tile = view.tile_px[1]
    params = profile.params
    lines = [
        f"走路标定档案（{width}×{height}）：更新于 {profile.updated_at or '未知'}，共 {profile.sessions} 次会话；"
        f"学过的起停 步行 {int(profile.runs.get('walk', 0))} 段、奔跑 {int(profile.runs.get('sprint', 0))} 段，"
        f"剔除异常 {profile.outlier_runs} 段。",
        f"匀速段（取中位数作匀速）：{cruise_text(profile.cruise, px_per_tile=per_tile)}。",
        f"步行：{describe_gait(params.walk, px_per_tile=per_tile)}。",
        f"奔跑：{describe_gait(params.sprint, px_per_tile=per_tile)}。",
        f"转身 180° 约 {params.turn_s_per_180 * 1000:.0f}ms，横移速度比例 {params.side_scale:.2f}。",
        f"置信度：{confidence_text(profile.confidence, ready=ready)}。",
    ]
    lines.extend(error_lines(profile.errors, profile.release_errors))
    lines.append(view_line(view, lattice_scale=view.lattice_scale, cam_px_per_deg=profile.cam_px_per_deg))
    if path is not None:
        lines.append(f"档案位置：{path}")
    return lines


__all__ = [
    "FLAG_LABELS",
    "GAIT_LABELS",
    "RELEASE_LABELS",
    "confidence_text",
    "cruise_sample_line",
    "cruise_text",
    "error_lines",
    "flag_text",
    "profile_report_lines",
    "release_line",
    "run_line",
    "view_line",
]

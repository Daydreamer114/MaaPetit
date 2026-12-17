"""Log lines for the pond walk model (issue #768): error statistics and a saved profile."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from maapetit.agent.pond_walk.model import GAITS, describe_gait
from maapetit.agent.pond_walk.profile import CATEGORY_LABELS, ErrorStat, PondWalkProfile

# Release-to-stop feedback tags reported through `PondWalkTracker.note_release`.
RELEASE_LABELS: dict[str, str] = {
    "brake_fish": "见鱼刹车",
    "brake_corner": "拐点刹车",
}
GAIT_LABELS: dict[str, str] = {"walk": "步行", "sprint": "奔跑"}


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
        f"步行：{describe_gait(params.walk, px_per_tile=per_tile)}。",
        f"奔跑：{describe_gait(params.sprint, px_per_tile=per_tile)}。",
        f"转身 180° 约 {params.turn_s_per_180 * 1000:.0f}ms，横移速度比例 {params.side_scale:.2f}。",
        f"置信度：{confidence_text(profile.confidence, ready=ready)}。",
    ]
    lines.extend(error_lines(profile.errors, profile.release_errors))
    view_parts = [f"游戏分辨率 {width}×{height}", "镜头俯视到底", f"地砖 {view.tile_px[0]:.0f}×{view.tile_px[1]:.0f}px"]
    if view.lattice_scale is not None:
        view_parts.append(f"实测格距比例 {view.lattice_scale:.3f}")
    if profile.cam_px_per_deg is not None:
        view_parts.append(f"转镜头 {profile.cam_px_per_deg:.1f}px/度")
    lines.append("视角：" + "，".join(view_parts) + "。")
    if path is not None:
        lines.append(f"档案位置：{path}")
    return lines


__all__ = ["GAIT_LABELS", "RELEASE_LABELS", "confidence_text", "error_lines", "profile_report_lines"]

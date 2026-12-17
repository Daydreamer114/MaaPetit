"""Ground shift between two top-down frames, and white-line readings for the pond walk model (issue #768).

The shift is measured on ground patches only: the HUD, the character (its sprite and outfit zone) and, when the
segmenter gives one, the pond water (animated, fish shadows moving) are left out. Each patch of the earlier
frame is searched for in the later one around the expected shift, which keeps the search window smaller than a
tile so a repetitive ground texture cannot alias by a whole tile. A robust affine fit over the matched patches
gives the shift under the character; its rotation part flags a camera turn the tracker did not hear about.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np
import numpy.typing as npt

from maapetit.agent.img_types import Frame
from maapetit.agent.navigation.line_contour import LineContour2DPlan, white_line_corner_ahead_px
from maapetit.agent.tree_chopping_vision import PLAYER_TILE_CENTER_XY

REF_W, REF_H = 1280, 720
WORK_W, WORK_H = 640, 360
_SCALE = REF_W / WORK_W
# Ground area worth matching (1280x720): below the top HUD band, above the bottom bar.
_VALID_BOX = (40, 118, 1240, 612)
# The character's sprite and outfit zone (`line_contour`'s untrusted zone, widened) and the HUD corners.
_PLAYER_BOX = (556, 262, 724, 504)
_HUD_BOXES: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 190, 115),
    (742, 0, 1280, 110),
    (1100, 518, 1280, 720),
    (0, 612, 218, 720),
)
PATCH_W, PATCH_H = 44, 34  # work px (88 x 68 screen px, about one tile)
_GRID_X = (40, 96, 152, 208, 264, 376, 432, 488, 544, 600)
_GRID_Y = (78, 118, 158, 198, 238, 278)
_MAX_PATCHES = 12
# Once the whole-view correlation agrees with the expected shift, patches are searched this close to it.
_REFINE_RADIUS_PX = 18.0
_MIN_TEXTURE = 4.0
_MIN_SCORE = 0.62
_MIN_MARGIN = 0.05
_INLIER_PX = 6.0


@dataclass(frozen=True)
class FramePrep:
    """A frame reduced for matching: half-resolution gray and the usable-ground mask."""

    gray: npt.NDArray[np.float32]
    valid: npt.NDArray[np.bool_]


@dataclass(frozen=True)
class GroundShift:
    """How far the ground moved on screen from the earlier frame to the later one (1280x720 px).

    `rotation_deg` is the camera turn the ground's swing implies (right positive).
    """

    dx: float
    dy: float
    rotation_deg: float
    quality: float
    patches: int
    residual_px: float


def _box(mask: npt.NDArray[np.bool_], box: tuple[int, int, int, int], value: bool) -> None:
    x0, y0, x1, y1 = box
    mask[
        max(0, int(y0 / _SCALE)) : min(WORK_H, int(math.ceil(y1 / _SCALE))),
        max(0, int(x0 / _SCALE)) : min(WORK_W, int(math.ceil(x1 / _SCALE))),
    ] = value


def prepare_frame(frame: Frame | None, water_mask: Frame | None = None) -> FramePrep | None:
    if frame is None or frame.ndim < 2 or frame.size == 0:
        return None
    if frame.ndim == 3 and frame.shape[2] >= 3:
        gray = cv2.cvtColor(np.ascontiguousarray(frame[:, :, :3]), cv2.COLOR_BGR2GRAY)
    else:
        gray = frame if frame.ndim == 2 else frame[:, :, 0]
    small = cv2.resize(gray, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    valid = np.zeros((WORK_H, WORK_W), dtype=bool)
    _box(valid, _VALID_BOX, True)
    _box(valid, _PLAYER_BOX, False)
    for hud in _HUD_BOXES:
        _box(valid, hud, False)
    if water_mask is not None and water_mask.ndim >= 2 and water_mask.size > 0:
        wm = (np.asarray(water_mask) > 0).astype(np.uint8)
        if wm.ndim == 3:
            wm = wm[:, :, 0]
        wm = cv2.resize(wm, (WORK_W, WORK_H), interpolation=cv2.INTER_NEAREST)
        wm = cv2.dilate(wm, np.ones((5, 5), np.uint8))
        valid &= wm == 0
    return FramePrep(small, valid)


def _coarse_shift(prev: FramePrep, cur: FramePrep) -> tuple[float, float, float]:
    """Whole-view phase correlation (screen px) and its response; masked areas are flattened first."""
    both = prev.valid & cur.valid
    if int(both.sum()) < 2000:
        return (0.0, 0.0, 0.0)
    y0, y1 = int(_VALID_BOX[1] / _SCALE), int(_VALID_BOX[3] / _SCALE)
    x0, x1 = int(_VALID_BOX[0] / _SCALE), int(_VALID_BOX[2] / _SCALE)

    def _flat(p: FramePrep) -> npt.NDArray[np.float32]:
        crop = p.gray[y0:y1, x0:x1].copy()
        mask = p.valid[y0:y1, x0:x1]
        mean = float(crop[mask].mean()) if mask.any() else float(crop.mean())
        crop[~mask] = mean
        return crop

    # A quarter of the screen resolution is plenty for a first guess the patches then refine.
    a, b = cv2.pyrDown(_flat(prev)), cv2.pyrDown(_flat(cur))
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (sx, sy), response = cv2.phaseCorrelate(a, b, window=win)
    if not (math.isfinite(sx) and math.isfinite(sy)):
        return (0.0, 0.0, 0.0)
    return (float(sx) * 2.0 * _SCALE, float(sy) * 2.0 * _SCALE, float(response))


def _subpixel(res: npt.NDArray[np.float32], x: int, y: int) -> tuple[float, float]:
    def _peak(m1: float, c: float, p1: float) -> float:
        den = m1 - 2.0 * c + p1
        if abs(den) < 1e-9:
            return 0.0
        return max(-0.5, min(0.5, 0.5 * (m1 - p1) / den))

    h, w = res.shape
    ox = _peak(float(res[y, x - 1]), float(res[y, x]), float(res[y, x + 1])) if 0 < x < w - 1 else 0.0
    oy = _peak(float(res[y - 1, x]), float(res[y, x]), float(res[y + 1, x])) if 0 < y < h - 1 else 0.0
    return (x + ox, y + oy)


def _match_patches(
    prev: FramePrep,
    cur: FramePrep,
    center: tuple[float, float],
    radius_px: float,
) -> list[tuple[float, float, float, float, float]]:
    """`(cx, cy, u, v, score)` per matched patch, screen px; `(u, v)` is the patch's shift."""
    r = max(3, int(math.ceil(radius_px / _SCALE)))
    cdx, cdy = center[0] / _SCALE, center[1] / _SCALE
    candidates: list[tuple[float, int, int]] = []
    for gy in _GRID_Y:
        for gx in _GRID_X:
            x0, y0 = gx - PATCH_W // 2, gy - PATCH_H // 2
            if x0 < 0 or y0 < 0 or x0 + PATCH_W > WORK_W or y0 + PATCH_H > WORK_H:
                continue
            if float(prev.valid[y0 : y0 + PATCH_H, x0 : x0 + PATCH_W].mean()) < 0.92:
                continue
            patch = prev.gray[y0 : y0 + PATCH_H, x0 : x0 + PATCH_W]
            texture = float(patch.std())
            if texture < _MIN_TEXTURE:
                continue
            candidates.append((texture, x0, y0))
    candidates.sort(reverse=True)
    out: list[tuple[float, float, float, float, float]] = []
    for _, x0, y0 in candidates[:_MAX_PATCHES]:
        sx0 = int(math.floor(x0 + cdx)) - r
        sy0 = int(math.floor(y0 + cdy)) - r
        sx1 = sx0 + PATCH_W + 2 * r + 1
        sy1 = sy0 + PATCH_H + 2 * r + 1
        cx0, cy0 = max(0, sx0), max(0, sy0)
        cx1, cy1 = min(WORK_W, sx1), min(WORK_H, sy1)
        if cx1 - cx0 < PATCH_W + 4 or cy1 - cy0 < PATCH_H + 4:
            continue
        window = cur.gray[cy0:cy1, cx0:cx1]
        patch = prev.gray[y0 : y0 + PATCH_H, x0 : x0 + PATCH_W]
        res = np.asarray(cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED), dtype=np.float32)
        _, best, _, loc = cv2.minMaxLoc(res)
        if not math.isfinite(best) or best < _MIN_SCORE:
            continue
        bx, by = int(loc[0]), int(loc[1])
        # A second peak almost as good (repetitive texture, a featureless strip) makes the match ambiguous.
        suppressed = res.copy()
        suppressed[max(0, by - 4) : by + 5, max(0, bx - 4) : bx + 5] = -1.0
        second = float(suppressed.max()) if suppressed.size else -1.0
        if best - second < _MIN_MARGIN:
            continue
        mx, my = _subpixel(res, bx, by)
        tx, ty = cx0 + mx, cy0 + my
        ix, iy = int(round(tx)), int(round(ty))
        landing = cur.valid[max(0, iy) : iy + PATCH_H, max(0, ix) : ix + PATCH_W]
        if landing.size == 0 or float(landing.mean()) < 0.75:
            continue
        u, v = (tx - x0) * _SCALE, (ty - y0) * _SCALE
        out.append(((x0 + PATCH_W / 2.0) * _SCALE, (y0 + PATCH_H / 2.0) * _SCALE, u, v, float(best)))
    return out


def _robust_affine(
    pts: list[tuple[float, float, float, float, float]],
    origin: tuple[float, float],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_], float] | None:
    """IRLS affine displacement field `u = a0 + a1 X + a2 Y`, `v = b0 + b1 X + b2 Y` around `origin`."""
    arr = np.asarray(pts, dtype=np.float64)
    x = arr[:, 0] - origin[0]
    y = arr[:, 1] - origin[1]
    design = np.stack([np.ones_like(x), x / 100.0, y / 100.0], axis=1)
    u, v = arr[:, 2], arr[:, 3]
    w = arr[:, 4].copy()
    coef_u = coef_v = np.zeros(3)
    for _ in range(6):
        sw = np.sqrt(np.maximum(w, 1e-6))
        try:
            coef_u = np.linalg.lstsq(design * sw[:, None], u * sw, rcond=None)[0]
            coef_v = np.linalg.lstsq(design * sw[:, None], v * sw, rcond=None)[0]
        except np.linalg.LinAlgError:
            return None
        res = np.hypot(u - design @ coef_u, v - design @ coef_v)
        w = arr[:, 4] * np.where(res <= 3.0, 1.0, 3.0 / np.maximum(res, 1e-6))
    res = np.hypot(u - design @ coef_u, v - design @ coef_v)
    inliers = res <= _INLIER_PX
    rms = float(np.sqrt(np.mean(res[inliers] ** 2))) if inliers.any() else float("inf")
    return (np.concatenate([coef_u, coef_v]), inliers, rms)


def measure_ground_shift(
    prev: FramePrep,
    cur: FramePrep,
    *,
    predicted: tuple[float, float] = (0.0, 0.0),
    search_px: float = 60.0,
    tile_px: tuple[float, float] = (100.0, 75.0),
    min_patches: int = 3,
) -> GroundShift | None:
    """Ground shift from `prev` to `cur`, searched within `search_px` of `predicted`; `None` when unclear."""
    radius = max(12.0, min(110.0, float(search_px)))
    center = (float(predicted[0]), float(predicted[1]))
    if radius > _REFINE_RADIUS_PX:
        cdx, cdy, response = _coarse_shift(prev, cur)
        if response >= 0.06 and math.hypot(cdx - center[0], cdy - center[1]) <= radius + 20.0:
            center, radius = (cdx, cdy), _REFINE_RADIUS_PX
    pts = _match_patches(prev, cur, center, radius)
    if len(pts) < max(2, min_patches):
        return None
    origin = (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1]))
    if len(pts) >= 4:
        fitted = _robust_affine(pts, origin)
        if fitted is None:
            return None
        coef, inliers, rms = fitted
        n_in = int(inliers.sum())
        if n_in < min_patches:
            return None
        if n_in < len(pts):
            refit = _robust_affine([p for p, ok in zip(pts, inliers) if ok], origin)
            if refit is not None and int(refit[1].sum()) >= min_patches:
                coef, _, rms = refit
        a0, a2, b0, b1 = float(coef[0]), float(coef[2]) / 100.0, float(coef[3]), float(coef[4]) / 100.0
        sx, sy = tile_px
        # Turning the camera right by `phi` swings the ground round the character: `u = (sx/sy) phi Y`,
        # `v = -(sy/sx) phi X` (screen y down). `rot` is that camera turn, right positive.
        rot = math.degrees(0.5 * (a2 * sy / sx - b1 * sx / sy))
        scores = [p[4] for p, ok in zip(pts, inliers) if ok]
        quality = min(1.0, n_in / 6.0) * (sum(scores) / len(scores))
        return GroundShift(a0, b0, rot, quality, n_in, rms)
    us = sorted(p[2] for p in pts)
    vs = sorted(p[3] for p in pts)
    mu, mv = us[len(us) // 2], vs[len(vs) // 2]
    spread = max(max(abs(p[2] - mu), abs(p[3] - mv)) for p in pts)
    if spread > 4.0:
        return None
    quality = min(1.0, len(pts) / 6.0) * (sum(p[4] for p in pts) / len(pts))
    return GroundShift(mu, mv, 0.0, quality, len(pts), spread)


def signed_line_offset_px(plan: LineContour2DPlan) -> float | None:
    """The character's offset from the white line across the screen (+: it stands right of the line).

    Only on a leg running up the screen, where the line's entry point near the feet is beside the character.
    """
    if not plan.found or plan.at_dead_end or abs(float(plan.bearing_deg)) > 25.0:
        return None
    dist = float(plan.dist_to_line_px)
    if not math.isfinite(dist) or dist > 160.0:
        return None
    seed_x = float(plan.seed_xy[0])
    if abs(seed_x - PLAYER_TILE_CENTER_XY[0]) < 2.0 or dist < 2.0:
        return 0.0
    return dist if seed_x < PLAYER_TILE_CENTER_XY[0] else -dist


def corner_ahead_px(plan: LineContour2DPlan) -> float | None:
    try:
        ahead = white_line_corner_ahead_px(plan)
    except (ValueError, ZeroDivisionError):
        return None
    if ahead is None or not math.isfinite(ahead):
        return None
    return float(ahead)


__all__ = [
    "PATCH_H",
    "PATCH_W",
    "FramePrep",
    "GroundShift",
    "corner_ahead_px",
    "measure_ground_shift",
    "prepare_frame",
    "signed_line_offset_px",
]

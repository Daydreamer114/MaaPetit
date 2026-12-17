"""Ground shift between two top-down frames, and white-line readings for the pond walk model (issue #768).

The shift is measured on ground patches only: the HUD, the character (its sprite and outfit zone) and, when the
segmenter gives one, the pond water (animated, fish shadows moving) are left out. A camera turn between the
frames, when known, is undone first by rotating the earlier frame about the character.

The ground is laid in tiles (100 x 75 px on screen), and the farm road and its white-line print repeat tile by
tile: a shift and the same shift plus a whole tile can look alike. Patches are therefore searched for no farther
than `ALIAS_SAFE_FRACTION` of a tile from a center (the expected shift, or a whole-view phase correlation that
agrees with it), so a search window holds one candidate only. The candidate one tile over in every direction is
then scored the same way: one that matches clearly better means the expected shift was a tile off and the ground
says so; several that match about as well mean the ground repeats, and the one nearest the expected shift is
taken only while that expectation is good to well under half a tile; otherwise the shift is known only up to whole
tiles (`GroundShift.unresolved`, returned on request: a steady stretch can still use it, see `cruise`). A robust
affine fit over the matched patches gives the shift under the character; its rotation part flags a camera turn the
tracker did not hear of.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
import statistics
from typing import Literal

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
# Search no farther than this share of a tile (per axis) from a center: a window then holds at most one of the
# shifts a tile-periodic ground cannot tell apart.
ALIAS_SAFE_FRACTION = 0.42
# Median patch score by which a candidate a whole tile away must beat (or trail) the one found to count as
# better (or as just as good).
ALIAS_MARGIN = 0.04
# On repeating ground the expected shift picks the candidate only while its uncertainty is within this share of
# half a tile.
ALIAS_TRUST_FRACTION = 0.5
_ALIAS_PATCHES = 8
_ALIAS_RADIUS_WORK = 3
# How far the camera may face off the tile rows (deg) for the whole-tile check, and how well a neighbour must
# match to overrule the expected shift.
_LATTICE_TILT_DEG = 15.0
_REALIGN_MIN_SCORE = 0.85
# A camera turn smaller than this (deg) is left to the affine fit instead of rotating the earlier frame.
_MIN_DEROTATE_DEG = 0.2


@dataclass(frozen=True)
class FramePrep:
    """A frame reduced for matching: half-resolution gray and the usable-ground mask."""

    gray: npt.NDArray[np.float32]
    valid: npt.NDArray[np.bool_]
    # Integral image of `valid` (a row and a column more): the usable share of any window at once.
    valid_sum: npt.NDArray[np.int32] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "valid_sum", cv2.integral(self.valid.astype(np.uint8)))

    def valid_share(self, x0: int, y0: int, x1: int, y1: int) -> float:
        """The usable share of `valid[y0:y1, x0:x1]`, clipped to the frame (0 when nothing is left)."""
        h, w = self.valid.shape
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        s = self.valid_sum
        total = int(s[y1, x1]) - int(s[y0, x1]) - int(s[y1, x0]) + int(s[y0, x0])
        return total / float((x1 - x0) * (y1 - y0))


@dataclass(frozen=True)
class GroundShift:
    """How far the ground moved on screen from the earlier frame to the later one (1280x720 px).

    `rotation_deg` is the camera turn the ground's swing implies (right positive), the known turn included.
    `ambiguous`: the ground repeats, and a whole tile more or less matched about as well; the expected shift
    chose. `unresolved`: ambiguous, and the expected shift was too unsure to choose: the shift is right only up to
    whole tiles. `realigned`: the ground clearly matched a whole tile away from the expected shift.
    """

    dx: float
    dy: float
    rotation_deg: float
    quality: float
    patches: int
    residual_px: float
    ambiguous: bool = False
    realigned: bool = False
    unresolved: bool = False


# Why `measure_ground_shift` gave no shift: too little textured ground in the earlier frame, too few patches
# matching near the centers searched, the shift known only up to whole tiles (and not asked for), or the whole-tile
# neighbour chosen not matching on its own.
ShiftFailure = Literal["texture", "match", "unresolved", "neighbour"]


@dataclass
class ShiftDiagnostics:
    """What `measure_ground_shift` saw on one frame pair, for the log; filled in when passed.

    `patches`: textured ground patches of the earlier frame to measure with. Of those, in the search the shift came
    from (or the last one tried): `matched`; and the ones left out, for a best score under `_MIN_SCORE`
    (`low_score`), for a second peak about as high in the search window (`double_peak`: the ground repeats within
    it), or for landing off usable ground (`off_ground`). `median_score`: the matched ones' median score. `alias_scores`: the median score at the
    shift found and at the best whole-tile neighbour; `alias_ties`: neighbours that matched about as well (the
    ground repeats tile by tile). `frame_diff`: the mean gray-level difference of the two frames' usable ground
    (about 0: the same picture twice). `reason`: why there is no shift, `None` when there is one.
    """

    patches: int = 0
    matched: int = 0
    low_score: int = 0
    double_peak: int = 0
    off_ground: int = 0
    median_score: float | None = None
    alias_scores: tuple[float, float] | None = None
    alias_ties: int = 0
    frame_diff: float | None = None
    reason: ShiftFailure | None = None


@dataclass
class _MatchTally:
    """How the patches of one search fared (`ShiftDiagnostics`)."""

    low_score: int = 0
    double_peak: int = 0
    off_ground: int = 0
    scores: list[float] = field(default_factory=list)


def _note_tally(diag: ShiftDiagnostics | None, tally: _MatchTally | None) -> None:
    """Put how the patches of a search fared into `diag`."""
    if diag is None or tally is None:
        return
    diag.matched = len(tally.scores)
    diag.low_score, diag.double_peak, diag.off_ground = tally.low_score, tally.double_peak, tally.off_ground
    diag.median_score = float(statistics.median(tally.scores)) if tally.scores else None


def _alias_trusted(prediction_sigma_px: float, tile_px: tuple[float, float]) -> bool:
    """Whether an expected shift this good (px) may choose among candidates a whole tile apart."""
    return float(prediction_sigma_px) <= ALIAS_TRUST_FRACTION * 0.5 * min(float(tile_px[0]), float(tile_px[1]))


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


def _rotated(prep: FramePrep, rotation_deg: float, tile_px: tuple[float, float]) -> FramePrep:
    """`prep` as the camera would see it after turning right by `rotation_deg` (about the character)."""
    phi = math.radians(rotation_deg)
    k = float(tile_px[0]) / float(tile_px[1])
    c, s = math.cos(phi), math.sin(phi)
    # Screen offsets from the character map as `X' = X cos + k Y sin`, `Y' = -X sin / k + Y cos`: the ground
    # turns on the tiles' own scale (one tile is `k` times wider than tall on screen).
    a11, a12, a21, a22 = c, k * s, -s / k, c
    cx, cy = PLAYER_TILE_CENTER_XY[0] / _SCALE, PLAYER_TILE_CENTER_XY[1] / _SCALE
    m = np.array(
        [[a11, a12, cx - a11 * cx - a12 * cy], [a21, a22, cy - a21 * cx - a22 * cy]],
        dtype=np.float64,
    )
    gray = cv2.warpAffine(prep.gray, m, (WORK_W, WORK_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpAffine(
        prep.valid.astype(np.uint8), m, (WORK_W, WORK_H), flags=cv2.INTER_NEAREST, borderValue=(0,)
    )
    return FramePrep(np.asarray(gray, dtype=np.float32), np.asarray(valid, dtype=np.uint8) > 0)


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


def _select_patches(prev: FramePrep, limit: int = _MAX_PATCHES) -> list[tuple[int, int]]:
    """Top-left corners (work px) of the best-textured, fully usable ground patches, most textured first."""
    candidates: list[tuple[float, int, int]] = []
    for gy in _GRID_Y:
        for gx in _GRID_X:
            x0, y0 = gx - PATCH_W // 2, gy - PATCH_H // 2
            if x0 < 0 or y0 < 0 or x0 + PATCH_W > WORK_W or y0 + PATCH_H > WORK_H:
                continue
            if prev.valid_share(x0, y0, x0 + PATCH_W, y0 + PATCH_H) < 0.92:
                continue
            texture = float(prev.gray[y0 : y0 + PATCH_H, x0 : x0 + PATCH_W].std())
            if texture < _MIN_TEXTURE:
                continue
            candidates.append((texture, x0, y0))
    candidates.sort(reverse=True)
    return [(x0, y0) for _, x0, y0 in candidates[:limit]]


def _window(
    cur: FramePrep, x0: int, y0: int, center: tuple[float, float], rx: int, ry: int
) -> tuple[int, int, int, int] | None:
    """The search window in `cur` (work px) for the patch at `(x0, y0)` around a screen-px shift."""
    sx0 = int(math.floor(x0 + center[0] / _SCALE)) - rx
    sy0 = int(math.floor(y0 + center[1] / _SCALE)) - ry
    cx0, cy0 = max(0, sx0), max(0, sy0)
    cx1, cy1 = min(WORK_W, sx0 + PATCH_W + 2 * rx + 1), min(WORK_H, sy0 + PATCH_H + 2 * ry + 1)
    if cx1 - cx0 < PATCH_W + 2 or cy1 - cy0 < PATCH_H + 2:
        return None
    return (cx0, cy0, cx1, cy1)


def _usable_window(
    cur: FramePrep, x0: int, y0: int, center: tuple[float, float], rx: int, ry: int
) -> tuple[int, int, int, int] | None:
    """`_window`, when mostly usable ground."""
    win = _window(cur, x0, y0, center, rx, ry)
    if win is None or cur.valid_share(*win) < 0.75:
        return None
    return win


def _landing_ok(cur: FramePrep, tx: float, ty: float) -> bool:
    ix, iy = int(round(tx)), int(round(ty))
    return cur.valid_share(ix, iy, ix + PATCH_W, iy + PATCH_H) >= 0.75


def _match_patches(
    prev: FramePrep,
    cur: FramePrep,
    patches: Sequence[tuple[int, int]],
    center: tuple[float, float],
    radius_px: tuple[float, float],
    tally: _MatchTally | None = None,
) -> list[tuple[float, float, float, float, float]]:
    """`(cx, cy, u, v, score)` per matched patch, screen px; `(u, v)` is the patch's shift. `tally` counts how
    every patch fared."""
    rx = max(3, int(math.ceil(radius_px[0] / _SCALE)))
    ry = max(3, int(math.ceil(radius_px[1] / _SCALE)))
    out: list[tuple[float, float, float, float, float]] = []
    for x0, y0 in patches:
        win = _window(cur, x0, y0, center, rx, ry)
        if win is None:
            if tally is not None:
                tally.off_ground += 1
            continue
        cx0, cy0, cx1, cy1 = win
        patch = prev.gray[y0 : y0 + PATCH_H, x0 : x0 + PATCH_W]
        res = np.asarray(cv2.matchTemplate(cur.gray[cy0:cy1, cx0:cx1], patch, cv2.TM_CCOEFF_NORMED), dtype=np.float32)
        _, best, _, loc = cv2.minMaxLoc(res)
        if not math.isfinite(best) or best < _MIN_SCORE:
            if tally is not None:
                tally.low_score += 1
            continue
        bx, by = int(loc[0]), int(loc[1])
        # A second peak almost as good (a featureless strip, a texture repeating inside the window) makes the
        # match ambiguous.
        suppressed = res.copy()
        suppressed[max(0, by - 4) : by + 5, max(0, bx - 4) : bx + 5] = -1.0
        second = float(suppressed.max()) if suppressed.size else -1.0
        if best - second < _MIN_MARGIN:
            if tally is not None:
                tally.double_peak += 1
            continue
        mx, my = _subpixel(res, bx, by)
        tx, ty = cx0 + mx, cy0 + my
        if not _landing_ok(cur, tx, ty):
            if tally is not None:
                tally.off_ground += 1
            continue
        u, v = (tx - x0) * _SCALE, (ty - y0) * _SCALE
        out.append(((x0 + PATCH_W / 2.0) * _SCALE, (y0 + PATCH_H / 2.0) * _SCALE, u, v, float(best)))
        if tally is not None:
            tally.scores.append(float(best))
    return out


def _peak_value(res: npt.NDArray[np.float32], x: int, y: int) -> float:
    """The score at the sub-pixel peak near `(x, y)`: one tile of shift is a fractional number of work px, so
    candidates a tile apart land on different pixel phases and must be compared at their true peaks."""
    c = float(res[y, x])
    h, w = res.shape
    gain = 0.0
    for m1, p1 in (
        (float(res[y, x - 1]), float(res[y, x + 1])) if 0 < x < w - 1 else (c, c),
        (float(res[y - 1, x]), float(res[y + 1, x])) if 0 < y < h - 1 else (c, c),
    ):
        curv = m1 + p1 - 2.0 * c
        if curv < -1e-6:
            slope = 0.5 * (p1 - m1)
            gain += min(0.1, slope * slope / (-2.0 * curv))
    return min(1.0, c + gain)


def _score_at(
    prev: FramePrep,
    cur: FramePrep,
    patches: Sequence[tuple[int, int]],
    shift: tuple[float, float],
    radius_work: tuple[int, int] = (_ALIAS_RADIUS_WORK, _ALIAS_RADIUS_WORK),
) -> tuple[float, tuple[float, float]] | None:
    """Median best patch score near `shift` (within `radius_work`) and where the patches matched best (median
    shift, screen px); `None` when too few patches land in view."""
    rx, ry = radius_work
    scores: list[float] = []
    us: list[float] = []
    vs: list[float] = []
    for x0, y0 in patches:
        win = _usable_window(cur, x0, y0, shift, rx, ry)
        if win is None:
            continue
        cx0, cy0, cx1, cy1 = win
        patch = prev.gray[y0 : y0 + PATCH_H, x0 : x0 + PATCH_W]
        res = np.asarray(cv2.matchTemplate(cur.gray[cy0:cy1, cx0:cx1], patch, cv2.TM_CCOEFF_NORMED), dtype=np.float32)
        _, best, _, loc = cv2.minMaxLoc(res)
        if not math.isfinite(best):
            continue
        bx, by = int(loc[0]), int(loc[1])
        scores.append(_peak_value(res, bx, by))
        mx, my = _subpixel(res, bx, by)
        us.append((cx0 + mx - x0) * _SCALE)
        vs.append((cy0 + my - y0) * _SCALE)
    if len(scores) < 3:
        return None
    return (float(statistics.median(scores)), (float(statistics.median(us)), float(statistics.median(vs))))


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


def _fit_shift(
    pts: list[tuple[float, float, float, float, float]],
    *,
    tile_px: tuple[float, float],
    min_patches: int,
) -> GroundShift | None:
    """The shift under the character from matched patches (rotation relative to the frames compared)."""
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


def _alias_patches(
    cur: FramePrep,
    pool: Sequence[tuple[int, int]],
    places: dict[tuple[int, int], tuple[tuple[float, float], tuple[int, int]]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The patches of `pool` to score every place with, and the places scored: the same patches for all of
    them, as scores of different patches do not compare. Places too near the frame's edge for enough patches
    (a neighbour a tile beyond a long shift) are left out, fewest landing first."""
    lands = {
        key: {p for p in pool if _usable_window(cur, p[0], p[1], shift, rad[0], rad[1]) is not None}
        for key, (shift, rad) in places.items()
    }
    keys = list(places)
    while True:
        common = [p for p in pool if all(p in lands[key] for key in keys)]
        if len(common) >= _ALIAS_PATCHES or len(keys) <= 1:
            return (common[:_ALIAS_PATCHES], keys)
        drop = min((key for key in keys if key != (0, 0)), key=lambda key: len(lands[key]))
        if len(common) >= 3 and len(lands[drop]) >= _ALIAS_PATCHES:
            # Every place left has patches enough of its own: score with the fewer common ones.
            return (common, keys)
        keys.remove(drop)


def _alias_choice(
    prev: FramePrep,
    cur: FramePrep,
    pool: Sequence[tuple[int, int]],
    found: tuple[float, float],
    predicted: tuple[float, float],
    tile_px: tuple[float, float],
    diag: ShiftDiagnostics | None = None,
) -> tuple[tuple[float, float] | None, bool, bool]:
    """Which whole-tile neighbour of `found` the ground is: `(where it matched, ambiguous, realigned)`, the
    first `None` when it is `found` itself. `diag` gets the scores compared.

    The camera need not face along the tile rows: up to `_LATTICE_TILT_DEG` off, a tile over lies a little
    across as well, so a neighbour is looked for that much around its nominal place.
    """
    sx, sy = tile_px
    k = sx / sy
    tilt = math.sin(math.radians(_LATTICE_TILT_DEG))
    places: dict[tuple[int, int], tuple[tuple[float, float], tuple[int, int]]] = {}
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            radius = (
                _ALIAS_RADIUS_WORK + int(math.ceil(abs(j) * sy * k * tilt / _SCALE)),
                _ALIAS_RADIUS_WORK + int(math.ceil(abs(i) * sx * tilt / k / _SCALE)),
            )
            places[(i, j)] = ((found[0] + i * sx, found[1] + j * sy), radius)
    patches, keys = _alias_patches(cur, pool, places)
    if len(patches) < 3:
        return (None, False, False)
    found_at: dict[tuple[int, int], tuple[float, tuple[float, float]]] = {}
    for key in keys:
        shift, radius = places[key]
        scored = _score_at(prev, cur, patches, shift, radius)
        if scored is not None:
            found_at[key] = scored
    if (0, 0) not in found_at:
        return (None, False, False)
    base = found_at[(0, 0)][0]
    chosen = (0, 0)
    best = max(found_at, key=lambda key: found_at[key][0])
    realigned = best != (0, 0) and found_at[best][0] >= max(base + ALIAS_MARGIN, _REALIGN_MIN_SCORE)
    if realigned:
        chosen = best
    top_score = found_at[chosen][0]
    ties = [key for key in found_at if key != chosen and found_at[key][0] >= top_score - ALIAS_MARGIN]
    if diag is not None:
        others = [score for key, (score, _) in found_at.items() if key != (0, 0)]
        diag.alias_scores = (base, max(others)) if others else None
        diag.alias_ties = len(ties)
    if not ties:
        return (None if chosen == (0, 0) else found_at[chosen][1], False, realigned)
    # The ground repeats: of the candidates that match about as well, the one nearest the expected shift.
    def _miss(key: tuple[int, int]) -> float:
        at = found if key == (0, 0) else found_at[key][1]
        return math.hypot(at[0] - predicted[0], at[1] - predicted[1])

    pick = min([chosen, *ties], key=_miss)
    return (None if pick == (0, 0) else found_at[pick][1], True, False)


def measure_ground_shift(
    prev: FramePrep,
    cur: FramePrep,
    *,
    predicted: tuple[float, float] = (0.0, 0.0),
    search_px: float = 60.0,
    tile_px: tuple[float, float] = (100.0, 75.0),
    min_patches: int = 3,
    rotation_deg: float = 0.0,
    prediction_sigma_px: float | None = None,
    keep_unresolved: bool = False,
    diag: ShiftDiagnostics | None = None,
) -> GroundShift | None:
    """Ground shift from `prev` to `cur` near `predicted`; `None` when unclear.

    `search_px`: how far from `predicted` the whole-view correlation may place the shift. `rotation_deg`: the
    known camera turn between the frames (right positive). `prediction_sigma_px`: how good `predicted` is; on
    repeating ground a shift is only taken from it while this is well under half a tile, else it is `None`, or
    with `keep_unresolved` the candidate nearest `predicted`, flagged `unresolved`. `diag` gets what was seen,
    and why there is no shift.
    """
    sx, sy = float(tile_px[0]), float(tile_px[1])
    if sx <= 0.0 or sy <= 0.0:
        return None
    if diag is not None:
        both = prev.valid & cur.valid
        if both.any():
            diag.frame_diff = float(np.abs(prev.gray[both] - cur.gray[both]).mean())
    turn = float(rotation_deg) if math.isfinite(rotation_deg) else 0.0
    src = _rotated(prev, turn, (sx, sy)) if abs(turn) >= _MIN_DEROTATE_DEG else prev
    # Every usable patch, best textured first: the first `_MAX_PATCHES` measure, any may judge whole tiles.
    pool = _select_patches(src, limit=len(_GRID_X) * len(_GRID_Y))
    patches = pool[:_MAX_PATCHES]
    if diag is not None:
        diag.patches = len(patches)
    if len(patches) < max(2, min_patches):
        if diag is not None:
            diag.reason = "texture"
        return None
    pred = (float(predicted[0]), float(predicted[1]))
    radius = max(12.0, min(110.0, float(search_px)))
    safe = (min(radius, ALIAS_SAFE_FRACTION * sx), min(radius, ALIAS_SAFE_FRACTION * sy))
    centers: list[tuple[tuple[float, float], tuple[float, float]]] = []
    if radius > _REFINE_RADIUS_PX:
        cdx, cdy, response = _coarse_shift(src, cur)
        if response >= 0.06 and math.hypot(cdx - pred[0], cdy - pred[1]) <= radius + 20.0:
            centers.append(((cdx, cdy), (_REFINE_RADIUS_PX, _REFINE_RADIUS_PX)))
    centers.append((pred, safe))
    shift: GroundShift | None = None
    for center, rad in centers:
        tally = _MatchTally() if diag is not None else None
        shift = _fit_shift(
            _match_patches(src, cur, patches, center, rad, tally), tile_px=(sx, sy), min_patches=min_patches
        )
        _note_tally(diag, tally)
        if shift is not None:
            break
    if shift is None:
        if diag is not None:
            diag.reason = "match"
        return None
    other, ambiguous, realigned = _alias_choice(src, cur, pool, (shift.dx, shift.dy), pred, (sx, sy), diag)
    unresolved = ambiguous and prediction_sigma_px is not None and not _alias_trusted(prediction_sigma_px, (sx, sy))
    if unresolved and not keep_unresolved:
        if diag is not None:
            diag.reason = "unresolved"
        return None
    if other is not None:
        center = other
        tally = _MatchTally() if diag is not None else None
        moved = _fit_shift(
            _match_patches(src, cur, patches, center, (_REFINE_RADIUS_PX, _REFINE_RADIUS_PX), tally),
            tile_px=(sx, sy),
            min_patches=min_patches,
        )
        # The patches seen are those of the match the shift comes from.
        _note_tally(diag, tally)
        if moved is None:
            if diag is not None:
                diag.reason = "neighbour"
            return None
        shift = moved
    return GroundShift(
        shift.dx,
        shift.dy,
        shift.rotation_deg + (turn if src is not prev else 0.0),
        shift.quality,
        shift.patches,
        shift.residual_px,
        ambiguous,
        realigned,
        unresolved,
    )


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
    "ALIAS_MARGIN",
    "ALIAS_SAFE_FRACTION",
    "ALIAS_TRUST_FRACTION",
    "PATCH_H",
    "PATCH_W",
    "FramePrep",
    "GroundShift",
    "ShiftDiagnostics",
    "ShiftFailure",
    "corner_ahead_px",
    "measure_ground_shift",
    "prepare_frame",
    "signed_line_offset_px",
]

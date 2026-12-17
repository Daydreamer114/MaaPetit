"""Cruise speed of a steady stretch from frame pairs whose ground shift may be known only up to whole tiles (#768).

On ground that repeats tile by tile, a frame pair shows how far the ground moved only modulo one tile once the
expected shift is too unsure to pick among the candidates a tile apart (the pair is "wrapped"). A pair short
enough for the expected shift to pick, or ground of its own, shows the shift outright. While cruising, every pair
moves `speed * dt`, so the speed is the one that explains all pairs at once: outright pairs and wrapped pairs of
different lengths rule out the speeds a whole tile per pair away. The speed is taken only when it explains the
pairs clearly better than any other (`CruiseFit.unique`); its whole tiles then restore every wrapped pair.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
import numpy.typing as npt

# A frame pair's forward shift is good to about this (px), and a frame's capture time to about this (s).
NOISE_PX = 2.0
TIMING_S = 0.012
# Residuals count up to this many sigmas: one bad pair cannot outweigh the rest.
_CLIP_SIGMAS = 3.0
# How much worse (sum of squared sigmas) the best other speed must explain the pairs for the speed to be taken.
MIN_MARGIN = 12.0


@dataclass(frozen=True)
class CruisePair:
    """One frame pair of a steady stretch: seconds between the frames, forward shift (px), known only up to whole
    tiles or not."""

    dt: float
    px: float
    wrapped: bool


@dataclass(frozen=True)
class CruiseFit:
    """The speed that explains a stretch's pairs, and the pairs with their whole tiles restored.

    `seconds` / `px`: time and forward distance of the pairs that agree with the speed; `restored`: how many of
    those were wrapped; `margin`: how much worse the best other speed does (`inf` when none competes), and
    `runner_up_px_s` that speed (`None` when none competes).
    """

    speed_px_s: float
    seconds: float
    px: float
    pairs: int
    restored: int
    rms_px: float
    margin: float
    speed_sigma_px_s: float
    # Whole tiles to add to each input pair (0 for outright pairs), and which pairs agree with the speed.
    tiles: tuple[int, ...]
    inliers: tuple[bool, ...]
    runner_up_px_s: float | None = None

    @property
    def unique(self) -> bool:
        return self.margin >= MIN_MARGIN


def _sigma(speed: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """How far off a pair's forward shift may be at `speed` (px/s): matching, and both frames' capture times."""
    return np.sqrt(NOISE_PX * NOISE_PX + (speed * TIMING_S) ** 2)


def _sigma_at(speed: float) -> float:
    return math.sqrt(NOISE_PX * NOISE_PX + (speed * TIMING_S) ** 2)


def resolve_cruise(
    pairs: Sequence[CruisePair],
    *,
    period_px: float,
    speed_range: tuple[float, float],
    prior: tuple[float, float] | None = None,
) -> CruiseFit | None:
    """The cruise speed (px/s) that explains `pairs`, searched in `speed_range`; `None` without usable pairs.

    `period_px`: one tile along the forward axis on screen. `prior`: `(speed, sigma)` px/s from an earlier
    calibration, which then also weighs in (it picks among speeds a whole tile per pair apart, while the
    distance taken stays the measured one).
    """
    index = [i for i, p in enumerate(pairs) if p.dt > 1e-4 and math.isfinite(p.dt) and math.isfinite(p.px)]
    usable = [pairs[i] for i in index]
    lo, hi = float(speed_range[0]), float(speed_range[1])
    period = float(period_px)
    if not usable or period <= 0.0 or not (0.0 <= lo < hi):
        return None
    dt = np.array([p.dt for p in usable], dtype=np.float64)
    px = np.array([p.px for p in usable], dtype=np.float64)
    wrapped = np.array([p.wrapped for p in usable], dtype=bool)
    # A step fine enough that no speed explaining the longest pair is skipped.
    step = max(0.25, min(2.0, _sigma_at(lo) / (3.0 * float(dt.max()))))
    speeds = np.arange(lo, hi + step, step, dtype=np.float64)
    resid = px[None, :] - speeds[:, None] * dt[None, :]
    resid = np.where(wrapped[None, :], (resid + period / 2.0) % period - period / 2.0, resid)
    z = resid / _sigma(speeds)[:, None]
    cost = np.minimum(z * z, _CLIP_SIGMAS * _CLIP_SIGMAS).sum(axis=1)
    if prior is not None and prior[1] > 0.0:
        cost = cost + ((speeds - float(prior[0])) / float(prior[1])) ** 2
    best = int(np.argmin(cost))
    # The best speed's own basin: from it, out to where the cost stops rising on either side.
    left = best
    while left > 0 and cost[left - 1] >= cost[left]:
        left -= 1
    right = best
    while right < len(cost) - 1 and cost[right + 1] >= cost[right]:
        right += 1
    outside = np.concatenate([np.arange(0, left), np.arange(right + 1, len(cost))])
    margin = math.inf
    runner_up: float | None = None
    if outside.size:
        other = int(outside[int(np.argmin(cost[outside]))])
        margin = float(cost[other] - cost[best])
        runner_up = float(speeds[other])
    speed = float(speeds[best])
    sigma = _sigma_at(speed)
    tiles = np.where(wrapped, np.round((speed * dt - px) / period), 0.0)
    unwrapped = px + tiles * period
    inliers = np.abs(unwrapped - speed * dt) <= _CLIP_SIGMAS * sigma
    if not inliers.any():
        return None
    seconds = float(dt[inliers].sum())
    distance = float(unwrapped[inliers].sum())
    speed = distance / seconds
    rms = float(np.sqrt(np.mean((unwrapped[inliers] - speed * dt[inliers]) ** 2)))
    n = int(inliers.sum())
    # The distance is a sum over consecutive pairs: frame timing errors cancel but at the ends.
    speed_sigma = math.sqrt(2.0 * (speed * TIMING_S) ** 2 + n * NOISE_PX * NOISE_PX) / seconds
    full_tiles = [0] * len(pairs)
    flags = [False] * len(pairs)
    for j, i in enumerate(index):
        full_tiles[i] = int(tiles[j])
        flags[i] = bool(inliers[j])
    return CruiseFit(
        speed_px_s=speed,
        seconds=seconds,
        px=distance,
        pairs=n,
        restored=int((wrapped & inliers).sum()),
        rms_px=rms,
        margin=margin,
        speed_sigma_px_s=speed_sigma,
        tiles=tuple(full_tiles),
        inliers=tuple(flags),
        runner_up_px_s=runner_up,
    )


__all__ = ["MIN_MARGIN", "NOISE_PX", "TIMING_S", "CruiseFit", "CruisePair", "resolve_cruise"]

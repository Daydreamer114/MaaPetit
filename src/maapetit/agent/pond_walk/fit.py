"""Robust fitting of the pond walk model from observed start-to-stop runs (issue #768).

A run is one stretch of movement from rest to rest: its key timeline (presses, sprint switches) and the ground
shifts measured between the frames taken during it. Every measured shift is one equation: the model's
displacement between the two capture times must match it. The fit is a regularized Levenberg-Marquardt over all
recent runs (the current model is the prior, so a parameter the runs say nothing about stays put), with Huber
weights inside a run and whole runs left out when they disagree with the rest (blocked by an obstacle, a lag
spike, a misread frame). The profile then moves only a bounded step toward the fit.

A cruise speed measured on steady stretches (`fixed_speeds`, the calibration) is held where it is: the runs then
only fit how the character starts and stops.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import statistics

import numpy as np
import numpy.typing as npt

from maapetit.agent.pond_walk.model import (
    GAIT_FIELDS,
    Gait,
    GaitSwitch,
    KinematicTrace,
    MotionParams,
    Press,
    vector_bounds,
)

HUBER_K = 2.0
_N_GAIT = len(GAIT_FIELDS)
# Prior sigma of a parameter held fixed: the fit cannot move it.
_FIXED_SIGMA = 1e-6


@dataclass(frozen=True)
class Increment:
    """Ground shift between two frames of a run: run-relative capture times, screen px (1280x720)."""

    t_a: float
    t_b: float
    dx_px: float
    dy_px: float
    sigma_px: float


@dataclass(frozen=True)
class WalkRun:
    """One start-to-stop run, its times relative to the reference frame (or the first press without one)."""

    category: str
    gait0: Gait
    presses: tuple[Press, ...]
    switches: tuple[GaitSwitch, ...]
    # Unit command direction in the camera frame: (right, forward). `W` is (0, 1).
    direction: tuple[float, float]
    increments: tuple[Increment, ...]
    tile_px: tuple[float, float] = (100.0, 75.0)
    settled: bool = False
    turn_known: bool = True
    # Increments that start before this run-relative time are left out of the fit: with an unknown turn first,
    # only shifts measured once the character cruises (or stops) do not depend on when it set off.
    fit_after: float = -math.inf

    @property
    def gaits(self) -> frozenset[Gait]:
        out: set[Gait] = {self.gait0}
        out.update(s.gait for s in self.switches)
        return frozenset(out)

    @property
    def sideways(self) -> bool:
        return abs(self.direction[0]) > 0.2

    def trace(self, params: MotionParams) -> KinematicTrace:
        return KinematicTrace(params, self.presses, self.switches, gait0=self.gait0)

    def px_per_tile(self, side_scale: float) -> float:
        r, f = self.direction
        return math.hypot(r * self.tile_px[0] * side_scale, f * self.tile_px[1])

    def along_tiles(self, dx_px: float, dy_px: float, side_scale: float) -> float:
        """Character displacement along the command direction, from a ground shift (the ground moves opposite)."""
        r, f = self.direction
        right = -float(dx_px) / (self.tile_px[0] * side_scale)
        forward = float(dy_px) / self.tile_px[1]
        return right * r + forward * f

    def fit_increments(self) -> list[Increment]:
        return [inc for inc in self.increments if inc.t_a >= self.fit_after]

    def residuals(self, params: MotionParams, *, trace: KinematicTrace | None = None) -> list[float]:
        tr = self.trace(params) if trace is None else trace
        scale = self.px_per_tile(params.side_scale)
        out: list[float] = []
        for inc in self.fit_increments():
            measured = self.along_tiles(inc.dx_px, inc.dy_px, params.side_scale)
            predicted = tr.position(inc.t_b) - tr.position(inc.t_a)
            out.append((measured - predicted) * scale / max(0.5, inc.sigma_px))
        return out

    def measured_total(self, params: MotionParams) -> float | None:
        """Tiles from the reference frame to the settled frame when the shifts chain without a gap."""
        if not self.settled or not self.increments:
            return None
        incs = sorted(self.increments, key=lambda inc: inc.t_a)
        if incs[0].t_a > 1e-6 or (self.presses and incs[0].t_a > self.presses[0].t_down):
            return None
        for prev, cur in zip(incs, incs[1:]):
            if abs(cur.t_a - prev.t_b) > 1e-6:
                return None
        return sum(self.along_tiles(inc.dx_px, inc.dy_px, params.side_scale) for inc in incs)

    def predicted_total(self, params: MotionParams) -> float:
        return self.trace(params).total


@dataclass(frozen=True)
class FitResult:
    params: MotionParams
    used_runs: int
    outlier_runs: int
    residual_rms: float
    ok: bool
    note: str = ""
    # Indices (into the runs passed in) of the runs left out as disagreeing with the rest.
    outlier_indices: tuple[int, ...] = ()


def prior_sigmas(params: MotionParams, scale: float = 1.0) -> npt.NDArray[np.float64]:
    """How far the fit may wander from `params` without evidence (one sigma per parameter)."""
    out: list[float] = []
    for gait in (params.walk, params.sprint):
        out.append(max(0.25, 0.2 * gait.speed))
        out += [0.05] * (_N_GAIT - 1)
    out += [0.08, 0.2]
    return np.asarray(out, dtype=np.float64) * max(0.1, float(scale))


def _speed_index(gait: Gait) -> int:
    return 0 if gait == "walk" else _N_GAIT


def _depends(run: WalkRun) -> npt.NDArray[np.bool_]:
    dep = np.zeros(2 * _N_GAIT + 2, dtype=bool)
    if "walk" in run.gaits:
        dep[:_N_GAIT] = True
    if "sprint" in run.gaits:
        dep[_N_GAIT : 2 * _N_GAIT] = True
    dep[2 * _N_GAIT] = any(abs(p.turn_deg) > 1.0 for p in run.presses)
    dep[2 * _N_GAIT + 1] = run.sideways
    return dep


def _huber_weights(r: npt.NDArray[np.float64], k: float = HUBER_K) -> npt.NDArray[np.float64]:
    a = np.abs(r)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-9))


def _huber_cost(r: npt.NDArray[np.float64], k: float = HUBER_K) -> float:
    a = np.abs(r)
    return float(np.sum(np.where(a <= k, 0.5 * a * a, k * a - 0.5 * k * k)))


class _Problem:
    def __init__(self, runs: Sequence[WalkRun], mu: npt.NDArray[np.float64], sig: npt.NDArray[np.float64]) -> None:
        self.runs = list(runs)
        self.mu = mu
        self.sig = sig
        self.deps = [_depends(run) for run in self.runs]
        self.free = sig > 10.0 * _FIXED_SIGMA
        bounds = vector_bounds()
        self.lo = np.asarray([b[0] for b in bounds], dtype=np.float64)
        self.hi = np.asarray([b[1] for b in bounds], dtype=np.float64)

    def run_residuals(self, theta: npt.NDArray[np.float64]) -> list[npt.NDArray[np.float64]]:
        params = MotionParams.from_vector(theta.tolist())
        return [np.asarray(run.residuals(params), dtype=np.float64) for run in self.runs]

    def cost(self, per_run: list[npt.NDArray[np.float64]], theta: npt.NDArray[np.float64]) -> float:
        data = sum(_huber_cost(r) for r in per_run)
        prior = 0.5 * float(np.sum(((theta - self.mu) / self.sig) ** 2))
        return data + prior

    def jacobian(
        self, theta: npt.NDArray[np.float64], base: list[npt.NDArray[np.float64]]
    ) -> npt.NDArray[np.float64]:
        sizes = [len(r) for r in base]
        offsets = np.cumsum([0] + sizes)
        jac = np.zeros((int(offsets[-1]), theta.size), dtype=np.float64)
        for j in range(theta.size):
            if not self.free[j]:
                continue
            runs_j = [i for i, dep in enumerate(self.deps) if dep[j] and sizes[i] > 0]
            if not runs_j:
                continue
            h = max(1e-4, 1e-3 * abs(float(theta[j])))
            if theta[j] + h > self.hi[j]:
                h = -h
            bumped = theta.copy()
            bumped[j] += h
            params = MotionParams.from_vector(bumped.tolist())
            for i in runs_j:
                r_new = np.asarray(self.runs[i].residuals(params), dtype=np.float64)
                jac[offsets[i] : offsets[i + 1], j] = (r_new - base[i]) / h
        return jac

    def solve(self, theta0: npt.NDArray[np.float64], iterations: int) -> npt.NDArray[np.float64]:
        theta = np.clip(theta0.copy(), self.lo, self.hi)
        per_run = self.run_residuals(theta)
        cost = self.cost(per_run, theta)
        lam = 1e-2
        inv_var = 1.0 / (self.sig**2)
        for _ in range(max(1, iterations)):
            r = np.concatenate(per_run) if per_run else np.zeros(0)
            jac = self.jacobian(theta, per_run)
            w = _huber_weights(r)
            a = jac.T @ (w[:, None] * jac) + np.diag(inv_var)
            g = jac.T @ (w * r) + (theta - self.mu) * inv_var
            improved = False
            for _attempt in range(6):
                damped = a + lam * np.diag(np.diag(a))
                try:
                    step = np.linalg.solve(damped, -g)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                cand = np.clip(theta + step, self.lo, self.hi)
                cand_runs = self.run_residuals(cand)
                cand_cost = self.cost(cand_runs, cand)
                if cand_cost < cost:
                    theta, per_run, cost = cand, cand_runs, cand_cost
                    lam = max(1e-6, lam * 0.3)
                    improved = True
                    break
                lam *= 5.0
            if not improved or float(np.max(np.abs(g))) < 1e-6:
                break
        return theta


def fit_motion_params(
    runs: Sequence[WalkRun],
    current: MotionParams,
    *,
    prior_scale: float = 1.0,
    iterations: int = 8,
    min_runs: int = 3,
    fixed_speeds: Sequence[Gait] = (),
) -> FitResult:
    """Fit the model to `runs` with `current` as the prior; leaves out runs that disagree with the rest.

    `fixed_speeds`: gaits whose cruise speed stays as in `current` (measured on steady stretches).
    """
    usable_idx = [i for i, run in enumerate(runs) if run.fit_increments()]
    usable = [runs[i] for i in usable_idx]
    if len(usable) < min_runs:
        return FitResult(current, len(usable), 0, 0.0, False, "样本不足")
    mu = np.asarray(current.to_vector(), dtype=np.float64)
    sig = prior_sigmas(current, prior_scale)
    for gait in fixed_speeds:
        sig[_speed_index(gait)] = _FIXED_SIGMA
    first = _Problem(usable, mu, sig)
    theta1 = first.solve(mu, iterations)
    per_run = first.run_residuals(theta1)
    rms = [float(np.sqrt(np.mean(r * r))) if r.size else 0.0 for r in per_run]
    med = statistics.median(rms)
    mad = statistics.median([abs(x - med) for x in rms]) * 1.4826
    limit = max(3.0, med + 4.0 * max(mad, 0.25))
    keep = [run for run, value in zip(usable, rms) if value <= limit]
    dropped = tuple(i for i, value in zip(usable_idx, rms) if value > limit)
    outliers = len(dropped)
    if len(keep) < min_runs:
        return FitResult(current, len(keep), outliers, med, False, "一致的样本不足", dropped)
    if outliers:
        second = _Problem(keep, mu, sig)
        theta = second.solve(theta1, iterations)
        final_runs = second.run_residuals(theta)
    else:
        theta = theta1
        final_runs = per_run
    flat = np.concatenate(final_runs) if final_runs else np.zeros(0)
    residual_rms = float(np.sqrt(np.mean(flat * flat))) if flat.size else 0.0
    return FitResult(MotionParams.from_vector(theta.tolist()), len(keep), outliers, residual_rms, True, "", dropped)


def blend_params(
    current: MotionParams,
    fitted: MotionParams,
    *,
    weight: float,
    max_rel_speed: float = 0.08,
    max_abs_s: float = 0.02,
    max_abs_side: float = 0.05,
) -> MotionParams:
    """Move `current` a bounded step toward `fitted` (one odd batch must not skew the model)."""
    cur = current.to_vector()
    fit = fitted.to_vector()
    out: list[float] = []
    for i, (c, f) in enumerate(zip(cur, fit)):
        delta = (f - c) * max(0.0, min(1.0, float(weight)))
        if i % _N_GAIT == 0 and i < 2 * _N_GAIT:
            limit = abs(c) * max_rel_speed
        elif i == 2 * _N_GAIT + 1:
            limit = max_abs_side
        else:
            limit = max_abs_s
        out.append(c + max(-limit, min(limit, delta)))
    return MotionParams.from_vector(out)


def relative_error(measured: float, predicted: float) -> float:
    return abs(measured - predicted) / max(0.5, abs(measured))


__all__ = [
    "FitResult",
    "Increment",
    "WalkRun",
    "blend_params",
    "fit_motion_params",
    "prior_sigmas",
    "relative_error",
]

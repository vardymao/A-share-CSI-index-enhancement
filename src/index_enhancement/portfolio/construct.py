"""Long-only index-enhanced weights under tracking-error and exposure caps.

The construction is a diagonal mean-variance score tilt followed by
projection onto a convex constraint set. It is deterministic and does not
call a commercial quadratic-programming solver.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from index_enhancement.factors.transforms import neutralize_industry_size, zscore
from index_enhancement.portfolio.risk import ex_ante_tracking_error


def project_sum_box(
    values: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    target_sum: float,
) -> np.ndarray:
    """Euclidean projection onto ``lower <= x <= upper`` and ``sum(x) = target``.

    The projection shifts every coordinate by the same Lagrange multiplier and
    clips. If ``target`` sits outside the range the box can produce, the
    nearest bound (all-lower or all-upper) is returned.
    """

    point = np.asarray(values, dtype=float).copy()
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if point.shape != lower.shape or point.shape != upper.shape:
        raise ValueError("projection arrays must share a shape")
    if np.any(lower > upper + 1e-12):
        raise ValueError("lower bound exceeds upper bound")
    sum_lower = float(lower.sum())
    sum_upper = float(upper.sum())
    if target_sum <= sum_lower + 1e-12:
        return lower.copy()
    if target_sum >= sum_upper - 1e-12:
        return upper.copy()

    def clipped(tau: float) -> np.ndarray:
        return np.clip(point - tau, lower, upper)

    span = float(np.max(np.abs(point)) + np.max(upper - lower) + 1.0)
    lo, hi = -span, span
    for _ in range(16):
        if float(clipped(lo).sum()) >= target_sum and float(clipped(hi).sum()) <= target_sum:
            break
        span *= 2.0
        lo, hi = -span, span
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if float(clipped(mid).sum()) > target_sum:
            lo = mid
        else:
            hi = mid
    return clipped(hi)


def _industry_groups(industry: pd.Series) -> list[np.ndarray]:
    labels = industry.to_numpy()
    return [np.flatnonzero(labels == code) for code in pd.unique(industry)]


def _feasible(
    holding: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    groups: list[np.ndarray],
    industry_cap: float,
    tol: float,
) -> bool:
    if np.any(holding < lower - tol) or np.any(holding > upper + tol):
        return False
    if abs(float(holding.sum())) > tol:
        return False
    for idx in groups:
        if abs(float(holding[idx].sum())) > industry_cap + tol:
            return False
    return True


def _project_once(
    holding: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    groups: list[np.ndarray],
    industry_cap: float,
    iters: int,
) -> np.ndarray:
    """Alternate industry-cap projections with the sum-to-zero box projection."""

    point = np.clip(np.asarray(holding, dtype=float), lower, upper)
    for _ in range(iters):
        for idx in groups:
            group_sum = float(point[idx].sum())
            if abs(group_sum) <= industry_cap:
                continue
            target = math.copysign(industry_cap, group_sum)
            group_lower = float(lower[idx].sum())
            group_upper = float(upper[idx].sum())
            target = min(max(target, group_lower), group_upper)
            point[idx] = project_sum_box(point[idx], lower[idx], upper[idx], target)
        point = project_sum_box(point, lower, upper, 0.0)
        if _feasible(point, lower, upper, groups, industry_cap, tol=1e-9):
            return point
    return point


def project_active_weights(
    holding: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    groups: list[np.ndarray],
    industry_cap: float,
) -> np.ndarray:
    """Project active weights onto box, industry, and dollar-neutral constraints.

    The zero vector is always feasible when every bound interval contains zero,
    which is how the bounds are built from a long-only benchmark. If a raw
    tilt cannot be repaired, it is scaled toward zero until the projection
    lands inside the set.
    """

    raw = np.asarray(holding, dtype=float)
    candidate = _project_once(raw, lower, upper, groups, industry_cap, iters=10)
    if _feasible(candidate, lower, upper, groups, industry_cap, tol=1e-8):
        return candidate
    best = np.zeros_like(raw)
    lo, hi = 0.0, 1.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        candidate = _project_once(raw * mid, lower, upper, groups, industry_cap, iters=8)
        if _feasible(candidate, lower, upper, groups, industry_cap, tol=1e-8):
            best = candidate
            lo = mid
        else:
            hi = mid
    return best


def construct_enhanced_portfolio(
    benchmark: pd.Series,
    score: pd.Series,
    industry: pd.Series,
    cov_period: pd.DataFrame,
    *,
    te_target: float,
    active_name_cap: float,
    industry_active_cap: float,
    max_weight: float = 0.10,
    periods_per_year: int = 12,
    long_only: bool = True,
    log_size: pd.Series | None = None,
    neutralize_size: bool = True,
) -> pd.Series:
    """Turn a cross-sectional score into benchmark-relative weights.

    Steps:

    1. Standardize ``score``.
    2. Divide by shrunk variance (diagonal mean-variance tilt).
    3. Remove industry means, and log-size exposure when requested, so the
       unconstrained tilt does not spend the tracking-error budget on those
       bets. Risk scaling can reintroduce them, which is why neutralization
       happens *after* the variance division.
    4. Search a scale whose ex-ante tracking error is as close as possible to
       ``te_target`` from below.
    5. Project onto long-only (optional), per-name active caps, an absolute
       weight cap, industry active caps, and full investment.

    The benchmark itself is always a feasible portfolio. ``max_weight`` is
    raised to the largest benchmark weight when a constituent already exceeds
    the cap, so the benchmark remains inside the set.
    """

    if te_target < 0 or active_name_cap < 0 or industry_active_cap < 0:
        raise ValueError("risk caps must be non-negative")
    if max_weight <= 0:
        raise ValueError("max_weight must be positive")
    if not benchmark.index.is_unique:
        raise ValueError("benchmark index must be unique")

    names = benchmark.index
    bench = benchmark.astype(float).copy()
    if (bench < -1e-10).any():
        raise ValueError("benchmark weights must be non-negative")
    if abs(float(bench.sum()) - 1.0) > 1e-8:
        total = float(bench.sum())
        if total <= 0:
            raise ValueError("benchmark weights must sum to a positive number")
        bench = bench / total
    bench_values = bench.to_numpy(dtype=float)

    effective_max = max(float(max_weight), float(bench_values.max()))
    lower = np.full(len(names), -float(active_name_cap))
    upper = np.full(len(names), float(active_name_cap))
    if long_only:
        lower = np.maximum(lower, -bench_values)
    upper = np.minimum(upper, effective_max - bench_values)
    lower = np.minimum(lower, upper)

    labels = industry.reindex(names)
    if labels.isna().any():
        raise ValueError("industry label missing for a benchmark constituent")
    sigma = cov_period.reindex(index=names, columns=names)
    if sigma.isna().any().any():
        raise ValueError("covariance is missing names that are in the benchmark")

    if te_target == 0 or active_name_cap == 0:
        return bench.rename("weight")

    alpha = zscore(score.reindex(names)).to_numpy(dtype=float)
    variance = np.clip(np.diag(sigma.to_numpy(dtype=float)), 1e-8, None)
    tilted = pd.Series(alpha / variance, index=names, dtype=float)
    size = None if log_size is None else log_size.reindex(names)
    direction_s = neutralize_industry_size(
        tilted,
        labels,
        size,
        neutralize_size=neutralize_size and size is not None,
    ).fillna(0.0)
    direction = direction_s.to_numpy(dtype=float)
    # Neutralization can leave numerical dust. Scaling that dust up to the
    # tracking-error budget would turn a flat score into noise weights.
    if float(np.max(np.abs(direction))) < 1e-8:
        return bench.rename("weight")
    base_te = ex_ante_tracking_error(direction, sigma, periods_per_year)
    if base_te < 1e-8:
        return bench.rename("weight")

    groups = _industry_groups(labels)
    unconstrained_k = te_target / base_te
    scales = (0.35, 0.55, 0.75, 0.9, 1.0, 1.15, 1.35, 1.6, 2.0, 2.6)
    best = np.zeros(len(names), dtype=float)
    best_te = -1.0
    for scale in scales:
        active = project_active_weights(
            direction * (unconstrained_k * scale),
            lower,
            upper,
            groups,
            float(industry_active_cap),
        )
        tracking = ex_ante_tracking_error(active, sigma, periods_per_year)
        if tracking <= te_target + 1e-9 and tracking >= best_te:
            best = active
            best_te = tracking

    weights = bench_values + best
    if not _feasible(best, lower, upper, groups, float(industry_active_cap), tol=1e-6):
        raise RuntimeError("portfolio projection left the constraint set")
    if abs(float(weights.sum()) - 1.0) > 1e-6:
        raise RuntimeError("enhanced weights do not sum to 1")
    out = pd.Series(weights, index=names, name="weight", dtype=float)
    return out

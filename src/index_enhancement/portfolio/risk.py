"""Shrunk covariance and ex-ante tracking error."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def shrink_covariance(returns: pd.DataFrame, shrink: float = 0.35) -> pd.DataFrame:
    """Covariance of period simple returns, shrunk toward its diagonal.

    ``shrink=0`` keeps the sample covariance. ``shrink=1`` keeps only variances.
    Eigenvalues are floored at a tiny positive number so the matrix used in
    tracking-error math is symmetric positive definite. This is a fixed-intensity
    shrinkage, not the analytic Ledoit-Wolf intensity.
    """

    if not 0.0 <= shrink <= 1.0:
        raise ValueError("shrink must be between 0 and 1")
    values = returns.to_numpy(dtype=float)
    finite_rows = np.isfinite(values).all(axis=1)
    clean = values[finite_rows]
    if clean.shape[0] < 2:
        variances = np.nanvar(values, axis=0)
        variances = np.where(np.isfinite(variances), variances, 0.0)
        cov = np.diag(variances)
    else:
        sample = np.cov(clean, rowvar=False, ddof=1)
        diagonal = np.diag(np.diag(sample))
        cov = (1.0 - shrink) * sample + shrink * diagonal
    cov = 0.5 * (cov + cov.T)
    eigval, eigvec = np.linalg.eigh(cov)
    eigval = np.clip(eigval, 1e-12, None)
    cov = eigvec @ np.diag(eigval) @ eigvec.T
    cov = 0.5 * (cov + cov.T)
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def ex_ante_tracking_error(
    active: pd.Series | np.ndarray,
    cov_period: pd.DataFrame | np.ndarray,
    periods_per_year: int,
) -> float:
    """Annualized tracking error ``sqrt(h' Σ h * periods_per_year)``.

    ``cov_period`` is the covariance of one holding period, not an annual
    covariance. The square-root-of-time step assumes period active returns
    are uncorrelated.
    """

    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if isinstance(cov_period, pd.DataFrame):
        sigma = cov_period.to_numpy(dtype=float)
        if isinstance(active, pd.Series):
            holding = active.reindex(cov_period.columns).fillna(0.0).to_numpy(dtype=float)
        else:
            holding = np.asarray(active, dtype=float)
    else:
        sigma = np.asarray(cov_period, dtype=float)
        holding = np.asarray(active, dtype=float)
    if holding.shape != (sigma.shape[0],) or sigma.shape[0] != sigma.shape[1]:
        raise ValueError("active weights and covariance are misaligned")
    variance = float(holding @ sigma @ holding)
    variance = max(variance, 0.0)
    return math.sqrt(variance * periods_per_year)

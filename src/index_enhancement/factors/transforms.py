"""Cross-sectional standardization and industry / size neutralization."""

from __future__ import annotations

import numpy as np
import pandas as pd


def zscore(values: pd.Series) -> pd.Series:
    """Cross-sectional z-score. Population standard deviation (ddof=0).

    Constant or undefined inputs become zeros. Non-finite inputs stay out of
    the mean and standard deviation and are returned as zero, i.e. a neutral
    score rather than a missing weight.
    """

    series = pd.to_numeric(values, errors="coerce")
    finite = series[np.isfinite(series.to_numpy(dtype=float))]
    if len(finite) < 2:
        return pd.Series(0.0, index=series.index, dtype=float)
    mu = float(finite.mean())
    sd = float(finite.std(ddof=0))
    if not np.isfinite(sd) or sd < 1e-12:
        return pd.Series(0.0, index=series.index, dtype=float)
    out = (series - mu) / sd
    return out.where(np.isfinite(out), 0.0).astype(float)


def winsorize(values: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    """Clip finite observations to empirical quantiles.

    Samples smaller than five observations are returned unchanged so that a
    handful of names cannot collapse to a single point.
    """

    if not 0.0 <= lower_q < upper_q <= 1.0:
        raise ValueError("quantiles must satisfy 0 <= lower < upper <= 1")
    series = pd.to_numeric(values, errors="coerce")
    finite = series[np.isfinite(series.to_numpy(dtype=float))]
    if len(finite) < 5:
        return series.astype(float)
    lo = float(finite.quantile(lower_q))
    hi = float(finite.quantile(upper_q))
    return series.clip(lower=lo, upper=hi).astype(float)


def industry_demean(values: pd.Series, industry: pd.Series) -> pd.Series:
    """Subtract the within-industry mean. Each industry then has mean zero."""

    series = pd.to_numeric(values, errors="coerce").astype(float)
    labels = industry.reindex(series.index)
    if labels.isna().any():
        raise ValueError("industry label missing for some names")
    means = series.groupby(labels, sort=False).transform("mean")
    return series - means


def residualize(y: pd.Series, x: pd.Series) -> pd.Series:
    """OLS residual of ``y`` on ``x`` with an intercept.

    The residual on the overlapping finite sample is orthogonal to ``x``.
    Names that are missing on either side stay missing.
    """

    left = pd.to_numeric(y, errors="coerce").astype(float)
    right = pd.to_numeric(x, errors="coerce").astype(float)
    frame = pd.concat([left.rename("y"), right.rename("x")], axis=1)
    mask = frame.notna().all(axis=1)
    out = left.copy()
    if int(mask.sum()) < 3:
        mu = float(left[mask].mean()) if int(mask.sum()) else 0.0
        out.loc[mask] = left.loc[mask] - mu
        return out
    yy = frame.loc[mask, "y"].to_numpy(dtype=float)
    xx = frame.loc[mask, "x"].to_numpy(dtype=float)
    xc = xx - xx.mean()
    yc = yy - yy.mean()
    denom = float(xc @ xc)
    if denom < 1e-18:
        resid = yy - yy.mean()
    else:
        beta = float(xc @ yc) / denom
        alpha = float(yy.mean() - beta * xx.mean())
        resid = yy - (alpha + beta * xx)
    out.loc[mask] = resid
    return out


def neutralize_industry_size(
    values: pd.Series,
    industry: pd.Series,
    log_size: pd.Series | None = None,
    *,
    neutralize_size: bool = True,
) -> pd.Series:
    """Industry-demean, then optionally residualize on industry-demeaned log size.

    The result has mean zero inside each industry. When size neutralization
    runs, it is also orthogonal to log size after the same industry demean.
    """

    demeaned = industry_demean(values, industry)
    if not neutralize_size or log_size is None:
        return demeaned
    size = industry_demean(pd.to_numeric(log_size, errors="coerce"), industry)
    return residualize(demeaned, size)

"""Point-in-time factor and residual-momentum scores.

Every function takes an ``asof`` index and reads only rows ``0..asof``.
The portfolio that uses the score earns the *next* period's return.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from index_enhancement.data.panel import MarketPanel
from index_enhancement.factors.transforms import neutralize_industry_size, winsorize, zscore

FACTOR_NAMES: tuple[str, ...] = ("ep", "bp", "momentum", "quality", "low_vol")


def signal_windows(periods_per_year: int) -> dict[str, int]:
    """Horizon, in periods, for momentum, volatility, covariance, and residual momentum.

    Monthly data uses a 12-1 momentum window and 24 months of covariance.
    Weekly data uses 52-4 and 78 weeks. Other frequencies scale like a year
    of lookback and about one month skipped.
    """

    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if periods_per_year == 12:
        lookback, skip, vol, cov = 12, 1, 12, 24
    elif periods_per_year >= 52:
        lookback, skip, vol, cov = 52, 4, 52, 78
    else:
        skip = max(1, int(round(periods_per_year / 12)))
        lookback = max(skip + 1, int(round(periods_per_year)))
        vol = lookback
        cov = max(lookback * 2, periods_per_year)
    return {
        "mom_lookback": lookback,
        "mom_skip": skip,
        "vol_window": vol,
        "cov_window": cov,
        "resid_lookback": lookback,
        "resid_skip": skip,
    }


def min_asof_index(periods_per_year: int) -> int:
    """Smallest date index at which every default signal is fully defined."""

    windows = signal_windows(periods_per_year)
    return max(
        windows["mom_lookback"] + windows["mom_skip"] - 1,
        windows["vol_window"] - 1,
        windows["cov_window"] - 1,
        windows["resid_lookback"] + windows["resid_skip"],
    )


def trailing_compound(
    returns: pd.DataFrame,
    asof: int,
    lookback: int,
    skip: int,
) -> pd.Series:
    """Compound return over a lagged window ending ``skip`` periods before ``asof``.

    With monthly ``lookback=12`` and ``skip=1`` this is classic 12-1 momentum:
    the last completed month is left out. Rows after ``asof`` are ignored.
    """

    if lookback < 1 or skip < 0:
        raise ValueError("lookback must be >= 1 and skip must be >= 0")
    if asof < 0 or asof >= len(returns):
        raise IndexError("asof is outside the return history")
    end = asof - skip
    start = end - lookback + 1
    empty = pd.Series(np.nan, index=returns.columns, dtype=float)
    if start < 0 or end < 0:
        return empty
    window = returns.iloc[start : end + 1]
    compounded = (1.0 + window).prod(axis=0, skipna=False) - 1.0
    return compounded.astype(float)


def trailing_volatility(returns: pd.DataFrame, asof: int, window: int) -> pd.Series:
    """Sample standard deviation of simple returns over ``window`` periods through ``asof``."""

    if window < 2:
        raise ValueError("volatility window must be at least 2")
    if asof < 0 or asof >= len(returns):
        raise IndexError("asof is outside the return history")
    start = asof - window + 1
    if start < 0:
        return pd.Series(np.nan, index=returns.columns, dtype=float)
    return returns.iloc[start : asof + 1].std(axis=0, ddof=1).astype(float)


def compute_raw_factors(
    panel: MarketPanel,
    asof: int,
    universe: pd.Index,
    *,
    mom_lookback: int,
    mom_skip: int,
    vol_window: int,
) -> pd.DataFrame:
    """Raw descriptors on ``universe`` at ``asof``: EP, BP, 12-1 momentum, ROE, low-vol.

    Earnings yield and book-to-price use the close fundamentals stored on
    ``asof``. Momentum and volatility use returns through ``asof`` only.
    Low-volatility is minus trailing volatility so that a high score is a
    quieter name.
    """

    names = pd.Index(universe)
    cap = panel.market_cap.iloc[asof].reindex(names).astype(float)
    earnings = panel.earnings.iloc[asof].reindex(names).astype(float)
    book = panel.book_equity.iloc[asof].reindex(names).astype(float)
    safe_cap = cap.where(cap > 0)
    safe_book = book.where(book > 0)
    history = panel.returns.reindex(columns=names)
    momentum = trailing_compound(history, asof, mom_lookback, mom_skip)
    low_vol = -trailing_volatility(history, asof, vol_window)
    return pd.DataFrame(
        {
            "ep": earnings / safe_cap,
            "bp": book / safe_cap,
            "momentum": momentum,
            "quality": earnings / safe_book,
            "low_vol": low_vol,
        },
        index=names,
    )


def combine_factors(
    raw: pd.DataFrame,
    weights: dict[str, float],
    industry: pd.Series,
    log_size: pd.Series,
    *,
    neutralize_size: bool = True,
) -> pd.Series:
    """Winsorize, neutralize, z-score, and weight descriptors into one alpha.

    Weights are renormalized over the strictly positive ones. A zero weight
    drops that sleeve.
    """

    unknown = set(weights) - set(FACTOR_NAMES)
    if unknown:
        raise ValueError(f"unknown factor names: {sorted(unknown)}")
    positive = {name: float(weight) for name, weight in weights.items() if float(weight) > 0}
    total = float(sum(positive.values()))
    if total <= 0:
        raise ValueError("at least one factor weight must be positive")
    acc: pd.Series | None = None
    for name, weight in positive.items():
        cleaned = winsorize(raw[name])
        neutral = neutralize_industry_size(
            cleaned,
            industry.reindex(cleaned.index),
            log_size.reindex(cleaned.index),
            neutralize_size=neutralize_size,
        )
        scored = zscore(neutral)
        share = weight / total
        acc = scored * share if acc is None else acc + scored * share
    assert acc is not None
    return zscore(acc)


def residual_momentum_score(
    panel: MarketPanel,
    asof: int,
    universe: pd.Index,
    *,
    lookback: int,
    skip: int,
    neutralize_size: bool = True,
) -> pd.Series:
    """Sum of lagged monthly (or weekly) residuals, then cross-sectionally scored.

    Each period's simple return is industry-demeaned and, by default,
    residualized on log market cap known at the *previous* close, so the
    size regressor does not contain the return being explained. The most
    recent ``skip`` periods are excluded (the 12-1 convention when skip is 1).
    The summed score is neutralized once more and z-scored.

    This is not price momentum. Price momentum compounds total return;
    residual momentum compounds what industry and size did not explain.
    """

    if lookback < 1 or skip < 0:
        raise ValueError("lookback must be >= 1 and skip must be >= 0")
    names = pd.Index(universe)
    industry = panel.industry.reindex(names)
    end = asof - skip
    start = end - lookback + 1
    if start < 1 or end < 1:
        return pd.Series(np.nan, index=names, dtype=float)
    acc = pd.Series(0.0, index=names, dtype=float)
    for period in range(start, end + 1):
        current = panel.returns.iloc[period].reindex(names).astype(float)
        lagged_cap = panel.market_cap.iloc[period - 1].reindex(names).astype(float)
        log_size = np.log(lagged_cap.where(lagged_cap > 0))
        resid = neutralize_industry_size(
            winsorize(current),
            industry,
            log_size,
            neutralize_size=neutralize_size,
        )
        acc = acc + resid.fillna(0.0)
    cap_now = panel.market_cap.iloc[asof].reindex(names).astype(float)
    score = neutralize_industry_size(
        winsorize(acc),
        industry,
        np.log(cap_now.where(cap_now > 0)),
        neutralize_size=neutralize_size,
    )
    return zscore(score)

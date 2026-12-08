"""In-memory market panel shared by every strategy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MarketPanel:
    """Point-in-time panel for one simulated (or adapter-supplied) history.

    ``returns.iloc[t]`` is the simple return earned over the period that
    *ends* on ``dates[t]``. A decision at date index ``t`` may use rows
    ``0..t`` only, and earns ``returns.iloc[t + 1]``.

    Benchmark weight rows are close-of-day cap weights within one index
    universe and sum to one.
    """

    dates: pd.DatetimeIndex
    returns: pd.DataFrame
    prices: pd.DataFrame
    market_cap: pd.DataFrame
    book_equity: pd.DataFrame
    earnings: pd.DataFrame
    industry: pd.Series
    universes: dict[str, pd.Index]
    benchmark_weights: dict[str, pd.DataFrame]
    periods_per_year: int
    freq: str
    min_asof_index: int
    seed: int | None = None

    def __post_init__(self) -> None:
        self.universes = {key: pd.Index(names) for key, names in self.universes.items()}


def validate_panel(panel: MarketPanel) -> None:
    """Raise ``ValueError`` if the panel breaks the backtest contract."""

    n_dates = len(panel.dates)
    frames = {
        "returns": panel.returns,
        "prices": panel.prices,
        "market_cap": panel.market_cap,
        "book_equity": panel.book_equity,
        "earnings": panel.earnings,
    }
    for name, frame in frames.items():
        if len(frame.index) != n_dates:
            raise ValueError(f"{name} row count does not match dates")
        if frame.isna().any().any():
            raise ValueError(f"{name} contains NaN")
    if (panel.returns <= -1.0).any().any():
        raise ValueError("simple returns must be greater than -100%")
    if (panel.market_cap <= 0).any().any():
        raise ValueError("market cap must be positive")
    if (panel.book_equity <= 0).any().any():
        raise ValueError("book equity must be positive")
    if (panel.earnings <= 0).any().any():
        raise ValueError("earnings must be positive")
    if panel.periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if panel.min_asof_index < 0:
        raise ValueError("min_asof_index must be non-negative")

    all_names = list(panel.returns.columns)
    if len(set(all_names)) != len(all_names):
        raise ValueError("duplicate tickers in returns")
    if set(panel.industry.index) != set(all_names):
        raise ValueError("industry index must match the return columns")
    if panel.industry.isna().any():
        raise ValueError("industry labels contain NaN")

    seen: set[str] = set()
    for key, names in panel.universes.items():
        unknown = set(names) - set(all_names)
        if unknown:
            raise ValueError(f"universe {key} has tickers missing from returns")
        overlap = seen & set(names)
        if overlap:
            raise ValueError(f"universe {key} overlaps another universe")
        seen |= set(names)
        weights = panel.benchmark_weights.get(key)
        if weights is None:
            raise ValueError(f"missing benchmark weights for {key}")
        if set(weights.columns) != set(names):
            raise ValueError(f"benchmark columns do not match universe {key}")
        if len(weights.index) != n_dates:
            raise ValueError(f"benchmark {key} row count does not match dates")
        sums = weights.sum(axis=1).to_numpy(dtype=float)
        if not np.allclose(sums, 1.0, atol=1e-8):
            raise ValueError(f"benchmark {key} weights must sum to 1")
        if (weights.to_numpy(dtype=float) < -1e-12).any():
            raise ValueError(f"benchmark {key} has negative weights")

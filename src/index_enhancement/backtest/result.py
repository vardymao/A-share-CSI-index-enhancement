"""Backtest output passed to the report printer and the tests."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class BacktestResult:
    """Net-of-cost index-enhancement result on one strategy and one panel."""

    strategy_name: str
    display_name: str
    benchmark_key: str
    universe_size: int
    seed: int | None
    start: pd.Timestamp
    end: pd.Timestamp
    periods_per_year: int
    rebalance_every: int
    cost_bps: float
    n_rebalances: int
    metrics: dict[str, float]
    portfolio_returns: pd.Series
    gross_returns: pd.Series
    benchmark_returns: pd.Series
    turnovers: pd.Series
    last_weights: pd.Series
    last_benchmark: pd.Series
    last_industry: pd.Series
    notes: str

    @property
    def active_returns(self) -> pd.Series:
        """Net portfolio return minus the benchmark return, period by period."""

        return self.portfolio_returns - self.benchmark_returns

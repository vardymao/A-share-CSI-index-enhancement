"""Backtest timing: next-period returns, drift, turnover, and cost."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from index_enhancement.backtest.engine import run_backtest
from index_enhancement.data.panel import MarketPanel
from index_enhancement.strategies.base import EnhancementStrategy


class _Fixed(EnhancementStrategy):
    def __init__(self, weights: pd.Series) -> None:
        self._weights = weights.astype(float)
        self.name = "fixed"
        self.display_name = "固定权重"
        self.universe_key = "u"
        self.benchmark_key = "u"

    def target_weights(self, panel: MarketPanel, asof: int) -> pd.Series:
        return self._weights.copy()

    def describe(self) -> str:
        return "测试用固定权重"


def _panel(returns: np.ndarray) -> MarketPanel:
    dates = pd.date_range("2020-01-31", periods=len(returns), freq="ME")
    names = pd.Index(["A", "B"])
    frame = pd.DataFrame(returns, index=dates, columns=names, dtype=float)
    bench = pd.DataFrame(0.5, index=dates, columns=names)
    return MarketPanel(
        dates=pd.DatetimeIndex(dates),
        returns=frame,
        prices=100.0 * (1.0 + frame).cumprod(),
        market_cap=pd.DataFrame(100.0, index=dates, columns=names),
        book_equity=pd.DataFrame(50.0, index=dates, columns=names),
        earnings=pd.DataFrame(5.0, index=dates, columns=names),
        industry=pd.Series(["银行", "电子"], index=names),
        universes={"u": names},
        benchmark_weights={"u": bench},
        periods_per_year=12,
        freq="M",
        min_asof_index=0,
        seed=1,
    )


def test_first_period_return_turnover_and_cost() -> None:
    returns = np.array(
        [
            [0.01, 0.02],
            [0.10, -0.05],
            [0.05, -0.02],
            [-0.02, 0.04],
            [0.03, 0.01],
        ]
    )
    panel = _panel(returns)
    strategy = _Fixed(pd.Series({"A": 0.7, "B": 0.3}))
    result = run_backtest(panel, strategy, rebalance_every=1, cost_bps=0.0)
    assert result.gross_returns.iloc[0] == pytest.approx(0.7 * 0.10 + 0.3 * -0.05)
    assert result.benchmark_returns.iloc[0] == pytest.approx(0.5 * 0.10 + 0.5 * -0.05)
    assert result.turnovers.iloc[0] == pytest.approx(0.2)
    assert result.portfolio_returns.iloc[0] == pytest.approx(result.gross_returns.iloc[0])

    costly = run_backtest(panel, strategy, rebalance_every=1, cost_bps=100.0)
    assert costly.portfolio_returns.iloc[0] == pytest.approx(result.gross_returns.iloc[0] - 0.2 * 0.01)


def test_weights_drift_between_rebalances() -> None:
    returns = np.array(
        [
            [0.00, 0.00],
            [0.10, -0.05],
            [0.05, -0.02],
            [0.01, 0.02],
            [0.00, 0.01],
        ]
    )
    panel = _panel(returns)
    target = pd.Series({"A": 0.7, "B": 0.3})
    result = run_backtest(panel, _Fixed(target), rebalance_every=10, cost_bps=0.0)
    grown = target * (1.0 + pd.Series({"A": 0.10, "B": -0.05}))
    drifted = grown / float(grown.sum())
    expected = float((drifted * pd.Series({"A": 0.05, "B": -0.02})).sum())
    assert result.gross_returns.iloc[1] == pytest.approx(expected)
    assert result.n_rebalances == 1


def test_rebalance_every_counts_decision_dates() -> None:
    returns = np.zeros((8, 2))
    returns[:, 0] = 0.01
    panel = _panel(returns)
    strategy = _Fixed(pd.Series({"A": 0.6, "B": 0.4}))
    monthly = run_backtest(panel, strategy, rebalance_every=1, cost_bps=0.0)
    quarterly = run_backtest(panel, strategy, rebalance_every=3, cost_bps=0.0)
    assert monthly.n_rebalances == 7
    assert quarterly.n_rebalances == 3
    assert len(monthly.portfolio_returns) == 7

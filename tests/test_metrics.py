"""Annualization, tracking error, information ratio, and drawdown."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from index_enhancement.backtest.metrics import max_drawdown, performance_metrics


def test_max_drawdown_peak_to_trough() -> None:
    returns = pd.Series([0.10, -0.50, 0.20])
    assert max_drawdown(returns) == pytest.approx(0.50)
    assert max_drawdown(pd.Series([0.01, 0.02, 0.03])) == pytest.approx(0.0)


def test_tracking_error_and_information_ratio() -> None:
    port = pd.Series([0.02, 0.00, -0.01, 0.03])
    bench = pd.Series([0.01, 0.01, 0.01, 0.01])
    gross = port.copy()
    turnovers = pd.Series([0.10, 0.20])
    metrics = performance_metrics(
        port, bench, gross, turnovers, periods_per_year=12, rebalance_every=1
    )
    active = (port - bench).to_numpy()
    te = float(pd.Series(active).std(ddof=1) * math.sqrt(12))
    arith = float(active.mean() * 12)
    assert metrics["tracking_error"] == pytest.approx(te)
    assert metrics["ann_excess_arithmetic"] == pytest.approx(arith)
    assert metrics["information_ratio"] == pytest.approx(arith / te)
    assert metrics["avg_turnover_one_way"] == pytest.approx(0.15)
    assert metrics["ann_turnover_one_way"] == pytest.approx(0.30 / (4 / 12))
    assert metrics["ann_cost_drag"] == pytest.approx(0.0)
    assert metrics["n_periods"] == 4


def test_cost_drag_is_the_gap_between_gross_and_net() -> None:
    gross = pd.Series([0.02, 0.01, 0.00, 0.03])
    net = gross - pd.Series([0.001, 0.0, 0.0, 0.001])
    bench = pd.Series(0.0, index=gross.index)
    metrics = performance_metrics(
        net, bench, gross, pd.Series([0.1]), periods_per_year=12, rebalance_every=1
    )
    assert metrics["ann_cost_drag"] == pytest.approx(float((gross - net).mean() * 12))
    assert metrics["ann_excess_arithmetic_gross"] > metrics["ann_excess_arithmetic"]

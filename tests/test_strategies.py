"""The three strategies are distinct, constrained, and free of lookahead."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from index_enhancement.backtest.engine import run_backtest
from index_enhancement.data.synthetic import generate_market
from index_enhancement.factors.compute import signal_windows
from index_enhancement.portfolio.risk import ex_ante_tracking_error, shrink_covariance
from index_enhancement.strategies import (
    CSI300_FACTOR_WEIGHTS,
    build_csi1000_strategy,
    build_csi300_strategy,
    build_residual_momentum_strategy,
)
from index_enhancement.strategies.multifactor import MultiFactorEnhancement


def test_factor_mixes_and_universes_differ() -> None:
    large = build_csi300_strategy()
    small = build_csi1000_strategy()
    residual = build_residual_momentum_strategy("csi1000")
    assert large.universe_key == "csi300"
    assert small.universe_key == "csi1000"
    assert large.factor_weights != small.factor_weights
    assert large.te_target < small.te_target
    assert CSI300_FACTOR_WEIGHTS["ep"] > small.factor_weights["ep"]
    assert small.factor_weights["momentum"] > large.factor_weights["momentum"]
    assert residual.name == "residual"
    assert residual.benchmark_key == "csi1000"
    assert "EP" in residual.describe()


def test_strategy_weights_obey_constraints_and_differ() -> None:
    panel = generate_market(seed=7, n_csi300=24, n_csi1000=28, n_periods=40)
    asof = panel.min_asof_index
    books = [
        build_csi300_strategy(),
        build_csi1000_strategy(),
        build_residual_momentum_strategy("csi1000"),
    ]
    held = {strategy.name + strategy.universe_key: strategy.target_weights(panel, asof) for strategy in books}
    multi = held["csi1000csi1000"]
    resid = held["residualcsi1000"]
    assert not np.allclose(multi, resid, atol=1e-4)
    for strategy in books:
        weights = held[strategy.name + strategy.universe_key]
        bench = strategy.benchmark_row(panel, asof)
        industry = panel.industry.reindex(weights.index)
        assert weights.sum() == pytest.approx(1.0, abs=1e-6)
        assert (weights >= -1e-8).all()
        active = weights - bench
        assert active.abs().max() <= strategy.active_name_cap + 1e-5
        for _, group in active.groupby(industry):
            assert abs(float(group.sum())) <= strategy.industry_active_cap + 1e-5
        windows = signal_windows(panel.periods_per_year)
        start = asof - windows["cov_window"] + 1
        cov = shrink_covariance(panel.returns.loc[:, weights.index].iloc[start : asof + 1])
        te = ex_ante_tracking_error(active, cov, panel.periods_per_year)
        assert te <= strategy.te_target + 1e-4


def test_no_lookahead_in_target_weights() -> None:
    panel = generate_market(seed=5, n_csi300=20, n_csi1000=20, n_periods=40)
    asof = panel.min_asof_index
    strategies = [build_csi300_strategy(), build_residual_momentum_strategy("csi300")]
    originals = [strategy.target_weights(panel, asof) for strategy in strategies]
    panel.returns.iloc[asof + 1 :] = 0.25
    panel.earnings.iloc[asof + 1 :] *= 4.0
    panel.market_cap.iloc[asof + 1 :] *= 3.0
    for strategy, original in zip(strategies, originals, strict=True):
        pd.testing.assert_series_equal(original, strategy.target_weights(panel, asof))


def test_residual_ignores_fundamentals_multifactor_does_not() -> None:
    panel = generate_market(seed=9, n_csi300=24, n_csi1000=24, n_periods=40)
    asof = panel.min_asof_index
    residual = build_residual_momentum_strategy("csi300")
    before = residual.target_weights(panel, asof)
    panel.earnings.iloc[:, :] *= 3.0
    panel.book_equity.iloc[:, :] *= 0.4
    after = residual.target_weights(panel, asof)
    pd.testing.assert_series_equal(before, after)

    fresh = generate_market(seed=9, n_csi300=24, n_csi1000=24, n_periods=40)
    multi = build_csi300_strategy()
    base = multi.target_weights(fresh, asof)
    names = fresh.universes["csi300"]
    fresh.earnings.iloc[asof, :] = fresh.earnings.iloc[asof] * np.linspace(0.2, 4.0, fresh.earnings.shape[1])
    # Keep the CSI 300 block strictly positive and very dispersed.
    fresh.earnings.loc[fresh.dates[asof], names] = np.linspace(0.5, 40.0, len(names))
    moved = multi.target_weights(fresh, asof)
    assert not np.allclose(base, moved, atol=1e-4)


def test_backtest_window_on_a_real_strategy() -> None:
    panel = generate_market(seed=3, n_csi300=16, n_csi1000=16, n_periods=36)
    result = run_backtest(panel, build_csi300_strategy(), rebalance_every=3, cost_bps=10.0)
    assert len(result.portfolio_returns) == len(panel.dates) - panel.min_asof_index - 1
    assert result.n_rebalances == 4
    assert np.isfinite(result.metrics["tracking_error"])
    assert result.metrics["ann_cost_drag"] > 0


def test_strong_value_premium_is_harvested() -> None:
    panel = generate_market(
        seed=123,
        n_csi300=36,
        n_csi1000=16,
        n_periods=48,
        premia={"ep": 0.02, "bp": 0.0, "momentum": 0.0, "quality": 0.0, "low_vol": 0.0},
        idio_ar=0.0,
        idio_vol_scale=0.45,
        size_premium=0.0,
    )
    strategy = MultiFactorEnhancement(
        name="ep_only",
        display_name="EP",
        universe_key="csi300",
        factor_weights={"ep": 1.0, "bp": 0.0, "momentum": 0.0, "quality": 0.0, "low_vol": 0.0},
        te_target=0.12,
        active_name_cap=0.04,
        industry_active_cap=0.10,
        max_weight=0.15,
    )
    result = run_backtest(panel, strategy, rebalance_every=1, cost_bps=0.0)
    assert result.metrics["ann_excess_arithmetic"] > 0.0


def test_strong_residual_momentum_is_harvested() -> None:
    panel = generate_market(
        seed=21,
        n_csi300=16,
        n_csi1000=40,
        n_periods=48,
        premia={"ep": 0.0, "bp": 0.0, "momentum": 0.0, "quality": 0.0, "low_vol": 0.0},
        idio_ar=0.45,
        idio_vol_scale=1.0,
        size_premium=0.0,
    )
    strategy = build_residual_momentum_strategy("csi1000")
    strategy.te_target = 0.15
    strategy.active_name_cap = 0.04
    strategy.industry_active_cap = 0.10
    result = run_backtest(panel, strategy, rebalance_every=1, cost_bps=0.0)
    assert result.metrics["ann_excess_arithmetic"] > 0.0


def test_changing_past_returns_changes_momentum_weights() -> None:
    panel = generate_market(seed=4, n_csi300=20, n_csi1000=16, n_periods=36)
    asof = panel.min_asof_index
    strategy = build_csi300_strategy()
    base = strategy.target_weights(panel, asof)
    panel.returns.iloc[: asof + 1, :] = 0.0
    panel.returns.iloc[asof - 8 : asof, 0] = 0.08
    moved = strategy.target_weights(panel, asof)
    assert not np.allclose(base.to_numpy(), moved.to_numpy(), atol=1e-4)

"""Periodic-rebalance backtest. Weights decided at t earn the return at t+1."""

from __future__ import annotations

import numpy as np
import pandas as pd

from index_enhancement.backtest.metrics import performance_metrics
from index_enhancement.backtest.result import BacktestResult
from index_enhancement.data.panel import MarketPanel
from index_enhancement.strategies.base import EnhancementStrategy


def _one_way_turnover(new: pd.Series, old: pd.Series) -> float:
    aligned = pd.concat([new.astype(float), old.astype(float)], axis=1, keys=["new", "old"]).fillna(0.0)
    return 0.5 * float((aligned["new"] - aligned["old"]).abs().sum())


def _drift(weights: pd.Series, asset_returns: pd.Series) -> pd.Series:
    grown = weights.astype(float) * (1.0 + asset_returns.reindex(weights.index).astype(float))
    total = float(grown.sum())
    if not np.isfinite(total) or total <= 1e-12:
        return weights.astype(float)
    return grown / total


def run_backtest(
    panel: MarketPanel,
    strategy: EnhancementStrategy,
    *,
    rebalance_every: int = 1,
    cost_bps: float = 15.0,
) -> BacktestResult:
    """Rebalance every ``rebalance_every`` periods and charge one-way cost.

    The book starts on the benchmark, so the first turnover is the initial
    tilt away from index weights. Between rebalances, weights drift with
    constituent returns. The benchmark leg is the stored cap-weight row at
    the decision close, which for this panel is the drifted cap-weight index.

    Cost model: ``one_way_turnover * cost_bps / 10000``, subtracted from the
    portfolio return of the period that begins at the rebalance. One-way
    turnover is half the L1 distance between weight vectors. ``cost_bps`` is
    an all-in educational assumption (commission, spread, and half of a
    sell-side tax), not a broker tariff.
    """

    if rebalance_every < 1:
        raise ValueError("rebalance_every must be at least 1")
    if cost_bps < 0:
        raise ValueError("cost_bps must be non-negative")
    names = panel.universes[strategy.universe_key]
    benchmark_frame = panel.benchmark_weights[strategy.benchmark_key].reindex(columns=names)
    first = int(panel.min_asof_index)
    last_decision = len(panel.dates) - 2
    if first > last_decision:
        raise ValueError(
            f"panel length {len(panel.dates)} is shorter than min_asof_index {first}; "
            "generate a longer history"
        )
    decision_index = list(range(first, last_decision + 1, rebalance_every))
    if not decision_index:
        raise ValueError("no rebalance dates in the sample")

    cost_rate = float(cost_bps) / 10000.0
    held: pd.Series | None = None
    gross_list: list[float] = []
    net_list: list[float] = []
    bench_list: list[float] = []
    return_dates: list[pd.Timestamp] = []
    turnover_values: list[float] = []
    turnover_dates: list[pd.Timestamp] = []
    last_target = benchmark_frame.iloc[first].astype(float)
    last_bench = last_target.copy()

    for t in range(first, last_decision + 1):
        if t in decision_index or held is None:
            target = strategy.target_weights(panel, t).reindex(names).astype(float)
            target = target.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            if (not np.isfinite(target.to_numpy()).all()) or float(target.sum()) <= 0:
                target = benchmark_frame.iloc[t].astype(float)
            else:
                target = target.clip(lower=0.0)
                target = target / float(target.sum())
            reference = benchmark_frame.iloc[t].astype(float) if held is None else held
            turnover = _one_way_turnover(target, reference)
            turnover_values.append(turnover)
            turnover_dates.append(panel.dates[t])
            held = target
            last_target = target
            last_bench = benchmark_frame.iloc[t].astype(float)
            period_cost = turnover * cost_rate
        else:
            period_cost = 0.0

        asset_r = panel.returns.iloc[t + 1].reindex(names).astype(float)
        assert held is not None
        gross = float((held * asset_r).sum())
        bench_r = float((benchmark_frame.iloc[t].astype(float) * asset_r).sum())
        gross_list.append(gross)
        net_list.append(gross - period_cost)
        bench_list.append(bench_r)
        return_dates.append(panel.dates[t + 1])
        held = _drift(held, asset_r)

    index = pd.DatetimeIndex(return_dates, name="date")
    portfolio = pd.Series(net_list, index=index, name="portfolio")
    gross_s = pd.Series(gross_list, index=index, name="gross")
    benchmark = pd.Series(bench_list, index=index, name="benchmark")
    if len(portfolio) < 3:
        raise ValueError("backtest produced fewer than 3 return observations; extend the sample")
    turnovers = pd.Series(turnover_values, index=pd.DatetimeIndex(turnover_dates), name="turnover_one_way")
    metrics = performance_metrics(
        portfolio,
        benchmark,
        gross_s,
        turnovers,
        periods_per_year=panel.periods_per_year,
        rebalance_every=rebalance_every,
    )
    return BacktestResult(
        strategy_name=strategy.name,
        display_name=strategy.display_name,
        benchmark_key=strategy.benchmark_key,
        universe_size=len(names),
        seed=panel.seed,
        start=index[0],
        end=index[-1],
        periods_per_year=panel.periods_per_year,
        rebalance_every=rebalance_every,
        cost_bps=float(cost_bps),
        n_rebalances=len(turnovers),
        metrics=metrics,
        portfolio_returns=portfolio,
        gross_returns=gross_s,
        benchmark_returns=benchmark,
        turnovers=turnovers,
        last_weights=last_target,
        last_benchmark=last_bench,
        last_industry=panel.industry.reindex(names),
        notes=strategy.describe(),
    )

"""Performance statistics for an enhanced portfolio versus its benchmark.

Annualization uses ``periods_per_year`` (12 or 52). Information ratio is
arithmetic annualized active return divided by annualized tracking error.
Geometric excess is the gap between the two compound annual growth rates and
is reported separately because volatility drag can make it differ from the
arithmetic number that enters the information ratio.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough loss as a positive fraction. ``0.2`` means 20%."""

    if len(returns) == 0:
        return float("nan")
    wealth = (1.0 + returns.astype(float)).cumprod()
    peak = wealth.cummax()
    drawdown = wealth / peak - 1.0
    return float(-drawdown.min())


def _geometric(returns: pd.Series, periods_per_year: int) -> float:
    n = len(returns)
    if n == 0:
        return float("nan")
    wealth = float(np.prod(1.0 + returns.to_numpy(dtype=float)))
    if wealth <= 0 or not math.isfinite(wealth):
        return float("nan")
    return wealth ** (periods_per_year / n) - 1.0


def _tracking_error(active: pd.Series, periods_per_year: int) -> float:
    if len(active) < 2:
        return float("nan")
    return float(active.std(ddof=1) * math.sqrt(periods_per_year))


def performance_metrics(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    gross_returns: pd.Series,
    turnovers: pd.Series,
    *,
    periods_per_year: int,
    rebalance_every: int,
) -> dict[str, float]:
    """Summarize a net-of-cost backtest. ``turnovers`` are one-way, one value per rebalance."""

    if periods_per_year <= 0 or rebalance_every <= 0:
        raise ValueError("periods_per_year and rebalance_every must be positive")
    port = portfolio_returns.astype(float)
    bench = benchmark_returns.astype(float)
    gross = gross_returns.astype(float)
    active = port - bench
    active_gross = gross - bench
    n = len(port)
    te = _tracking_error(active, periods_per_year)
    te_gross = _tracking_error(active_gross, periods_per_year)
    arith = float(active.mean() * periods_per_year) if n else float("nan")
    arith_gross = float(active_gross.mean() * periods_per_year) if n else float("nan")
    ir = arith / te if math.isfinite(te) and te > 1e-12 else float("nan")
    ir_gross = arith_gross / te_gross if math.isfinite(te_gross) and te_gross > 1e-12 else float("nan")
    vol = float(port.std(ddof=1) * math.sqrt(periods_per_year)) if n > 1 else float("nan")
    years = n / periods_per_year if n else float("nan")
    turnover_values = turnovers.to_numpy(dtype=float) if len(turnovers) else np.array([], dtype=float)
    avg_turnover = float(turnover_values.mean()) if len(turnover_values) else float("nan")
    ann_turnover = float(turnover_values.sum() / years) if years and years > 0 else float("nan")
    cost = (gross - port).astype(float)
    ann_cost = float(cost.mean() * periods_per_year) if n else float("nan")
    ann_port = _geometric(port, periods_per_year)
    ann_bench = _geometric(bench, periods_per_year)
    return {
        "ann_return": ann_port,
        "ann_benchmark": ann_bench,
        "ann_excess_geometric": ann_port - ann_bench,
        "ann_excess_arithmetic": arith,
        "ann_excess_arithmetic_gross": arith_gross,
        "tracking_error": te,
        "tracking_error_gross": te_gross,
        "information_ratio": ir,
        "information_ratio_gross": ir_gross,
        "ann_vol": vol,
        "max_drawdown": max_drawdown(port),
        "benchmark_max_drawdown": max_drawdown(bench),
        "excess_max_drawdown": max_drawdown(active),
        "avg_turnover_one_way": avg_turnover,
        "ann_turnover_one_way": ann_turnover,
        "active_hit_rate": float((active > 0).mean()) if n else float("nan"),
        "ann_cost_drag": ann_cost,
        "n_periods": float(n),
    }

"""Text and CSV reports. Numbers are whatever the backtest just produced."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from index_enhancement.backtest.result import BacktestResult

BENCHMARK_LABELS = {
    "csi300": "沪深300（合成基准）",
    "csi1000": "中证1000（合成基准）",
}


def _pct(value: float) -> str:
    if not np.isfinite(value):
        return "   n/a"
    return f"{value * 100:7.2f}%"


def _num(value: float) -> str:
    if not np.isfinite(value):
        return "  n/a"
    return f"{value:6.2f}"


def _visual_width(text: str) -> int:
    return sum(2 if ord(ch) > 127 else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _visual_width(text))


def _industry_lines(result: BacktestResult, n: int = 5) -> list[str]:
    weights = result.last_weights.astype(float)
    benchmark = result.last_benchmark.reindex(weights.index).astype(float)
    industry = result.last_industry.reindex(weights.index)
    grouped = (weights - benchmark).groupby(industry, sort=False).sum().sort_values()
    if float(grouped.abs().max()) < 1e-6:
        return ["  （行业主动权重近似为 0）"]
    picks = pd.concat([grouped.tail(n), grouped.head(n)]).groupby(level=0).first()
    ordered = picks.reindex(picks.abs().sort_values(ascending=False).index)
    lines = ["  行业主动（正为超配）"]
    for name, value in ordered.items():
        lines.append(f"    {_pad(str(name), 12)} {value:+7.2%}")
    return lines


def _active_lines(result: BacktestResult, n: int = 5) -> list[str]:
    weights = result.last_weights.astype(float)
    benchmark = result.last_benchmark.reindex(weights.index).astype(float)
    industry = result.last_industry.reindex(weights.index)
    active = weights - benchmark
    lines: list[str] = []
    if float(active.abs().max()) < 1e-6:
        return ["  （主动权重近似为 0，组合贴近基准）"]
    blocks = (
        ("超配", active.sort_values(ascending=False).head(n)),
        ("低配", active.sort_values(ascending=True).head(n)),
    )
    for title, block in blocks:
        lines.append(f"  {title}")
        for ticker, value in block.items():
            ind = industry.loc[ticker]
            lines.append(
                f"    {ticker}  {_pad(str(ind), 10)} 权重 {weights.loc[ticker]:6.2%}"
                f"  基准 {benchmark.loc[ticker]:6.2%}  主动 {value:+7.2%}"
            )
    return lines


def render_report(result: BacktestResult) -> str:
    """Full text report for one strategy."""

    m = result.metrics
    bench = BENCHMARK_LABELS.get(result.benchmark_key, result.benchmark_key)
    lines = [
        f"=== {result.display_name} ===",
        (
            f"代码 {result.strategy_name} | 基准 {bench} | 成分 {result.universe_size} 只"
            f" | 种子 {result.seed}"
        ),
        (
            f"收益样本 {result.start.date()} → {result.end.date()}"
            f" | {int(m['n_periods'])} 期 | 调仓 {result.n_rebalances} 次"
            f"（每 {result.rebalance_every} 期） | 单边成本 {result.cost_bps:.0f} bps"
        ),
        result.notes,
        (
            f"年化收益(净) {_pct(m['ann_return'])}   年化波动 {_pct(m['ann_vol'])}"
            f"   最大回撤 {_pct(m['max_drawdown'])}"
        ),
        (
            f"基准年化     {_pct(m['ann_benchmark'])}"
            f"   基准最大回撤 {_pct(m['benchmark_max_drawdown'])}"
        ),
        (
            f"年化超额(算术,净) {_pct(m['ann_excess_arithmetic'])}"
            f"   年化超额(几何) {_pct(m['ann_excess_geometric'])}"
            f"   年化超额(算术,毛) {_pct(m['ann_excess_arithmetic_gross'])}"
        ),
        (
            f"跟踪误差(净) {_pct(m['tracking_error'])}"
            f"   信息比率(净) {_num(m['information_ratio'])}"
            f"   信息比率(毛) {_num(m['information_ratio_gross'])}"
            f"   超额最大回撤 {_pct(m['excess_max_drawdown'])}"
        ),
        (
            f"平均单边换手(每次调仓) {_pct(m['avg_turnover_one_way'])}"
            f"   年化单边换手 {_pct(m['ann_turnover_one_way'])}"
            f"   年化成本拖累 {_pct(m['ann_cost_drag'])}"
            f"   主动胜率 {_pct(m['active_hit_rate'])}"
        ),
        "期末主动权重（最后一次调仓，相对当时基准）:",
        *_industry_lines(result),
        *_active_lines(result),
    ]
    return "\n".join(lines)


def render_comparison(results: list[BacktestResult]) -> str:
    """One row per strategy. Useful after ``--strategy all``."""

    name_width = max(24, max(_visual_width(result.display_name) for result in results))
    header = (
        f"{_pad('策略', name_width)} {'年化超额':>10} {'跟踪误差':>10} {'信息比率':>8}"
        f" {'最大回撤':>10} {'年化换手':>10}"
    )
    rows = [header, "-" * _visual_width(header)]
    for result in results:
        m = result.metrics
        rows.append(
            f"{_pad(result.display_name, name_width)} {_pct(m['ann_excess_arithmetic']):>10}"
            f" {_pct(m['tracking_error']):>10} {_num(m['information_ratio']):>8}"
            f" {_pct(m['max_drawdown']):>10} {_pct(m['ann_turnover_one_way']):>10}"
        )
    rows.append("年化超额为算术口径、扣成本后。信息比率 = 该超额 / 跟踪误差。")
    return "\n".join(rows)


def results_frame(results: list[BacktestResult]) -> pd.DataFrame:
    """Flat table of metrics. One row per strategy."""

    rows: list[dict[str, object]] = []
    for result in results:
        row: dict[str, object] = {
            "strategy": result.strategy_name,
            "display_name": result.display_name,
            "benchmark": result.benchmark_key,
            "universe_size": result.universe_size,
            "seed": result.seed,
            "start": result.start.date().isoformat(),
            "end": result.end.date().isoformat(),
            "rebalance_every": result.rebalance_every,
            "cost_bps": result.cost_bps,
            "n_rebalances": result.n_rebalances,
        }
        row.update(result.metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def write_summary_csv(results: list[BacktestResult], path: str | Path) -> Path:
    """Write the summary table as UTF-8 with BOM so Excel opens the Chinese headers."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    results_frame(results).to_csv(target, index=False, encoding="utf-8-sig")
    return target

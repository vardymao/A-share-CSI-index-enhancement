"""Command-line demo for the three synthetic index-enhancement strategies."""

from __future__ import annotations

import argparse

from index_enhancement.backtest.engine import run_backtest
from index_enhancement.data.synthetic import generate_market
from index_enhancement.factors.compute import min_asof_index
from index_enhancement.reporting import render_comparison, render_report, write_summary_csv
from index_enhancement.strategies import (
    EnhancementStrategy,
    build_csi1000_strategy,
    build_csi300_strategy,
    build_residual_momentum_strategy,
    build_strategies,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m index_enhancement",
        description=(
            "教学用 CSI 指数增强仿真。行情为合成数据，不连接券商，不下单，不构成投资建议。"
        ),
    )
    parser.add_argument(
        "--strategy",
        choices=("csi300", "csi1000", "residual", "all"),
        default="all",
        help="csi300 多因子、csi1000 多因子、residual 残差动量，或 all（默认）",
    )
    parser.add_argument(
        "--residual-universe",
        choices=("csi300", "csi1000"),
        default="csi1000",
        help="残差动量所跟踪的基准。默认中证1000，便于和中证1000多因子对照",
    )
    parser.add_argument("--seed", type=int, default=42, help="合成数据随机种子（默认 42）")
    parser.add_argument(
        "--months",
        type=int,
        default=120,
        help="日历历史长度（月）。周频会换成相应的周数（默认 120）",
    )
    parser.add_argument("--freq", choices=("M", "W"), default="M", help="M 月频（默认）或 W 周频")
    parser.add_argument(
        "--rebalance-every",
        type=int,
        default=1,
        help="每隔多少期调仓。1 为每期，3 在月频下近似季度（默认 1）",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=15.0,
        help="单边交易成本，基点，乘在单边换手上（默认 15）",
    )
    parser.add_argument("--n-csi300", type=int, default=80, help="沪深300风格成分数量（默认 80，真实指数为 300）")
    parser.add_argument("--n-csi1000", type=int, default=120, help="中证1000风格成分数量（默认 120，真实指数为 1000）")
    parser.add_argument("--start", default="2015-01-31", help="合成样本起点（默认 2015-01-31）")
    parser.add_argument(
        "--output",
        default=None,
        help="可选。把绩效表写成 CSV，例如 outputs/summary.csv",
    )
    return parser


def _periods(freq: str, months: int) -> tuple[int, int]:
    if months < 1:
        raise ValueError("months must be positive")
    if freq == "W":
        periods_per_year = 52
        n_periods = int(round(months * 52 / 12))
    else:
        periods_per_year = 12
        n_periods = months
    return n_periods, periods_per_year


def _select(strategy: str, residual_universe: str) -> list[EnhancementStrategy]:
    if strategy == "all":
        return build_strategies(residual_universe)
    if strategy == "csi300":
        return [build_csi300_strategy()]
    if strategy == "csi1000":
        return [build_csi1000_strategy()]
    return [build_residual_momentum_strategy(residual_universe)]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rebalance_every < 1:
        parser.error("--rebalance-every 必须 >= 1")
    if args.cost_bps < 0:
        parser.error("--cost-bps 不能为负")
    try:
        n_periods, periods_per_year = _periods(args.freq, args.months)
    except ValueError as exc:
        parser.error(str(exc))
    needed = min_asof_index(periods_per_year) + 6
    if n_periods < needed:
        parser.error(
            f"样本太短。{args.freq} 频率至少需要 {needed} 期"
            f"（约 {math_months(needed, periods_per_year)} 个日历月）才能形成动量和协方差。"
        )
    try:
        panel = generate_market(
            seed=args.seed,
            n_csi300=args.n_csi300,
            n_csi1000=args.n_csi1000,
            n_periods=n_periods,
            freq=args.freq,
            start=args.start,
        )
    except ValueError as exc:
        parser.error(str(exc))
    freq_label = "月频" if args.freq == "M" else "周频"
    print("CSI 指数增强教学仿真 | 合成数据 | 非投资建议 | 无实盘")
    print(
        f"种子 {args.seed} | {freq_label} | {panel.dates[0].date()} → {panel.dates[-1].date()}"
        f" | {len(panel.dates)} 期 | 行业 {panel.industry.nunique()} 个"
    )
    print(
        f"股票池 沪深300风格 {args.n_csi300} 只，中证1000风格 {args.n_csi1000} 只"
        f"（演示用缩小池，不是交易所真实成分）"
    )
    print(
        "调仓在期末，只用当期及以前的数据，赚下一期收益。"
        f"单边成本 {args.cost_bps:.0f} bps × 单边换手。"
    )
    strategies = _select(args.strategy, args.residual_universe)
    results = []
    for strategy in strategies:
        print(f"\n运行 {strategy.display_name} ...", flush=True)
        result = run_backtest(
            panel,
            strategy,
            rebalance_every=args.rebalance_every,
            cost_bps=args.cost_bps,
        )
        results.append(result)
        print(render_report(result))
    if len(results) > 1:
        print("\n=== 对照（同一条合成路径） ===")
        print(render_comparison(results))
    print("\n注: 以上全部来自合成数据回测，不是历史实盘、不是审计业绩、不构成投资建议。")
    if args.output:
        path = write_summary_csv(results, args.output)
        print(f"已写入 {path}")
    return 0


def math_months(n_periods: int, periods_per_year: int) -> int:
    if periods_per_year == 12:
        return n_periods
    return int(round(n_periods * 12 / periods_per_year))


if __name__ == "__main__":
    raise SystemExit(main())

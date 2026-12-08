"""Multi-factor index enhancement shared by the CSI 300 and CSI 1000 sleeves."""

from __future__ import annotations

import numpy as np
import pandas as pd

from index_enhancement.data.panel import MarketPanel
from index_enhancement.factors.compute import combine_factors, compute_raw_factors, signal_windows
from index_enhancement.portfolio.construct import construct_enhanced_portfolio
from index_enhancement.portfolio.risk import shrink_covariance
from index_enhancement.strategies.base import EnhancementStrategy


class MultiFactorEnhancement(EnhancementStrategy):
    """Composite of value, momentum, quality, and low-volatility, tilted off a cap-weight benchmark.

    Each descriptor is winsorized, industry-neutralized, and (by default)
    size-neutralized before it is z-scored and weighted. CSI 300 and CSI 1000
    differ in universe, benchmark, factor mix, and how wide the active-risk
    budget is. They share this implementation on purpose.
    """

    def __init__(
        self,
        *,
        name: str,
        display_name: str,
        universe_key: str,
        factor_weights: dict[str, float],
        te_target: float,
        active_name_cap: float,
        industry_active_cap: float,
        max_weight: float = 0.10,
        neutralize_size: bool = True,
    ) -> None:
        self.name = name
        self.display_name = display_name
        self.universe_key = universe_key
        self.benchmark_key = universe_key
        self.factor_weights = {
            key: float(value) for key, value in factor_weights.items() if float(value) > 0
        }
        total = float(sum(self.factor_weights.values()))
        if total <= 0:
            raise ValueError("factor weights must sum to a positive number")
        self.factor_weights = {key: value / total for key, value in self.factor_weights.items()}
        self.te_target = float(te_target)
        self.active_name_cap = float(active_name_cap)
        self.industry_active_cap = float(industry_active_cap)
        self.max_weight = float(max_weight)
        self.neutralize_size = bool(neutralize_size)

    def describe(self) -> str:
        mix = ", ".join(f"{name}={weight:.0%}" for name, weight in self.factor_weights.items())
        size_note = "行业+市值中性" if self.neutralize_size else "行业中性"
        return (
            f"信号: 多因子（{size_note}）权重 {mix}。"
            f"月频动量为 12-1，周频为 52-4。\n"
            f"约束: 事前跟踪误差≤{self.te_target:.1%}，"
            f"个股主动权重≤{self.active_name_cap:.1%}，"
            f"行业主动权重≤{self.industry_active_cap:.1%}，"
            f"绝对权重≤{self.max_weight:.1%}（若基准个股权重已更高，则放宽到该权重）。"
        )

    def target_weights(self, panel: MarketPanel, asof: int) -> pd.Series:
        benchmark = self.benchmark_row(panel, asof)
        if asof < panel.min_asof_index:
            return benchmark.rename("weight")
        windows = signal_windows(panel.periods_per_year)
        names = panel.universes[self.universe_key]
        raw = compute_raw_factors(
            panel,
            asof,
            names,
            mom_lookback=windows["mom_lookback"],
            mom_skip=windows["mom_skip"],
            vol_window=windows["vol_window"],
        )
        industry = panel.industry.reindex(names)
        cap = panel.market_cap.iloc[asof].reindex(names).astype(float)
        log_size = np.log(cap.where(cap > 0))
        score = combine_factors(
            raw,
            self.factor_weights,
            industry,
            log_size,
            neutralize_size=self.neutralize_size,
        )
        start = asof - windows["cov_window"] + 1
        history = panel.returns.loc[:, names].iloc[start : asof + 1]
        cov = shrink_covariance(history)
        return construct_enhanced_portfolio(
            benchmark,
            score,
            industry,
            cov,
            te_target=self.te_target,
            active_name_cap=self.active_name_cap,
            industry_active_cap=self.industry_active_cap,
            max_weight=self.max_weight,
            periods_per_year=panel.periods_per_year,
            log_size=log_size,
            neutralize_size=self.neutralize_size,
        )

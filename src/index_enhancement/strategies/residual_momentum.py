"""行业中性残差动量增强。

Alpha is accumulated return *residuals*, not a composite of EP, BP, ROE,
price momentum, and low volatility. Default benchmark is the CSI 1000-style
universe so it can be compared with the multi-factor CSI 1000 sleeve on the
same index. Pass ``universe_key='csi300'`` to run it on the large-cap book.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from index_enhancement.data.panel import MarketPanel
from index_enhancement.factors.compute import residual_momentum_score, signal_windows
from index_enhancement.portfolio.construct import construct_enhanced_portfolio
from index_enhancement.portfolio.risk import shrink_covariance
from index_enhancement.strategies.base import EnhancementStrategy

_RISK = {
    "csi300": {"te_target": 0.045, "active_name_cap": 0.010, "industry_active_cap": 0.020},
    "csi1000": {"te_target": 0.060, "active_name_cap": 0.015, "industry_active_cap": 0.025},
}


class ResidualMomentumEnhancement(EnhancementStrategy):
    """Long-biased residual-momentum tilt with the same constraint language as the multi-factor sleeves."""

    def __init__(
        self,
        universe_key: str = "csi1000",
        *,
        neutralize_size: bool = True,
        te_target: float | None = None,
        active_name_cap: float | None = None,
        industry_active_cap: float | None = None,
        max_weight: float = 0.08,
    ) -> None:
        if universe_key not in _RISK:
            raise ValueError("universe_key must be 'csi300' or 'csi1000'")
        defaults = _RISK[universe_key]
        self.name = "residual"
        self.universe_key = universe_key
        self.benchmark_key = universe_key
        self.neutralize_size = bool(neutralize_size)
        self.te_target = float(defaults["te_target"] if te_target is None else te_target)
        self.active_name_cap = float(
            defaults["active_name_cap"] if active_name_cap is None else active_name_cap
        )
        self.industry_active_cap = float(
            defaults["industry_active_cap"] if industry_active_cap is None else industry_active_cap
        )
        self.max_weight = float(max_weight)
        label = "沪深300" if universe_key == "csi300" else "中证1000"
        self.display_name = f"行业中性残差动量增强（{label}）"

    def describe(self) -> str:
        size_note = "并剔除对数市值" if self.neutralize_size else "不剔除市值"
        return (
            "信号: 将每期收益对行业虚拟变量做中性"
            f"{size_note}，再把残差按 12-1（周频 52-4）累加后排序。"
            "不使用 EP、BP、ROE 或低波。\n"
            f"约束: 事前跟踪误差≤{self.te_target:.1%}，"
            f"个股主动权重≤{self.active_name_cap:.1%}，"
            f"行业主动权重≤{self.industry_active_cap:.1%}，"
            f"绝对权重≤{self.max_weight:.1%}。"
            "行业约束仍保留：中性化是信号步骤，限额是风险步骤。"
        )

    def target_weights(self, panel: MarketPanel, asof: int) -> pd.Series:
        benchmark = self.benchmark_row(panel, asof)
        if asof < panel.min_asof_index:
            return benchmark.rename("weight")
        windows = signal_windows(panel.periods_per_year)
        names = panel.universes[self.universe_key]
        score = residual_momentum_score(
            panel,
            asof,
            names,
            lookback=windows["resid_lookback"],
            skip=windows["resid_skip"],
            neutralize_size=self.neutralize_size,
        )
        industry = panel.industry.reindex(names)
        cap = panel.market_cap.iloc[asof].reindex(names).astype(float)
        log_size = np.log(cap.where(cap > 0))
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


def build_residual_momentum_strategy(universe_key: str = "csi1000") -> ResidualMomentumEnhancement:
    """Residual-momentum enhancement. Defaults to the CSI 1000-style benchmark."""

    return ResidualMomentumEnhancement(universe_key=universe_key)

"""沪深300指数增强：大盘价值与质量权重大于动量。"""

from __future__ import annotations

from index_enhancement.strategies.multifactor import MultiFactorEnhancement

# Large-cap enhancement budget. Value and profitability dominate; momentum is a sleeve.
CSI300_FACTOR_WEIGHTS: dict[str, float] = {
    "ep": 0.28,
    "bp": 0.22,
    "momentum": 0.15,
    "quality": 0.25,
    "low_vol": 0.10,
}


def build_csi300_strategy() -> MultiFactorEnhancement:
    """CSI 300-style multi-factor enhancement against the synthetic large-cap benchmark.

    Tracking error, single-name, and industry caps are tighter than the CSI 1000
    sleeve, in line with a large-cap enhanced-index mandate.
    """

    return MultiFactorEnhancement(
        name="csi300",
        display_name="沪深300指数增强",
        universe_key="csi300",
        factor_weights=CSI300_FACTOR_WEIGHTS,
        te_target=0.045,
        active_name_cap=0.010,
        industry_active_cap=0.020,
        max_weight=0.08,
        neutralize_size=True,
    )

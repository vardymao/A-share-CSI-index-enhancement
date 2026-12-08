"""中证1000指数增强：同样的多因子框架，小盘基准与更宽的主动风险。"""

from __future__ import annotations

from index_enhancement.strategies.multifactor import MultiFactorEnhancement

# Small/mid-cap mix. Momentum is the largest sleeve; value and quality stay in the book.
CSI1000_FACTOR_WEIGHTS: dict[str, float] = {
    "ep": 0.18,
    "bp": 0.12,
    "momentum": 0.35,
    "quality": 0.20,
    "low_vol": 0.15,
}


def build_csi1000_strategy() -> MultiFactorEnhancement:
    """CSI 1000-style multi-factor enhancement on the synthetic smaller-cap universe.

    The engine, neutralization, and constraint projector are the CSI 300 ones.
    The tradable universe, benchmark weights, factor mix, and risk budget are not.
    """

    return MultiFactorEnhancement(
        name="csi1000",
        display_name="中证1000指数增强",
        universe_key="csi1000",
        factor_weights=CSI1000_FACTOR_WEIGHTS,
        te_target=0.070,
        active_name_cap=0.015,
        industry_active_cap=0.030,
        max_weight=0.08,
        neutralize_size=True,
    )

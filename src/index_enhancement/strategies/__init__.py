"""The three index-enhancement strategies."""

from __future__ import annotations

from index_enhancement.strategies.base import EnhancementStrategy
from index_enhancement.strategies.csi1000 import CSI1000_FACTOR_WEIGHTS, build_csi1000_strategy
from index_enhancement.strategies.csi300 import CSI300_FACTOR_WEIGHTS, build_csi300_strategy
from index_enhancement.strategies.residual_momentum import (
    ResidualMomentumEnhancement,
    build_residual_momentum_strategy,
)

__all__ = [
    "CSI1000_FACTOR_WEIGHTS",
    "CSI300_FACTOR_WEIGHTS",
    "EnhancementStrategy",
    "ResidualMomentumEnhancement",
    "build_csi1000_strategy",
    "build_csi300_strategy",
    "build_residual_momentum_strategy",
    "build_strategies",
]


def build_strategies(residual_universe: str = "csi1000") -> list[EnhancementStrategy]:
    """CSI 300 multi-factor, CSI 1000 multi-factor, and residual momentum.

    Residual momentum defaults to the CSI 1000 benchmark so the third book can
    be read next to the second: same index, different alpha.
    """

    return [
        build_csi300_strategy(),
        build_csi1000_strategy(),
        build_residual_momentum_strategy(residual_universe),
    ]

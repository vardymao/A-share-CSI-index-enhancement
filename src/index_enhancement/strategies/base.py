"""Shared strategy surface used by the backtest engine."""

from __future__ import annotations

import pandas as pd

from index_enhancement.data.panel import MarketPanel


class EnhancementStrategy:
    """Long-biased index enhancement against one benchmark universe.

    ``target_weights`` is called at the close of ``asof`` and may read panel
    rows ``0..asof`` only. The engine applies the weights to the next period.
    """

    name: str
    display_name: str
    universe_key: str
    benchmark_key: str

    def target_weights(self, panel: MarketPanel, asof: int) -> pd.Series:
        raise NotImplementedError

    def describe(self) -> str:
        """Short Chinese description of the signal and the risk budget."""

        return ""

    def benchmark_row(self, panel: MarketPanel, asof: int) -> pd.Series:
        weights = panel.benchmark_weights[self.benchmark_key].iloc[asof]
        names = panel.universes[self.universe_key]
        return weights.reindex(names).astype(float)

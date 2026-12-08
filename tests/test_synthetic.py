"""Synthetic panel: reproducibility, universe structure, and planted premia."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from index_enhancement.data.panel import validate_panel
from index_enhancement.data.synthetic import IDIO_AR, PREMIA, generate_market
from index_enhancement.factors.transforms import zscore


def test_generate_is_reproducible_and_seeded() -> None:
    left = generate_market(seed=1, n_csi300=12, n_csi1000=12, n_periods=16)
    right = generate_market(seed=1, n_csi300=12, n_csi1000=12, n_periods=16)
    other = generate_market(seed=2, n_csi300=12, n_csi1000=12, n_periods=16)
    pd.testing.assert_frame_equal(left.returns, right.returns)
    assert not np.allclose(left.returns.to_numpy(), other.returns.to_numpy())


def test_universes_are_disjoint_and_large_caps_are_larger() -> None:
    panel = generate_market(seed=0, n_csi300=16, n_csi1000=20, n_periods=12)
    validate_panel(panel)
    names_300 = set(panel.universes["csi300"])
    names_1000 = set(panel.universes["csi1000"])
    assert names_300.isdisjoint(names_1000)
    assert len(names_300) == 16
    med_300 = panel.market_cap.iloc[0].loc[list(names_300)].median()
    med_1000 = panel.market_cap.iloc[0].loc[list(names_1000)].median()
    assert med_300 > med_1000 * 5
    for key in ("csi300", "csi1000"):
        assert np.allclose(panel.benchmark_weights[key].sum(axis=1), 1.0, atol=1e-8)


def test_default_premia_stay_modest() -> None:
    assert set(PREMIA) == {"ep", "bp", "momentum", "quality", "low_vol"}
    assert all(0.0 < value < 0.01 for value in PREMIA.values())
    assert 0.0 < IDIO_AR < 0.25


def test_planted_earnings_yield_predicts_the_next_return() -> None:
    panel = generate_market(
        seed=0,
        n_csi300=60,
        n_csi1000=60,
        n_periods=80,
        premia={"ep": 0.01, "bp": 0.0, "momentum": 0.0, "quality": 0.0, "low_vol": 0.0},
        idio_ar=0.0,
        idio_vol_scale=0.5,
        size_premium=0.0,
    )
    names = panel.universes["csi300"]
    slopes: list[float] = []
    for t in range(10, len(panel.dates) - 1):
        ep = (panel.earnings.iloc[t] / panel.market_cap.iloc[t]).loc[names]
        future = panel.returns.iloc[t + 1].loc[names]
        z = zscore(ep)
        var = float(np.dot(z, z))
        slopes.append(float(np.dot(z, future)) / var)
    assert float(np.mean(slopes)) > 0.005

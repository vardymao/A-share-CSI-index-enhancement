"""Point-in-time descriptors and residual momentum."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from index_enhancement.data.panel import MarketPanel
from index_enhancement.factors.compute import (
    compute_raw_factors,
    min_asof_index,
    residual_momentum_score,
    signal_windows,
    trailing_compound,
)


def test_signal_windows_monthly_and_weekly() -> None:
    monthly = signal_windows(12)
    assert monthly["mom_lookback"] == 12
    assert monthly["mom_skip"] == 1
    assert monthly["cov_window"] == 24
    assert min_asof_index(12) == 23
    weekly = signal_windows(52)
    assert weekly["mom_lookback"] == 52
    assert weekly["mom_skip"] == 4
    assert min_asof_index(52) == 77


def test_trailing_compound_skips_the_last_period() -> None:
    returns = pd.DataFrame({"A": [0.10, 0.10, -0.50]})
    scored = trailing_compound(returns, asof=2, lookback=2, skip=1)
    assert scored["A"] == pytest.approx(0.21)


def test_trailing_compound_ignores_rows_after_asof() -> None:
    returns = pd.DataFrame({"A": [0.10, 0.10, 5.0]})
    scored = trailing_compound(returns, asof=1, lookback=2, skip=0)
    assert scored["A"] == pytest.approx(0.21)


def _panel(returns: pd.DataFrame, earnings: float = 2.0, book: float = 10.0, cap: float = 20.0) -> MarketPanel:
    dates = pd.date_range("2020-01-31", periods=len(returns), freq="ME")
    returns = returns.copy()
    returns.index = dates
    n = len(dates)
    names = returns.columns
    flat = pd.DataFrame(cap, index=dates, columns=names, dtype=float)
    earn = pd.DataFrame(earnings, index=dates, columns=names, dtype=float)
    books = pd.DataFrame(book, index=dates, columns=names, dtype=float)
    industry = pd.Series(["银行", "银行", "电子", "电子"][: len(names)], index=names)
    bench = pd.DataFrame(1.0 / len(names), index=dates, columns=names)
    return MarketPanel(
        dates=pd.DatetimeIndex(dates),
        returns=returns.astype(float),
        prices=100.0 * (1.0 + returns).cumprod(),
        market_cap=flat,
        book_equity=books,
        earnings=earn,
        industry=industry,
        universes={"u": pd.Index(names)},
        benchmark_weights={"u": bench},
        periods_per_year=12,
        freq="M",
        min_asof_index=23,
        seed=0,
    )


def test_raw_factors_match_definitions() -> None:
    rng = np.random.default_rng(0)
    returns = pd.DataFrame(rng.normal(0.01, 0.04, size=(30, 4)), columns=list("ABCD"))
    panel = _panel(returns, earnings=4.0, book=16.0, cap=20.0)
    panel.earnings.iloc[-1, 0] = 8.0
    panel.book_equity.iloc[-1, 0] = 40.0
    panel.market_cap.iloc[-1, 0] = 10.0
    raw = compute_raw_factors(
        panel,
        asof=29,
        universe=panel.universes["u"],
        mom_lookback=12,
        mom_skip=1,
        vol_window=12,
    )
    assert raw.loc["A", "ep"] == pytest.approx(8.0 / 10.0)
    assert raw.loc["A", "bp"] == pytest.approx(40.0 / 10.0)
    assert raw.loc["A", "quality"] == pytest.approx(8.0 / 40.0)
    manual_mom = trailing_compound(panel.returns, 29, 12, 1)
    assert raw.loc["A", "momentum"] == pytest.approx(manual_mom["A"])
    assert raw.loc["B", "low_vol"] == pytest.approx(-panel.returns["B"].iloc[-12:].std(ddof=1))


def test_raw_factors_ignore_the_future() -> None:
    rng = np.random.default_rng(1)
    returns = pd.DataFrame(rng.normal(0.0, 0.03, size=(30, 4)), columns=list("ABCD"))
    panel = _panel(returns)
    before = compute_raw_factors(
        panel, 20, panel.universes["u"], mom_lookback=12, mom_skip=1, vol_window=12
    )
    panel.returns.iloc[21:] = 0.5
    panel.earnings.iloc[21:] = 99.0
    after = compute_raw_factors(
        panel, 20, panel.universes["u"], mom_lookback=12, mom_skip=1, vol_window=12
    )
    pd.testing.assert_frame_equal(before, after)


def test_residual_momentum_skip_ignores_the_current_month() -> None:
    returns = pd.DataFrame(0.0, index=range(24), columns=list("ABCD"))
    returns.iloc[23, 0] = 0.30
    returns.iloc[23, 1] = -0.30
    panel = _panel(returns)
    skipped = residual_momentum_score(
        panel, asof=23, universe=panel.universes["u"], lookback=12, skip=1, neutralize_size=True
    )
    assert skipped.abs().max() == pytest.approx(0.0, abs=1e-8)
    kept = residual_momentum_score(
        panel, asof=23, universe=panel.universes["u"], lookback=12, skip=0, neutralize_size=True
    )
    assert kept["A"] > 0
    assert kept["B"] < 0
    assert kept["A"] > kept["C"]


def test_residual_momentum_ignores_future_and_prefers_persistent_residual() -> None:
    returns = pd.DataFrame(0.0, index=range(30), columns=list("ABCD"))
    returns.iloc[10:29, 0] = 0.04
    returns.iloc[10:29, 1] = -0.04
    returns.iloc[10:29, 2] = 0.01
    returns.iloc[10:29, 3] = -0.01
    panel = _panel(returns)
    asof = 28
    score = residual_momentum_score(
        panel, asof, panel.universes["u"], lookback=12, skip=1, neutralize_size=True
    )
    assert score["A"] > score["B"]
    panel.returns.iloc[29] = [1.0, -1.0, 1.0, -1.0]
    panel.earnings.iloc[:, :] *= 5
    again = residual_momentum_score(
        panel, asof, panel.universes["u"], lookback=12, skip=1, neutralize_size=True
    )
    pd.testing.assert_series_equal(score, again)

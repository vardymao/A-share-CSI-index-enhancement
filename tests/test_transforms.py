"""Cross-sectional z-score, winsorize, and neutralization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from index_enhancement.factors.transforms import (
    industry_demean,
    neutralize_industry_size,
    residualize,
    winsorize,
    zscore,
)


def test_zscore_is_mean_zero_and_unit_std() -> None:
    raw = pd.Series([1.0, 2.0, 3.0, 4.0, 8.0])
    scored = zscore(raw)
    assert scored.mean() == pytest.approx(0.0, abs=1e-12)
    assert scored.std(ddof=0) == pytest.approx(1.0, abs=1e-12)


def test_zscore_constant_is_zero() -> None:
    scored = zscore(pd.Series([2.0, 2.0, 2.0, 2.0]))
    assert np.allclose(scored.to_numpy(), 0.0)


def test_zscore_non_finite_does_not_contaminate() -> None:
    raw = pd.Series([1.0, 2.0, 3.0, np.nan, np.inf])
    scored = zscore(raw)
    finite = zscore(pd.Series([1.0, 2.0, 3.0]))
    assert scored.iloc[:3].tolist() == pytest.approx(finite.tolist())
    assert scored.iloc[3] == 0.0
    assert scored.iloc[4] == 0.0


def test_winsorize_clips_tails() -> None:
    raw = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0])
    clipped = winsorize(raw, 0.10, 0.90)
    assert clipped.max() < 100.0
    assert clipped.iloc[-1] == pytest.approx(float(raw.quantile(0.90)))
    assert clipped.iloc[0] == 0.0


def test_winsorize_rejects_bad_quantiles() -> None:
    with pytest.raises(ValueError):
        winsorize(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), 0.8, 0.2)


def test_industry_demean_centers_each_group() -> None:
    industry = pd.Series(["银行", "银行", "电子", "电子"])
    values = pd.Series([1.0, 3.0, 10.0, 14.0])
    demeaned = industry_demean(values, industry)
    assert demeaned.iloc[0] == pytest.approx(-1.0)
    assert demeaned.iloc[1] == pytest.approx(1.0)
    assert demeaned.groupby(industry).mean().abs().max() == pytest.approx(0.0, abs=1e-12)


def test_industry_demean_requires_labels() -> None:
    with pytest.raises(ValueError):
        industry_demean(pd.Series([1.0, 2.0]), pd.Series(["银行", np.nan]))


def test_residualize_is_orthogonal_to_regressor() -> None:
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    y = 2.0 + 3.0 * x + pd.Series([0.2, -0.1, 0.05, -0.2, 0.05])
    resid = residualize(y, x)
    corr = np.corrcoef(resid.to_numpy(), x.to_numpy())[0, 1]
    assert corr == pytest.approx(0.0, abs=1e-10)
    assert resid.mean() == pytest.approx(0.0, abs=1e-10)


def test_neutralize_industry_and_size() -> None:
    industry = pd.Series(["银行", "银行", "银行", "电子", "电子", "电子"])
    log_size = pd.Series([1.0, 2.0, 3.0, 1.5, 2.5, 3.5])
    values = log_size * 4.0 + pd.Series([0.5, -0.2, 0.1, 0.4, -0.3, 0.2])
    neutral = neutralize_industry_size(values, industry, log_size, neutralize_size=True)
    assert neutral.groupby(industry).mean().abs().max() == pytest.approx(0.0, abs=1e-10)
    size_neutral = industry_demean(log_size, industry)
    corr = np.corrcoef(neutral.to_numpy(), size_neutral.to_numpy())[0, 1]
    assert corr == pytest.approx(0.0, abs=1e-8)

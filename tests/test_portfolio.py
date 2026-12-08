"""Covariance shrinkage, ex-ante tracking error, and constraint projection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from index_enhancement.portfolio.construct import (
    construct_enhanced_portfolio,
    project_active_weights,
    project_sum_box,
)
from index_enhancement.portfolio.risk import ex_ante_tracking_error, shrink_covariance


def test_project_sum_box_hits_target_inside_bounds() -> None:
    point = np.array([0.4, -0.1, 0.2])
    lower = np.array([-0.5, -0.5, -0.5])
    upper = np.array([0.5, 0.5, 0.5])
    out = project_sum_box(point, lower, upper, 0.0)
    assert out.sum() == pytest.approx(0.0, abs=1e-8)
    assert np.all(out <= upper + 1e-12)
    assert np.all(out >= lower - 1e-12)


def test_project_sum_box_returns_bound_when_target_is_outside() -> None:
    lower = np.array([0.0, 0.0])
    upper = np.array([0.2, 0.2])
    out = project_sum_box(np.array([0.1, 0.1]), lower, upper, 5.0)
    assert np.allclose(out, upper)


def test_shrink_covariance_diagonal_and_sample() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(40, 3)), columns=list("ABC"))
    diagonal = shrink_covariance(frame, shrink=1.0)
    assert np.allclose(diagonal.to_numpy() - np.diag(np.diag(diagonal.to_numpy())), 0.0, atol=1e-8)
    sample = shrink_covariance(frame, shrink=0.0)
    expected = frame.cov()
    assert np.allclose(sample.to_numpy(), expected.to_numpy(), atol=1e-8)
    eigval = np.linalg.eigvalsh(sample.to_numpy())
    assert eigval.min() > 0


def test_ex_ante_tracking_error_manual() -> None:
    active = np.array([0.01, -0.01])
    cov = np.array([[0.04, 0.0], [0.0, 0.04]])
    te = ex_ante_tracking_error(active, cov, periods_per_year=12)
    assert te == pytest.approx((8e-6 * 12) ** 0.5)


def _book(n: int = 8, n_ind: int = 2) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    names = pd.Index([f"S{i:02d}" for i in range(n)])
    bench = pd.Series(1.0 / n, index=names)
    industry = pd.Series([f"I{i % n_ind}" for i in range(n)], index=names)
    cov = pd.DataFrame(np.eye(n) * 0.01, index=names, columns=names)
    return bench, industry, cov


def test_zero_score_and_zero_te_stay_on_the_benchmark() -> None:
    bench, industry, cov = _book()
    flat = pd.Series(0.0, index=bench.index)
    held = construct_enhanced_portfolio(
        bench, flat, industry, cov, te_target=0.05, active_name_cap=0.02, industry_active_cap=0.04
    )
    assert np.allclose(held, bench, atol=1e-8)
    sized = construct_enhanced_portfolio(
        bench,
        pd.Series(np.linspace(-1, 1, len(bench)), index=bench.index),
        industry,
        cov,
        te_target=0.0,
        active_name_cap=0.02,
        industry_active_cap=0.04,
    )
    assert np.allclose(sized, bench, atol=1e-8)


def test_high_scores_are_overweight_and_constraints_hold() -> None:
    bench, industry, cov = _book(n=12, n_ind=3)
    score = pd.Series(np.linspace(-2.0, 2.0, len(bench)), index=bench.index)
    name_cap = 0.02
    ind_cap = 0.03
    te_target = 0.05
    held = construct_enhanced_portfolio(
        bench,
        score,
        industry,
        cov,
        te_target=te_target,
        active_name_cap=name_cap,
        industry_active_cap=ind_cap,
        max_weight=0.2,
        periods_per_year=12,
    )
    _assert_constraints(held, bench, industry, name_cap, ind_cap, 0.2)
    te = ex_ante_tracking_error(held - bench, cov, 12)
    assert te <= te_target + 1e-6
    corr = np.corrcoef(held.to_numpy(), score.to_numpy())[0, 1]
    assert corr > 0.4


def test_industry_cap_binds_on_a_one_sided_tilt() -> None:
    # The score tilt is industry-neutralized before scaling, so a pure industry
    # score never reaches the projector. The cap itself is tested here.
    holding = np.array([0.05, 0.05, -0.05, -0.05])
    lower = np.full(4, -0.08)
    upper = np.full(4, 0.08)
    groups = [np.array([0, 1]), np.array([2, 3])]
    out = project_active_weights(holding, lower, upper, groups, industry_cap=0.01)
    assert out.sum() == pytest.approx(0.0, abs=1e-8)
    assert np.all(out <= upper + 1e-8)
    assert np.all(out >= lower - 1e-8)
    assert out[:2].sum() == pytest.approx(0.01, abs=1e-6)
    assert out[2:].sum() == pytest.approx(-0.01, abs=1e-6)


def test_max_weight_binds_before_the_active_cap() -> None:
    names = pd.Index([f"S{i}" for i in range(10)])
    bench = pd.Series(0.10, index=names)
    industry = pd.Series(["同业"] * 10, index=names)
    cov = pd.DataFrame(np.eye(10) * 0.0001, index=names, columns=names)
    score = pd.Series(0.0, index=names)
    score.iloc[0] = 10.0
    held = construct_enhanced_portfolio(
        bench,
        score,
        industry,
        cov,
        te_target=1.0,
        active_name_cap=0.20,
        industry_active_cap=0.50,
        max_weight=0.15,
        periods_per_year=12,
    )
    _assert_constraints(held, bench, industry, 0.20, 0.50, 0.15)
    assert held.iloc[0] == pytest.approx(0.15, abs=1e-6)


def test_pure_size_score_is_removed_when_size_neutral() -> None:
    bench, industry, cov = _book(n=12, n_ind=3)
    log_size = pd.Series(np.linspace(0.0, 5.0, len(bench)), index=bench.index)
    held = construct_enhanced_portfolio(
        bench,
        log_size,
        industry,
        cov,
        te_target=0.10,
        active_name_cap=0.03,
        industry_active_cap=0.05,
        log_size=log_size,
        neutralize_size=True,
    )
    assert np.allclose(held, bench, atol=1e-6)


def _assert_constraints(
    held: pd.Series,
    bench: pd.Series,
    industry: pd.Series,
    name_cap: float,
    ind_cap: float,
    max_weight: float,
) -> None:
    assert held.sum() == pytest.approx(1.0, abs=1e-8)
    assert (held >= -1e-10).all()
    effective_max = max(max_weight, float(bench.max()))
    assert (held <= effective_max + 1e-8).all()
    active = held - bench
    assert active.abs().max() <= name_cap + 1e-8
    for _, group in active.groupby(industry):
        assert abs(float(group.sum())) <= ind_cap + 1e-6

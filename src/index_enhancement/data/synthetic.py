"""Synthetic CSI-style panel so demos and tests run without a data vendor.

The return equation plants small, documented characteristic premia and a
mild idiosyncratic AR(1). Backtests on this panel illustrate the pipeline
when the signal matches the data-generating process. They are not estimates
of live A-share information ratios.

Overrides ``premia``, ``idio_ar``, ``idio_vol_scale``, and ``size_premium``
exist so tests can isolate one priced shock. The CLI always uses the module
defaults below.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from index_enhancement.data.panel import MarketPanel, validate_panel
from index_enhancement.factors.compute import min_asof_index, signal_windows, trailing_compound, trailing_volatility
from index_enhancement.factors.transforms import zscore

INDUSTRIES: tuple[str, ...] = (
    "银行",
    "非银金融",
    "食品饮料",
    "医药生物",
    "电子",
    "电力设备",
    "计算机",
    "机械设备",
    "基础化工",
    "交通运输",
)

# Monthly log-return loading on a within-universe z-score of each descriptor.
# Kept well below 1% per unit z so a default demo cannot print a fantasy IR
# just by turning these knobs up. Tests that need a loud signal pass their own map.
PREMIA: dict[str, float] = {
    "ep": 0.0012,
    "bp": 0.0006,
    "momentum": 0.0016,
    "quality": 0.0010,
    "low_vol": 0.0004,
}
IDIO_AR: float = 0.10
SIZE_PREMIUM: float = -0.0010


def _month_end_dates(start: str, periods: int) -> pd.DatetimeIndex:
    try:
        return pd.date_range(start, periods=periods, freq="ME")
    except ValueError:
        return pd.date_range(start, periods=periods, freq="M")


def _resolve_frequency(freq: str, n_periods: int, start: str) -> tuple[pd.DatetimeIndex, int, str]:
    key = freq.upper()
    if key in {"M", "ME", "MONTHLY"}:
        return _month_end_dates(start, n_periods), 12, "M"
    if key in {"W", "W-FRI", "WEEKLY"}:
        return pd.date_range(start, periods=n_periods, freq="W-FRI"), 52, "W"
    raise ValueError("freq must be 'M' or 'W'")


def _industry_count(n_csi300: int, n_csi1000: int) -> int:
    smallest = min(n_csi300, n_csi1000)
    counted = max(2, min(len(INDUSTRIES), (n_csi300 + n_csi1000) // 8))
    return max(2, min(counted, smallest))


def _assign_industries(n_names: int, n_industries: int, offset: int = 0) -> np.ndarray:
    return (np.arange(n_names) + offset) % n_industries


def _z_universe(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = np.zeros(len(idx), dtype=float)
    part = values[idx]
    scored = zscore(pd.Series(part)).to_numpy(dtype=float)
    out[:] = scored
    return out


def generate_market(
    seed: int = 42,
    n_csi300: int = 80,
    n_csi1000: int = 120,
    n_periods: int = 132,
    freq: str = "M",
    start: str = "2015-01-31",
    *,
    premia: dict[str, float] | None = None,
    idio_ar: float | None = None,
    idio_vol_scale: float = 1.0,
    size_premium: float | None = None,
) -> MarketPanel:
    """Build a joint CSI 300-style and CSI 1000-style universe.

    The two universes are disjoint. CSI 300 names are initialized at a much
    higher market cap. Both are free-float-style cap-weighted *within* their
    own index. Industry labels are the ten Shenwan-like buckets in
    ``INDUSTRIES``, collapsed when the universe is too small to fill them.

    Characteristic premia that enter return ``t`` are computed from information
    dated ``t-1`` (fundamentals stored at the previous close, and trailing
    returns that end at ``t-1``). That is the same information a strategy sees
    when it trades at ``t-1`` to earn return ``t``.
    """

    if n_csi300 < 8 or n_csi1000 < 8:
        raise ValueError("each universe needs at least 8 names")
    if n_periods < 3:
        raise ValueError("n_periods must be at least 3")
    if idio_vol_scale <= 0:
        raise ValueError("idio_vol_scale must be positive")

    dates, periods_per_year, freq_key = _resolve_frequency(freq, n_periods, start)
    windows = signal_windows(periods_per_year)
    loadings = dict(PREMIA if premia is None else premia)
    missing = set(PREMIA) - set(loadings)
    if missing:
        raise ValueError(f"premia is missing keys: {sorted(missing)}")
    phi = IDIO_AR if idio_ar is None else float(idio_ar)
    size_loading = SIZE_PREMIUM if size_premium is None else float(size_premium)

    rng = np.random.default_rng(seed)
    n_ind = _industry_count(n_csi300, n_csi1000)
    codes_300 = [f"SH{600000 + i:06d}" for i in range(1, n_csi300 + 1)]
    codes_1000 = [f"SZ{300000 + i:06d}" for i in range(1, n_csi1000 + 1)]
    codes = codes_300 + codes_1000
    n = len(codes)
    idx_300 = np.arange(n_csi300)
    idx_1000 = np.arange(n_csi300, n)
    ind_code = np.concatenate(
        [
            _assign_industries(n_csi300, n_ind, offset=0),
            _assign_industries(n_csi1000, n_ind, offset=1),
        ]
    )
    industry = pd.Series(
        [INDUSTRIES[int(code)] for code in ind_code],
        index=pd.Index(codes, name="ticker"),
        name="industry",
    )

    log_cap = np.empty(n, dtype=float)
    log_cap[idx_300] = 11.0 + rng.normal(0.0, 0.35, n_csi300)
    log_cap[idx_1000] = 8.3 + rng.normal(0.0, 0.40, n_csi1000)
    log_book = log_cap + rng.normal(-0.30, 0.30, n)
    log_earn = log_book + rng.normal(-2.15, 0.35, n)
    cap = np.exp(log_cap)
    book = np.exp(log_book)
    earn = np.exp(log_earn)

    is_300 = np.zeros(n, dtype=bool)
    is_300[idx_300] = True
    idio_vol = np.where(is_300, 0.055, 0.080) * float(idio_vol_scale)
    idio_state = np.zeros(n, dtype=float)

    returns = np.zeros((n_periods, n), dtype=float)
    cap_hist = np.zeros((n_periods, n), dtype=float)
    book_hist = np.zeros((n_periods, n), dtype=float)
    earn_hist = np.zeros((n_periods, n), dtype=float)

    for t in range(n_periods):
        ep = earn / cap
        bp = book / cap
        quality = earn / book
        z_ep = np.zeros(n)
        z_bp = np.zeros(n)
        z_qual = np.zeros(n)
        z_size = np.zeros(n)
        z_mom = np.zeros(n)
        z_lv = np.zeros(n)
        for idx in (idx_300, idx_1000):
            z_ep[idx] = _z_universe(ep, idx)
            z_bp[idx] = _z_universe(bp, idx)
            z_qual[idx] = _z_universe(quality, idx)
            z_size[idx] = _z_universe(np.log(cap), idx)
        if t > 0:
            history = pd.DataFrame(returns[:t], columns=codes)
            asof = t - 1
            mom = trailing_compound(
                history, asof, windows["mom_lookback"], windows["mom_skip"]
            ).to_numpy(dtype=float)
            vol = trailing_volatility(history, asof, windows["vol_window"]).to_numpy(dtype=float)
            low_vol = -vol
            for idx in (idx_300, idx_1000):
                z_mom[idx] = _z_universe(mom, idx)
                z_lv[idx] = _z_universe(low_vol, idx)

        signal = (
            loadings["ep"] * z_ep
            + loadings["bp"] * z_bp
            + loadings["momentum"] * z_mom
            + loadings["quality"] * z_qual
            + loadings["low_vol"] * z_lv
        )
        idio = phi * idio_state + rng.normal(0.0, 1.0, n) * idio_vol
        ind_shock = rng.normal(0.0, 0.022, n_ind)
        market = float(rng.normal(0.003, 0.050))
        log_r = (
            0.0015
            + market
            + ind_shock[ind_code]
            + size_loading * z_size
            + signal
            + idio
        )
        simple = np.expm1(log_r)
        returns[t] = simple
        cap = cap * (1.0 + simple)
        log_cap = np.log(cap)
        log_book = 0.985 * log_book + 0.015 * log_cap + rng.normal(0.0, 0.015, n)
        log_earn = 0.97 * log_earn + 0.03 * (log_book - 2.10) + rng.normal(0.0, 0.035, n)
        book = np.exp(log_book)
        earn = np.exp(log_earn)
        idio_state = idio
        cap_hist[t] = cap
        book_hist[t] = book
        earn_hist[t] = earn

    prices = 100.0 * np.cumprod(1.0 + returns, axis=0)
    frame_index = pd.DatetimeIndex(dates, name="date")
    columns = pd.Index(codes, name="ticker")

    def _frame(array: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(array, index=frame_index, columns=columns, dtype=float)

    bench: dict[str, pd.DataFrame] = {}
    universes = {
        "csi300": pd.Index(codes_300, name="ticker"),
        "csi1000": pd.Index(codes_1000, name="ticker"),
    }
    cap_frame = _frame(cap_hist)
    for key, names in universes.items():
        block = cap_frame.loc[:, names]
        weights = block.div(block.sum(axis=1), axis=0)
        bench[key] = weights.astype(float)

    panel = MarketPanel(
        dates=frame_index,
        returns=_frame(returns),
        prices=_frame(prices),
        market_cap=cap_frame,
        book_equity=_frame(book_hist),
        earnings=_frame(earn_hist),
        industry=industry,
        universes=universes,
        benchmark_weights=bench,
        periods_per_year=periods_per_year,
        freq=freq_key,
        min_asof_index=min_asof_index(periods_per_year),
        seed=int(seed),
    )
    validate_panel(panel)
    return panel

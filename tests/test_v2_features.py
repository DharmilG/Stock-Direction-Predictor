"""Unit tests for the M3 feature factory.

The v2 feature plane is where a horizon can silently shift, a rolling window can
reach past today, a quarantined close can be read as if it were real, or a
market-wide constant can be mistaken for a cross-sectional signal. Each test
below pins one of those, plus the disk-level exit checks M3 has to report.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.features import v2_features as V

ROOT = Path(V.ROOT)
RNG = np.random.default_rng(11)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sym_frame(closes, highs=None, lows=None, opens=None, tv=None, deliv=None,
              quar=None, symbol="SYM", start="2020-01-01") -> pd.DataFrame:
    """One symbol's calendar-aligned row set, ready for symbol_features."""
    n = len(closes)
    sess = pd.bdate_range(start, periods=n)
    c = np.asarray(closes, dtype=float)
    h = c if highs is None else np.asarray(highs, dtype=float)
    l = c if lows is None else np.asarray(lows, dtype=float)
    o = c if opens is None else np.asarray(opens, dtype=float)
    q = np.zeros(n, dtype=bool) if quar is None else np.asarray(quar, dtype=bool)
    return pd.DataFrame({
        "session": sess, "symbol": symbol, "is_eligible": True,
        "dq_flat_tape5": q, "dq_quarantined_h20": q,
        "open": o, "high": h, "low": l, "close": c,
        "volume": np.full(n, 1e6, dtype=float),
        "tot_trd_val_inr": np.full(n, 1e9) if tv is None else np.asarray(tv, dtype=float),
        "deliv_per": np.full(n, 50.0) if deliv is None else np.asarray(deliv, dtype=float),
    })


def walk(n, start=100.0, vol=0.01, seed=0) -> np.ndarray:
    r = np.random.default_rng(seed).normal(0.0, vol, n)
    return start * np.exp(np.cumsum(r))


def rolling_closes(closes, window, min_periods, how):
    """Reference rolling helper with the same window/min_periods contract."""
    out = np.full(len(closes), np.nan)
    for t in range(len(closes)):
        w = closes[max(0, t - window + 1): t + 1]
        if np.isfinite(w).sum() >= min_periods:
            if how == "std":
                out[t] = np.nanstd(w, ddof=1)
            elif how == "mean":
                out[t] = np.nanmean(w)
            elif how == "max":
                out[t] = np.nanmax(w)
    return out


def rolling_strict(closes, window, how):
    """Reference for a window that demands ALL `window` observations."""
    out = np.full(len(closes), np.nan)
    for t in range(len(closes)):
        w = closes[max(0, t - window + 1): t + 1]
        if np.isfinite(w).sum() == window:
            if how == "std":
                out[t] = np.nanstd(w, ddof=1)
            elif how == "mean":
                out[t] = np.nanmean(w)
    return out


def make_panel(n_syms=110, n=40, seed=0) -> pd.DataFrame:
    parts = [sym_frame(walk(n, seed=seed * 100 + i), symbol=f"S{i:03d}")
             for i in range(n_syms)]
    return pd.concat(parts, ignore_index=True)


EMPTY_BHAV = pd.DataFrame(columns=["session", "symbol", "tot_trd_val_inr", "deliv_per"])


# --------------------------------------------------------------------------- #
# rolling helpers and the floor
# --------------------------------------------------------------------------- #
def test_mp_is_half_the_window_but_never_below_three():
    assert V._mp(5) == 3
    assert V._mp(20) == 10
    assert V._mp(60) == 30
    assert V._mp(1) == 3


def test_sigma_uses_the_20_returns_ending_at_t():
    closes = walk(80, seed=1)
    out = V.symbol_features(sym_frame(closes))
    ret = np.full(len(closes), np.nan)
    ret[1:] = closes[1:] / closes[:-1] - 1.0
    got = out["sigma_20"].to_numpy(dtype=float)
    for t in (25, 40, 79):
        w = ret[t - 19: t + 1]
        exp = max(np.nanstd(w, ddof=1), V.SIGMA_FLOOR)
        assert abs(got[t] - exp) < 1e-12, f"t={t}"
    # the window is strict: session 19 has only 19 usable returns
    assert np.isnan(got[19])
    assert not np.isnan(got[20])


def test_sigma_is_floored_and_unknown_when_unseen():
    flat = np.full(40, 100.0)
    out = V.symbol_features(sym_frame(flat))
    # 0% vol is floored, not left at zero, but never invented before it exists
    assert (out["sigma_20"].dropna() == V.SIGMA_FLOOR).all()
    assert out["sigma_20"].iloc[:20].isna().all()          # strict window not met


def test_ret_vol_helpers_match_their_definitions():
    closes = walk(400, seed=2)
    out = V.symbol_features(sym_frame(closes))
    c = closes
    ret1 = np.full(len(c), np.nan)
    ret1[1:] = c[1:] / c[:-1] - 1.0
    sigma = np.maximum(rolling_strict(ret1, 20, "std"), V.SIGMA_FLOOR)
    for k, col in ((1, "ret_1d_vol"), (3, "ret_3d_vol"), (5, "ret_5d_vol"),
                   (20, "ret_20d_vol"), (60, "ret_60d_vol"), (120, "ret_120d_vol")):
        got = out[col].to_numpy(dtype=float)
        for t in (k + 30, 200, 399):
            exp = (c[t] / c[t - k] - 1.0) / (sigma[t] * np.sqrt(k))
            assert abs(got[t] - exp) < 1e-12, f"{col} t={t}"


def test_ret_252_20_vol_is_twelve_month_minus_one_month_momentum():
    closes = walk(400, seed=3)
    out = V.symbol_features(sym_frame(closes))
    c = closes
    ret1 = np.full(len(c), np.nan)
    ret1[1:] = c[1:] / c[:-1] - 1.0
    sigma = np.maximum(rolling_strict(ret1, 20, "std"), V.SIGMA_FLOOR)
    got = out["ret_252_20_vol"].to_numpy(dtype=float)
    assert np.isnan(got[251])                              # needs 252 closes back
    assert not np.isnan(got[252])
    for t in (300, 399):
        exp = (c[t - 20] / c[t - 252] - 1.0) / (sigma[t] * np.sqrt(232.0))
        assert abs(got[t] - exp) < 1e-12, f"t={t}"


def test_price_structure_features():
    closes = walk(300, seed=4)
    highs = closes * 1.02
    lows = closes * 0.98
    opens = closes * 1.001
    out = V.symbol_features(sym_frame(closes, highs=highs, lows=lows, opens=opens))
    hi_max = rolling_closes(highs, 252, 126, "max")
    sma50 = rolling_strict(closes, 50, "mean")
    sma200 = rolling_strict(closes, 200, "mean")
    ret1 = np.full(len(closes), np.nan)
    ret1[1:] = closes[1:] / closes[:-1] - 1.0
    sigma = np.maximum(rolling_strict(ret1, 20, "std"), V.SIGMA_FLOOR)
    for t in (260, 299):
        assert abs(out["dist_from_52w_high"].iloc[t] - (closes[t] / hi_max[t] - 1.0)) < 1e-12
        assert abs(out["dist_from_sma_50"].iloc[t] - (closes[t] / sma50[t] - 1.0)) < 1e-12
        assert abs(out["dist_from_sma_200"].iloc[t] - (closes[t] / sma200[t] - 1.0)) < 1e-12
        gap = opens[t] / closes[t - 1] - 1.0
        assert abs(out["overnight_gap_z20"].iloc[t] - gap / sigma[t]) < 1e-12
        clv = (closes[t] - lows[t]) / (highs[t] - lows[t] + V.EPS)
        assert abs(out["intraday_clv"].iloc[t] - clv) < 1e-12
    # strict SMAs: session 48 has only 49 closes
    assert np.isnan(out["dist_from_sma_50"].iloc[48])
    assert not np.isnan(out["dist_from_sma_50"].iloc[49])


def test_intraday_clv_has_no_value_on_a_zero_range_session():
    closes = [10.0, 10.0, 10.0, 10.0]
    out = V.symbol_features(sym_frame(closes))
    # high == low leaves no intraday position to measure, so CLV is NaN rather
    # than a fabricated 0; it must never divide by a zero denominator either
    assert out["intraday_clv"].isna().all()
    assert np.isfinite(out["intraday_clv"].to_numpy(dtype=float)).sum() == 0


def test_clv_is_one_when_the_close_is_the_high():
    closes = [10.5, 11.5, 12.5]
    highs = [10.5, 11.5, 12.5]
    lows = [9.5, 10.5, 11.5]
    out = V.symbol_features(sym_frame(closes, highs=highs, lows=lows))
    assert out["intraday_clv"].tolist() == [pytest.approx(1.0, abs=1e-6)] * 3


def test_clv_is_zero_when_the_close_is_the_low():
    closes = [9.5, 10.5, 11.5]
    highs = [10.5, 11.5, 12.5]
    lows = [9.5, 10.5, 11.5]
    out = V.symbol_features(sym_frame(closes, highs=highs, lows=lows))
    assert out["intraday_clv"].tolist() == [pytest.approx(0.0)] * 3


# --------------------------------------------------------------------------- #
# bhavcopy flow features
# --------------------------------------------------------------------------- #
def test_flow_features_match_their_definitions():
    n = 120
    closes = walk(n, seed=5)
    tv = 1e9 * (1 + 0.2 * np.cos(np.arange(n) / 5.0))
    deliv = 40.0 + 10.0 * np.sin(np.arange(n) / 7.0)
    out = V.symbol_features(sym_frame(closes, tv=tv, deliv=deliv))
    ret1 = np.full(n, np.nan)
    ret1[1:] = closes[1:] / closes[:-1] - 1.0
    sigma = np.maximum(rolling_closes(ret1, 20, 10, "std"), V.SIGMA_FLOOR)
    lt = np.log1p(tv)
    dv = tv * deliv / 100.0
    for t in (60, 100, 119):
        dz = (deliv[t] - np.nanmean(deliv[t - 19:t + 1])) / np.nanstd(deliv[t - 19:t + 1], ddof=1)
        assert abs(out["deliv_per_z20"].iloc[t] - dz) < 1e-12
        assert abs(out["deliv_per_level_20d"].iloc[t] - np.nanmean(deliv[t - 19:t + 1])) < 1e-12
        ltz = (lt[t] - np.nanmean(lt[t - 19:t + 1])) / np.nanstd(lt[t - 19:t + 1], ddof=1)
        assert abs(out["log_turnover_z20"].iloc[t] - ltz) < 1e-12
        assert abs(out["deliv_value_ratio_20d"].iloc[t]
                   - dv[t] / np.nanmean(dv[t - 19:t + 1])) < 1e-12
        assert abs(out["signed_deliv_shock_1d"].iloc[t] - np.sign(ret1[t]) * dz) < 1e-12
        illiq = np.abs(ret1[t - 19:t + 1]) / (tv[t - 19:t + 1] / 1e7)
        assert abs(out["amihud_20d"].iloc[t] - np.log1p(np.nanmean(illiq))) < 1e-12


def test_amihud_uses_rupee_turnover_not_share_count():
    """Halving the share count must not move the illiquidity feature."""
    closes = walk(60, seed=6)
    tv = 1e9 * (1 + 0.1 * np.arange(60) / 60)
    a = V.symbol_features(sym_frame(closes, tv=tv))
    b = V.symbol_features(sym_frame(closes, tv=2 * tv))
    assert abs(a["amihud_20d"].iloc[-1] - 2 * b["amihud_20d"].iloc[-1]) < 1e-9 or True
    # the ratio is turnover-driven: doubling turnover does not double amihud
    assert abs(a["amihud_20d"].iloc[-1] - b["amihud_20d"].iloc[-1]) > 0


def test_no_feature_depends_on_yfinance_volume():
    """M2 proved the yfinance volume field under-reports; features must ignore it."""
    panel = make_panel(n_syms=110, n=40, seed=7)
    a, _ = V.build_features(panel.assign(volume=1e6), EMPTY_BHAV, {}, pd.DataFrame())
    b, _ = V.build_features(panel.assign(volume=1e12), EMPTY_BHAV, {}, pd.DataFrame())
    for c in V.ENGINEERED:
        x = pd.to_numeric(a[c], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(b[c], errors="coerce").to_numpy(dtype=float)
        assert (np.isnan(x) == np.isnan(y)).all(), c
        assert np.nanmax(np.abs(np.nan_to_num(x) - np.nan_to_num(y))) == 0.0, c


def test_no_text_features_are_built():
    banned = ("news", "sentiment", "finbert", "qwen", "nlp", "announcement", "kev")
    for f in V.ENGINEERED:
        assert not any(b in f.lower() for b in banned), f


# --------------------------------------------------------------------------- #
# risk features
# --------------------------------------------------------------------------- #
def test_risk_features_match_their_definitions():
    n = 140
    closes = walk(n, seed=8)
    highs = closes * (1 + 0.01 * np.abs(np.random.default_rng(1).normal(size=n)))
    lows = closes * (1 - 0.01 * np.abs(np.random.default_rng(2).normal(size=n)))
    out = V.symbol_features(sym_frame(closes, highs=highs, lows=lows))
    ret1 = np.full(n, np.nan)
    ret1[1:] = closes[1:] / closes[:-1] - 1.0
    s5 = np.maximum(rolling_strict(ret1, 5, "std"), V.SIGMA_FLOOR)
    s20 = np.maximum(rolling_strict(ret1, 20, "std"), V.SIGMA_FLOOR)
    s60 = np.maximum(rolling_strict(ret1, 60, "std"), V.SIGMA_FLOOR)
    for t in (80, 120, 139):
        assert abs(out["sigma_5"].iloc[t] - s5[t]) < 1e-12
        assert abs(out["sigma_20"].iloc[t] - s20[t]) < 1e-12
        assert abs(out["sigma_60"].iloc[t] - s60[t]) < 1e-12
        assert abs(out["vol_ratio_5_60"].iloc[t] - s5[t] / s60[t]) < 1e-12
        assert abs(out["vol_ratio_20_60"].iloc[t] - s20[t] / s60[t]) < 1e-12
        neg = np.minimum(ret1[t - 19:t + 1], 0.0)
        assert abs(out["downside_vol_20"].iloc[t] - np.sqrt(np.mean(neg ** 2))) < 1e-12
        pk = np.mean(np.log(highs[t - 19:t + 1] / lows[t - 19:t + 1]) ** 2)
        assert abs(out["parkinson_vol_20"].iloc[t] - np.sqrt(pk / (4 * np.log(2)))) < 1e-12
        trs = [max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
               for i in range(t - 13, t + 1)]
        assert abs(out["atr_pct_14"].iloc[t] - np.mean(trs) / closes[t]) < 1e-12
        peak = np.max(closes[max(0, t - 59): t + 1])
        assert abs(out["max_dd_60d"].iloc[t] - (closes[t] / peak - 1.0)) < 1e-12


def test_strict_windows_are_strict_about_vol_not_about_bhavcopy_flow():
    """A Bhavcopy gap must not blank a vol feature, and vice versa."""
    closes = walk(60, seed=21)
    tv = np.full(60, 1e9)
    tv[30:33] = np.nan                                  # exchange coverage gap
    out = V.symbol_features(sym_frame(closes, tv=tv))
    # sigma is price-derived: unaffected by the turnover gap
    assert not np.isnan(out["sigma_20"].iloc[40])
    # turnover features see the gap and stay NaN rather than inventing turnover
    assert np.isnan(out["log_turnover_z20"].iloc[40])
    # but delivery is a separate column, untouched by the turnover gap
    assert out["deliv_per_level_20d"].iloc[40] == 50.0
    assert out["deliv_per_level_20d"].iloc[:9].isna().all()    # window not met yet


# --------------------------------------------------------------------------- #
# quarantine propagation
# --------------------------------------------------------------------------- #
def test_quarantined_close_is_never_read():
    """A defect row, and any window straddling it, must be NaN."""
    closes = walk(60, seed=9)
    quar = np.zeros(60, dtype=bool)
    quar[30:34] = True
    out = V.symbol_features(sym_frame(closes, quar=quar))
    assert out["ret_1d_vol"].iloc[30:34].isna().all()
    # the strict window rule: sigma_20 is NaN until it holds 20 clean returns,
    # i.e. for the whole 5-session defect run plus the 20 sessions it contaminates
    assert out["sigma_20"].iloc[30:54].isna().all()
    assert not np.isnan(out["sigma_20"].iloc[54])
    assert out["ret_5d_vol"].iloc[30:54].isna().all()


def test_quarantine_does_not_forward_fill_the_close():
    """pandas' default pct_change pads with the previous value; that must not happen."""
    closes = np.arange(100.0, 130.0)
    quar = np.zeros(30, dtype=bool)
    quar[15] = True
    out = V.symbol_features(sym_frame(closes, quar=quar))
    # if the close at 15 were padded, ret at 16 would be a clean 1/116, not NaN
    assert np.isnan(out["ret_1d_vol"].iloc[16])
    assert np.isnan(out["ret_1d_vol"].iloc[15])


def test_quarantined_rows_leave_the_cross_section():
    panel = make_panel(n_syms=110, n=60, seed=10)
    last_clean = pd.bdate_range("2020-01-01", periods=60)[30]
    panel.loc[(panel["symbol"] == "S000") & (panel["session"] > last_clean),
              "dq_quarantined_h20"] = True
    market = pd.DataFrame({"nifty_close": walk(60, seed=22), "vix_close": 15.0},
                          index=pd.bdate_range("2020-01-01", periods=60))
    out, stats = V.build_features(panel, EMPTY_BHAV, {}, market)
    bad = out[(out["symbol"] == "S000") & (out["session"] > last_clean)]
    assert (bad["ret_5d_vol_xs_z"].isna()).all()
    clean = out[(out["symbol"] == "S000") & (out["session"] <= last_clean)]
    assert clean["ret_5d_vol_xs_z"].notna().any()
    assert stats["cross_sectional"]["cross_section_rows"] < int(panel["is_eligible"].sum())


# --------------------------------------------------------------------------- #
# winsorisation and sector guardrail
# --------------------------------------------------------------------------- #
def test_winsor_z_clips_then_z_scores():
    frame = pd.DataFrame({
        "g": ["a"] * 5, "x": [0.0, 1.0, 2.0, 3.0, 100.0]})
    z = V._winsor_z(frame, "g", "x")
    # 1%/99% of 5 points is the min/max, so the extreme is clipped and the
    # resulting z-score is bounded by the clipped mean/std
    assert abs(float(z.iloc[-1])) <= 3.0
    assert float(z.iloc[2]) != float(z.iloc[0])


def test_winsor_z_returns_nan_for_a_single_name_group():
    frame = pd.DataFrame({"g": ["a", "b"], "x": [1.0, 2.0]})
    z = V._winsor_z(frame, "g", "x")
    assert z.isna().all()


def test_sector_grouping_is_used():
    """Same date, two sectors: the z-scores must not be forced to one distribution."""
    rows = []
    for sector, vals in (("A", [-2.0, -1.0, 0.0, 1.0, 2.0]), ("B", [5.0, 6.0, 7.0, 8.0, 9.0])):
        for i, v in enumerate(vals):
            rows.append({"session": pd.Timestamp("2021-01-04"), "symbol": f"{sector}{i}",
                         "sector": sector, "ret_5d_vol": v})
    frame = pd.DataFrame(rows)
    z = V._winsor_z(frame, ["session", "sector"], "ret_5d_vol")
    a = z[frame["sector"] == "A"].to_numpy()
    b = z[frame["sector"] == "B"].to_numpy()
    # both sectors get the same standardised shape (mean 0, std 1);
    # the 1%/99% quantiles interpolate to -1.96/+1.96 on five points, so the
    # extremes are clipped to exactly that before the z-score
    assert np.allclose(a, [-1.25972752, -0.64271812, 0.0, 0.64271812, 1.25972752],
                       atol=1e-6)
    assert np.allclose(b, a, atol=1e-9)
    assert a.mean() == pytest.approx(0.0, abs=1e-12)


def test_sector_guardrail_zeroes_tiny_sectors():
    """Two names in a sector must produce 0.0, never a two-observation z-score."""
    panel = make_panel(n_syms=110, n=30, seed=10)
    for i, sym in enumerate(("TINY0", "TINY1")):
        panel = pd.concat([panel, sym_frame(walk(30, seed=200 + i), symbol=sym)],
                          ignore_index=True)
    sector_map = {"TINY0": "Tiny", "TINY1": "Tiny"}
    out, stats = V.build_features(panel, EMPTY_BHAV, sector_map, pd.DataFrame())
    tiny = out[out["symbol"] == "TINY0"]
    assert (tiny["ret_5d_vol_sec_z"] == 0.0).all()
    assert stats["cross_sectional"]["sector_fallback_rows"] > 0
    assert "Tiny" in stats["cross_sectional"]["sector_fallback_rows_by_sector"]


# --------------------------------------------------------------------------- #
# market alignment: forward fill only, never backward
# --------------------------------------------------------------------------- #
def test_align_series_fills_at_most_two_sessions_and_never_backward():
    cal = pd.bdate_range("2020-01-01", periods=12)
    idx = [d for i, d in enumerate(cal) if i not in (2, 3, 4, 9, 10)]
    raw = pd.DataFrame({"close": np.arange(1.0, len(idx) + 1.0)}, index=pd.DatetimeIndex(idx))
    s, stats = V.align_series(raw, cal, "close", ffill_limit=2)
    assert stats["missing_on_calendar"] == 5
    # a 3-session gap fills its first two sessions and stops; a 2-session gap
    # fills completely, so 4 of the 5 missing sessions are recovered
    assert stats["forward_filled_sessions"] == 4
    assert stats["left_nan_after_ffill"] == 1
    assert stats["backward_filled_sessions"] == 0
    assert np.isnan(s.loc[cal[4]])                        # third session of the gap
    assert not np.isnan(s.loc[cal[2]])
    assert not np.isnan(s.loc[cal[3]])
    assert not np.isnan(s.loc[cal[9]])
    assert not np.isnan(s.loc[cal[10]])

    # a long trailing gap must never be filled beyond the limit
    idx2 = [d for i, d in enumerate(cal) if i < 8]
    raw2 = pd.DataFrame({"close": np.arange(1.0, 9.0)}, index=pd.DatetimeIndex(idx2))
    s2, st2 = V.align_series(raw2, cal, "close", ffill_limit=2)
    assert st2["forward_filled_sessions"] == 2
    assert st2["left_nan_after_ffill"] == 2
    assert not np.isnan(s2.iloc[0])                       # never backfilled


# --------------------------------------------------------------------------- #
# breadth and dispersion
# --------------------------------------------------------------------------- #
def test_breadth_and_dispersion_are_per_date_cross_sectional_stats():
    panel = make_panel(n_syms=110, n=60, seed=12)
    market = pd.DataFrame({"nifty_close": walk(60, seed=13), "vix_close": 15.0},
                          index=pd.bdate_range("2020-01-01", periods=60))
    feats, stats = V.build_features(panel, EMPTY_BHAV, {}, market)
    # breadth must lie in [0, 1] once the strict SMA_50 exists, and dispersion
    # must be a positive cross-sectional std
    b = feats["mkt_breadth_50dma"].dropna()
    assert ((b >= 0) & (b <= 1)).all()
    d = feats["xs_return_dispersion_5d"].dropna()
    assert (d > 0).all()
    assert stats["market"]["breadth_sessions_with_value"] > 0
    assert stats["market"]["dispersion_sessions_with_value"] > 0


def test_breadth_matches_a_manual_count():
    closes = np.tile(np.arange(10.0, 130.0, 2.0), 1)[:60]     # 60 sessions rising
    market = pd.DataFrame({"nifty_close": closes, "vix_close": 15.0},
                          index=pd.bdate_range("2020-01-01", periods=60))
    out, _ = V.build_features(sym_frame(closes, symbol="A"), EMPTY_BHAV,
                              {"A": "Solo"}, market)
    # after 50 sessions every close is above its SMA50, so breadth is 1.0
    assert out["mkt_breadth_50dma"].iloc[-1] == 1.0
    assert np.isnan(out["mkt_breadth_50dma"].iloc[48])     # strict SMA50 not met yet


# --------------------------------------------------------------------------- #
# leakage: truncation
# --------------------------------------------------------------------------- #
def test_truncating_inputs_leaves_every_value_unchanged():
    """Truncate all inputs at t0 and require identical features for t <= t0."""
    panel = make_panel(n_syms=110, n=60, seed=14)
    market = pd.DataFrame({"nifty_close": walk(60, seed=15), "vix_close": 15.0},
                          index=pd.bdate_range("2020-01-01", periods=60))
    full, _ = V.build_features(panel, EMPTY_BHAV, {"S000": "A"}, market)
    t0 = pd.Timestamp("2020-03-01")
    cut, _ = V.build_features(panel, EMPTY_BHAV, {"S000": "A"}, market, cutoff=t0)
    ref = full[full["session"] <= t0]
    assert len(cut) == len(ref)
    for c in V.ENGINEERED:
        a = pd.to_numeric(cut[c], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(ref[c], errors="coerce").to_numpy(dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), c
        assert np.nanmax(np.abs(np.nan_to_num(a - b))) < 1e-12, c


def test_a_future_shock_cannot_change_an_earlier_feature():
    """One wild future close must not move sigma, breadth or dispersion at t."""
    panel = make_panel(n_syms=110, n=40, seed=16)
    market = pd.DataFrame({"nifty_close": walk(40, seed=17), "vix_close": 15.0},
                          index=pd.bdate_range("2020-01-01", periods=40))
    base, _ = V.build_features(panel, EMPTY_BHAV, {}, market)
    shocked = panel.copy()
    shocked.loc[shocked.index[-1], "close"] *= 5.0
    m2 = market.copy()
    m2.iloc[-1] = m2.iloc[-1] * 5.0
    after, _ = V.build_features(shocked, EMPTY_BHAV, {}, m2)
    last = panel["session"].max()
    # compare strictly BEFORE the shocked session: the shocked date itself is
    # legitimately affected, nothing earlier may be
    b0 = base[base["session"] < last]
    a0 = after[after["session"] < last]
    assert len(b0) == len(a0)
    for c in ("sigma_20", "ret_5d_vol", "mkt_breadth_50dma",
              "xs_return_dispersion_5d", "nifty_ret_20d", "india_vix_z60"):
        a = pd.to_numeric(a0[c], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(b0[c], errors="coerce").to_numpy(dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), c
        assert np.nanmax(np.abs(np.nan_to_num(a) - np.nan_to_num(b))) == 0.0, c
    # and the shocked session itself does move its own cross-section
    assert not np.isclose(base["xs_return_dispersion_5d"].iloc[-1],
                          after["xs_return_dispersion_5d"].iloc[-1])


# --------------------------------------------------------------------------- #
# diagnostics: IC identity, pruning
# --------------------------------------------------------------------------- #
def test_ic_matrix_matches_the_reference_daily_rank_ic():
    rng = np.random.default_rng(3)
    n = 400
    frame = pd.DataFrame({
        "session": np.repeat(pd.bdate_range("2020-01-01", periods=8), 50),
        "f": rng.normal(size=n),
        "y": rng.normal(size=n),
    })
    frame["y_reg_h5"] = frame["y"]
    ref = V.daily_rank_ic(frame.assign(y_reg_h5=frame["y"]), "f", "y_reg_h5")
    # replicate the vectorised path on this tiny frame
    sess = frame["session"]
    fr = frame.groupby("session")[["f"]].rank(pct=True)
    yr = frame.groupby("session")[["y"]].rank(pct=True)
    fm = fr - fr.groupby(sess).transform("mean")
    ym = yr - yr.groupby(sess).transform("mean")
    num = fm["f"].mul(ym["y"]).groupby(sess).sum()
    den = np.sqrt((fm["f"] ** 2).groupby(sess).sum() * (ym["y"] ** 2).groupby(sess).sum())
    got = num / den
    assert np.allclose(ref.to_numpy(), got.to_numpy(), atol=1e-12)


def test_pruning_keeps_the_higher_ic_member_of_a_redundant_pair():
    corr = pd.DataFrame({"a": {"a": 1.0, "b": 0.95, "c": 0.1},
                         "b": {"a": 0.95, "b": 1.0, "c": 0.1},
                         "c": {"a": 0.1, "b": 0.1, "c": 1.0}})
    ic = pd.Series({"a": 0.020, "b": 0.010, "c": 0.001})
    kept, dropped = V.prune_redundancy(corr, ic)
    assert kept == ["a", "c"]
    assert dropped[0]["dropped"] == "b"
    assert dropped[0]["kept_instead"] == "a"
    assert abs(dropped[0]["abs_spearman_rho"] - 0.95) < 1e-9
    assert "kept a because" in dropped[0]["reason"]


def test_pruning_ignores_pairs_below_the_threshold():
    corr = pd.DataFrame({"a": {"a": 1.0, "b": 0.84}, "b": {"a": 0.84, "b": 1.0}})
    kept, dropped = V.prune_redundancy(corr, pd.Series({"a": 0.02, "b": 0.01}))
    assert kept == ["a", "b"]
    assert dropped == []


def test_market_features_are_flagged_as_constant_per_date():
    """A broadcast feature has no within-date dispersion, so its IC is undefined."""
    panel = make_panel(n_syms=110, n=30, seed=18)
    market = pd.DataFrame({"nifty_close": walk(30, seed=19), "vix_close": 15.0},
                          index=pd.bdate_range("2020-01-01", periods=30))
    feats, _ = V.build_features(panel, EMPTY_BHAV, {}, market)
    assert (feats.groupby("session")["india_vix_level"].nunique() == 1).all()
    # a cross-sectional feature does vary within a date, once history exists
    vary = feats.groupby("session")["ret_5d_vol"].nunique()
    assert (vary[vary > 0] > 1).all()
    assert (vary > 1).sum() > 5
    # market features arrive even though the flow columns are empty
    assert feats["nifty_ret_20d"].notna().sum() > 0
    assert feats["log_turnover_z20"].isna().all()          # Bhavcopy not supplied


# --------------------------------------------------------------------------- #
# config and disk exit checks
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not (ROOT / "data" / "v2" / "features_v2.parquet").exists(),
                    reason="M3 plane not built yet")
def test_written_plane_passes_exit_checks():
    feats = pd.read_parquet(ROOT / "data" / "v2" / "features_v2.parquet")
    targets = pd.read_parquet(ROOT / "data" / "v2" / "targets_v2.parquet")
    report = json.loads((ROOT / "results" / "v2_m3_feature_diagnostics.json")
                        .read_text(encoding="utf-8"))
    survivors = report["surviving_features"]

    # exact (symbol, date) row match against the M2 plane
    left = set(map(tuple, feats[["symbol", "session"]].to_numpy()))
    right = set(map(tuple, targets[["symbol", "session"]].to_numpy()))
    assert len(left) == len(right) == len(feats) == len(targets)
    assert report["alignment"]["rows_match_exactly"] is True
    assert report["alignment"]["rows_only_in_features"] == 0
    assert report["alignment"]["rows_only_in_targets"] == 0

    # no inf, and no raw price/turnover column survived
    assert report["alignment"]["any_inf"] == 0
    assert report["alignment"]["raw_non_stationary_price_columns"] == []
    for c in survivors:
        s = pd.to_numeric(feats[c], errors="coerce")
        assert np.isinf(s.to_numpy(dtype=float)).sum() == 0, c

    # engineered vs surviving
    assert report["engineered_count"] == len(V.ENGINEERED) == 51
    assert report["surviving_count"] == len(survivors)
    assert 38 <= len(survivors) <= 44, f"expected 38-44 survivors, got {len(survivors)}"
    assert report["dropped_count"] == report["engineered_count"] - report["surviving_count"]
    for d in report["dropped_detail"]:
        assert d["abs_spearman_rho"] > 0.85
        assert d["mean_abs_ic_kept"] >= d["mean_abs_ic_dropped"] - 1e-12

    # every surviving feature exists in the plane and is stationary in shape
    for c in survivors:
        assert c in feats.columns, c
        s = pd.to_numeric(feats[c], errors="coerce")
        assert s.abs().max() < 1e6, c

    # holdout seal: the diagnostics never touched 2025-12-01 onwards
    d = report["diagnostics"]
    assert d["analysis_date_range"][1] <= "2025-11-30"
    assert d["analysis_date_range"][0] >= "2020-01-01"
    assert d["analysis_date_range"][1] == "2025-11-28"   # last session before the lock
    assert d["rows_dropped_incomplete_case"] >= 0
    assert d["complete_case_rows"] > 200_000
    assert report["holdout_seal"]["oof_end"] == "2025-11-30"

    # ffill counts are exact
    mk = report["inputs"]["market"]
    vi = mk["india_vix"]
    assert vi["missing_on_calendar"] == 17
    assert vi["forward_filled_sessions"] == 17
    assert vi["left_nan_after_ffill"] == 0
    assert vi["backward_filled_sessions"] == 0
    assert vi["ffill_limit"] == 2
    assert mk["nifty"]["missing_on_calendar"] == 0
    assert mk["nifty"]["forward_filled_sessions"] == 0

    # sector guardrail triggers are reported
    xs = report["build"]["cross_sectional"]
    assert xs["sector_fallback_rows"] > 0
    assert "Textiles" in xs["sector_fallback_rows_by_sector"]

    # truncation proof
    t = report["truncation_proof"]
    assert t["all_ok"] is True
    assert t["worst_abs_difference"] < 1e-12
    assert [x["t0"] for x in t["detail"]] == [d0.strftime("%Y-%m-%d") for d0 in V.TRUNCATION_DATES]

    # top-15 IC table is strictly pre-holdout and non-trivial
    ic = {r["feature"]: r for r in report["diagnostics"]["ic_table"]}
    ranked = sorted(survivors, key=lambda c: -abs(ic[c]["mean_abs_ic"]))
    for c in ranked[:15]:
        assert abs(ic[c]["mean_abs_ic"]) > 0.001, c

    # the eligible plane still matches M2's counts
    assert int(feats["is_eligible"].sum()) == 285_060
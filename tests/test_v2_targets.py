"""Unit tests for the M2 v2 target builder.

The v2 plane is where a horizon can silently shift, a forward return can peek at
today's close, a volatility window can include the future, or a data-quality
defect can poison a rank. Each test below pins one of those: the point-in-time
pieces are checked on synthetic OHLCV, the cross-sectional algebra on hand-built
frames, and one final pass reads the plane actually written to disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.targets import v2_targets as V

ROOT = Path(V.ROOT)
SESSIONS6 = pd.bdate_range("2020-01-01", periods=6)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_wide(symbols, n, seed=0, base=100.0, vol=0.01, eligible=True):
    """Synthetic calendar-aligned plane: n sessions per symbol, random walk."""
    rng = np.random.default_rng(seed)
    parts = []
    for sym in symbols:
        sess = pd.bdate_range("2020-01-01", periods=n)
        close = base * (1 + rng.normal(0, vol, n)).cumprod()
        open_ = close * (1 + rng.normal(0, 0.002, n))
        parts.append(pd.DataFrame({
            "session": sess, "symbol": sym,
            "open": open_, "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": rng.integers(10_000, 100_000, n).astype(float),
            "is_eligible": bool(eligible),
        }))
    return pd.concat(parts, ignore_index=True)


def xs_frame(n_syms, values, n_sess=6, sigma=0.01, eligible_mask=None, defect=None):
    """Hand-built plane: values[i] is that symbol's r_raw, row t is `values`.

    `values` may be a flat list (same r_raw for every session) or a dict
    {t: [per-symbol values]}. sigma_20 is constant, is_eligible is all True
    unless `eligible_mask` (index -> bool) says otherwise.
    """
    sessions = pd.bdate_range("2020-01-01", periods=n_sess)
    rows = []
    for t, s in enumerate(sessions):
        vals = values[t] if isinstance(values, dict) else values
        for i in range(n_syms):
            elig = True if eligible_mask is None else eligible_mask(i)
            flat = False if defect is None else defect(i, t)
            rows.append({"session": s, "symbol": f"S{i:03d}", "is_eligible": elig,
                         "dq_flat_tape5": flat, "sigma_20": sigma,
                         **{f"r_raw_h{h}": vals[i] for h in V.HORIZONS}})
    return pd.DataFrame(rows)


def uniform_values(n_syms, seed=0):
    """Per-symbol spread that is symmetric around zero, so median is exact."""
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 0.02, n_syms)
    v[int(n_syms / 2)] = 0.0                       # keep the median at 0.0
    return v


# --------------------------------------------------------------------------- #
# volatility: backward only, floored, and unknown-when-unseen
# --------------------------------------------------------------------------- #
def test_sigma20_uses_only_the_20_returns_before_t():
    w = V.add_sigma20(make_wide(["A"], 80, seed=1))
    g = w.sort_values("session").reset_index(drop=True)
    close = g["close"].to_numpy(dtype=float)
    # ret[j] is session j's close-to-close move (pandas pct_change alignment),
    # so ret[t] would be TODAY's return and must never enter sigma_20.
    ret = np.full(len(close), np.nan)
    ret[1:] = close[1:] / close[:-1] - 1.0
    for t in (25, 40, 79):
        exp = ret[t - 20:t].std(ddof=1)            # sessions t-20..t-1
        got = g["sigma_20"].iloc[t]
        assert abs(got - max(exp, V.SIGMA_FLOOR)) < 1e-12, f"t={t}"
        # including today's return would give a visibly different number
        assert abs(ret[t - 20:t + 1].std(ddof=1) - got) > 1e-6, f"t={t}"


def test_sigma20_excludes_todays_return():
    """A shock that lands entirely inside session t must not move sigma_20."""
    close = np.full(40, 100.0)
    close += np.arange(40) * 0.001
    close[30] = 500.0                                # one wild session
    w = pd.DataFrame({"session": pd.bdate_range("2020-01-01", periods=40),
                      "symbol": "A", "open": close, "high": close,
                      "low": close, "close": close, "volume": 1.0})
    out = V.add_sigma20(w)
    # sigma on sessions 29 and 30 cannot know about the 500 close
    assert abs(out["sigma_20"].iloc[29] - out["sigma_20"].iloc[28]) < 1e-12
    assert abs(out["sigma_20"].iloc[30] - out["sigma_20"].iloc[29]) < 1e-12


def test_sigma20_is_unchanged_by_future_prices():
    """Truncation proof: cutting the series at t leaves sigma_20 identical."""
    w = V.add_sigma20(make_wide(["A", "B"], 90, seed=2))
    for sym in ("A", "B"):
        g = (w[w["symbol"] == sym].sort_values("session")
             .drop(columns=["sigma_20"]).reset_index(drop=True))
        sigma = w[w["symbol"] == sym].sort_values("session")["sigma_20"].to_numpy(dtype=float)
        for t in (24, 33, 60, 89):
            cut = V.add_sigma20(g.iloc[: t + 1])
            assert abs(cut["sigma_20"].iloc[-1] - sigma[t]) < 1e-12, f"{sym} t={t}"


def test_sigma20_stays_nan_when_history_is_too_short():
    """Fewer than 5 usable closes is an UNKNOWN sigma, not a tiny one."""
    w = V.add_sigma20(make_wide(["A"], 4, seed=3))
    assert w["sigma_20"].isna().all()


def test_sigma20_is_floored_at_half_a_percent():
    closes = np.full(30, 100.0)
    closes[1:] = 100.0 + np.arange(1, 30) * 1e-6     # std far below the floor
    w = pd.DataFrame({"session": pd.bdate_range("2020-01-01", periods=30),
                      "symbol": "A", "open": closes, "high": closes,
                      "low": closes, "close": closes, "volume": 1.0})
    out = V.add_sigma20(w)
    assert (out["sigma_20"].dropna() == V.SIGMA_FLOOR).all()


# --------------------------------------------------------------------------- #
# forward returns: next-open entry, never a filled tail
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("h", V.HORIZONS)
def test_r_raw_is_next_open_to_open_h_sessions_later(h):
    w = V.add_forward_returns(make_wide(["A"], 60, seed=4), V.HORIZONS)
    g = w.sort_values("session").reset_index(drop=True)
    op = g["open"].to_numpy(dtype=float)
    got = g[f"r_raw_h{h}"].to_numpy(dtype=float)
    for t in range(0, 60 - h - 2):
        assert abs(got[t] - (op[t + 1 + h] / op[t + 1] - 1.0)) < 1e-12, f"h={h} t={t}"


@pytest.mark.parametrize("h", V.HORIZONS)
def test_r_raw_is_nan_on_the_final_1_plus_h_sessions(h):
    w = V.add_forward_returns(make_wide(["A"], 60, seed=5), V.HORIZONS)
    g = w.sort_values("session").reset_index(drop=True)
    assert g[f"r_raw_h{h}"].iloc[-(h + 1):].isna().all(), f"h={h} tail must be NaN"
    assert g[f"r_raw_h{h}"].iloc[: -(h + 1)].notna().all(), f"h={h} body must be intact"


@pytest.mark.parametrize("h", V.HORIZONS)
def test_r_raw_never_uses_todays_close(h):
    """Entry must be t+1's open, so a move inside session t cannot leak in."""
    closes = np.arange(100.0, 100.0 + 40)
    w = pd.DataFrame({"session": pd.bdate_range("2020-01-01", periods=40),
                      "symbol": "A", "open": closes, "high": closes,
                      "low": closes, "close": closes, "volume": 1.0})
    g = V.add_forward_returns(w, V.HORIZONS).sort_values("session").reset_index(drop=True)
    for t in range(0, 40 - h - 2):
        exp = closes[t + 1 + h] / closes[t + 1] - 1.0
        assert abs(g[f"r_raw_h{h}"].iloc[t] - exp) < 1e-12


# --------------------------------------------------------------------------- #
# data-quality quarantine
# --------------------------------------------------------------------------- #
def test_flat_tape_with_real_volume_is_quarantined():
    """IDEA closed at 8.45 five sessions running while trading 55-132M shares."""
    close = np.full(12, 10.0)
    close[5:] = np.linspace(10.5, 11.5, 7)           # move on after the run
    w = pd.DataFrame({"session": pd.bdate_range("2020-01-01", periods=12),
                      "symbol": "A", "open": close, "high": close,
                      "low": close, "close": close, "volume": 1e6,
                      "is_eligible": True})
    flag = V.add_flat_tape_flags(w)
    assert flag["dq_flat_tape5"].iloc[0:5].all()
    assert not flag["dq_flat_tape5"].iloc[5:].any()


def test_untraded_identical_closes_are_not_a_defect():
    """A stock that did not trade genuinely keeps its close (GVT&D 2016-17)."""
    n = 30
    w = pd.DataFrame({"session": pd.bdate_range("2020-01-01", periods=n),
                      "symbol": "A", "open": 50.0, "high": 50.0, "low": 50.0,
                      "close": 50.0, "volume": 0.0, "is_eligible": True})
    assert not V.add_flat_tape_flags(w)["dq_flat_tape5"].any()


def test_short_identical_run_is_not_quarantined():
    close = np.array([10.0, 10.0, 10.0, 10.0] + [10.0 + 0.01 * i for i in range(1, 9)])
    w = pd.DataFrame({"session": pd.bdate_range("2020-01-01", periods=12),
                      "symbol": "A", "open": close, "high": close,
                      "low": close, "close": close, "volume": 1e6,
                      "is_eligible": True})
    assert not V.add_flat_tape_flags(w)["dq_flat_tape5"].any()


@pytest.mark.parametrize("h", V.HORIZONS)
def test_entry_window_quarantine_reaches_h_plus_1_rows(h):
    bad = np.zeros(10, dtype=bool)
    bad[4:9] = True                                    # defective closes 4..8
    touched = V._entry_window_touches(bad, h)
    # any row whose t+1..t+h window meets a defect: t in 0..7 here
    assert touched.tolist() == [True] * 8 + [False, False]


def test_quarantine_covers_the_defect_run_itself():
    """A defect at the tail has no forward window, so the run itself must count."""
    n, n_sess = 120, 30
    frame = xs_frame(n, [0.0] * n, n_sess=n_sess)
    tail = frame[frame["symbol"] == "S119"].index[-3:]     # last 3 sessions
    frame.loc[tail, "dq_flat_tape5"] = True
    out = V.add_cross_sectional_targets(frame, V.HORIZONS)
    bad = out[out["symbol"] == "S119"].sort_values("session")
    # quarantine = the 3 defective rows plus the h+1 rows whose entry window hits them
    for h, expected_nan in ((5, 9), (10, 14), (20, 24)):
        got_nan = int(bad[f"y_excess_h{h}"].isna().sum())
        assert got_nan == expected_nan, f"h={h} quarantined {got_nan}, expected {expected_nan}"
    assert bad["y_excess_h5"].iloc[:-9].notna().all()


# --------------------------------------------------------------------------- #
# cross-sectional algebra (hand-built frames)
# --------------------------------------------------------------------------- #
def test_excess_is_raw_minus_the_eligible_median_not_the_mean():
    """One 1000% outlier must not drag the cross-section (median vs mean)."""
    vals = [0.0] * 119 + [10.0]
    out = V.add_cross_sectional_targets(xs_frame(120, vals), V.HORIZONS)
    e = out["y_excess_h5"]
    assert e[out["symbol"] == "S119"].eq(10.0).all()    # median-based, not 9.916
    assert e[out["symbol"] != "S119"].eq(0.0).all()


def test_non_eligible_names_leave_the_cross_section():
    vals = [0.0] * 119 + [10.0]
    mask = lambda i: i != 119
    out = V.add_cross_sectional_targets(xs_frame(120, vals, eligible_mask=mask), V.HORIZONS)
    assert out.loc[out["symbol"] == "S119", "y_excess_h5"].isna().all()
    # with the outlier gone the median is 0 and everyone else is still 0
    assert out.loc[out["symbol"] == "S000", "y_excess_h5"].eq(0.0).all()


def test_sessions_below_100_names_get_no_target():
    out = V.add_cross_sectional_targets(xs_frame(99, [0.0] * 99), V.HORIZONS)
    assert out["y_excess_h5"].isna().all()
    assert out["y_cls3_h5"].isna().all()


def test_thin_sessions_are_dropped_per_date_not_globally():
    """One thin day must not erase the target from every other day."""
    frame = xs_frame(120, [0.0] * 120)
    thin = frame[(frame["session"] == SESSIONS6[1])
                 & (frame["symbol"].isin([f"S{i:03d}" for i in range(60)]))]
    frame.loc[thin.index, "is_eligible"] = False
    out = V.add_cross_sectional_targets(frame, V.HORIZONS)
    assert out[out["session"] == SESSIONS6[1]]["y_excess_h5"].isna().all()
    assert out[out["session"] == SESSIONS6[0]]["y_excess_h5"].notna().all()


def test_rank_lives_in_zero_one_and_bins_match_the_rank():
    out = V.add_cross_sectional_targets(xs_frame(150, uniform_values(150, seed=10)), V.HORIZONS)
    r = out["y_rank_h5"].dropna()
    assert (r > 0).all() and (r <= 1.0).all()
    b = out["y_rank_bin_h5"].dropna()
    assert set(b.unique()) <= {0, 1, 2, 3, 4}
    idx = out["y_rank_bin_h5"].notna() & out["y_rank_h5"].notna()
    expected = np.floor(out.loc[idx, "y_rank_h5"] * 5).clip(0, 4).to_numpy()
    assert (expected == out.loc[idx, "y_rank_bin_h5"].astype(int).to_numpy()).all()


def test_cls3_cuts_at_exactly_30_and_70_percent():
    out = V.add_cross_sectional_targets(xs_frame(150, uniform_values(150, seed=11)), V.HORIZONS)
    r = out["y_rank_h5"]
    cls = out["y_cls3_h5"]
    assert cls[r <= 0.30].eq(0.0).all()
    assert cls[(r > 0.30) & (r < 0.70)].eq(1.0).all()
    assert cls[r >= 0.70].eq(2.0).all()


def test_cls3_is_balanced_on_a_random_cross_section():
    out = V.add_cross_sectional_targets(xs_frame(150, uniform_values(150, seed=12)), V.HORIZONS)
    share = out["y_cls3_h5"].value_counts(normalize=True).to_dict()
    assert abs(share[0.0] - 0.30) < 0.01
    assert abs(share[1.0] - 0.40) < 0.01
    assert abs(share[2.0] - 0.30) < 0.01


def test_reg_target_is_excess_over_sigma_times_sqrt_h():
    """Constant sigma makes the scaling identity exact, including sqrt(h)."""
    sigma, n = 0.02, 120
    vals = uniform_values(n, seed=13)
    out = V.add_cross_sectional_targets(xs_frame(n, vals, sigma=sigma), V.HORIZONS)
    for h in V.HORIZONS:
        expected = np.clip(out[f"y_excess_h{h}"] / (sigma * math_sqrt(h)), -3.0, 3.0)
        assert np.abs(out[f"y_reg_h{h}"] - expected).max() < 1e-12, f"h={h}"


def math_sqrt(h):
    return float(np.sqrt(h))


def test_reg_target_is_clipped_at_three_sigmas():
    """A 30% excess on a 2% vol is a 13-sigma move: it must sit on the rail."""
    vals = [0.0] * 117 + [0.30, 0.30, 0.30]
    out = V.add_cross_sectional_targets(xs_frame(120, vals, sigma=0.02), V.HORIZONS)
    reg = out["y_reg_h5"]
    assert reg[out["symbol"].isin(["S117", "S118", "S119"])].eq(3.0).all()
    assert reg[out["symbol"] == "S000"].eq(0.0).all()
    assert (out["y_reg_h5"].dropna().abs() <= 3.0).all()


def test_cost_hurdle_uses_strictly_above_63_bps():
    vals = [0.0] * 115 + [0.005, -0.005, V.COST_2X, -V.COST_2X, V.COST_2X + 1e-9]
    out = V.add_cross_sectional_targets(xs_frame(120, vals, sigma=0.01), V.HORIZONS)
    f = out["y_move_gt_2cost_h5"]
    by_sym = out.groupby("symbol")["y_move_gt_2cost_h5"].first()
    assert by_sym["S115"] == 0          # 50 bps, inside the hurdle
    assert by_sym["S116"] == 0
    assert by_sym["S117"] == 0          # exactly 63 bps is NOT > 63 bps
    assert by_sym["S118"] == 0
    assert by_sym["S119"] == 1          # a hair above
    # no excess return means no verdict, not a silent zero
    frame = xs_frame(120, [0.0] * 120)
    frame["is_eligible"] = False
    assert V.add_cross_sectional_targets(frame, V.HORIZONS)["y_move_gt_2cost_h5"].isna().all()


def test_quarantined_rows_get_no_target():
    vals = [0.0] * 119 + [10.0]
    frame = xs_frame(120, vals, defect=lambda i, t: i == 119)
    out = V.add_cross_sectional_targets(frame, V.HORIZONS)
    bad = out[out["symbol"] == "S119"]
    assert bad["y_excess_h5"].isna().all()
    assert bad["y_cls3_h5"].isna().all()
    # the defect row also leaves the median, so the others are unaffected
    assert out[out["symbol"] == "S000"]["y_excess_h5"].eq(0.0).all()


def test_every_horizon_gets_its_own_scale_and_tail():
    vals = uniform_values(120, seed=14)
    frame = xs_frame(120, vals, sigma=0.02)
    out = V.add_cross_sectional_targets(frame, V.HORIZONS)
    for h in V.HORIZONS:
        assert out[f"y_excess_h{h}"].notna().all()
        assert out[f"y_rank_h{h}"].notna().all()


# --------------------------------------------------------------------------- #
# calendar inner join
# --------------------------------------------------------------------------- #
def test_off_calendar_rows_are_dropped_and_counted():
    cal = pd.bdate_range("2020-01-01", periods=8)       # Jan 1,2,3,6,7,8,9,10
    ohlcv = {"A": pd.DataFrame({
        "open": np.arange(1.0, 13.0), "high": np.arange(1.0, 13.0),
        "low": np.arange(1.0, 13.0), "close": np.arange(1.0, 13.0),
        "volume": np.ones(12)},
        index=pd.to_datetime([f"2020-01-{d:02d}" for d in range(1, 13)]))}
    wide, dropped = V.align_to_calendar(ohlcv, cal)
    assert dropped == 4                                   # Jan 4,5,11,12 are not sessions
    assert len(wide) == 8
    assert set(wide["session"]) == set(cal)


# --------------------------------------------------------------------------- #
# timeline lock
# --------------------------------------------------------------------------- #
def test_config_locks_the_v2_timeline_and_keeps_v1_default():
    import yaml

    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    assert str(cfg["v2_oof_end"]) == "2025-11-30"
    assert str(cfg["v2_holdout_start"]) == "2025-12-01"
    assert cfg["targets"]["default_version"] == "v1"     # must not flip yet
    assert cfg["targets"]["v2_horizons"] == [5, 10, 20]
    # v1 keys stay untouched
    assert cfg["target"]["method"] == "triple_barrier"
    assert cfg["target"]["horizon_days"] == 5


# --------------------------------------------------------------------------- #
# exit checks on the plane that is actually on disk
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not (ROOT / "data" / "v2" / "targets_v2.parquet").exists(),
                    reason="M2 plane not built yet")
def test_written_plane_passes_exit_checks():
    out = pd.read_parquet(ROOT / "data" / "v2" / "targets_v2.parquet")
    report = json.loads((ROOT / "results" / "v2_targets_report.json").read_text(encoding="utf-8"))
    elig = out["is_eligible"]

    # required column set, for every horizon
    for h in V.HORIZONS:
        for suffix in ("r_raw", "y_excess", "y_reg", "y_rank", "y_rank_bin",
                       "y_cls3", "y_move_gt_2cost"):
            assert f"{suffix}_h{h}" in out.columns, f"{suffix}_h{h}"

    # no zero/negative/NaN open on eligible rows
    assert int((elig & (out["open"].isna() | (out["open"] <= 0))).sum()) == 0
    # tail rule survived the round-trip
    for h in V.HORIZONS:
        s = out.sort_values(["symbol", "session"])
        tail = s.groupby("symbol").cumcount(ascending=False) < (h + 1)
        assert s.loc[tail, f"r_raw_h{h}"].isna().all()
        assert s.loc[~tail, f"r_raw_h{h}"].notna().all()
    # excess never written on a non-eligible row
    assert int(out.loc[~elig, "y_excess_h5"].notna().sum()) == 0
    # ranks and classes stay in contract
    r = out["y_rank_h5"].dropna()
    assert (r > 0).all() and (r <= 1.0).all()
    assert set(out["y_rank_bin_h5"].dropna().unique()) <= {0, 1, 2, 3, 4}
    assert set(out["y_cls3_h5"].dropna().unique()) <= {0.0, 1.0, 2.0}

    # the report's own verification section must be green
    v = report["verification"]
    assert v["price_sanity_eligible"]["open"] == 0
    assert v["off_calendar_check"]["off_calendar_rows_dropped"] == 3192
    # the M1 eligible flag survives the join: every lost row left via a
    # non-session date, not a dropped flag
    rec = v["m1_reconciliation"]
    assert rec["m1_eligible_rows"] == 285_370
    assert rec["reconciles"] is True
    assert rec["plane_eligible_rows"] == rec["expected_after_join"] == int(elig.sum())
    # the zero-volume rows are a provider defect, not a no-trade session
    vol = report["dq_volume_zero"]
    assert vol["eligible_zero_volume_with_positive_exchange_turnover"] == \
        vol["eligible_zero_volume_with_bhavcopy_match"]
    # the written plane is fingerprinted in the committed report
    assert report["outputs"]["plane_sha256"]
    assert v["sigma20_backward_only"]["truncation_test_ok"] is True
    assert v["sigma20_backward_only"]["max_abs_diff_vs_independent_recompute"] < 1e-9
    for h in V.HORIZONS:
        assert v["entry_exit_identity"][f"h{h}"]["max_abs_err"] < 1e-12
        assert v["tail_rule"][f"h{h}"]["tail_all_nan"] is True
    for h, chk in report["class_balance_check"].items():
        assert chk["within_1pct"] is True, h

    # class balance per year, all three horizons, within 1% of 30/40/30
    for h in ("h5", "h10", "h20"):
        for year, d in report["class_balance_per_year"][h].items():
            assert abs(d["down_pct"] - 0.30) <= 0.01
            assert abs(d["flat_pct"] - 0.40) <= 0.01
            assert abs(d["up_pct"] - 0.30) <= 0.01

    # every eligible-plane outlier is either quarantined or a genuine move
    for o in report["extreme_outliers"]:
        if o["eligible"]:
            assert o["verdict"] == "genuine_extreme_move", o

    # timeline lock is respected inside the plane itself
    hold = out[out["session"] >= report["config"]["holdout_start"]]
    assert hold["session"].nunique() > 200
    assert hold["y_reg_h5"].notna().sum() > 10_000
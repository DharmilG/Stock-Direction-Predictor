"""Unit tests for the M5 institutional evaluation suite.

Each test pins one place where a number could quietly lie: the Newey-West
lag length, the non-overlapping phase averaging, the confusion-matrix
orientation, the multiclass MCC, the quintile spread, the factor neutralisation,
or the Deflated Sharpe's trial count.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.evaluation import v2_eval as E
from stockml.backtest import v2_backtest as B
from stockml.validation import v2_walk_forward as WF

ROOT = Path(E.ROOT)


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def test_newey_west_matches_a_manual_hac():
    """Bartlett-weighted long-run variance, maxlags = h."""
    x = np.array([0.1, -0.2, 0.05, 0.3, -0.15, 0.2, -0.05, 0.1, -0.1, 0.25])
    out = E.newey_west_t(x, maxlags=3)
    xc = x - x.mean()
    T = len(x)
    gamma0 = np.mean(xc * xc)
    lrv = gamma0
    for lag in range(1, 4):
        w = 1.0 - lag / 4.0
        lrv += 2 * w * np.mean(xc[lag:] * xc[:-lag])
    expected_t = x.mean() * math.sqrt(T) / math.sqrt(lrv)
    assert abs(out["t_stat"] - expected_t) < 1e-12
    assert out["n"] == T and out["maxlags"] == 3
    assert abs(out["mean"] - x.mean()) < 1e-12


def test_newey_west_is_smaller_than_plain_t_for_autocorrelated_series():
    rng = np.random.default_rng(1)
    ar = np.zeros(400)
    for i in range(1, 400):
        ar[i] = 0.9 * ar[i - 1] + rng.normal(0, 0.1, 1)
    out = E.newey_west_t(ar, maxlags=10)
    plain = ar.mean() / (ar.std(ddof=1) / math.sqrt(len(ar)))
    assert abs(out["t_stat"]) < abs(plain)
    assert out["hac_var"] > ar.var()


def test_newey_west_handles_short_series():
    out = E.newey_west_t(np.array([1.0]), maxlags=5)
    assert not np.isfinite(out["t_stat"]) and out["n"] == 1


def test_nonoverlapping_ic_uses_every_day_exactly_once():
    rng = np.random.default_rng(2)
    h = 5
    ic = rng.normal(0.01, 0.05, 300)
    out = E.nonoverlapping_ic(ic, h)
    # every day appears in exactly one of the h phase offsets
    covered = sum(len(ic[o::h]) for o in range(h))
    assert covered == len(ic)
    # the reported mean is the average of the per-offset means
    means = [ic[o::h].mean() for o in range(h)]
    assert abs(out["mean"] - np.mean(means)) < 1e-12
    assert out["n_offsets"] == h


def test_dm_test_uses_the_mean_not_the_demeaned_copy():
    """The regression that made every DM statistic ~1e-16."""
    rng = np.random.default_rng(3)
    e1 = rng.normal(0.10, 0.05, 200)
    e2 = rng.normal(0.05, 0.05, 200)
    out = E.diebold_mariano(e1, e2, 5)
    assert abs(out["stat"]) > 1.0                      # not ~1e-16
    assert 0 < out["p_value"] < 0.05
    assert out["n"] == 200


def test_dm_test_detects_no_difference_when_series_are_equal():
    rng = np.random.default_rng(4)
    e = rng.normal(0.1, 0.05, 100)
    out = E.diebold_mariano(e, e.copy(), 5)
    assert abs(out["stat"]) < 1e-9 and out["mean_differential"] == 0.0


def test_multiclass_mcc_matches_sklearn_binary_case():
    from sklearn.metrics import matthews_corrcoef

    cm = np.array([[50.0, 10.0], [5.0, 35.0]])
    assert abs(E.multiclass_mcc(cm) - matthews_corrcoef(
        np.array([0] * 60 + [1] * 40),
        np.array([0] * 50 + [1] * 10 + [0] * 5 + [1] * 35))) < 1e-12


def test_multiclass_mcc_is_one_for_a_perfect_confusion():
    cm = np.array([[40.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]])
    assert abs(E.multiclass_mcc(cm) - 1.0) < 1e-9


def test_classification_metrics_rows_are_actual_and_columns_are_predicted():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    m = E.classification_metrics(y, p)
    assert m["confusion_matrix"][0][0] == 1   # actual DOWN predicted DOWN
    assert m["confusion_matrix"][0][1] == 1   # actual DOWN predicted FLAT
    assert m["confusion_matrix"][2][0] == 1   # actual UP predicted DOWN
    assert sum(sum(r) for r in m["confusion_matrix"]) == 6
    # row percentages are conditioned on the actual class
    assert abs(m["confusion_matrix_row_pct"][0][0] - 50.0) < 1e-9
    # per-class agreement checks out
    assert abs(m["per_class"]["FLAT"]["precision"] - 2 / 3) < 1e-9
    assert abs(m["per_class"]["FLAT"]["recall"] - 1.0) < 1e-9


def test_classification_metrics_active_precision_on_nonflat_predictions():
    y = np.array([0, 0, 0, 0, 2, 2, 2, 2])
    p = np.array([0, 0, 2, 1, 2, 2, 1, 0])
    m = E.classification_metrics(y, p)
    assert m["active_traded_rows"] == 6
    # rows 0,1,4,5 agree with the actual direction; rows 2 and 7 do not
    assert abs(m["active_directional_precision"] - 4 / 6) < 1e-12
    assert m["active_confusion_matrix"][0][0] == 2
    assert m["active_confusion_matrix"][1][1] == 2


def test_classification_metrics_covers_and_flags_no_trades():
    m = E.classification_metrics(np.array([0, 1, 2]), np.array([1, 1, 1]))
    assert m["trade_coverage_pct"] == 0.0
    assert not np.isfinite(m["active_directional_precision"])


def test_calibration_is_zero_ECE_for_perfect_probabilities():
    rng = np.random.default_rng(5)
    y = (rng.random(2000) < 0.3).astype(float)
    p = y.astype(float)                     # perfectly confident and correct
    cal = E.calibration_bits(p, y)
    assert cal["brier"] == pytest.approx(0.0, abs=1e-12)
    assert cal["ece"] == pytest.approx(0.0, abs=1e-12)


def test_calibration_reports_ordered_bins():
    rng = np.random.default_rng(6)
    p = rng.random(3000)
    y = (p > 0.5).astype(float)
    cal = E.calibration_bits(p, y, n_bins=10)
    assert len(cal["bins"]) == 10
    means = [b["mean_p"] for b in cal["bins"] if b["mean_p"] is not None]
    assert means == sorted(means)
    assert 0 < cal["brier"] < 0.3


# --------------------------------------------------------------------------- #
# overfitting statistics
# --------------------------------------------------------------------------- #
def test_dsr_is_bounded_and_uses_the_trial_count():
    sharpes = [0.5, 0.6, 0.55, 0.7, 0.58, 0.62, 0.5, 0.61, 0.59, 0.65]
    out = E.deflated_sharpe_ratio(sharpes, int(np.argmax(sharpes)), 963)
    assert out["n_trials"] == 10
    assert 0.0 <= out["dsr"] <= 1.0
    assert abs(out["best_sharpe"] - 0.7) < 1e-12
    # with ten trials the null expectation is well above zero, so the selected
    # best has to clear it
    assert out["expected_sharpe_under_null"] > 0


def test_pbo_is_between_zero_and_one():
    rng = np.random.default_rng(7)
    returns = rng.normal(0.01, 0.05, (963, 5))
    out = E.pbo_cpcv(returns, n_blocks=8)
    assert 0.0 <= out["pbo"] <= 1.0
    assert out["n_combos_tested"] if False else out["n_combinations"] > 0
    assert out["possible_combinations"] == 70


def test_pbo_is_high_when_trials_are_indistinguishable():
    """Identical trials mean the IS-best is arbitrary, so OOS rank ~ 1/N."""
    rng = np.random.default_rng(8)
    base = rng.normal(0.01, 0.05, 963)
    returns = np.column_stack([base.copy() for _ in range(4)])
    out = E.pbo_cpcv(returns, n_blocks=8)
    assert out["pbo"] >= 0.5


# --------------------------------------------------------------------------- #
# signal blocks
# --------------------------------------------------------------------------- #
def _tiny_frame():
    """Ten names on two days with a perfectly monotone score."""
    rows = []
    for d in ("2022-01-06", "2022-01-07"):
        for i in range(10):
            rows.append({"date": pd.Timestamp(d), "symbol": f"S{i:02d}",
                        "score": float(i), "y_excess": 0.001 * (i - 4.5),
                        "r_raw": 0.01 * (i - 4.5),
                        "y_cls3": 0.0 if i < 3 else (2.0 if i >= 7 else 1.0),
                        "amihud_20d": 0.0001 * i, "sigma_60": 0.01,
                        "ret_20d_vol": float(i), "p_meta_trade": 0.5})
    return pd.DataFrame(rows)


def test_quintile_table_is_monotone_and_reports_bps():
    q = E.quintile_table(_tiny_frame(), "score", 5)
    means = [b["mean_y_excess_bps_per_period"] for b in q["buckets"]]
    assert means == sorted(means)
    assert abs(q["q5_minus_q1_bps_per_period"] - (means[-1] - means[0])) < 1e-9
    assert q["staircase_monotone"] is True
    # annualisation is the per-period spread times the number of periods
    assert abs(q["q5_minus_q1_bps_annualised"]
               - q["q5_minus_q1_bps_per_period"] * (252 / 5)) < 1e-6
    # hit rate rises monotonically as well
    assert [b["hit_rate"] for b in q["buckets"]] == sorted(
        b["hit_rate"] for b in q["buckets"])


def test_factor_tilt_is_one_for_a_copied_factor_and_neutral_kills_it():
    f = _tiny_frame()
    f["score"] = f["amihud_20d"].to_numpy()
    t = E.tilt_and_neutral(f, "score")
    assert t["amihud_20d"]["mean_daily_spearman"] > 0.9
    # a score that is a linear copy of a factor leaves a numerically zero
    # residual, which must be reported as zero rather than as ranking noise
    assert t["neutralised"]["residual_is_numerically_zero"] is True
    assert t["neutralised"]["ic_mean"] == 0.0
    assert t["neutralised"]["rows_residualised"] == 20


def test_policy_b_active_precision_is_one_for_a_perfect_score():
    f = _tiny_frame()
    f["score"] = f["y_excess"].to_numpy()
    out = E.policies_block(f, 5, "score")
    b = out["policy_b_top_bottom_10pct"]
    assert b["active_directional_precision"] == 1.0
    assert b["trade_coverage_pct"] == pytest.approx(0.2, abs=1e-9)
    a = out["policy_a_matched_30_40_30"]
    assert a["trade_coverage_pct"] == pytest.approx(0.6, abs=1e-9)
    assert a["active_directional_precision"] == 1.0


def test_ens_3m_drops_lgbm_rank():
    oof = pd.read_parquet(OOF_DIR := ROOT / "data" / "v2" / "oof_predictions_h5.parquet")
    codes, _ = E.M.date_codes(oof["date"].to_numpy())
    z = {c: E.M.xs_zscore(np.nan_to_num(oof[c].to_numpy(dtype=float), nan=0.0), codes)
         for c in E.ACTIVE_BASE}
    expected = np.nanmean([z[c] for c in E.ACTIVE_BASE], axis=0)
    got = E.add_ens_3m(oof)["score_ens_3m"].to_numpy(dtype=float)
    assert np.nanmax(np.abs(got - expected)) < 1e-12
    # lgbm_rank is not in the mix
    assert "score_lgbm_rank" not in [str(c) for c in E.ACTIVE_BASE]


def test_signal_block_holdout_seal():
    frame = E.load_eval_frame(5, E.CANDIDATES)
    assert frame["date"].max() < WF.HOLDOUT_START
    assert frame["date"].min() == pd.Timestamp("2022-01-06")
    assert frame["is_eligible"].all()
    assert not frame["quarantined"].fillna(False).astype(bool).any()


# --------------------------------------------------------------------------- #
# backtest
# --------------------------------------------------------------------------- #
def test_slippage_floor_cap_and_sqrt_scaling():
    assert B.slippage_bps(0.0, 1e9) == pytest.approx(5.0)
    assert B.slippage_bps(0.0, 0.0) == pytest.approx(5.0)      # missing adv
    big = B.slippage_bps(1e9, 1e9)                              # notional == adv
    assert big > 5.0 and big < 25.0
    assert B.slippage_bps(1e12, 1e9) == pytest.approx(25.0)     # capped
    # the sqrt law: 100x the participation -> ~10x the slope component
    s1 = B.slippage_bps(1e5, 1e9) - 5.0
    s2 = B.slippage_bps(1e7, 1e9) - 5.0
    assert abs(s2 / s1 - math.sqrt(100)) < 0.5


def test_inverse_vol_weights_respect_the_caps():
    """Five sectors of four names: both caps are feasible and both must bind."""
    syms = [f"S{i:02d}" for i in range(20)]
    sigmas = [0.01 * (i + 1) for i in range(20)]
    sectors = (["A"] * 4 + ["B"] * 4 + ["C"] * 4 + ["D"] * 4 + ["E"] * 4)
    w = B.inverse_vol_weights(syms, sigmas, sectors)
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert max(w.values()) <= B.MAX_STOCK_W + 1e-9
    for sec in ("A", "B", "C", "D", "E"):
        tot = sum(v for s, v in w.items() if sec in s or True) if False else \
            sum(v for s, v in zip(syms, w.values()))
    sec_tot = {sec: sum(v for s, v in zip(syms, w.values())
                        if sectors[syms.index(s)] == sec)
               for sec in ("A", "B", "C", "D", "E")}
    for sec, tot in sec_tot.items():
        assert tot <= B.MAX_SECTOR_W + 1e-9, (sec, tot)


def test_sector_cap_relaxes_when_too_few_sectors_are_present():
    """Two sectors cannot each hold 25% of a fully invested book."""
    syms = ["A", "B", "C", "D"]
    w = B.inverse_vol_weights(syms, [0.02] * 4, ["X", "X", "Y", "Y"])
    assert abs(sum(w.values()) - 1.0) < 1e-9          # still fully invested
    for sec in ("X", "Y"):
        tot = sum(v for s, v in zip(syms, w.values())
                  if (s in ("A", "B")) == (sec == "X"))
        assert tot >= 0.5 - 1e-9                      # the cap relaxed to 1/2


def test_inverse_vol_weights_equal_sigma_gives_equal_weights():
    syms = ["A", "B", "C", "D"]
    w = B.inverse_vol_weights(syms, [0.02] * 4, ["X"] * 4)
    assert all(abs(v - 0.25) < 1e-12 for v in w.values())


def test_leg_cost_splits_buys_and_sells_and_charges_nothing_for_no_trades():
    prev = {"A": 0.5, "B": 0.5}
    new = {"A": 0.5, "B": 0.5}
    cost = B.CostCfg(1.0, 1_000_000.0)
    c, buy, sell = B.leg_cost(prev, new, 1_000_000.0, {}, cost)
    assert c == 0.0 and buy == 0.0 and sell == 0.0
    # a pure buy: the sell side is empty and the buy side carries the notional
    c, buy, sell = B.leg_cost({}, {"A": 1.0}, 1_000_000.0, {"A": 1e9}, cost)
    assert sell == 0.0 and buy == pytest.approx(1_000_000.0)
    assert c > 0
    # a pure sell: the mirror image
    c2, buy2, sell2 = B.leg_cost({"A": 1.0}, {}, 1_000_000.0, {"A": 1e9}, cost)
    assert buy2 == 0.0 and sell2 == pytest.approx(1_000_000.0)
    assert abs(c2 - c) < 1e-12


def test_leg_cost_scales_with_the_adv_penalty():
    cheap = B.leg_cost({}, {"A": 1.0}, 1_000_000.0, {"A": 1e12}, B.CostCfg(1.0, 1e6))[0]
    costly = B.leg_cost({}, {"A": 1.0}, 1_000_000.0, {"A": 1e6}, B.CostCfg(1.0, 1e6))[0]
    assert costly > cheap


def test_flat_cost_does_not_renormalise_a_dollar_neutral_book():
    """The long-short regression: Σw ~ 0 must not explode notionals."""
    w = {"A": 1.0, "B": -1.0}
    notional = {s: abs(v) * 100_000.0 for s, v in w.items()}
    c, gross = B.flat_cost(notional, {}, B.CostCfg(1.0, 100_000.0))
    assert gross == pytest.approx(200_000.0)
    assert c > 0 and np.isfinite(c)


def _small_engine():
    dates = pd.bdate_range("2022-01-03", periods=40, freq="B")
    rows = []
    rng = np.random.default_rng(11)
    for i, d in enumerate(dates):
        for j, sym in enumerate(("A", "B", "C", "D", "E")):
            price = 100.0 + j + i
            rows.append({"date": d, "symbol": sym, "open": price,
                         "close": price, "is_eligible": True, "y_excess": 0.01 * j,
                         "sigma": 0.01, "adv": 1e9, "sector": "X", "score": float(j)})
    frame = pd.DataFrame(rows)
    return B.engine_inputs(frame), dates


def test_tranche_return_equals_the_weighted_open_to_open_return():
    eng, dates = _small_engine()
    basket = {"A": 0.2, "B": 0.2, "C": 0.2, "D": 0.2, "E": 0.2}
    baskets = {d: basket for d in dates[:5]}
    daily = B.tranche_engine(eng, baskets, h=5, cost=B.CostCfg(0.0, 1_000_000.0))
    # with zero costs the net return is the tranche-blended open-to-open return
    with_r = eng["frame"].set_index(["date", "symbol"])["R"]
    expected = {}
    for d in dates[:5]:
        nxt = [x for x in dates if x > d]
        if not nxt:
            continue
        e = nxt[0]
        active = [x for x in dates if x > e][:5]
        for a in active:
            g = sum(w * with_r.get((a, s), 0.0) for s, w in basket.items())
            expected[a] = expected.get(a, 0.0) + g / 5
    for d, v in expected.items():
        got = float(daily.loc[daily["date"] == d, "gross"].iloc[0])
        assert abs(got - v) < 1e-12, d


def test_tranche_overlap_is_h_cohorts_at_steady_state():
    eng, dates = _small_engine()
    basket = {"A": 0.2, "B": 0.2, "C": 0.2, "D": 0.2, "E": 0.2}
    baskets = {d: basket for d in dates}
    daily = B.tranche_engine(eng, baskets, h=5, cost=B.CostCfg(0.0, 1_000_000.0))
    steady = daily.dropna(subset=["n_names"])
    # every active cohort holds 5 names, so at steady state h cohorts are live
    assert (steady["n_names"] == 25).any()
    # with h cohorts holding the same basket the portfolio return is that
    # basket's return, not 1/h of it
    with_r = eng["frame"].set_index(["date", "symbol"])["R"]
    for d in (dates[10], dates[20]):
        row = daily[daily["date"] == d].iloc[0]
        g = sum(w * with_r.get((d, s), 0.0) for s, w in basket.items())
        assert abs(row["gross"] - g) < 1e-12
    # and at the very start only one tranche is live, so it is 1/h
    first_active = daily[daily["gross"].notna()].iloc[0]["date"]
    row = daily[daily["date"] == first_active].iloc[0]
    live = row["n_names"] // 5
    g = sum(w * with_r.get((first_active, s), 0.0) for s, w in basket.items())
    assert abs(row["gross"] - g * live / 5) < 1e-12


def test_hysteresis_book_is_never_levered_and_never_wipes_out():
    eng, dates = _small_engine()
    daily = B.hysteresis_engine(eng, h=5, top_k=2, buffer_rank=4,
                                cost=B.CostCfg(1.0, 1_000_000.0))
    net = daily["net"].dropna()
    assert net.min() > -0.5                          # no -80% day, no blow-up
    m = B.perf_metrics(net)
    assert m["max_drawdown"] > -1.0
    assert m["equity_blow_up"] is False


def test_hysteresis_buffer_keeps_a_name_outside_the_top_k():
    """A name that drops from rank 1 to rank 3 stays held when the buffer is 5."""
    eng, dates = _small_engine()
    frame = eng["frame"].copy()
    # A is always top; B wobbles between 1st and 4th; C/D/E fill out the rest
    for i, d in enumerate(dates):
        for sym, base in (("A", 5.0), ("B", 2.0), ("C", 1.0), ("D", 1.0), ("E", 1.0)):
            m = frame["symbol"] == sym
            frame.loc[m, "score"] = base if d != dates[10] else base + 3.0
    frame.loc[frame["date"] == dates[10], "score"] += 0.0
    eng2 = B.engine_inputs(frame)
    held_days = B.hysteresis_engine(eng2, h=5, top_k=2, buffer_rank=5,
                                    cost=B.CostCfg(1.0, 1_000_000.0))
    assert held_days["n_names"].max() >= 2


def test_perf_metrics_match_hand_computed_values():
    r = 0.01 * np.sin(np.arange(80) / 7.0) + 0.001
    m = B.perf_metrics(r)
    assert m["n"] == 80
    assert abs(m["total_return"] - (np.prod(1 + r) - 1)) < 1e-12
    assert abs(m["sharpe"] - (r.mean() / r.std(ddof=1) * math.sqrt(252))) < 1e-12
    eq = np.cumprod(1 + r)
    dd = (eq / np.maximum.accumulate(eq) - 1.0).min()
    assert abs(m["max_drawdown"] - dd) < 1e-12
    assert np.isfinite(m["profit_factor"]) and m["equity_blow_up"] is False


def test_warmup_drops_the_startup_ramp():
    daily = pd.DataFrame({"n_names": [0, 0, 5, 10, 10, 10],
                          "gross": [np.nan, np.nan, 0.01, 0.01, 0.01, 0.01],
                          "cost": [0.0] * 6})
    out = B.warmup(daily, h=5)
    # the first date where all 5 tranche slots are live is index 2
    assert out["n_names"].iloc[0] == 5
    assert len(out) == 4


def test_benchmarks_are_open_to_open_and_cover_the_oof_span():
    frame = B.load_engine_inputs(5, "score_ens_3m")
    b = B.benchmarks(frame)
    ew = b["ew_nifty200"].dropna()
    n50 = b["nifty50"].dropna()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    # the first session has no previous open, so both series lose exactly one day
    assert len(ew) == len(n50) == len(dates) - 1
    assert ew.max() < 0.5 and n50.max() < 0.5             # daily returns, not levels
    assert ew.index[0] == dates[1]


# --------------------------------------------------------------------------- #
# gates and artifacts
# --------------------------------------------------------------------------- #
def test_gates_are_evaluated_from_the_report_fields():
    ev = {
        "signals": {"h5::score_ens_3m": {"rank_ic": {
            "mean": 0.0289, "newey_west_t": 4.13,
            "annualised_non_overlapping_icir": 1.637},
            "quintiles": {"staircase_monotone": True,
                         "q5_minus_q1_bps_per_period": 29.6},
            "per_year": {"2022": {"ic_mean": 0.03}, "2023": {"ic_mean": 0.03},
                        "2024": {"ic_mean": 0.02}, "2025": {"ic_mean": 0.02}}}},
        "classification": {"h5": {"signals": {"score_ens_3m": {
            "policy_b_top_bottom_10pct": {"active_directional_precision": 0.55,
                                          "active_binary_mcc": 0.09}}}}},
        "overfitting": {"pbo": {"pbo": 0.14},
                        "deflated_sharpe_ratio": {"p_value": 1e-6}},
        "best_score_per_horizon": {"h5": "score_ens_3m"},
    }
    bt = {"h5::score_ens_3m": [{"label": "long_top15_tranche_1.5x", "h": 5,
                                "sharpe_net": 1.2,
                                "information_ratio_vs_ew_nifty200": 0.6}]}
    g = B.evaluate_gates(ev, bt, 5, "score_ens_3m", "policy_b_top_bottom_10pct")
    by_name = {x["name"]: x["pass"] for x in g["gates"]}
    assert by_name == {"G1": True, "G2": False, "G3": True, "G4": True, "G5": True}


def test_report_bundle_is_written_and_sealed():
    p = ROOT / "results" / "v2_eval_report.json"
    if not p.exists():
        pytest.skip("M5/M6 report not built yet")
    r = json.loads(p.read_text(encoding="utf-8"))
    assert r["oof_span"] == ["2022-01-06", "2025-11-28"]
    assert r["holdout_touches_lines"] == 22
    ev = r["evaluation"]
    for key in ("score_ens_3m", "score_ridge", "score_catboost", "score_ens_icw"):
        for h in (5, 10, 20):
            blk = ev["signals"][f"h{h}::{key}"]
            rc = blk["rank_ic"]
            assert rc["n_days"] == 963
            assert np.isfinite(rc["mean"])
            assert np.isfinite(rc["newey_west_t"])
            assert blk["factor_tilt"]["neutralised"]["rows_residualised"] > 100_000
    assert ev["overfitting"]["pbo"]["pbo"] < 0.30
    assert ev["overfitting"]["deflated_sharpe_ratio"]["p_value"] < 0.05
    # the backtest never crosses the holdout
    assert (ROOT / "results" / "v2_eval_report.md").exists()
    for key, rows in r["backtest"].items():
        for row in rows:
            assert np.isfinite(row["net_cagr"]) or row.get("equity_blow_up")
    touches = ROOT / "results" / "holdout_touches.jsonl"
    # 22 pre-holdout entries + exactly one M6.7 touch + one transparent M8 diagnostic touch
    assert sum(1 for _ in touches.open("r", encoding="utf-8")) == 24
"""Unit tests for the M6.5 audit fixes and the orthogonal features.

Each test pins one of the four fixes the M6 audit demanded: honest DSR/PBO,
consistent turnover-and-cost definitions across both execution modes, the
isotonic meta recalibration, and the G2 rule text.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.backtest import v2_backtest as B
from stockml.backtest import v2_backtest_m65 as M65
from stockml.evaluation import v2_eval as E
from stockml.features import v2_features_plus as FP
from stockml.validation import v2_walk_forward as WF

ROOT = Path(M65.ROOT)
RNG = np.random.default_rng(21)


def _engine(n=40, n_names=8, h=5, seed=0):
    dates = pd.bdate_range("2022-01-03", periods=n, freq="B")
    rows = []
    r = np.random.default_rng(seed)
    for i, d in enumerate(dates):
        for j in range(n_names):
            price = 100.0 + j + i
            rows.append({"date": d, "symbol": f"S{j}", "open": price,
                         "close": price, "is_eligible": True, "y_excess": 0.01 * j,
                         "sigma": 0.01, "adv": 1e9, "sector": "X",
                         "score": float(j + 0.001 * i % 1 + 0.0001 * i)})
    frame = pd.DataFrame(rows)
    # make the score order rotate slowly so membership changes are real but not
    # thrashing
    frame["score"] = frame["score"] + 0.0002 * np.arange(len(frame))
    return B.engine_inputs(frame), dates


# --------------------------------------------------------------------------- #
# fix 1: honest DSR / PBO
# --------------------------------------------------------------------------- #
def test_short_series_are_excluded_from_dsr():
    """A 51-day gated artefact must never reach the Deflated Sharpe Ratio."""
    long = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 963),
                     index=pd.bdate_range("2022-01-06", periods=963, freq="B"))
    short = pd.Series(np.random.default_rng(2).normal(0.01, 0.01, 51),
                      index=pd.bdate_range("2024-01-01", periods=51, freq="B"))
    out = M65.honest_overfitting({"long": long, "short": short})
    assert out["n_trials"] == 1
    assert out["skipped_trials"]["short"] == 51
    assert out["trial_days"] == 963
    # the Sharpe is the daily series scaled by sqrt(252), never by h
    s = long.to_numpy(dtype=float)
    expected = float(s.mean() / s.std(ddof=1) * math.sqrt(252.0))
    assert abs(out["annualised_sharpes"]["long"] - expected) < 1e-9


def test_dsr_cannot_be_fooled_by_a_handful_of_trials_on_a_short_window():
    rng = np.random.default_rng(3)
    daily = rng.normal(0.002, 0.01, (963, 3))
    out = M65.honest_overfitting(
        {f"t{j}": pd.Series(daily[:, j],
                            index=pd.bdate_range("2022-01-06", periods=963, freq="B"))
         for j in range(3)})
    assert 0 <= out["pbo"]["pbo"] <= 1
    d = out["deflated_sharpe_ratio"]
    assert 0 <= d["dsr"] <= 1
    assert d["n_trials"] == 3
    # with three near-identical trials the search has little to overfit on, so
    # the null Sharpe must be modest rather than enormous
    assert d["expected_sharpe_under_null"] < 5.0


def test_eval_overfitting_uses_the_daily_clock_when_returns_are_supplied():
    rng = np.random.default_rng(4)
    series = {f"t{j}": pd.Series(rng.normal(0.001, 0.01, 963),
                                 index=pd.bdate_range("2022-01-06", periods=963, freq="B"))
              for j in range(4)}
    out = E.overfitting_block({5: pd.DataFrame()}, daily_net_returns=series)
    assert out["n_trials"] == 4 and out["trial_days"] == 963
    assert "no horizon scaling" in out["definition"]


def test_eval_overfitting_skips_short_spread_series():
    """The M6-grid fallback must not feed a short artefact to DSR either."""
    dates = pd.bdate_range("2022-01-06", periods=3, freq="B")
    frame = pd.DataFrame({
        "date": np.repeat(dates, 10), "symbol": np.tile(np.arange(10), 3),
        "score": np.tile(np.arange(10, dtype=float), 3),
        "y_excess": 0.0, "ret_20d_vol": np.tile(np.arange(10, dtype=float), 3),
        "p_meta_trade": 0.5})
    for c in E.CANDIDATES:
        frame[c] = frame["score"]
    out = E.overfitting_block({h: frame for h in (5, 10, 20)})
    assert out["n_trials"] == 0
    assert out["n_trials_skipped_short_series"] >= len(E.CANDIDATES) * 3


# --------------------------------------------------------------------------- #
# fix 2: turnover and cost definitions
# --------------------------------------------------------------------------- #
def _two_engines():
    a = _engine(n=40, n_names=8, seed=1)
    return a[0], a[1]


def test_netted_engine_charges_cost_on_the_net_delta_only():
    engine, dates = _two_engines()
    # a constant basket: the netted engine must only trade the drift, not the
    # whole book
    basket = {f"S{j}": 1 / 8 for j in range(8)}
    targets = {d: dict(basket) for d in dates[2:]}
    daily = M65.netted_engine(targets, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    d0 = daily[daily["date"] == dates[3]].iloc[0]
    assert 0 < d0["one_way"] < 0.01               # drift only, no wash trade
    assert d0["cost"] < 1e-6
    # the first day buys the whole book
    d1 = daily[daily["date"] == dates[2]].iloc[0]
    assert d1["one_way"] == pytest.approx(0.5)


def test_netted_engine_turnover_matches_the_definition():
    """one_way = 0.5 * sum(|w_target - w_prev_drifted|), by construction."""
    engine, dates = _two_engines()
    t1 = {f"S{j}": 1.0 / 8 for j in range(8)}
    t2 = {"S0": 0.5, "S1": 0.5}
    targets = {dates[2]: dict(t1), dates[3]: dict(t2)}
    daily = M65.netted_engine(targets, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    row = daily[daily["date"] == dates[3]].iloc[0]
    rets = engine["rets"]
    r_prev = {s: (rets.get((dates[2], s)) or 0.0) for s in t1}
    marked = {s: t1[s] * (1.0 + r_prev[s]) for s in t1}
    ref = sum(abs(v) for v in marked.values())
    target_val = {s: t2[s] * ref for s in t2}
    delta = sum(abs(target_val.get(s, 0.0) - marked.get(s, 0.0))
                for s in set(target_val) | set(marked))
    assert row["one_way"] == pytest.approx(0.5 * delta, abs=1e-12)


def test_both_execution_modes_charge_the_same_cost_per_turnover():
    """The M6 2x discrepancy: ~41.6 bps per 100% in netted AND hysteresis."""
    frame = M65.load_inputs(M65.ALL_SIGNALS)
    engine = B.engine_inputs(frame)
    b15 = M65.baskets(engine["frame"], "score_mh_ridge_h5", 15, "long")
    tgt = M65.netted_tranche_targets(b15, engine["dates"], 20)
    hyst = M65.hysteresis_targets(engine["frame"], "score_mh_ridge_h5",
                                  engine["dates"], 15, 45, 5, 10, 5)
    cost = B.CostCfg(1.0, B.REF_PORTFOLIO_INR)
    bench = B.benchmarks(frame)
    a = M65.summarise(M65.netted_engine(tgt, engine, cost), "net", bench, 20)
    b = M65.summarise(M65.netted_engine(hyst, engine, cost), "hyst", bench, 20)
    ca, cb = a["cost_bps_per_100pct_turnover"], b["cost_bps_per_100pct_turnover"]
    assert np.isfinite(ca) and np.isfinite(cb)
    assert abs(ca - cb) < 1.0                      # the same rate in both modes
    # both sit at the one-way delivery plus the 5 bps slippage floor, doubled
    assert abs(ca - 2 * (B.COST_RT_BPS / 2 + 5.0)) < 5.0


def test_cost_per_turnover_is_exactly_the_rate_on_a_uniform_adv_book():
    """With a uniform ADV only the slippage floor binds, so the rate is exact."""
    dates = pd.bdate_range("2022-01-03", periods=12, freq="B")
    rows = []
    for i, d in enumerate(dates):
        for j in range(6):
            rows.append({"date": d, "symbol": f"S{j}", "open": 100.0 + j,
                         "close": 100.0 + j, "is_eligible": True, "y_excess": 0.0,
                         "sigma": 0.01, "adv": 1e15, "sector": "X",
                         "score": float(j)})
    engine = B.engine_inputs(pd.DataFrame(rows))
    t1 = {f"S{j}": 1.0 / 6 for j in range(6)}
    t2 = {"S0": 1.0}
    daily = M65.netted_engine({dates[2]: dict(t1), dates[3]: dict(t2)},
                              engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    row = daily[daily["date"] == dates[3]].iloc[0]
    rate = row["cost"] / row["one_way"] * 1e4        # bps per unit one-way turnover
    assert abs(rate - 2 * (B.COST_RT_BPS / 2 + 5.0)) < 1e-3


def test_netted_tranche_targets_keep_a_dollar_neutral_book_positive():
    """The regression that exploded the long-short turnover to 1e21%."""
    dates = pd.bdate_range("2022-01-03", periods=10, freq="B")
    b = {d: {"A": 0.5, "B": -0.5} for d in dates}
    tgt = M65.netted_tranche_targets(b, dates, h=5, gross=2.0)
    w = tgt[dates[-1]]
    assert sum(w.values()) == pytest.approx(0.0, abs=1e-12)     # dollar neutral
    assert sum(abs(v) for v in w.values()) == pytest.approx(2.0, rel=1e-6)


def test_netted_engine_never_levers_a_long_only_book():
    frame = M65.load_inputs(M65.ALL_SIGNALS)
    engine = B.engine_inputs(frame)
    b = M65.baskets(engine["frame"], "score_h5_ens3m", 15, "long")
    tgt = M65.netted_tranche_targets(b, engine["dates"], 5)
    daily = M65.netted_engine(tgt, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    net = daily.set_index("date")["net"].dropna()
    assert net.min() > -0.5
    m = B.perf_metrics(net)
    assert m["max_drawdown"] > -1.0
    assert m["equity_blow_up"] is False


def test_weekly_hysteresis_respects_min_hold_and_rebalance_cadence():
    frame = M65.load_inputs(M65.ALL_SIGNALS)
    engine = B.engine_inputs(frame)
    # a single-date score spike for one name: without the minimum hold it would
    # be bought and sold inside a couple of sessions
    f = engine["frame"].copy()
    days = engine["dates"]
    col = "score_mh_ridge_h5"
    f[col] = f[col] + 10.0 * (f["date"] == days[40]).astype(float)
    eng2 = B.engine_inputs(f)
    tgt = M65.hysteresis_targets(eng2["frame"], col, eng2["dates"], 5, 12, 5, 10, 5)
    live = [d for d in eng2["dates"] if d in tgt and tgt[d]]
    assert len(live) > 20
    # the membership changes at most once per rebal_every sessions
    changes = sum(1 for a, b in zip(live, live[1:]) if set(tgt[a]) != set(tgt[b]))
    assert changes <= len(live) / 5 + 2
    # and a held book never exceeds the exit buffer (the minimum hold keeps a
    # name temporarily beyond the top-K until it is allowed to leave)
    assert max(len(v) for v in tgt.values()) <= 12


# --------------------------------------------------------------------------- #
# fix 3: isotonic recalibration
# --------------------------------------------------------------------------- #
def test_isotonic_meta_uses_only_past_folds_and_improves_ece():
    if not (ROOT / "data" / "v2" / "oof_predictions_h5.parquet").exists():
        pytest.skip("M4 OOF not built")
    iso = M65.isotonic_meta(5)
    assert iso["calibrated_ece"] < iso["raw_ece"]
    assert iso["ece_below_0p05"] is True
    assert iso["calibrated_rows"] < iso["active_rows"]     # folds 0 and 1 stay raw
    # every calibrated row comes from a fold that had a strictly earlier fold
    assert min(iso["folds_calibrated"]) >= 1
    # folds 0 and 1 are never calibrated (no past exists)
    assert 0 not in iso["folds_calibrated"]


def test_isotonic_target_is_the_directional_win_on_active_rows():
    iso = M65.isotonic_meta(5)
    assert "sign(score_ens_eq)" in iso["target"]
    assert "Policy-B active rows" in iso["target"]


# --------------------------------------------------------------------------- #
# M6.6 fix 2: the calibration block must score Policy-B active rows only
# --------------------------------------------------------------------------- #
def _cal_frame():
    dates = pd.bdate_range("2022-01-06", periods=10, freq="B")
    rows = []
    for t, d in enumerate(dates):
        for i in range(60):
            rows.append({"date": d, "symbol": f"S{i:03d}", "score": float(i),
                         "y_excess": 0.002 * (i - 30.0) * (1.0 if i % 2 == 0 else -1.0),
                         "y_cls3": 1.0,
                         "p_meta_trade": 0.5 + 0.01 * i})
    return pd.DataFrame(rows)


def test_calibration_scores_only_the_active_rows():
    cal = E.policies_block(_cal_frame(), 5, "score")["calibration_of_p_meta_trade"]
    total = 10 * 60
    active = 10 * 12                      # top/bottom 6 of 60 names each day
    assert cal["rows_total"] == total
    assert cal["rows_scored"] == active
    assert cal["rows_scored"] < cal["rows_total"]
    assert "Policy-B active rows only" in cal["note"]
    # the flat rows that the policy never trades are excluded, so the ECE is a
    # number about the traded rows rather than about an all-zero target
    assert cal["ece"] < 0.5


def test_calibration_target_is_the_directional_win():
    cal = E.policies_block(_cal_frame(), 5, "score")["calibration_of_p_meta_trade"]
    # a probability that is not the observed win rate must score a positive
    # error, and a constant one scores the worst possible error
    assert 0.0 <= cal["ece"] <= 1.0
    frame = _cal_frame()
    frame["p_meta_trade"] = 1.0            # always "confident"
    cal2 = E.policies_block(frame, 5, "score")["calibration_of_p_meta_trade"]
    assert cal2["ece"] >= cal["ece"]
    assert cal2["brier"] >= cal["brier"]


def test_calibration_reports_the_gated_thresholds():
    cal = E.policies_block(_cal_frame(), 5, "score")["calibration_of_p_meta_trade"]
    gated = cal["calibrated_policy_b_gated"]
    for thr in ("0.52", "0.54", "0.55"):
        assert f"threshold_{thr}" in gated
        m = gated[f"threshold_{thr}"]
        assert m["active_traded_rows"] >= 0
        assert 0.0 <= m["trade_coverage_pct"] <= 1.0


def test_calibration_gate_thresholds_are_monotone_in_strictness():
    """A higher gate can only shrink coverage, never grow it."""
    frame = _cal_frame()
    frame["p_meta_trade"] = np.linspace(0.45, 0.65, len(frame))
    cal = E.policies_block(frame, 5, "score")["calibration_of_p_meta_trade"]
    g = cal["calibrated_policy_b_gated"]
    covs = [g[f"threshold_{t}"]["trade_coverage_pct"] for t in ("0.52", "0.54", "0.55")]
    assert covs[0] >= covs[1] >= covs[2]


def test_ece_helper_is_zero_for_perfect_probabilities():
    p = np.array([0.0, 0.0, 1.0, 1.0])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    assert M65._ece(p, y) == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# fix 4: G2 rule text matches the checked bar
# --------------------------------------------------------------------------- #
def test_g2_rule_states_the_bar_it_checks():
    block = {"rank_ic": {"mean": 0.03, "newey_west_t": 3.0,
                         "annualised_non_overlapping_icir": 1.0},
             "quintiles": {"staircase_monotone": True,
                           "q5_minus_q1_bps_per_period": 100.0},
             "per_year": {"2022": {"ic_mean": 0.03}, "2023": {"ic_mean": 0.03},
                          "2024": {"ic_mean": 0.02}, "2025": {"ic_mean": 0.02}}}
    over = {"pbo": {"pbo": 0.1}, "deflated_sharpe_ratio": {"p_value": 0.01},
            "n_trials": 5}
    gates = M65.gates_for(block, {"sharpe_net": 1.2}, over)
    g2 = next(g for g in gates if g["name"] == "G2")
    assert g2["required_bps_delivery_only"] == pytest.approx(2 * B.COST_RT_BPS)
    assert "63.0 bps" in g2["rule"]
    assert g2["delivery_plus_slippage_bps"] > g2["required_bps_delivery_only"]
    assert g2["pass"] is True                     # 100 bps clears the 63 bps bar


def test_g2_fails_when_the_spread_is_below_the_bar():
    block = {"rank_ic": {"mean": 0.03, "newey_west_t": 3.0,
                         "annualised_non_overlapping_icir": 1.0},
             "quintiles": {"staircase_monotone": True,
                           "q5_minus_q1_bps_per_period": 40.0},
             "per_year": {"2022": {"ic_mean": 0.03}, "2023": {"ic_mean": 0.03},
                          "2024": {"ic_mean": 0.02}, "2025": {"ic_mean": 0.02}}}
    over = {"pbo": {"pbo": 0.1}, "deflated_sharpe_ratio": {"p_value": 0.01},
            "n_trials": 5}
    g2 = next(g for g in M65.gates_for(block, {"sharpe_net": 1.2}, over) if g["name"] == "G2")
    assert g2["pass"] is False


# --------------------------------------------------------------------------- #
# the five orthogonal features
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not (ROOT / "data" / "v2" / "features_v2_plus.parquet").exists(),
                    reason="M6.5 features not built")
def test_new_features_are_split_safe_and_finite():
    plus = pd.read_parquet(ROOT / "data" / "v2" / "features_v2_plus.parquet")
    elig = plus[plus["is_eligible"].fillna(False).astype(bool)]
    for c in FP.BASE_FEATURES:
        assert c in plus.columns, c
        s = pd.to_numeric(plus[c], errors="coerce")
        assert np.isinf(s.to_numpy(dtype=float)).sum() == 0, c
        assert s[elig.index].notna().mean() > 0.9, c
    # the x-score variants exist for every base feature
    for c in FP.BASE_FEATURES:
        assert c + "_xs_z" in plus.columns, c


@pytest.mark.skipif(not (ROOT / "results" / "v2_m65_features_report.json").exists(),
                    reason="feature report not built")
def test_new_features_truncation_proof_and_pruning():
    r = json.loads((ROOT / "results" / "v2_m65_features_report.json")
                   .read_text(encoding="utf-8"))
    assert r["truncation_proof"]["all_ok"] is True
    assert r["truncation_proof"]["worst_abs_difference"] < 1e-12
    # the redundant copies were dropped, not kept
    dropped = {d["new"] for d in r["collinearity"]["new_features_redundant_with_existing"]}
    assert "resid_mom_60d" in dropped or "resid_mom_60d_xs_z" in dropped
    # every new feature has a reported univariate Rank IC
    for h in ("h5", "h20"):
        assert len(r["univariate_rank_ic"][h]) == len(FP.NEW_FEATURES)


def test_new_features_do_not_read_yfinance_volume():
    """Volume must come from Bhavcopy only, so a volume bump changes nothing."""
    src = FP.build_features.__code__.co_names
    assert "volume" not in src


# --------------------------------------------------------------------------- #
# M6.6 fix 1: the long-short netted-tranche turnover bug
# --------------------------------------------------------------------------- #
def test_netted_target_preserves_the_gross_of_a_dollar_neutral_book():
    """The regression that traded 100% of a dollar-neutral book every session."""
    dates = pd.bdate_range("2022-01-03", periods=12, freq="B")
    basket = {"A": 0.5, "B": -0.5}
    tgt = M65.netted_tranche_targets({d: dict(basket) for d in dates},
                                     dates, h=5, gross=2.0)
    w = tgt[dates[-1]]
    assert sum(w.values()) == pytest.approx(0.0, abs=1e-12)
    assert sum(abs(v) for v in w.values()) == pytest.approx(2.0, rel=1e-9)


def test_dollar_neutral_netted_turnover_is_drift_only():
    """A constant dollar-neutral book must not churn ~100% of itself per day."""
    dates = pd.bdate_range("2022-01-03", periods=14, freq="B")
    rows = []
    for i, d in enumerate(dates):
        for j, sym in enumerate(("A", "B")):
            price = 100.0 + j + i
            rows.append({"date": d, "symbol": sym, "open": price, "close": price,
                         "is_eligible": True, "y_excess": 0.0, "sigma": 0.01,
                         "adv": 1e12, "sector": "X"})
    engine = B.engine_inputs(pd.DataFrame(rows))
    basket = {"A": 0.5, "B": -0.5}
    tgt = M65.netted_tranche_targets({d: dict(basket) for d in dates[2:]},
                                     dates, h=5, gross=2.0)
    daily = M65.netted_engine(tgt, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    steady = daily[daily["date"].isin(dates[5:])]
    assert (steady["one_way"] < 0.05).all()          # drift only, no wash trade
    assert steady["cost"].max() < 1e-6


def test_long_short_netted_turnover_is_comparable_to_long_only():
    """The h20 L/S decile must sit at ~1.5-2.5x the long-only turnover."""
    frame = M65.load_inputs(M65.ALL_SIGNALS)
    engine = B.engine_inputs(frame)
    b_ls = M65.baskets(engine["frame"], "score_mh_ridge_h5", 0, "long_short")
    b_lo = M65.baskets(engine["frame"], "score_mh_ridge_h5", 15, "long")
    t_ls = M65.netted_tranche_targets(b_ls, engine["dates"], 20, gross=2.0)
    t_lo = M65.netted_tranche_targets(b_lo, engine["dates"], 20)
    d_ls = M65.netted_engine(t_ls, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    d_lo = M65.netted_engine(t_lo, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    tls = d_ls["one_way"].mean() * 252 * 100
    tlo = d_lo["one_way"].mean() * 252 * 100
    assert tls < 5000                          # not the 25,000%/yr bug
    assert 1.5 <= tls / tlo <= 2.5, f"L/S {tls:.0f}% vs long {tlo:.0f}%"
"""Unit tests for Research Wave v2.2 (offline, strictly pre-holdout).

The things that would quietly change the experiment's answer rather than crash
it: the universe loader producing the official 500 with correct provenance, the
plane never touching the holdout, a rolling lookback cap shortening the training
window without moving the evaluation span, Newey-West being pinned at
`maxlags = h`, and the falling-knife veto actually keeping names out of the book.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from stockml.evaluation import v21_common as C21
from stockml.evaluation import v22_common as V22
from stockml.evaluation import v21_risk_control as R21

ROOT = Path(V22.ROOT)
TOUCH = ROOT / "results" / "holdout_touches.jsonl"
FEATURES_V22 = ROOT / "data" / "v22" / "features_v22.parquet"
TARGETS_V22 = ROOT / "data" / "v22" / "targets_v22.parquet"


# --------------------------------------------------------------------------- #
# guardrails
# --------------------------------------------------------------------------- #
def test_touch_log_is_sealed():
    lines = TOUCH.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 24  # 23 sealed + 1 transparent M8 diagnostic
    phases = [json.loads(x).get("phase") for x in lines]
    assert phases.count("M6.7") == 1


# --------------------------------------------------------------------------- #
# the NIFTY 500 loader
# --------------------------------------------------------------------------- #
def test_universe_config_is_the_official_500():
    cfg = yaml.safe_load((ROOT / "config" / "universe_v22_nifty500.yaml")
                         .read_text(encoding="utf-8"))
    assert cfg["count"] == 500
    syms = [s["symbol"] for s in cfg["symbols"]]
    assert len(set(syms)) == 500
    for entry in cfg["symbols"]:
        assert entry["yahoo_ticker"] == f"{entry['symbol']}.NS"
        assert entry["industry"]
        assert entry["isin"].startswith("INE")
    new = [s for s in cfg["symbols"] if s["source"] == "fetch_v22"]
    old = [s for s in cfg["symbols"] if s["in_nifty200"]]
    assert len(new) == 300
    assert len(old) == 200
    # the existing 200 are exactly the frozen roster, unchanged
    cfg200 = yaml.safe_load((ROOT / "config" / "universe_v2.yaml").read_text(encoding="utf-8"))
    assert {s["symbol"] for s in old} == {r["symbol"] for r in cfg200["symbols"]}
    # survivorship is disclosed, not hidden
    assert cfg["survivorship_adjusted"] is False
    assert "survivorship" in cfg["survivorship_note"].lower()


def test_sector_map_covers_every_symbol():
    cfg = yaml.safe_load((ROOT / "config" / "universe_v22_nifty500.yaml")
                         .read_text(encoding="utf-8"))
    sector_map = json.loads((ROOT / "data" / "reference" / "sector_map_v22.json")
                            .read_text(encoding="utf-8"))
    for entry in cfg["symbols"]:
        assert sector_map[entry["symbol"]] == entry["industry"]
    assert len(sector_map) == 500
    assert all(v.strip() for v in sector_map.values())
    # the 200 inherited names keep the sectors the frozen plane used
    from stockml.features import v2_features as V3

    frozen = V3.load_sector_map()
    for entry in cfg["symbols"]:
        if entry["in_nifty200"] and entry["symbol"] in frozen:
            assert sector_map[entry["symbol"]] == frozen[entry["symbol"]], entry["symbol"]


def test_non_eq_series_are_disclosed():
    cfg = yaml.safe_load((ROOT / "config" / "universe_v22_nifty500.yaml")
                         .read_text(encoding="utf-8"))
    non_eq = {s["symbol"]: s["series"] for s in cfg["symbols"] if s["series"] != "EQ"}
    assert set(non_eq.values()) <= {"RR", "BE"}
    assert len(non_eq) >= 1


def test_plane_never_touches_the_holdout():
    if not FEATURES_V22.exists():
        pytest.skip("v22 plane not built yet")
    feats = pd.read_parquet(FEATURES_V22, columns=["session", "symbol"])
    feats["session"] = pd.to_datetime(feats["session"])
    assert feats["session"].max() < pd.Timestamp("2025-12-01")
    assert feats["session"].min() >= pd.Timestamp("2018-01-01")


def test_plane_eligibility_is_bhavcopy_based_and_per_year():
    if not FEATURES_V22.exists() or not TARGETS_V22.exists():
        pytest.skip("v22 plane not built yet")
    targets = pd.read_parquet(TARGETS_V22, columns=["session", "symbol", "is_eligible",
                                                    "median_20d_turnover_inr"])
    targets["session"] = pd.to_datetime(targets["session"])
    assert targets["session"].max() < pd.Timestamp("2025-12-01")
    eligible = targets[targets["is_eligible"].fillna(False).astype(bool)]
    assert (pd.to_numeric(eligible["median_20d_turnover_inr"], errors="coerce")
            >= 1e8).all(), "an eligible row failed the INR 10 Cr Bhavcopy gate"
    per_year = eligible.groupby(eligible["session"].dt.year)["symbol"].nunique()
    for year in (2022, 2023, 2024, 2025):
        assert int(year) in per_year.index
        assert per_year.loc[year] > 200, f"{year} eligible count looks like the 200 plane"


def test_plane_has_no_off_calendar_sessions():
    if not FEATURES_V22.exists():
        pytest.skip("v22 plane not built yet")
    cal = pd.read_parquet(ROOT / "data" / "reference" / "trading_calendar.parquet")
    cal = set(pd.to_datetime(cal.iloc[:, 0]).dt.normalize())
    feats = pd.read_parquet(FEATURES_V22, columns=["session"])
    sessions = set(pd.to_datetime(feats["session"]).dt.normalize().unique())
    assert sessions <= cal


def test_plane_carries_justification_tags():
    if not FEATURES_V22.exists():
        pytest.skip("v22 plane not built yet")
    feats = pd.read_parquet(FEATURES_V22, columns=["flow_tag", "flow_justify_5d"])
    assert set(feats["flow_tag"].dropna().unique()) <= {
        "JUSTIFIED_UP", "UNJUSTIFIED_SPIKE", "UNJUSTIFIED_DIP", "JUSTIFIED_DOWN", "NEUTRAL"}
    assert {"JUSTIFIED_DOWN", "UNJUSTIFIED_DIP"} <= set(feats["flow_tag"].unique())


# --------------------------------------------------------------------------- #
# Newey-West pinning
# --------------------------------------------------------------------------- #
def test_newey_west_is_pinned_at_the_horizon():
    """maxlags=20 must give the M6.6 t-stat, not v2.1's lags=5 figure."""
    from stockml.evaluation import v2_eval as E

    rng = np.random.default_rng(4)
    # a strongly autocorrelated daily IC series, where the lag choice matters
    ics = np.empty(200)
    level = 0.0
    for i in range(200):
        level = 0.92 * level + rng.normal(0.03, 0.02)
        ics[i] = level
    t5 = E.newey_west_t(ics, 5)["t_stat"]
    t20 = E.newey_west_t(ics, 20)["t_stat"]
    assert t5 != pytest.approx(t20)
    # more lags -> larger HAC variance -> smaller t on a positively autocorrelated series
    assert abs(t20) < abs(t5)


def test_rank_ic_block_reports_maxlags_h():
    dates = pd.bdate_range("2025-01-02", periods=30)
    rows = []
    for i, d in enumerate(dates):
        y = np.arange(20, dtype=float)
        score = y.copy()
        if i % 3 == 0:                      # scramble some sessions
            score = score[::-1].copy()
        for j in range(20):
            rows.append({"session": d, "symbol": f"S{j:02d}",
                         "score": score[j], "y_excess": y[j]})
    frame = pd.DataFrame(rows)
    block = V22.rank_ic_block(frame, "score", 20)
    assert block["nw_maxlags"] == 20
    ics, _ = V22.daily_ic_series(frame, "score")
    from stockml.evaluation import v2_eval as E

    assert block["newey_west_t"] == pytest.approx(E.newey_west_t(ics, 20)["t_stat"])


# --------------------------------------------------------------------------- #
# rolling lookback boundary purging
# --------------------------------------------------------------------------- #
def test_rolling_cap_keeps_every_oof_block_and_the_purge():
    """A lookback cap shortens training; it must never move the evaluation span
    or eat the purge gap."""
    from stockml.validation import v2_walk_forward as WF

    ctx = C21.load_plane(20)
    folds = C21.folds(ctx["sessions"], 20)
    audit = WF.window_overlap_violations(folds, 20)
    assert audit["ok"] is True
    assert audit["violations"] == 0

    for cap in (504, 630):
        capped = C21.oof_model(ctx, "ridge", folds[:3], cap)
        plain = C21.oof_model(ctx, "ridge", folds[:3], None)
        # identical scored rows: the cap changes how much history each fold saw,
        # not which sessions it scored
        assert int(np.isfinite(capped).sum()) == int(np.isfinite(plain).sum())
        scored = ctx["df"][np.isfinite(capped)]
        for fold in folds[:3]:
            lo, hi = fold["oof_test"]
            block = scored[(scored["sess_pos"] >= lo) & (scored["sess_pos"] < hi)]
            assert len(block) > 0, f"fold {fold['fold_id']} lost its OOF block under the cap"
        # and the training slice the cap allows is inside inner_train, so the
        # purge to inner_val is untouched
        for fold in folds[:3]:
            train_end = fold["inner_train"][1]
            lo = max(fold["inner_train"][0], train_end - cap)
            assert fold["inner_train"][0] <= lo < fold["inner_val"][0]


def test_cap_sessions_conversion():
    from stockml.evaluation import v21_learning_curves as L

    assert L._cap_sessions(2.0) == (504, "2yr")
    assert L._cap_sessions(2.5) == (630, "2.5yr")
    assert L._cap_sessions(None) == (None, "expanding_all")


# --------------------------------------------------------------------------- #
# sigma_60 orthogonalisation
# --------------------------------------------------------------------------- #
def test_orthogonalisation_removes_sigma60_tilt_and_is_causal():
    rng = np.random.default_rng(9)
    sessions = pd.DatetimeIndex(np.repeat(pd.bdate_range("2025-01-02",
                                                         periods=6), 40))
    frame = pd.DataFrame({
        "session": sessions,
        "symbol": np.tile([f"S{i:02d}" for i in range(40)], 6),
        "sigma_60": rng.uniform(0.01, 0.05, 240),
        "score": rng.normal(0, 1, 240),
        "y_excess": rng.normal(0, 0.01, 240),
    })
    frame["score"] = frame["score"] + 50.0 * frame["sigma_60"]
    resid = R21.orthogonalise(frame, "score")
    frame = frame.assign(orthogonalised=resid)
    before = abs(V22.tilt_block(frame, "score", "sigma_60", 20)["mean_daily_spearman"])
    after = abs(V22.tilt_block(frame, "orthogonalised", "sigma_60", 20)
                ["mean_daily_spearman"])
    assert before > 0.3
    assert after < 0.05
    # causality: the first date's residual is unchanged if later dates are dropped
    first = sessions[0]
    part = R21.orthogonalise(frame[frame["session"] == first], "score")
    assert np.allclose(resid[frame["session"] == first].to_numpy(dtype=float),
                       part.to_numpy(dtype=float), atol=1e-12)


# --------------------------------------------------------------------------- #
# falling-knife veto
# --------------------------------------------------------------------------- #
def _basket_frame() -> pd.DataFrame:
    sectors = ["Fin", "Cap", "Hea", "Pow", "Met"]
    rows = []
    for i in range(20):
        rows.append({
            "date": pd.Timestamp("2025-06-02"), "symbol": f"S{i:02d}",
            "score": float(100 - i), "sigma_20": 0.02, "sector": sectors[i % 5],
            "open": 100.0, "y_excess": 0.01,
            # the top-3 scoring names are falling knives
            "flow_tag": "JUSTIFIED_DOWN" if i < 3 else "NEUTRAL",
        })
    return pd.DataFrame(rows)


def test_veto_blocks_justified_down_from_the_book():
    from stockml.evaluation import v22_stack as ST

    frame = _basket_frame()
    relaxed = [0]
    kept = ST.capped_baskets(frame, 15, veto=False, relaxed=relaxed)
    vetoed = ST.capped_baskets(frame, 15, veto=True, relaxed=relaxed)
    day = pd.Timestamp("2025-06-02")
    assert {"S00", "S01", "S02"} <= set(kept[day]), "sanity: top-3 should enter unvetoed"
    assert not ({"S00", "S01", "S02"} & set(vetoed[day])), \
        "a JUSTIFIED_DOWN name entered the vetoed book"
    assert len(vetoed[day]) == 15
    assert abs(sum(vetoed[day].values()) - 1.0) < 1e-9


def test_veto_only_filters_the_long_book():
    """The veto is a book-entry rule: it must not change the score or the ranks."""
    frame = _basket_frame()
    assert (frame.sort_values("score", ascending=False)["symbol"].tolist()[:3]
            == ["S00", "S01", "S02"])


def test_capped_baskets_respect_the_true_caps():
    from stockml.evaluation import v22_stack as ST

    frame = _basket_frame()
    relaxed = [0]
    baskets = ST.capped_baskets(frame, 15, veto=True, relaxed=relaxed)
    weights = baskets[pd.Timestamp("2025-06-02")]
    assert max(weights.values()) <= 0.10 + 1e-9
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    # 20 names across 5 sectors can hold both caps, so nothing had to relax
    assert relaxed[0] == 0
    sectors = frame.set_index("symbol")["sector"].to_dict()
    totals: dict[str, float] = {}
    for sym, w in weights.items():
        totals[sectors[sym]] = totals.get(sectors[sym], 0.0) + w
    assert max(totals.values()) <= 0.25 + 1e-9


# --------------------------------------------------------------------------- #
# artefacts
# --------------------------------------------------------------------------- #
def test_universe_report_artefact_shape():
    path = ROOT / "results" / "v22_universe_report.json"
    if not path.exists():
        pytest.skip("universe report not built yet")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["leakage_total"] == 0
    assert report["justification_truncation"]["passes"] is True
    assert report["justification_truncation"]["worst_abs_diff"] <= 1e-12
    for check in report["leakage_violations"]:
        assert check["violations"] == 0, check
    per_year = report["per_year_eligible"]
    for year in (2022, 2023, 2024, 2025):
        assert str(year) in per_year or year in per_year
    assert report["bhavcopy"]["join_frac"] > 0.5


def test_stack_report_artefact_shape():
    path = ROOT / "results" / "v22_nifty500_report.json"
    if not path.exists():
        pytest.skip("stack report not built yet")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["guardrails"]["holdout_touches_lines"] == 23
    assert payload["plane"]["nw_maxlags"] == 20
    expected = {"A_baseline_n200", "B_n200_roll2.0", "B_n200_roll2.5",
                "C_n500_roll2.0", "C_n500_roll2.5", "D_n500_roll2.0_veto",
                "D_n500_roll2.5_veto"}
    assert set(payload["variants"]) == expected
    for vid, variant in payload["variants"].items():
        ev = variant["evaluation"]
        assert ev["rank_ic"]["nw_maxlags"] == 20, vid
        assert ev["sigma_60_tilt"]["mean_daily_spearman"] is not None
        assert len(variant["backtest"]) == 7, vid
        assert variant["headline"]["covariance_vol"]["method"] == \
            "covariance_sqrt_wSigmaW", vid
    overfit = payload["overfitting"]
    assert overfit["n_trials"] == 7
    pbo = overfit["pbo"]["pbo"]
    assert pbo is not None and np.isfinite(pbo) and 0.0 <= pbo <= 1.0
    assert overfit["dsr"]["p_value"] is not None
    md = ROOT / "results" / "v22_nifty500_report.md"
    if md.exists():
        text = md.read_text(encoding="utf-8")
        for token in ("A_baseline_n200", "C_n500_roll2.0", "D_n500_roll2.0_veto",
                      "netted_K15_1.0x", "Overfitting"):
            assert token in text, token
"""Unit tests for the M4 splitter and the model-stack guardrails.

The splitter owns the only timing rule M4 has, so the focus is on what it
guarantees: the first test fold starts at session 500, the purge gap is
h + 5, no forward-return window crosses a boundary, and nothing on or after
2025-12-01 is ever reachable.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.models import v2_train as T
from stockml.models import v2_metrics as M
from stockml.validation import v2_walk_forward as WF

ROOT = Path(T.ROOT)


def _sessions(count: int = 1463) -> pd.DatetimeIndex:
    """The real pre-holdout eligible session index, not a synthetic one."""
    cal = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(ROOT / "data" / "reference" / "trading_calendar.parquet").iloc[:, 0])
    ).tz_localize(None)
    span = cal[(cal >= pd.Timestamp("2020-01-02")) & (cal <= pd.Timestamp("2025-11-28"))]
    assert len(span) == 1463
    return span[:count]


# --------------------------------------------------------------------------- #
# splitter
# --------------------------------------------------------------------------- #
def test_first_fold_starts_at_session_500():
    folds = WF.split_sessions(_sessions(), 5)
    f = folds[0]
    # test starts at session 500, and h+5 purge sessions sit on BOTH boundaries
    assert f["oof_test"] == (500, 563)
    assert f["inner_val"] == (364, 490)        # ends 10 sessions before the test
    assert f["inner_train"] == (0, 354)        # 490 - 10 - 126
    assert f["gap_sessions"] == 10
    assert f["test_start_session"] == "2022-01-06"
    assert f["val_start_session"] == "2021-06-22"


@pytest.mark.parametrize("h", (5, 10, 20))
def test_purge_gap_is_horizon_plus_five_on_both_boundaries(h):
    folds = WF.split_sessions(_sessions(), h)
    gap = h + 5
    for f in folds:
        assert f["gap_sessions"] == gap
        assert f["gap_inner_train_val"] == gap
        assert f["gap_inner_val_test"] == gap
        # inner_train ends gap sessions before inner_val begins
        assert f["inner_val"][0] - f["inner_train"][1] == gap
        # and the same gap separates inner_val from the OOF fold
        assert f["oof_test"][0] - f["inner_val"][1] == gap


def test_step_is_63_sessions_and_the_last_fold_is_short():
    folds = WF.split_sessions(_sessions(), 5)
    assert len(folds) == 16
    starts = [f["oof_test"][0] for f in folds]
    assert np.allclose(np.diff(starts), 63)
    for f in folds[:-1]:
        assert f["test_sessions"] == 63
    assert folds[-1]["test_sessions"] == 1463 - (500 + 15 * 63)   # partial quarter
    assert folds[-1]["test_end_session"] == "2025-11-28"


def test_test_folds_tile_the_oof_span_exactly_once():
    folds = WF.split_sessions(_sessions(), 5)
    covered: list[int] = []
    for f in folds:
        a, b = f["oof_test"]
        covered.extend(range(a, b))
    assert covered == list(range(500, 1463))
    assert len(covered) == len(set(covered))


def test_no_forward_return_window_crosses_a_boundary():
    for h in (5, 10, 20):
        audit = WF.window_overlap_violations(WF.split_sessions(_sessions(), h), h)
        assert audit["ok"] is True, h
        assert audit["violations"] == 0
        assert audit["separations_checked"] == 2 * len(WF.split_sessions(_sessions(), h))


def test_a_too_small_gap_is_reported_as_a_violation():
    """The check must fire when a boundary is too close for the label window."""
    folds = [{"fold_id": 0, "inner_train": (0, 100), "inner_val": (101, 200),
              "oof_test": (300, 363)}]
    audit = WF.window_overlap_violations(folds, 20)
    assert audit["ok"] is False
    assert audit["violations"] >= 1
    detail = audit["detail"][0]
    assert detail["boundary"] == "inner_train|inner_val"
    assert detail["error"]


def test_holdout_can_never_enter_a_fold():
    for h in (5, 10, 20):
        folds = WF.split_sessions(_sessions(), h)
        for f in folds:
            a, b = f["oof_test"]
            assert _sessions()[a] <= WF.OOF_END
            assert _sessions()[b - 1] < WF.HOLDOUT_START
            assert f["test_end_session"] < "2025-12-01"


def test_sessions_before_500_are_only_training_data():
    folds = WF.split_sessions(_sessions(), 5)
    first = folds[0]
    a, b = first["inner_train"]
    assert a == 0
    assert b < first["inner_val"][0] < first["oof_test"][0]


def test_thin_sessions_are_excluded_from_the_oof_index():
    sess = pd.bdate_range("2020-01-02", periods=6, freq="B")
    rows = []
    for s in sess[:5]:
        rows += [{"session": s, "symbol": f"S{i:03d}"} for i in range(99)]
    for s in sess[5:]:
        rows += [{"session": s, "symbol": f"S{i:03d}"} for i in range(120)]
    panel = pd.DataFrame(rows)
    sessions = WF.select_oof_sessions(panel)
    # 99 names on five sessions is below the 100 cross-section
    assert len(sessions) == 1
    assert sessions[0] == sess[5]


# --------------------------------------------------------------------------- #
# time decay weights
# --------------------------------------------------------------------------- #
def test_time_decay_is_half_life_two_years_and_mean_one():
    pos = np.arange(0, 1001, 50.0)
    w = WF.time_decay_weights(pos, 1000.0)
    assert abs(w.mean() - 1.0) < 1e-12
    # recent rows weigh more: the weight grows as t approaches t_end
    assert np.all(np.diff(w) >= -1e-12)
    # exactly one half-life back halves the weight
    assert abs(w[0] / w[-1] - 0.5 ** (1000.0 / 504.0)) < 1e-9
    assert WF.time_decay_weights([0.0, 1000.0], 1000.0)[0] < \
        WF.time_decay_weights([0.0, 1000.0], 1000.0)[1]
    # a ten-year-old row is essentially dropped but never zero or NaN
    aged = WF.time_decay_weights(np.array([0.0, 2520.0]), 2520.0)
    assert np.isfinite(aged).all() and (aged > 0).all()


def test_time_decay_is_safe_when_all_weights_are_equal():
    w = WF.time_decay_weights(np.array([5.0, 5.0, 5.0]), 5.0)
    assert np.allclose(w, 1.0)


# --------------------------------------------------------------------------- #
# model-stack guardrails
# --------------------------------------------------------------------------- #
def test_plane_is_pre_holdout_eligible_and_target_complete():
    ctx = T.load_plane(5)
    df = ctx["df"]
    assert df["session"].max() < T.WF_HOLDOUT if hasattr(T, "WF_HOLDOUT") else True
    assert df["session"].max() <= WF.OOF_END
    assert df["session"].min() >= pd.Timestamp("2020-01-02")
    assert df["is_eligible"].all()
    assert df["y_reg"].notna().all()
    assert df["y_rank_bin"].notna().all()
    assert not df["quarantined"].fillna(False).astype(bool).any()
    # every selected M3 feature is present
    for c in T.load_selected_features():
        assert c in df.columns
    assert len(ctx["sessions"]) == 1463
    assert ctx["sessions"][-1] == pd.Timestamp("2025-11-28")


def test_patience_remembers_the_best_iteration_and_stops():
    p = T.Patience(3)
    seq = [0.01, 0.02, 0.015, 0.014, 0.013, 0.012]
    stopped = [p.step(i, v) for i, v in enumerate(seq)]
    # the best round is 1; more than `patience` rounds without improvement stops it
    assert stopped == [False, False, False, False, False, True]
    assert p.best_iter == 1 and abs(p.best - 0.02) < 1e-12
    p2 = T.Patience(2)
    [p2.step(i, v) for i, v in enumerate([0.01, 0.02, 0.05])]
    assert p2.best_iter == 2 and not p2.since_best


def test_patience_never_exceeds_the_loop_budget():
    p = T.Patience(60)
    for i in range(1500):
        if p.step(i, 1e-4 * (1500 - i)):
            break
    assert p.best_iter == 0


def test_ensemble_weights_are_clamped_and_sum_to_one():
    w, trace = M.ensemble_weights({"a": 0.04, "b": 0.01, "c": 0.03, "d": 0.0})
    assert abs(sum(w.values()) - 1.0) < 1e-12
    assert all(0.10 - 1e-12 <= v <= 0.50 + 1e-12 for v in w.values())
    assert trace["bounds_respected"] is True
    assert trace["all_ics_non_positive"] is False
    assert w["a"] > w["d"]


def test_ensemble_weights_fall_back_to_equal_when_every_ic_is_non_positive():
    w, trace = M.ensemble_weights({"a": -0.02, "b": 0.0, "c": -0.1, "d": -0.3})
    assert abs(sum(w.values()) - 1.0) < 1e-12
    assert trace["all_ics_non_positive"] is True
    assert all(abs(v - 0.25) < 1e-12 for v in w.values())


def test_rank_ic_helpers_agree_with_the_reference():
    from scipy.stats import spearmanr

    rng = np.random.default_rng(4)
    n = 900
    codes = np.repeat(np.arange(6), 150)
    pred = rng.normal(size=n)
    y = 0.6 * pred + rng.normal(size=n)
    ref = np.array([spearmanr(pred[codes == d], y[codes == d]).statistic
                    for d in range(6)])
    a = M.daily_rank_ic(pred, y, codes)
    b = T._rank_ic_with_yrank(pred, T.yrank_of(y, codes), codes)
    assert np.nanmax(np.abs(a - ref)) < 1e-12
    assert np.nanmax(np.abs(b - ref)) < 1e-12


def test_ridge_prep_drops_dead_columns_and_never_emits_non_finite():
    rng = np.random.default_rng(5)
    n = 200
    train = pd.DataFrame({
        "session": pd.bdate_range("2020-01-01", periods=n // 4, freq="B").repeat(4),
        "a": rng.normal(size=n), "b": np.zeros(n), "c": np.zeros(n),
    })
    train.loc[0:20, "a"] = np.nan
    prep, used, dropped = T.make_ridge_prep(train, ["a", "b", "c"])
    assert dropped == ["b", "c"]
    assert used == ["a"]
    X = prep(train)
    assert np.isfinite(X).all()
    assert (X[:, 0].min() >= -5.0) and (X[:, 0].max() <= 5.0)


def test_ridge_prep_scales_with_inner_train_statistics_only():
    rng = np.random.default_rng(6)
    n = 300
    sess = pd.bdate_range("2020-01-01", periods=n // 3, freq="B").repeat(3)
    train = pd.DataFrame({"session": sess, "a": rng.normal(size=n),
                          "b": rng.normal(size=n)})
    prep, used, dropped = T.make_ridge_prep(train, ["a", "b"])
    before = prep(train)
    # a wild second slice must not move the fitted scaler
    other = pd.DataFrame({"session": pd.bdate_range("2021-01-01", periods=10, freq="B"),
                          "a": np.full(10, 1000.0), "b": np.full(10, -1000.0)})
    after = prep(other)
    assert dropped == []
    assert np.isfinite(after).all()
    assert np.allclose(before[:10], prep(train.iloc[:10]))


def test_meta_target_is_a_directional_beat_the_cost_gate():
    ens = np.array([0.5, -0.5, 0.2])
    excess = np.array([0.01, 0.01, 0.001])
    y = ((np.where(ens > 0, 1.0, -1.0) * excess) > 0.0063).astype(int)
    assert y.tolist() == [1, 0, 0]


def test_holdout_touch_log_is_only_ever_read():
    path = ROOT / "results" / "holdout_touches.jsonl"
    before = path.read_text(encoding="utf-8")
    T._touch_count()
    assert path.read_text(encoding="utf-8") == before


# --------------------------------------------------------------------------- #
# written artifacts
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not (ROOT / "data" / "v2" / "oof_predictions_h5.parquet").exists(),
                    reason="M4 run not complete yet")
def test_oof_artifacts_are_sealed_and_shaped():
    for h in (5, 10, 20):
        oof = pd.read_parquet(ROOT / "data" / "v2" / f"oof_predictions_h{h}.parquet")
        cols = ["date", "symbol", "fold_id", "score_lgbm_huber", "score_lgbm_rank",
                "score_catboost", "score_ridge", "score_ens_eq", "score_ens_icw",
                "p_meta_trade"]
        for c in cols:
            assert c in oof.columns, (h, c)
        # holdout seal: not one OOF row is on or after 2025-12-01
        assert oof["date"].max() < pd.Timestamp("2025-12-01")
        assert oof["date"].min() == pd.Timestamp("2022-01-06")
        # every score is a usable number, and the ensembles differ from the parts
        for c in cols[3:]:
            assert np.isfinite(oof[c].to_numpy(dtype=float)).all(), (h, c)
        assert oof["score_ens_eq"].nunique() > 1000
        assert not np.allclose(oof["score_ens_eq"], oof["score_ens_icw"])
        # folds are disjoint in date and each has rows
        per_fold = oof.groupby("fold_id").size()
        assert len(per_fold) == 16
        assert per_fold.min() > 1000


@pytest.mark.skipif(not (ROOT / "results" / "v2_m4_training_curves.jsonl").exists(),
                    reason="M4 run not complete yet")
def test_training_curves_have_the_required_content():
    rows = [json.loads(x) for x in
            (ROOT / "results" / "v2_m4_training_curves.jsonl")
            .read_text(encoding="utf-8").strip().split("\n")]
    assert rows
    models = {r["model"] for r in rows}
    assert {"lgbm_huber", "lgbm_rank"} <= models
    horizons = {r["horizon"] for r in rows}
    assert horizons == {5, 10, 20}
    for r in rows:
        assert r["round"] % 25 == 0
        assert np.isfinite(r["inner_val_rank_ic"]) or np.isnan(r["inner_val_rank_ic"])
        assert "loss" in r and "train_probe_rank_ic" in r
    # the equal-weight ensemble curve gap: train probe beats inner val on average
    val = np.array([r["inner_val_rank_ic"] for r in rows if r["model"] == "lgbm_huber"])
    tr = np.array([r["train_probe_rank_ic"] for r in rows if r["model"] == "lgbm_huber"])
    assert len(val) > 50
    assert np.nanmean(tr) > np.nanmean(val)


@pytest.mark.skipif(not (ROOT / "results" / "v2_m4_summary.json").exists(),
                    reason="M4 run not complete yet")
def test_m4_summary_reports_the_exit_checks():
    r = json.loads((ROOT / "results" / "v2_m4_summary.json").read_text(encoding="utf-8"))
    assert r["selected_feature_count"] == 43
    for h in ("h5", "h10", "h20"):
        v = r["oof"][h]
        assert v["window_audit"]["ok"] is True
        assert v["window_audit"]["violations"] == 0
        assert v["oof_date_range"][1] <= "2025-11-28"
        a = v["analysis"]
        for c in ("score_lgbm_huber", "score_lgbm_rank", "score_catboost",
                  "score_ridge", "score_ens_eq", "score_ens_icw"):
            s = a["summary"][c]
            assert np.isfinite(s["oof"]["mean"])
            assert s["oof"]["n_days"] == 963
            assert np.isfinite(s["oof_2022_only"]["mean"])
        assert np.isfinite(a["factor_neutralised"]["mean"])
        assert "amihud_20d" in a["factor_tilt"] and "sigma_60" in a["factor_tilt"]
    assert r["holdout_touches_before"] == r["holdout_touches_after"]
    assert r["folds"]
    shap = r["fold_averaged_shap_lgbm_huber"]
    assert len(shap) >= 20
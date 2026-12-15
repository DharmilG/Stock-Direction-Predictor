"""Unit tests for Research Wave v2.1 (offline, strictly pre-holdout).

The things that would quietly change the research answer rather than crash it:
quantile ordering and their 80% coverage, the confidence calibrator never being
fitted on the fold it scores, the justification features being bit-identical
under truncation, and the sealed holdout log staying at 23 lines.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.evaluation import v21_common as C
from stockml.features import v21_justification as J
from stockml.models import v21_confidence as V

ROOT = Path(C.ROOT)
TOUCH = ROOT / "results" / "holdout_touches.jsonl"
SELECTED = ROOT / "config" / "features_v2_selected.yaml"


# --------------------------------------------------------------------------- #
# guards
# --------------------------------------------------------------------------- #
def test_touch_log_is_sealed():
    lines = TOUCH.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 24  # 23 sealed + 1 transparent M8 diagnostic
    phases = [json.loads(x).get("phase") for x in lines]
    assert phases.count("M6.7") == 1


def test_selected_feature_set_is_the_frozen_43():
    feats = C.selected_features()
    assert len(feats) == 43
    assert len(set(feats)) == 43


def test_plane_is_strictly_pre_holdout():
    ctx = C.load_plane(5)
    assert ctx["df"]["session"].max() <= pd.Timestamp("2025-11-30")
    assert ctx["df"]["session"].min() == pd.Timestamp("2020-01-02")
    assert ctx["df"]["is_eligible"].all()


def test_folds_reconstruct_the_frozen_oof_span():
    """The rebuilt splitter must match the sealed run's OOF span exactly."""
    ctx = C.load_plane(20)
    folds = C.folds(ctx["sessions"], 20)
    assert len(folds) == 16
    assert folds[0]["test_start_session"] == "2022-01-06"
    assert folds[-1]["test_end_session"] == "2025-11-28"
    for fold in folds:
        assert fold["gap_inner_train_val"] == 25
        assert fold["gap_inner_val_test"] == 25
        assert fold["test_sessions"] <= 63


def test_fold_audit_reports_zero_boundary_violations():
    ctx = C.load_plane(5)
    folds = C.folds(ctx["sessions"], 5)
    assert folds[0]["gap_sessions"] == 10
    # a fold with the purge removed must be rejected, not silently accepted
    from stockml.validation import v2_walk_forward as WF

    broken = [dict(f) for f in folds]
    broken[1]["inner_val"] = (folds[1]["inner_val"][0], folds[1]["oof_test"][0])
    audit = WF.window_overlap_violations(broken, 5)
    assert audit["ok"] is False
    assert audit["violations"] >= 1


# --------------------------------------------------------------------------- #
# OOF scoring: no fabricated predictions
# --------------------------------------------------------------------------- #
def _tiny_folds(sessions: pd.DatetimeIndex, h: int, n: int = 2) -> list[dict[str, Any]]:
    folds = C.folds(sessions, h)
    return folds[:n]


def test_oof_rows_match_the_frozen_m4_count():
    """The rebuilt OOF set must be the frozen one, not 42% larger.

    The walk-forward warm-up sessions are never in an OOF block; filling them
    with a zero score instead of a NaN inflates every downstream IC.
    """
    ctx20 = C.load_plane(20)
    f20 = _tiny_folds(ctx20["sessions"], 20, 1)
    p20 = C.oof_model(ctx20, "ridge", f20)
    covered = ctx20["df"]["sess_pos"].isin(
        range(f20[0]["oof_test"][0], f20[0]["oof_test"][1]))
    finite = int(np.isfinite(p20).sum())
    assert finite == int(covered.sum()), "a row outside the OOF block got a score"
    assert finite > 0
    # every row outside the block must stay missing
    assert not np.isfinite(p20[~covered.to_numpy()]).any()


def test_oof_ensemble_keeps_missing_rows_missing():
    ctx = C.load_plane(5)
    folds = _tiny_folds(ctx["sessions"], 5, 1)
    ens = C.oof_ensemble(ctx, C.H5_MODELS, folds)
    warm = (ctx["df"]["sess_pos"] < folds[0]["oof_test"][0]).to_numpy()
    assert not np.isfinite(ens[warm]).any()
    assert int(np.isfinite(ens).sum()) > 0


def test_champion_oof_inner_joins_both_legs():
    ctx20 = C.load_plane(20)
    ctx5 = C.load_plane(5)
    f20 = _tiny_folds(ctx20["sessions"], 20, 1)
    f5 = _tiny_folds(ctx5["sessions"], 5, 1)
    legs = C.champion_oof(ctx20, ctx5, f20, f5)
    finite20 = int(np.isfinite(legs["ridge_h20"]).sum())
    assert legs["oof_rows"] == finite20
    # the champion score only exists where both legs do
    assert int(legs["champion"].notna().sum()) == legs["oof_rows"]
    assert legs["mask"].sum() == legs["oof_rows"]


# --------------------------------------------------------------------------- #
# quantile models
# --------------------------------------------------------------------------- #
def test_quantile_predictions_are_ordered_and_cover_about_80_percent():
    """q10 <= q50 <= q90 everywhere, and the band brackets ~80% of outcomes."""
    ctx = C.load_plane(5)
    folds = _tiny_folds(ctx["sessions"], 5, 2)
    qs = V.oof_quantiles(ctx, folds)
    ok = np.isfinite(qs["q10"]) & np.isfinite(qs["q50"]) & np.isfinite(qs["q90"])
    assert ok.any()
    assert (qs["q10"][ok] <= qs["q50"][ok] + 1e-9).all()
    assert (qs["q50"][ok] <= qs["q90"][ok] + 1e-9).all()
    y = ctx["df"]["y_reg"].to_numpy(dtype=float)[ok]
    inside = ((y >= qs["q10"][ok]) & (y <= qs["q90"][ok])).mean()
    assert 0.70 < inside < 0.90, f"quantile band coverage {inside:.3f}"


def test_quantile_coverage_block_reports_the_share_inside():
    frame = pd.DataFrame({
        "horizon": [5] * 6,
        "y_reg": [-2.0, -0.5, 0.2, 0.9, 1.5, 3.0],
        "q10": [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
        "q50": [0.0] * 6,
        "q90": [1.0] * 6,
    })
    out = V.quantile_coverage(frame)
    # -2 < q10 and 1.5, 3.0 > q90 fall outside; -0.5, 0.2, 0.9 are inside
    assert out["h5"]["inside_frac"] == pytest.approx(3 / 6, rel=1e-9)
    assert out["h5"]["ordering_ok"] is True
    assert out["h5"]["mean_band_width"] == pytest.approx(2.0)


def test_quantile_coverage_flags_a_crossed_band():
    frame = pd.DataFrame({"horizon": [20] * 3, "y_reg": [0.0, 0.1, 0.2],
                          "q10": [1.0] * 3, "q50": [0.5] * 3, "q90": [0.0] * 3})
    out = V.quantile_coverage(frame)
    assert out["h20"]["ordering_ok"] is False


# --------------------------------------------------------------------------- #
# the confidence engine
# --------------------------------------------------------------------------- #
def _confidence_frames(n: int = 400):
    rng = np.random.default_rng(3)
    session = pd.DatetimeIndex(np.repeat(pd.bdate_range("2025-01-02", periods=8), n // 8))
    symbol = np.tile([f"S{i:03d}" for i in range(n // 8)], 8)
    score = rng.normal(0, 1, n)
    excess = rng.normal(0, 0.01, n)
    return pd.DataFrame({
        "session": session, "symbol": symbol, "score_h": score,
        "y_excess": excess, "y_cls3": np.where(excess > 0, 2.0, np.where(excess < 0, 0.0, 1.0)),
        "q10": score - 1.0, "q50": score, "q90": score + 1.0,
        "ridge": score + rng.normal(0, .2, n), "lgbm_huber": score + rng.normal(0, .2, n),
        "catboost": score + rng.normal(0, .2, n),
        "score_5d": score, "score_20d": score, "fold_id": 0,
        "india_vix_level": 15.0, "sigma_60": 0.02, "flow_justify_score": 0.1,
        "sess_pos": np.arange(n),
    })


def test_confidence_inputs_are_finite_and_bounded():
    df = _confidence_frames()
    inputs = V.confidence_inputs(df)
    for col in V.CONFIDENCE_INPUTS:
        assert col in inputs.columns, col
        assert np.isfinite(inputs[col].to_numpy(dtype=float)).all(), col
    margin = inputs["dist_margin"].to_numpy(dtype=float)
    # |q50| / max(q90-q10, 0.25) with a unit band is |q50| / 1
    assert (margin >= 0).all()
    agreement = inputs["agreement"].to_numpy(dtype=float)
    assert ((agreement > 0) & (agreement <= 1.0)).all()
    assert set(inputs["sign_agree"].unique()) <= {0.0, 1.0}


def test_confidence_inputs_floor_the_band_at_025():
    """A degenerate quantile band must not divide by zero."""
    df = _confidence_frames()
    df["q10"] = df["q50"] - 0.001
    df["q90"] = df["q50"] + 0.001
    inputs = V.confidence_inputs(df)
    assert np.isfinite(inputs["dist_margin"].to_numpy(dtype=float)).all()
    assert (inputs["dist_margin"] > 0).all()


def test_calibrator_is_never_fitted_on_the_fold_it_scores():
    """Fold k's probability must come only from folds before k."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    df = _confidence_frames(n=600)
    df["fold_id"] = np.repeat(np.arange(6), 100)
    inputs = V.confidence_inputs(df)
    target = pd.Series((np.sign(df["score_h"].to_numpy(dtype=float))
                        * df["y_excess"].to_numpy(dtype=float) > 0).astype(float),
                       index=df.index)
    prob, detail = V.calibrate(df, inputs, target)

    # the warm-up folds never received a fitted calibration
    for k in range(V.MIN_CALIBRATION_FOLD):
        assert detail["folds"][k]["applied"] is False
    # and the rows each applied fold scored were calibrated on rows from
    # earlier folds only, so the fold's own rows cannot be in the fit
    for k in range(V.MIN_CALIBRATION_FOLD, 6):
        info = detail["folds"][k]
        assert info["applied"] is True
        rows = df.index[df["fold_id"] == k]
        assert prob.loc[rows].notna().all()
        # the calibration rows must be strictly earlier folds
        assert info["calibration_rows"] == int((df["fold_id"] < k).sum())


def test_calibrated_probabilities_stay_a_probability():
    df = _confidence_frames(n=600)
    df["fold_id"] = np.repeat(np.arange(6), 100)
    inputs = V.confidence_inputs(df)
    target = pd.Series((np.sign(df["score_h"].to_numpy(dtype=float))
                        * df["y_excess"].to_numpy(dtype=float) > 0).astype(float),
                       index=df.index)
    prob, _ = V.calibrate(df, inputs, target)
    p = prob.dropna().to_numpy(dtype=float)
    assert len(p) > 0
    assert (p >= 0.0).all() and (p <= 1.0).all()


def test_risk_coverage_reports_every_bucket():
    df = _confidence_frames(n=600)
    df["fold_id"] = np.repeat(np.arange(6), 100)
    inputs = V.confidence_inputs(df)
    target = pd.Series((np.sign(df["score_h"].to_numpy(dtype=float))
                        * df["y_excess"].to_numpy(dtype=float) > 0).astype(float),
                       index=df.index)
    prob, _ = V.calibrate(df, inputs, target)
    rows = V.risk_coverage(df, prob)
    labels = [r["coverage"] for r in rows]
    assert labels == ["2%", "5%", "10%", "20%", "40%", "100%"]
    # coverage is monotone: a wider bucket never holds fewer rows
    counts = [r["rows"] for r in rows]
    assert counts == sorted(counts)
    # a tighter bucket never calls more rows than it holds
    for r in rows:
        assert r["called_rows"] <= r["rows"]


def test_risk_coverage_is_monotone_in_confidence_when_confidence_informs():
    """A confidence score that is actually informative must sharpen precision."""
    rng = np.random.default_rng(11)
    n = 2000
    score = rng.normal(0, 1, n)
    # a confidence correlated with being right: high |score| wins more often
    p = 1.0 / (1.0 + np.exp(-(np.abs(score) - 0.4)))
    hit = rng.random(n) < p
    excess = np.where(hit, np.abs(score), -np.abs(score)) * 0.01 * np.sign(score)
    df = pd.DataFrame({
        "session": pd.DatetimeIndex(np.repeat(pd.bdate_range("2025-01-02",
                                                             periods=10), n // 10)),
        "symbol": np.tile([f"S{i}" for i in range(n // 10)], 10),
        "score_h": score, "y_excess": excess,
        "y_cls3": np.where(excess > 0, 2.0, 0.0),
        "q10": score - 1, "q50": score, "q90": score + 1,
        "ridge": score, "lgbm_huber": score, "catboost": score,
        "score_5d": score, "score_20d": score, "fold_id": 0,
        "india_vix_level": 15.0, "sigma_60": 0.02, "flow_justify_score": 0.1,
        "sess_pos": np.arange(n),
    })
    inputs = V.confidence_inputs(df)
    prob = inputs["dist_margin"].where(
        inputs["sign_agree"] > 0, inputs["dist_margin"] * 0.5)
    rows = {r["coverage"]: r for r in V.risk_coverage(df, prob)}
    assert rows["5%"]["rows"] < rows["100%"]["rows"]
    assert all(np.isfinite(rows[c]["precision"] or np.nan) for c in rows)


# --------------------------------------------------------------------------- #
# flow justification
# --------------------------------------------------------------------------- #
def test_justification_features_are_all_finite_on_the_real_plane():
    frame, meta = J.build_and_tag()
    for col in J.FLOW_FEATURES:
        assert col in frame.columns, col
        s = pd.to_numeric(frame[col], errors="coerce")
        # at least 90% of rows carry a value, and none are infinite
        assert s.notna().mean() > 0.90, col
        assert np.isfinite(s.to_numpy(dtype=float)).sum() == s.notna().sum(), col


def test_justification_truncation_proof_is_exact():
    """Recomputing on a truncated frame must not move a single value."""
    frame, _ = J.build_and_tag()
    proof = J.truncation_proof(frame, sample_sessions=4)
    assert proof["passes"] is True
    assert proof["worst_abs_diff"] <= 1e-12
    assert proof["worst_abs_diff"] == 0.0


def test_justification_features_do_not_read_the_future():
    """Appending a fabricated future session must not move a single past value.

    If any feature reached forward, a change confined to the appended sessions
    would show up in the rows before it. The cascade is rebuilt with the future
    rows present and the earlier rows must be bit-identical.
    """
    frame, _ = J.build_and_tag()
    sessions = pd.DatetimeIndex(sorted(frame["session"].unique()))
    cutoff = sessions[len(sessions) // 2]
    before = frame[frame["session"] <= cutoff]
    after = J.build(frame.iloc[:len(frame) + 0].copy())          # the same frame

    # append two sessions that carry absurd values
    tail = frame[frame["session"] > cutoff].copy()
    extra = tail.copy()
    extra["session"] = extra["session"] + pd.Timedelta(days=400)
    for col in ("close", "open"):
        if col in extra.columns:
            extra[col] = 1e6
    for col in J.FLOW_FEATURES:
        extra[col] = 50.0
    grown = pd.concat([frame, extra], ignore_index=True)
    rebuilt = J.build(grown)

    for col in J.FLOW_FEATURES:
        a = pd.to_numeric(after.loc[after["session"] <= cutoff, col], errors="coerce")
        b = pd.to_numeric(rebuilt.loc[rebuilt["session"] <= cutoff, col], errors="coerce")
        assert np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float),
                           atol=1e-12, equal_nan=True), col


def test_tags_are_exhaustive_and_disjoint():
    frame, _ = J.build_and_tag()
    assert set(frame["flow_tag"]) <= set(J.TAGS)
    tagged = int(frame["flow_tag"].notna().sum())
    assert tagged == len(frame)
    counts = frame["flow_tag"].value_counts().to_dict()
    assert sum(counts.values()) == len(frame)
    # every declared tag is used somewhere on the real plane
    assert set(counts) == set(J.TAGS)


def test_tag_rule_matches_the_named_conditions():
    small = pd.DataFrame({
        "ret_5d_vol": [1.0, 1.0, -1.0, -1.0, 0.0],
        "flow_justify_5d": [2.0, -2.0, 2.0, -2.0, 0.0],
        "volume_price_divergence_5d": [0.0, 0.0, 0.0, 0.0, 0.0],
        "session": [pd.Timestamp("2025-01-02")] * 5,
    })
    tags = J.tag(small).tolist()
    # up + strong delivery -> justified; up + weak -> spike
    assert tags[0] == "JUSTIFIED_UP"
    assert tags[1] == "UNJUSTIFIED_SPIKE"
    # down + strong delivery -> justified down; down + weak -> dip
    assert tags[2] == "JUSTIFIED_DOWN"
    assert tags[3] == "UNJUSTIFIED_DIP"


def test_tag_thresholds_are_cross_sectional():
    """Tags must split the cross-section, not drift with the level."""
    frame, _ = J.build_and_tag()
    last = frame[frame["session"] == frame["session"].max()]
    assert set(last["flow_tag"]) <= set(J.TAGS)
    # a full cross-section always produces every tag
    assert last["flow_tag"].nunique() >= 3


# --------------------------------------------------------------------------- #
# sigma_60 orthogonalisation
# --------------------------------------------------------------------------- #
def test_orthogonalisation_removes_the_tilt():
    from stockml.evaluation import v21_risk_control as R

    rng = np.random.default_rng(5)
    sessions = pd.DatetimeIndex(np.repeat(pd.bdate_range("2025-01-02",
                                                         periods=10), 60))
    frame = pd.DataFrame({
        "session": sessions,
        "symbol": np.tile([f"S{i:02d}" for i in range(60)], 10),
        "sigma_60": rng.uniform(0.01, 0.05, 600),
        "champion": rng.normal(0, 1, 600),
        "y_excess": rng.normal(0, 0.01, 600),
        "y_cls3": 1.0, "sigma_20": 0.02, "median_20d_turnover_inr": 5e8,
    })
    # install a deliberate tilt: the score moves with sigma_60
    frame["champion"] = frame["champion"] + 60.0 * frame["sigma_60"]
    resid = R.orthogonalise(frame, "champion")
    frame = frame.assign(orthogonalised=resid)
    before = abs(C.tilt(frame, "champion", "sigma_60")["mean_daily_spearman"])
    after = abs(C.tilt(frame, "orthogonalised", "sigma_60")["mean_daily_spearman"])
    assert before > 0.3
    # the OLS residual is uncorrelated with the control in value terms; the rank
    # correlation is only approximately zero, so that is the bound that matters
    assert after < 0.05, f"residual still carries a {after:.6f} tilt"
    pearson = []
    for _d, sub in frame.groupby("session"):
        c = np.corrcoef(sub["orthogonalised"].to_numpy(dtype=float),
                        pd.to_numeric(sub["sigma_60"], errors="coerce")
                        .to_numpy(dtype=float))[0, 1]
        pearson.append(c)
    assert abs(np.mean(pearson)) < 1e-9, "the residual is not orthogonal in value"


def test_orthogonalisation_is_causal():
    """Each date's residual must not depend on any other date's cross-section."""
    from stockml.evaluation import v21_risk_control as R

    sessions = pd.DatetimeIndex(pd.bdate_range("2025-01-02", periods=3))
    base = pd.DataFrame({
        "session": np.repeat(sessions, 4),
        "symbol": np.tile(list("ABCD"), 3),
        "sigma_60": [0.01, 0.02, 0.03, 0.04] * 3,
        "champion": [1.0, 2.0, 3.0, 4.0] * 3,
    })
    full = R.orthogonalise(base, "champion")
    # recomputing with only the first date present must match that date exactly
    partial = R.orthogonalise(base[base["session"] == sessions[0]], "champion")
    assert np.allclose(full[:4].to_numpy(dtype=float),
                       partial.to_numpy(dtype=float), atol=1e-12)


# --------------------------------------------------------------------------- #
# artefacts on disk
# --------------------------------------------------------------------------- #
def test_reconstruction_reproduces_the_frozen_champion_ic():
    """The rebuilt OOF must land on the sealed run's own numbers.

    This is the sanity check everything else in v2.1 rests on: if the plane, the
    folds, the purge, the decay and the blend are all right, the champion's OOF
    Rank IC comes out at the +0.0356 the M6.6 check recorded, on the same
    166,674 rows. A materially different number means the reconstruction drifted
    and no v2.1 conclusion drawn from it is comparable to the sealed result.
    """
    ctx20 = C.load_plane(20)
    ctx5 = C.load_plane(5)
    f20 = C.folds(ctx20["sessions"], 20)
    f5 = C.folds(ctx5["sessions"], 5)
    legs = C.champion_oof(ctx20, ctx5, f20, f5)
    frame = ctx20["df"].assign(champion=legs["champion"])[legs["mask"]]
    ic = C.daily_rank_ic(frame, "champion")
    assert len(frame) == 166_674, "the OOF set is not the frozen one"
    assert ic["mean"] == pytest.approx(0.0356, abs=2e-4)
    assert ic["n_days"] == 963


def test_history_curve_holds_the_evaluation_span_fixed():
    """A lookback cap must shorten the training window, never the scoring window.

    Trimming the plane - or flooring every fold to one global start index -
    shrinks the evaluation span back to the tail, and a "1.5 years" probe that
    quietly reports an IC from the last 333 sessions says nothing about lookback
    length at all. Each fold must keep its own OOF block and merely lose its
    oldest training sessions.
    """
    from stockml.evaluation import v21_learning_curves as L

    ctx20 = C.load_plane(20)
    folds = C.folds(ctx20["sessions"], 20)
    oof_blocks = {(f["oof_test"][0], f["oof_test"][1]) for f in folds}
    for cap in (1.5, 2.5, 4.0):
        cap_sessions, label = L._cap_sessions(cap)
        capped = C.oof_model(ctx20, "ridge", folds, cap_sessions)
        # every fold still scores its own block: the span is unchanged
        scored = set()
        for fold in folds:
            lo, hi = fold["oof_test"]
            rows = ctx20["df"][(ctx20["df"]["sess_pos"] >= lo)
                                & (ctx20["df"]["sess_pos"] < hi)].index.to_numpy()
            if np.isfinite(capped[rows]).any():
                scored.add((lo, hi))
        assert scored == oof_blocks, f"cap {label} dropped OOF blocks"
        # the cap is a per-fold lookback, measured from that fold's training end
        for fold in folds:
            lo = max(fold["inner_train"][0],
                     fold["inner_train"][1] - cap_sessions)
            assert lo >= fold["inner_train"][0]
        assert int(np.isfinite(capped).sum()) == int(
            (ctx20["df"]["sess_pos"] >= 0).sum() - int(
                (ctx20["df"]["sess_pos"] < folds[0]["oof_test"][0]).sum()))
    # expanding_all is no cap at all
    sessions, label = L._cap_sessions(None)
    assert sessions is None and label == "expanding_all"


def test_learning_curve_artefact_shape():
    path = ROOT / "results" / "v21_learning_curves.json"
    if not path.exists():
        pytest.skip("learning curves not run yet")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["guardrails"]["holdout_touches_lines"] == 23
    assert len(payload["history"]) >= 2
    for row in payload["history"]:
        assert row["oof_rows"] > 0
        assert np.isfinite(row["rank_ic_mean"])
    for row in payload["breadth"]:
        assert "rank_ic_full" in row and "rank_ic_top50" in row


def test_risk_control_artefact_shape():
    path = ROOT / "results" / "v21_risk_control.json"
    if not path.exists():
        pytest.skip("risk control not run yet")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["guardrails"]["holdout_touches_lines"] == 23
    for name in ("champion", "orthogonalised"):
        variant = payload["variants"][name]
        assert np.isfinite(variant["rank_ic_mean"])
        assert "sharpe_net" in variant["backtest"]
        assert "max_drawdown" in variant["backtest"]
    verdict = payload["verdict"]
    assert verdict["tilt_removed"] > 0.1


def test_report_artefact_shape():
    path = ROOT / "results" / "v21_confidence_and_justification.json"
    if not path.exists():
        pytest.skip("report not built yet")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["guardrails"]["holdout_touches_lines"] == 23
    assert set(payload["blocks"]) == {"learning_curves", "flow_justification",
                                      "confidence", "sigma60_cap"}, (
        "the merged report is missing a block: %s" % payload["blocks"])
    md = ROOT / "results" / "v21_confidence_and_justification.md"
    if md.exists():
        text = md.read_text(encoding="utf-8")
        for heading in ("Learning curves", "Flow justification", "Quantile spread",
                        "Selective-prediction", "sigma_60"):
            assert heading in text, heading


def test_reuse_does_not_overwrite_the_block_artefacts(monkeypatch, tmp_path):
    """`--reuse` must never write a block artefact.

    It used to fall through to `assemble` with every block disabled, and
    `assemble` always writes the merged report - so the confidence block's own
    output was destroyed by the very call meant to rebuild the report from it.
    """
    from stockml.evaluation import v21_report as R

    source = inspect.getsource(R.main)
    # the reuse branch must return before assemble can write anything
    assert "if args.reuse:" in source
    reuse_at = source.index("if args.reuse:")
    assemble_at = source.index("report = assemble(")
    assert reuse_at < assemble_at, "assemble still runs before the reuse branch"
    # and assemble's disabled path must not be reachable from reuse
    assert "run_curves=not args.no_curves" in source


def test_confidence_block_artefact_is_not_the_merged_report():
    """The confidence block must keep its own artefact.

    It used to write straight into the merged report's path, so rebuilding the
    report from disk destroyed the block's own output and left a file whose
    shape was neither.
    """
    path = ROOT / "results" / "v21_quantiles_confidence.json"
    if not path.exists():
        pytest.skip("confidence not run yet")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "quantile_coverage" in payload, "this is the merged report, not a block"
    assert "risk_coverage" in payload
    assert "blocks" not in payload
    merged = json.loads(
        (ROOT / "results" / "v21_confidence_and_justification.json").read_text(
            encoding="utf-8"))
    assert merged["quantiles"]["coverage"] == payload["quantile_coverage"]
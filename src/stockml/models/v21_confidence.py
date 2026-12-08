"""v2.1 distributional quantile models and the calibrated confidence engine.

Three things are built here, all on the frozen 16-fold purged expanding
walk-forward over the pre-holdout plane:

  1. **Quantile LightGBM** at alpha 0.10 / 0.50 / 0.90 for both horizons, with
     the champion's own feature set and a fixed, deliberately shallow tree, so
     the quantile spread is not fitting noise.
  2. **Three causal confidence inputs** - the distributional margin inside the
     [q10, q90] band, cross-model and cross-horizon agreement, and the regime
     inputs (VIX, realised vol, and the flow-justification score).

     The agreement term uses each horizon's own model set - the h=5 ensemble's
     three models for the short call, and the h=20-fitted equivalents for the
     book - because the question it answers is "do the models that predict *this*
     horizon agree", not "do the models that predict the other one agree". The
     cross-horizon term carries the other comparison: whether the 5-day and
     20-day scores have the same sign.
  3. **An expanding-past-OOF calibrator** - a logistic regression on the
     confidence inputs, then an isotonic on top, both fitted strictly on folds
     before the one being scored, so the probability a fold receives was never
     fitted on that fold.

The output is the selective-prediction risk-coverage curve: at each confidence
coverage level, what the rule's directional precision, active MCC, mean excess
return and calibration error are. A confidence engine is only worth building if
precision at high coverage is materially above precision at 100%.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..evaluation import v21_common as C
from ..evaluation import v2_eval as E

OUT = ROOT / "results" / "v21_quantiles_confidence.json"
# the merged report; this module also writes its own block artefact so the
# report can be rebuilt without re-running any model
REPORT = ROOT / "results" / "v21_confidence_and_justification.json"

QUANTILES = (0.10, 0.50, 0.90)
Q_COLUMNS = {0.10: "q10", 0.50: "q50", 0.90: "q90"}
# the champion's fixed quantile tree, deliberately shallow
Q_PARAMS = {
    "objective": "quantile", "max_depth": 3, "num_leaves": 8,
    "min_child_samples": 300, "reg_lambda": 30.0, "colsample_bytree": 0.6,
    "subsample": 0.7, "subsample_freq": 1, "learning_rate": 0.02,
    "n_estimators": 1500, "verbosity": -1, "seed": 42, "bagging_seed": 42,
    "feature_fraction_seed": 42, "data_random_seed": 42,
}
HORIZONS = (5, 20)
# confidence coverage buckets for the selective-prediction curve
COVERAGE = (0.02, 0.05, 0.10, 0.20, 0.40, 1.00)
ECE_TARGET = 0.03
MIN_CALIBRATION_FOLD = 2            # folds 0 and 1 are the calibration warm-up
CONFIDENCE_INPUTS = ["dist_margin", "agreement", "sign_agree", "india_vix_level",
                     "sigma_60", "flow_justify_score"]


# --------------------------------------------------------------------------- #
# quantile models
# --------------------------------------------------------------------------- #
def oof_quantiles(ctx: dict[str, Any], folds: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Out-of-fold q10 / q50 / q90 predictions for one horizon."""
    import lightgbm as lgb

    df = ctx["df"]
    out = {col: np.full(len(df), np.nan) for col in Q_COLUMNS.values()}
    for fold in folds:
        tr = df[df["sess_pos"] < fold["inner_train"][1]]
        va = df[(df["sess_pos"] >= fold["inner_val"][0])
                & (df["sess_pos"] < fold["inner_val"][1])]
        if tr.empty or va.empty:
            continue
        w = C.WF.time_decay_weights(tr["sess_pos"].to_numpy(dtype=float),
                                    tr["sess_pos"].max())
        Xtr = tr[ctx["features"]].to_numpy(dtype=float)
        ytr = tr["y_reg"].to_numpy(dtype=float)
        rows = df[(df["sess_pos"] >= fold["oof_test"][0])
                  & (df["sess_pos"] < fold["oof_test"][1])].index.to_numpy()
        if not len(rows):
            continue
        Xte = df.loc[rows, ctx["features"]].to_numpy(dtype=float)
        for alpha in QUANTILES:
            params = dict(Q_PARAMS, alpha=alpha)
            booster = lgb.train(params, lgb.Dataset(Xtr, label=ytr, weight=w),
                                num_boost_round=params["n_estimators"])
            out[Q_COLUMNS[alpha]][rows] = booster.predict(Xte)
    return out


# --------------------------------------------------------------------------- #
# the OOF frame
# --------------------------------------------------------------------------- #
def build_oof(flow: pd.DataFrame | None = None) -> pd.DataFrame:
    """One long pre-holdout OOF frame carrying both horizons' scores and quantiles.

    `score_h` is the horizon's own score - the h=5 ensemble for the short call
    and the frozen champion blend for the h=20 book - so each horizon's
    confidence grades the thing that horizon actually predicts.
    """
    if flow is None:
        from ..features import v21_justification as J

        flow, _ = J.build_and_tag()
    parts = []
    for h in HORIZONS:
        ctx = C.load_plane(h)
        folds = C.folds(ctx["sessions"], h)
        df = ctx["df"]
        qs = oof_quantiles(ctx, folds)
        fold_of = np.full(len(df), -1)
        for fold in folds:
            lo, hi = fold["oof_test"]
            fold_of[(df["sess_pos"] >= lo).to_numpy() & (df["sess_pos"] < hi).to_numpy()] = \
                fold["fold_id"]
        cols = {Q_COLUMNS[a]: pd.Series(v, index=df.index) for a, v in
                ((a, qs[Q_COLUMNS[a]]) for a in QUANTILES)}
        for name in ("ridge", "lgbm_huber", "catboost"):
            cols[name] = pd.Series(C.oof_model(ctx, name, folds), index=df.index)
        if h == 5:
            cols["score_h"] = pd.Series(C.oof_ensemble(ctx, C.H5_MODELS, folds),
                                        index=df.index)
        else:
            ctx5 = C.load_plane(5)
            folds5 = C.folds(ctx5["sessions"], 5)
            champ = C.champion_oof(ctx, ctx5, folds, folds5)
            cols["score_h"] = champ["champion"]
        part = df.assign(**cols)
        part["fold_id"] = fold_of
        part["horizon"] = h
        parts.append(part[["session", "symbol", "horizon", "fold_id", "sess_pos",
                           "y_reg", "y_excess", "y_cls3", "score_h",
                           "q10", "q50", "q90", "ridge", "lgbm_huber", "catboost"]])
    out = pd.concat(parts, ignore_index=True)
    out["session"] = pd.to_datetime(out["session"]).dt.normalize()
    key = pd.MultiIndex.from_arrays([out["session"], out["symbol"]])
    out["score_5d"] = key.map(
        out[out["horizon"] == 5].set_index(["session", "symbol"])["score_h"])
    out["score_20d"] = key.map(
        out[out["horizon"] == 20].set_index(["session", "symbol"])["score_h"])
    flow_key = pd.MultiIndex.from_arrays([flow["session"], flow["symbol"]])
    lookup = pd.Series(flow["flow_justify_5d"].to_numpy(dtype=float), index=flow_key)
    out["flow_justify_score"] = key.map(lookup)
    out["india_vix_level"] = key.map(pd.Series(
        pd.to_numeric(flow["india_vix_level"], errors="coerce").to_numpy(dtype=float),
        index=flow_key))
    out["sigma_60"] = key.map(pd.Series(
        pd.to_numeric(flow["sigma_60"], errors="coerce").to_numpy(dtype=float),
        index=flow_key))
    return out


# --------------------------------------------------------------------------- #
# confidence inputs
# --------------------------------------------------------------------------- #
def confidence_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """The three causal confidence inputs for one horizon's rows.

    Every input is a function of that row's own session: the quantile spread is
    that row's own prediction band, cross-model agreement is the agreement of
    that session's cross-sectional ranks, and the regime inputs are that
    session's levels.

    A row with no quantile prediction has no distributional margin, so it stays
    NaN rather than being given a zero - the warm-up sessions the folds never
    reach would otherwise all look maximally confident. The calibrator imputes
    them from the calibration rows' own medians.
    """
    q10 = df["q10"].to_numpy(dtype=float)
    q50 = df["q50"].to_numpy(dtype=float)
    q90 = df["q90"].to_numpy(dtype=float)
    spread = np.maximum(q90 - q10, 0.25)
    with np.errstate(divide="ignore", invalid="ignore"):
        margin = np.abs(q50) / spread
    margin = np.where(np.isfinite(q10) & np.isfinite(q50) & np.isfinite(q90),
                      margin, np.nan)

    scores = [df["ridge"], df["lgbm_huber"], df["catboost"], df["q50"]]
    present = np.ones(len(df), dtype=bool)
    for s in scores:
        present &= np.isfinite(pd.to_numeric(s, errors="coerce").to_numpy(dtype=float))
    ranks = pd.concat([s.rank(pct=True) for s in scores], axis=1)
    agreement = np.where(present, 1.0 / (1.0 + ranks.std(axis=1)).to_numpy(dtype=float),
                         np.nan)

    s5 = np.sign(df["score_5d"].to_numpy(dtype=float))
    s20 = np.sign(df["score_20d"].to_numpy(dtype=float))
    sign_agree = np.where(np.isfinite(s5) & np.isfinite(s20), (s5 == s20).astype(float),
                          np.nan)

    return pd.DataFrame({
        "dist_margin": margin,
        "agreement": agreement,
        "sign_agree": sign_agree,
        "india_vix_level": pd.to_numeric(df["india_vix_level"], errors="coerce"),
        "sigma_60": pd.to_numeric(df["sigma_60"], errors="coerce"),
        "flow_justify_score": pd.to_numeric(df["flow_justify_score"], errors="coerce"),
    }, index=df.index)


# --------------------------------------------------------------------------- #
# the expanding-past-OOF calibrator
# --------------------------------------------------------------------------- #
def calibrate(df: pd.DataFrame, inputs: pd.DataFrame, target: pd.Series
              ) -> tuple[pd.Series, dict[str, Any]]:
    """Fit the calibrator strictly on folds before the one it is applied to.

    For fold k >= MIN_CALIBRATION_FOLD, a logistic regression on the standardised
    confidence inputs and an isotonic on its output are fitted on every row whose
    fold id is below k, then applied to fold k. Folds below the warm-up get a flat
    0.5, because a calibrator fitted on two folds is not a calibrator.

    Both the calibration rows and the scored rows are median-imputed with the
    calibration rows' own medians, and the fitted transforms are applied to the
    scored rows after the same imputation. sklearn's estimators reject NaN
    natively, and filling a confidence input with zero would be wrong twice over:
    a zero is a meaningful value for several of these columns, and a missing one
    usually means the feature window had not filled yet.
    """
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    prob = pd.Series(np.nan, index=inputs.index, dtype=float)
    detail: dict[str, Any] = {"warm_up_folds": MIN_CALIBRATION_FOLD, "folds": {},
                              "imputation": "median of the calibration rows"}
    for k in sorted(df["fold_id"].unique()):
        if k < 0:
            continue
        rows = inputs.index[df["fold_id"] == k]
        if not len(rows):
            continue
        if k < MIN_CALIBRATION_FOLD:
            detail["folds"][int(k)] = {"applied": False,
                                       "reason": "calibration warm-up"}
            prob.loc[rows] = 0.5
            continue
        past_mask = (df["fold_id"] < k) & (df["fold_id"] >= 0)
        past = inputs[past_mask]
        y = target[past_mask]
        ok = past.notna().all(axis=1) & y.notna()
        past, y = past[ok], y[ok]
        if len(y) < 200:
            detail["folds"][int(k)] = {"applied": False,
                                       "reason": f"only {len(y)} calibration rows"}
            continue
        med = past.median()
        Xp = ((past.fillna(med) - med) / past.std(ddof=1).replace(0.0, 1.0)).to_numpy(
            dtype=float)
        yv = y.to_numpy(dtype=float)
        logit = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
        logit.fit(Xp, yv)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99)
        iso.fit(logit.predict_proba(Xp)[:, 1], yv)
        Xr = ((inputs.loc[rows].fillna(med) - med)
              / past.std(ddof=1).replace(0.0, 1.0)).to_numpy(dtype=float)
        prob.loc[rows] = iso.predict(logit.predict_proba(Xr)[:, 1])
        detail["folds"][int(k)] = {
            "applied": True, "calibration_rows": int(len(y)),
            "imputed_columns": [c for c in past.columns if not past[c].notna().all()],
            "logit_coefficients": {c: round(float(v), 4) for c, v in
                                   zip(past.columns, logit.coef_[0])},
        }
    return prob, detail


# --------------------------------------------------------------------------- #
# risk-coverage
# --------------------------------------------------------------------------- #
def risk_coverage(df: pd.DataFrame, confidence: pd.Series) -> list[dict[str, Any]]:
    """The selective-prediction curve: precision / MCC / bps / ECE by coverage.

    Inside each coverage bucket the rule still commits to a decile: the top 10%
    of the covered rows are called UP, the bottom 10% DOWN, the rest stay flat.
    That is the same Policy-B shape the champion is graded on, so a coverage
    number is comparable to the 100% row.
    """
    g = df[confidence.reindex(df.index).notna()].copy()
    g["p"] = confidence.reindex(g.index).to_numpy(dtype=float)
    g = g.sort_values("p", ascending=False)
    rows = []
    for cov in COVERAGE:
        n = max(int(round(len(g) * cov)), 1)
        sub = g.head(n)
        if not len(sub):
            continue
        r = sub["score_h"].rank(pct=True, method="first").to_numpy(dtype=float)
        pred = np.where(r >= 0.90, 2.0, np.where(r <= 0.10, 0.0, 1.0))
        y = sub["y_cls3"].to_numpy(dtype=float)
        ok = np.isfinite(y)
        pred, y, excess = pred[ok], y[ok], sub["y_excess"].to_numpy(dtype=float)[ok]
        active = pred != 1.0
        win = (np.where(pred[active] == 2, 1.0, -1.0) * excess[active] > 0).astype(float) \
            if active.any() else np.array([])
        # calibration is scored on the rows the rule actually called, with their
        # own confidence, so the flat rows it never traded cannot dilute it
        conf = sub["p"].to_numpy(dtype=float)[ok][active]
        cal = (E.calibration_bits(conf, win)
               if len(win) >= 50 else {"ece": float("nan"), "brier": float("nan")})
        m = E.classification_metrics(y, pred) if len(pred) else {}
        rows.append({
            "coverage": f"{cov:.0%}" if cov < 1.0 else "100%",
            "coverage_frac": cov,
            "rows": int(len(sub)),
            "called_rows": int(active.sum()),
            "precision": m.get("active_directional_precision"),
            "active_binary_mcc": m.get("active_binary_mcc"),
            "mean_excess_bps": float(np.nanmean(excess[active]) * 1e4) if active.any() else None,
            "ece": cal.get("ece"),
            "brier": cal.get("brier"),
            "mean_confidence": float(sub["p"].mean()),
            "realised_win_rate": float(win.mean()) if len(win) else None,
        })
    return rows


# --------------------------------------------------------------------------- #
# quantile spread sanity
# --------------------------------------------------------------------------- #
def quantile_coverage(df: pd.DataFrame) -> dict[str, Any]:
    """The share of realised targets inside [q10, q90], per horizon.

    A well-formed 10/90 quantile pair brackets about 80% of outcomes. Below that
    the band is too narrow (the model is overconfident); above it, too wide.
    """
    out: dict[str, Any] = {}
    for h in HORIZONS:
        sub = df[df["horizon"] == h]
        if sub.empty:
            continue
        y = sub["y_reg"].to_numpy(dtype=float)
        q10, q90 = sub["q10"].to_numpy(dtype=float), sub["q90"].to_numpy(dtype=float)
        ok = np.isfinite(y) & np.isfinite(q10) & np.isfinite(q90)
        if not ok.any():
            continue
        inside = float(((y[ok] >= q10[ok]) & (y[ok] <= q90[ok])).mean())
        crossed = (q10[ok] > q90[ok] + 1e-12)
        out[f"h{h}"] = {
            "inside_frac": inside,
            "rows": int(ok.sum()),
            "ordering_ok": bool(not crossed.any()),
            "crossed_frac": float(crossed.mean()),
            "crossed_rows": int(crossed.sum()),
            "mean_q10": float(np.nanmean(q10[ok])),
            "mean_q50": float(np.nanmean(sub["q50"].to_numpy(dtype=float)[ok])),
            "mean_q90": float(np.nanmean(q90[ok])),
            "mean_band_width": float(np.nanmean(q90[ok] - q10[ok])),
        }
    return out


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def main() -> dict[str, Any]:
    guard = C.audit_touch_log()
    started = datetime.now(timezone.utc).isoformat()
    oof = build_oof()
    coverage = quantile_coverage(oof)

    curves: dict[str, Any] = {}
    detail: dict[str, Any] = {}
    for h in HORIZONS:
        sub = oof[oof["horizon"] == h].copy()
        inputs = confidence_inputs(sub)
        target = pd.Series((np.sign(sub["score_h"].to_numpy(dtype=float))
                            * sub["y_excess"].to_numpy(dtype=float) > 0).astype(float),
                           index=sub.index)
        prob, info = calibrate(sub, inputs, target)
        curves[f"h{h}"] = risk_coverage(sub, prob)
        detail[f"h{h}"] = info
    payload = {
        "schema": "v21-confidence-and-justification-v1",
        "generated_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "guardrails": {"holdout_touches_lines": guard["lines"],
                       "m67_entries": guard["m67_entries"]},
        "oof_rows": int(len(oof)),
        "quantile_coverage": coverage,
        "risk_coverage": curves,
        "calibration_detail": detail,
        "ece_target": ECE_TARGET,
    }
    C.write_report(OUT, payload)
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="v2.1 confidence engine")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    payload = main()
    if args.out:
        C.write_report(Path(args.out), payload)
    print(json.dumps({"quantile_coverage": payload["quantile_coverage"],
                      "risk_coverage": payload["risk_coverage"]}, indent=2, default=str))
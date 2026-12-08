"""M6.5 part 2: retrain h=5 and h=20 on the upgraded feature set.

Same 16-fold purged expanding walk-forward as M4 (min_train_sessions 500, step
63, inner_val 126, purge h+5 on both boundaries), same inner_val Daily Mean Rank
IC early stopping. lgbm_rank is dropped permanently.

    h=5   lgbm_huber + catboost_huber + ridge          -> score_h5_ens3m
    h=20  ridge + ridge_neutralised + shallow lgbm     -> score_h20_ens
          score_h20_ens = the equal-weight daily z-scored trio

The multi-horizon composites blend the two horizons' scores as daily
cross-sectional z-scores, so the blend itself carries no future information.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..evaluation import v2_eval as E
from ..features import v2_features_plus as FP
from ..utils.io import atomic_write_parquet
from ..utils.logging import setup_logging
from ..validation import v2_walk_forward as WF
from . import v2_metrics as M
from . import v2_train as T4

FEATURES_PLUS = ROOT / "data" / "v2" / "features_v2_plus.parquet"
TARGETS = ROOT / "data" / "v2" / "targets_v2.parquet"
OUT_DIR = ROOT / "data" / "v2"
REPORT = ROOT / "results" / "v2_m65_training_report.json"

CANDIDATES_M65 = ["score_h5_ens3m", "score_h20_ens", "score_ridge_h20",
                  "score_mh_70_30", "score_mh_ridge_h5", "score_mh_50_50",
                  "score_mh_ridge_h5_ema5", "score_ens_icw"]
ACTIVE_H5 = ["score_lgbm_huber", "score_catboost_huber", "score_ridge"]
ACTIVE_H20 = ["score_ridge", "score_ridge_neut", "score_lgbm_shallow"]
COMPOSITE_SPECS = {
    "score_mh_70_30": (0.70, "score_h20_ens", 0.30, "score_h5_ens3m"),
    "score_mh_ridge_h5": (0.70, "score_ridge_h20", 0.30, "score_h5_ens3m"),
    "score_mh_50_50": (0.50, "score_h20_ens", 0.50, "score_h5_ens3m"),
}

LGBM_H5 = dict(T4.LGBM_COMMON, objective="huber", alpha=1.0, metric="huber")
LGBM_SHALLOW = dict(T4.LGBM_COMMON, max_depth=2, num_leaves=4, min_child_samples=400,
                    colsample_bytree=0.5, reg_alpha=10.0, reg_lambda=50.0,
                    learning_rate=0.02, n_estimators=1500,
                    objective="huber", alpha=1.0, metric="huber")


def log():
    return setup_logging(ROOT / "logs" / "v2_m65.log")


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_plane(h: int) -> dict[str, Any]:
    feats, dropped = FP.selected_feature_list()
    plane = pd.read_parquet(FEATURES_PLUS)
    plane["session"] = pd.to_datetime(plane["session"]).dt.normalize()
    targets = pd.read_parquet(TARGETS)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    keep = ["session", "symbol", "is_eligible", f"dq_quarantined_h{h}",
            f"y_reg_h{h}", f"y_excess_h{h}"]
    t = targets[keep].rename(columns={f"dq_quarantined_h{h}": "quarantined",
                                      f"y_reg_h{h}": "y_reg",
                                      f"y_excess_h{h}": "y_excess"})
    df = plane.drop(columns=["is_eligible"], errors="ignore").merge(
        t, on=["session", "symbol"], how="inner")
    df = df[df["session"] <= WF.OOF_END]
    df = df[(df["is_eligible"] & df["y_reg"].notna()
             & ~df["quarantined"].fillna(False).astype(bool))]
    df = df.sort_values(["session", "symbol"]).reset_index(drop=True)
    sessions = pd.DatetimeIndex(sorted(df["session"].unique()))
    pos = {s: i for i, s in enumerate(sessions)}
    df["sess_pos"] = df["session"].map(pos).astype(int)
    df["date_code"] = M.date_codes(df["session"].to_numpy())[0]
    return {"df": df, "features": feats, "dropped_new": dropped,
            "sessions": sessions, "horizon": h}


# --------------------------------------------------------------------------- #
# base models (identical machinery to M4, parameterised by the feature set)
# --------------------------------------------------------------------------- #
def fit_lgbm(tr, va, ctx, feats, params, curves, fold, label):
    import lightgbm as lgb

    Xtr, Xva = tr[feats].to_numpy(dtype=float), va[feats].to_numpy(dtype=float)
    ytr, yva = tr["y_reg"].to_numpy(dtype=float), va["y_reg"].to_numpy(dtype=float)
    w = WF.time_decay_weights(tr["sess_pos"].to_numpy(dtype=float), tr["sess_pos"].max())
    cva = va["date_code"].to_numpy()
    ctr = tr["date_code"].to_numpy()
    yr = T4.yrank_of(yva, cva)
    yrt = T4.yrank_of(ytr, ctr)
    probe = np.linspace(0, len(tr) - 1, min(4000, len(tr))).astype(int)
    patience = T4.Patience(60)
    dtrain = lgb.Dataset(Xtr, label=ytr, weight=w, free_raw_data=False)
    dval = lgb.Dataset(Xva, label=yva, reference=dtrain, free_raw_data=False)
    ev: dict[str, dict[str, list[float]]] = {}

    def cb(env):
        it = env.iteration
        model = env.model
        pv = model.predict(Xva, num_iteration=it + 1)
        ic = T4.ic_mean(pv, yva, yr, cva)
        if (it + 1) % T4.CURVE_EVERY == 0:
            pt = model.predict(Xtr[probe], num_iteration=it + 1)
            curves.append({"horizon": ctx["horizon"], "fold_id": fold["fold_id"],
                           "model": label, "round": int(it + 1),
                           "train_probe_rank_ic": T4.ic_mean(pt, ytr[probe], yrt[probe],
                                                             ctr[probe]),
                           "inner_val_rank_ic": ic, "loss": float(np.nan)})
        if patience.step(it, ic):
            raise lgb.EarlyStopException(
                patience.best_iter, [("valid_0", "rank_ic", patience.best, True)])

    bst = lgb.train(params, dtrain, num_boost_round=params["n_estimators"],
                    valid_sets=[dval],
                    callbacks=[cb, lgb.record_evaluation(ev)])
    best = int(bst.best_iteration + 1)
    loss_hist = ev.get("valid_0", {}).get(params.get("metric", "huber"), [])
    for row in [r for r in curves if r["model"] == label]:
        r_ = row["round"] - 1
        if 0 <= r_ < len(loss_hist):
            row["loss"] = float(loss_hist[r_])
    return {"pred_val": bst.predict(Xva, num_iteration=best),
            "predict": lambda frame: bst.predict(
                frame[feats].to_numpy(dtype=float), num_iteration=best),
            "model": bst, "best_iteration": best,
            "hit_max": bool(best >= params["n_estimators"]),
            "importance": dict(zip(feats, bst.feature_importance("gain")))}


def fit_xgb(tr, va, ctx, feats, curves, fold, label):
    import xgboost as xgb

    Xtr, Xva = tr[feats].to_numpy(dtype=float), va[feats].to_numpy(dtype=float)
    ytr, yva = tr["y_reg"].to_numpy(dtype=float), va["y_reg"].to_numpy(dtype=float)
    w = WF.time_decay_weights(tr["sess_pos"].to_numpy(dtype=float), tr["sess_pos"].max())
    cva = va["date_code"].to_numpy()
    yr = T4.yrank_of(yva, cva)
    round_no = [0]

    def metric(y_true, y_score):
        round_no[0] += 1
        ic = T4.ic_mean(np.asarray(y_score), yva, yr, cva)
        if round_no[0] % T4.CURVE_EVERY == 0:
            curves.append({"horizon": ctx["horizon"], "fold_id": fold["fold_id"],
                           "model": label, "round": round_no[0],
                           "inner_val_rank_ic": ic, "train_probe_rank_ic": float(np.nan),
                           "loss": float(np.nan)})
        return -ic                                  # xgboost minimises the metric

    m = xgb.XGBRegressor(objective="reg:pseudohubererror",
                         early_stopping_rounds=60, eval_metric=metric,
                         **T4.XGB_COMMON)
    m.fit(Xtr, ytr, sample_weight=w, eval_set=[(Xva, yva)], verbose=False)
    best = (int(m.best_iteration) + 1 if m.best_iteration is not None
            else int(T4.XGB_COMMON["n_estimators"]))
    ev = m.evals_result().get("validation_0", {})
    for row in [r for r in curves if r["model"] == label]:
        r_ = row["round"] - 1
        hist = ev.get("mphe", []) or ev.get(list(ev)[0] if ev else "mphe", [])
        if 0 <= r_ < len(hist):
            row["loss"] = float(hist[r_])
    return {"pred_val": np.asarray(m.predict(Xva, iteration_range=(0, best)), dtype=float),
            "predict": lambda frame: np.asarray(
                m.predict(np.asarray(frame[feats], dtype=float),
                          iteration_range=(0, best)), dtype=float),
            "model": m, "best_iteration": best,
            "hit_max": bool(best >= T4.XGB_COMMON["n_estimators"]), "importance": {}}


def fit_ridge(tr, va, ctx, feats, label, target: str = "y_reg"):
    from sklearn.linear_model import Ridge

    ytr = tr[target].to_numpy(dtype=float)
    yva = va[target].to_numpy(dtype=float)
    w = WF.time_decay_weights(tr["sess_pos"].to_numpy(dtype=float), tr["sess_pos"].max())
    cva = va["date_code"].to_numpy()
    yr = T4.yrank_of(yva, cva)
    prep, used, dropped = T4.make_ridge_prep(tr, feats)
    Xtr, Xva = prep(tr), prep(va)
    best_alpha, best_ic, best_model = None, -np.inf, None
    sweep = []
    for alpha in T4.RIDGE_ALPHAS:
        m = Ridge(alpha=alpha)
        m.fit(Xtr, ytr, sample_weight=w)
        pv = m.predict(Xva)
        ic = T4.ic_mean(pv, yva, yr, cva)
        sweep.append({"alpha": float(alpha), "inner_val_rank_ic": float(ic)})
        if ic > best_ic:
            best_alpha, best_ic, best_model = float(alpha), float(ic), m
    return {"pred_val": np.asarray(best_model.predict(Xva), dtype=float),
            "predict": lambda frame: np.asarray(best_model.predict(prep(frame)), dtype=float),
            "model": best_model, "best_iteration": 1, "hit_max": False,
            "importance": {}, "alpha": best_alpha, "alpha_sweep": sweep,
            "dropped_zero_variance": dropped}


def neutral_target(train: pd.DataFrame) -> np.ndarray:
    """Daily OLS residual of y_reg on [amihud_20d, sigma_60, 1], inner_train only."""
    cols = ["amihud_20d", "sigma_60"]
    d = train.copy()
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=cols + ["y_reg"])
    A = np.column_stack([d[c].to_numpy(dtype=float) for c in cols] + [np.ones(len(d))])
    y = d["y_reg"].to_numpy(dtype=float)
    codes = d["date_code"].to_numpy()
    resid = np.full(len(d), np.nan)
    for c in np.unique(codes):
        m = codes == c
        if m.sum() < 8:
            resid[m] = y[m] - y[m].mean()
            continue
        Ad = A[m]
        try:
            beta = np.linalg.solve(Ad.T @ Ad, Ad.T @ y[m])
        except np.linalg.LinAlgError:
            beta, *_ = np.linalg.lstsq(Ad, y[m], rcond=None)
        resid[m] = y[m] - Ad @ beta
    out = pd.Series(resid, index=d.index).reindex(train.index)
    return out.to_numpy(dtype=float)


# --------------------------------------------------------------------------- #
# fold and driver
# --------------------------------------------------------------------------- #
def train_fold(fold, ctx, feat_models, curves):
    tr = ctx["df"][(ctx["df"]["sess_pos"] >= fold["inner_train"][0])
                   & (ctx["df"]["sess_pos"] < fold["inner_train"][1])]
    va = ctx["df"][(ctx["df"]["sess_pos"] >= fold["inner_val"][0])
                   & (ctx["df"]["sess_pos"] < fold["inner_val"][1])]
    te = ctx["df"][(ctx["df"]["sess_pos"] >= fold["oof_test"][0])
                   & (ctx["df"]["sess_pos"] < fold["oof_test"][1])]
    feats = ctx["features"]
    fits = {}
    for spec in feat_models:
        label = spec["label"]
        if spec["kind"] == "lgbm":
            res = fit_lgbm(tr, va, ctx, feats, spec["params"], curves, fold, label)
        elif spec["kind"] == "xgb":
            res = fit_xgb(tr, va, ctx, feats, curves, fold, label)
        elif spec["kind"] == "ridge":
            res = fit_ridge(tr, va, ctx, feats, label)
        elif spec["kind"] == "ridge_neut":
            # the neutral target is undefined where the tilt factors are missing;
            # those rows leave the training slice for this model only
            tr2 = tr.assign(y_reg_neut=neutral_target(tr))
            tr2 = tr2[np.isfinite(tr2["y_reg_neut"])]
            va2 = va.assign(y_reg_neut=va["y_reg"].to_numpy(dtype=float))
            res = fit_ridge(tr2, va2, ctx, feats, label, target="y_reg_neut")
        else:
            raise ValueError(spec["kind"])
        fits[label] = res

    base = {}
    for label, res in fits.items():
        base[f"score_{label}"] = np.asarray(res["predict"](te), dtype=float)
    cte = te["date_code"].to_numpy()
    yreg = te["y_reg"].to_numpy(dtype=float)
    yrte = T4.yrank_of(yreg, cte)
    active = ACTIVE_H5 if ctx["horizon"] == 5 else ACTIVE_H20
    ens = np.nanmean([M.xs_zscore(base[c], cte) for c in active], axis=0)
    base["score_ens"] = ens
    diag = {
        "fold_id": fold["fold_id"], "horizon": ctx["horizon"],
        "train_window": [str(ctx["sessions"][fold["inner_train"][0]].date()),
                         str(ctx["sessions"][fold["inner_train"][1] - 1].date())],
        "val_window": [str(ctx["sessions"][fold["inner_val"][0]].date()),
                       str(ctx["sessions"][fold["inner_val"][1] - 1].date())],
        "test_window": [str(ctx["sessions"][fold["oof_test"][0]].date()),
                        str(ctx["sessions"][fold["oof_test"][1] - 1].date())],
        "best_iteration": {k: int(v["best_iteration"]) for k, v in fits.items()},
        "hit_max_iterations": {k: bool(v["hit_max"]) for k, v in fits.items()},
        "oof_rank_ic": {
            k: float(np.nanmean(T4._rank_ic_with_yrank(v, yrte, cte)))
            for k, v in base.items()},
    }
    out = pd.DataFrame({"date": te["session"].to_numpy(),
                        "symbol": te["symbol"].to_numpy(),
                        "fold_id": fold["fold_id"], "y_reg": yreg,
                        **{k: v for k, v in base.items()}})
    return {"diag": diag, "test": out, "fits": fits}


H5_MODELS = [
    {"label": "lgbm_huber", "kind": "lgbm", "params": LGBM_H5},
    {"label": "catboost_huber", "kind": "xgb"},
    {"label": "ridge", "kind": "ridge"},
]
H20_MODELS = [
    {"label": "ridge", "kind": "ridge"},
    {"label": "ridge_neut", "kind": "ridge_neut"},
    {"label": "lgbm_shallow", "kind": "lgbm", "params": LGBM_SHALLOW},
]


def run_horizon(h: int, models: list[dict], curves: list, verbose=True):
    ctx = load_plane(h)
    folds = WF.split_sessions(ctx["sessions"], h)
    audit = WF.window_overlap_violations(folds, h)
    if not audit["ok"]:
        raise RuntimeError(f"boundary overlap at h={h}")
    diags, tests = [], []
    for fold in folds:
        t0 = time.time()
        res = train_fold(fold, ctx, models, curves)
        diags.append(res["diag"])
        tests.append(res["test"])
        if verbose:
            log().info("h=%d fold %d/%d test %s..%s rows=%d (%.1fs)", h,
                       fold["fold_id"], len(folds), res["diag"]["test_window"][0],
                       res["diag"]["test_window"][1], len(res["test"]), time.time() - t0)
    oof = pd.concat(tests, ignore_index=True)
    return {"ctx": ctx, "oof": oof, "diags": diags, "audit": audit}


def add_composites(h5: pd.DataFrame, h20: pd.DataFrame) -> pd.DataFrame:
    """Daily cross-sectional z blends of the two horizons' OOF scores."""
    a = h5[["date", "symbol", "score_ens"]].rename(columns={"score_ens": "h5"})
    b = h20[["date", "symbol", "score_ridge", "score_ens"]].rename(
        columns={"score_ridge": "r20", "score_ens": "h20"})
    m = a.merge(b, on=["date", "symbol"], how="inner")
    codes, _ = M.date_codes(m["date"].to_numpy())
    z_h5 = M.xs_zscore(m["h5"].to_numpy(dtype=float), codes)
    z_h20 = M.xs_zscore(m["h20"].to_numpy(dtype=float), codes)
    z_r20 = M.xs_zscore(m["r20"].to_numpy(dtype=float), codes)
    m["score_mh_70_30"] = 0.70 * z_h20 + 0.30 * z_h5
    m["score_mh_ridge_h5"] = 0.70 * z_r20 + 0.30 * z_h5
    m["score_mh_50_50"] = 0.50 * z_h20 + 0.50 * z_h5
    # the EMA variant is strictly backward-looking over the composite
    m = m.sort_values(["symbol", "date"]).reset_index(drop=True)
    for col in ("score_mh_ridge_h5", "score_mh_70_30", "score_mh_50_50"):
        m[col + "_ema5"] = (m.groupby("symbol")[col]
                            .transform(lambda s: s.ewm(span=5, adjust=False).mean()))
    return m


def run() -> dict[str, Any]:
    curves: list[dict] = []
    h5 = run_horizon(5, H5_MODELS, curves)
    h20 = run_horizon(20, H20_MODELS, curves)
    oof5, oof20 = h5["oof"], h20["oof"]
    # equal-weight daily z ensemble of the h20 trio
    codes5, _ = M.date_codes(oof5["date"].to_numpy())
    codes20, _ = M.date_codes(oof20["date"].to_numpy())
    oof20["score_h20_ens"] = oof20["score_ens"]
    oof5["score_h5_ens3m"] = oof5["score_ens"]
    comp = add_composites(oof5, oof20)
    oof20 = oof20.rename(columns={"score_ridge": "score_ridge_h20"})
    for col in list(COMPOSITE_SPECS) + ["score_mh_ridge_h5_ema5",
                                        "score_mh_70_30_ema5", "score_mh_50_50_ema5"]:
        oof20 = oof20.merge(comp[["date", "symbol", col]], on=["date", "symbol"],
                            how="left")

    atomic_write_parquet(oof5, OUT_DIR / "oof_m65_h5.parquet")
    atomic_write_parquet(oof20, OUT_DIR / "oof_m65_h20.parquet")
    with (ROOT / "results" / "v2_m65_training_curves.jsonl").open(
            "w", encoding="utf-8") as fh:
        for c in curves:
            fh.write(json.dumps(c, default=str) + "\n")

    report = {
        "schema": "m65-training-v1",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "feature_count": len(h5["ctx"]["features"]),
        "dropped_new_features": h5["ctx"]["dropped_new"],
        "walk_forward": {"h5": h5["audit"], "h20": h20["audit"]},
        "h5": {"folds": h5["diags"], "oof_rows": int(len(oof5)),
               "oof_span": [str(oof5["date"].min().date()), str(oof5["date"].max().date())]},
        "h20": {"folds": h20["diags"], "oof_rows": int(len(oof20)),
                "oof_span": [str(oof20["date"].min().date()),
                             str(oof20["date"].max().date())]},
        "median_best_iteration": {
            "h5": {k: int(np.median([f["best_iteration"][k] for f in h5["diags"]]))
                   for k in h5["diags"][0]["best_iteration"]},
            "h20": {k: int(np.median([f["best_iteration"][k] for f in h20["diags"]]))
                    for k in h20["diags"][0]["best_iteration"]},
        },
    }
    (ROOT / "results" / "v2_m65_training_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run()
    print(json.dumps({"features": r["feature_count"],
                      "dropped": r["dropped_new_features"],
                      "h5_rows": r["h5"]["oof_rows"], "h20_rows": r["h20"]["oof_rows"],
                      "median_iters": r["median_best_iteration"]}, indent=2))
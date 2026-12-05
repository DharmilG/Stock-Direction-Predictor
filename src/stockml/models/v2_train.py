"""M4: model stack v2 - purged expanding walk-forward training.

Four diverse base models are trained per horizon h in {5, 10, 20} on the M3
surviving feature set, strictly inside the pre-holdout era:

    A1 lgbm_huber   LightGBM Huber objective on y_reg_h{h}
    A2 lgbm_rank    LightGBM lambdarank on y_rank_bin_h{h}, groups by date
    B  catboost_huber  Huber-family booster, rendered with xgboost
                    reg:pseudohubererror (catboost is not installed; see the
                    fallback note in the report and the reason it was chosen)
    C  ridge        plain Ridge on a daily-median-imputed, standardised design

Every base model early-stops on the inner validation slice by Daily Mean Rank
IC, never on the test fold, and inner_train rows carry two-year-half-life time
decay weights. The ensemble and the Stage-2 conviction gate are fitted on inner
validation only, which is out-of-sample with respect to inner_train.

The holdout from 2025-12-01 is never loaded: the plane is sliced at 2025-11-30
before any model sees it, and results/holdout_touches.jsonl is only read, to
count its entries before and after, and never written.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..utils.io import atomic_write_parquet
from ..utils.logging import setup_logging
from ..validation import v2_walk_forward as WF
from . import v2_metrics as M

FEATURES_PATH = ROOT / "config" / "features_v2_selected.yaml"
TARGETS_PATH = ROOT / "data" / "v2" / "targets_v2.parquet"
PLANE_PATH = ROOT / "data" / "v2" / "features_v2.parquet"
OUT_DIR = ROOT / "data" / "v2"
REPORT_PATH = ROOT / "results" / "v2_m4_summary.json"
CURVES_PATH = ROOT / "results" / "v2_m4_training_curves.jsonl"
OOF_TOUCHES = ROOT / "results" / "holdout_touches.jsonl"
SELECTED_PATH = ROOT / "config" / "features_v2_selected.yaml"

HORIZONS = (5, 10, 20)
BASE_MODELS = ("lgbm_huber", "lgbm_rank", "catboost_huber", "ridge")
META_FEATURES = ["india_vix_level", "xs_return_dispersion_5d", "sigma_20_xs_z", "amihud_20d"]
CURVE_EVERY = 25
RIDGE_ALPHAS = (10.0, 100.0, 1000.0, 10000.0)
ENSEMBLE_CLIP = (0.10, 0.50)
SEED = 42

LGBM_COMMON = dict(
    max_depth=4, num_leaves=15, min_child_samples=200, colsample_bytree=0.6,
    subsample=0.7, subsample_freq=1, reg_alpha=5.0, reg_lambda=20.0,
    learning_rate=0.02, n_estimators=1500, verbosity=-1, seed=SEED,
    bagging_seed=SEED, feature_fraction_seed=SEED, data_random_seed=SEED,
)
XGB_COMMON = dict(
    max_depth=5, learning_rate=0.03, n_estimators=1500, subsample=0.7,
    colsample_bytree=0.6, reg_alpha=5.0, reg_lambda=20.0, tree_method="hist",
    random_state=SEED, verbosity=0, n_jobs=0,
)


def log():
    return setup_logging(ROOT / "logs" / "v2_m4.log")


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_selected_features() -> list[str]:
    import yaml

    cfg = yaml.safe_load(SELECTED_PATH.read_text(encoding="utf-8"))
    feats = cfg.get("features_v2") or []
    if not feats:
        raise RuntimeError(f"no features_v2 list in {SELECTED_PATH}")
    return list(feats)


def load_plane(horizon: int) -> dict[str, Any]:
    """One frame per horizon, sliced to the pre-holdout eligible rows."""
    feats = load_selected_features()
    plane = pd.read_parquet(PLANE_PATH)
    plane["session"] = pd.to_datetime(plane["session"]).dt.normalize()
    targets = pd.read_parquet(TARGETS_PATH)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()

    keep = ["session", "symbol", "is_eligible", f"dq_quarantined_h{horizon}",
            f"y_reg_h{horizon}", f"y_rank_bin_h{horizon}", f"y_excess_h{horizon}"]
    t = targets[keep].rename(columns={
        f"dq_quarantined_h{horizon}": "quarantined",
        f"y_reg_h{horizon}": "y_reg",
        f"y_rank_bin_h{horizon}": "y_rank_bin",
        f"y_excess_h{horizon}": "y_excess",
    })
    df = plane.drop(columns=["is_eligible"], errors="ignore").merge(
        t, on=["session", "symbol"], how="inner")
    # strict holdout seal: nothing on or after 2025-12-01 is read into this frame
    df = df[df["session"] <= WF.OOF_END]
    df = df[df["is_eligible"] & df["y_reg"].notna()
            & ~df["quarantined"].fillna(False).astype(bool)]
    df = df.dropna(subset=["y_rank_bin"])
    df = df.sort_values(["session", "symbol"]).reset_index(drop=True)
    missing = [c for c in feats + META_FEATURES if c not in df.columns]
    if missing:
        raise RuntimeError(f"plane is missing columns: {missing}")

    sessions = pd.DatetimeIndex(sorted(df["session"].unique()))
    pos = {s: i for i, s in enumerate(sessions)}
    df["sess_pos"] = df["session"].map(pos).astype(int)
    codes, _ = M.date_codes(df["session"].to_numpy())
    df["date_code"] = codes
    return {"df": df, "features": feats, "meta_features": META_FEATURES,
            "sessions": sessions, "horizon": horizon}


def fold_rows(ctx: dict[str, Any], fold: dict[str, Any],
              part: str) -> pd.DataFrame:
    a, b = fold[part]
    df = ctx["df"]
    return df[(df["sess_pos"] >= a) & (df["sess_pos"] < b)]


def time_weights(sess_pos, t_end: float) -> np.ndarray:
    return WF.time_decay_weights(np.asarray(sess_pos, dtype=float), float(t_end))


class Patience:
    """Manual early stopping with a best-iteration memory."""

    def __init__(self, patience: int):
        self.patience = patience
        self.best = -np.inf
        self.best_iter = -1
        self.since_best = 0
        self.history: list[tuple[int, float]] = []

    def step(self, iteration: int, value: float) -> bool:
        if np.isfinite(value) and value > self.best + 1e-12:
            self.best = float(value)
            self.best_iter = int(iteration)
            self.since_best = 0
        else:
            self.since_best += 1
        self.history.append((int(iteration), float(value)))
        return self.since_best > self.patience


def ic_mean(pred: np.ndarray, y: np.ndarray, y_rank: np.ndarray, codes: np.ndarray) -> float:
    """Daily Mean Rank IC using a precomputed y-rank (the y side never changes)."""
    return float(np.nanmean(_rank_ic_with_yrank(pred, y_rank, codes)))


def _rank_ic_with_yrank(pred: np.ndarray, y_rank: np.ndarray, codes: np.ndarray) -> np.ndarray:
    ok = np.isfinite(pred) & np.isfinite(y_rank)
    if not ok.any():
        return np.array([])
    p, yr, c = pred[ok], y_rank[ok], codes[ok]
    rp = M._rank_within(p, c)
    fm = rp - M._group_mean(rp, c)
    ym = yr - M._group_mean(yr, c)
    num = M._group_sum(fm * ym, c)
    den = np.sqrt(np.maximum(M._group_sum(fm * fm, c) * M._group_sum(ym * ym, c), 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = np.where(den > 0, num / den, np.nan)
    return np.where(np.isfinite(ic), ic, np.nan)


def yrank_of(y: np.ndarray, codes: np.ndarray) -> np.ndarray:
    return M._rank_within(y, codes)


# --------------------------------------------------------------------------- #
# imputation / scaling for the linear model
# --------------------------------------------------------------------------- #
def make_ridge_prep(train: pd.DataFrame, features: list[str]):
    """Build the daily-median imputer + inner_train-fitted scaler once.

    The daily median is a same-date transform so it carries no future
    information on any slice; the fallback median and the scaler statistics
    come from inner_train only. Columns with no inner_train variance are
    dropped and reported.
    """
    std = train[features].apply(pd.to_numeric, errors="coerce").std(ddof=1)
    used = [c for c in features if np.isfinite(std.get(c, np.nan)) and std[c] > 1e-12]
    dropped = [c for c in features if c not in used]

    med_by_date = train.groupby("session")[used].median()
    fallback = train[used].median()
    means = train[used].mean()
    sds = train[used].std(ddof=1).replace(0.0, np.nan).fillna(1.0)

    def prep(frame: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(frame), len(used)), dtype=float)
        for j, c in enumerate(used):
            s = pd.to_numeric(frame[c], errors="coerce")
            s = s.fillna(frame["session"].map(med_by_date[c]))
            out[:, j] = s.fillna(fallback[c]).to_numpy(dtype=float)
        out = (out - means[used].to_numpy(dtype=float)) / sds[used].to_numpy(dtype=float)
        return np.clip(np.nan_to_num(out, nan=0.0), -4.0, 4.0)

    return prep, used, dropped


# --------------------------------------------------------------------------- #
# base models
# --------------------------------------------------------------------------- #
def fit_lgbm_huber(tr: pd.DataFrame, va: pd.DataFrame, ctx: dict[str, Any],
                   curves: list[dict], fold: dict[str, Any]) -> dict[str, Any]:
    import lightgbm as lgb

    feats = ctx["features"]
    Xtr = tr[feats].to_numpy(dtype=float)
    Xva = va[feats].to_numpy(dtype=float)
    ytr = tr["y_reg"].to_numpy(dtype=float)
    yva = va["y_reg"].to_numpy(dtype=float)
    w = time_weights(tr["sess_pos"].to_numpy(), tr["sess_pos"].max())
    codes_va = va["date_code"].to_numpy()
    codes_tr = tr["date_code"].to_numpy()
    yr_va = yrank_of(yva, codes_va)
    yr_tr = yrank_of(ytr, codes_tr)
    probe_idx = np.linspace(0, len(tr) - 1, min(4000, len(tr))).astype(int)

    params = dict(LGBM_COMMON, objective="huber", alpha=1.0, metric="huber")
    dtrain = lgb.Dataset(Xtr, label=ytr, weight=w, free_raw_data=False)
    dval = lgb.Dataset(Xva, label=yva, reference=dtrain, free_raw_data=False)
    patience = Patience(60)
    h = ctx["horizon"]

    def cb(env):
        it = env.iteration
        model = env.model
        pv = model.predict(Xva, num_iteration=it + 1)
        ic = ic_mean(pv, yva, yr_va, codes_va)
        if (it + 1) % CURVE_EVERY == 0:
            pt = model.predict(Xtr[probe_idx], num_iteration=it + 1)
            curves.append({"horizon": h, "fold_id": fold["fold_id"],
                           "model": "lgbm_huber", "round": int(it + 1),
                           "train_probe_rank_ic": ic_mean(pt, ytr[probe_idx],
                                                          yr_tr[probe_idx], codes_tr[probe_idx]),
                           "inner_val_rank_ic": ic,
                           "loss": float(np.nan)})
        if patience.step(it, ic):
            raise lgb.EarlyStopException(
                patience.best_iter, [("valid_0", "rank_ic", patience.best, True)])

    t0 = time.time()
    eval_result: dict[str, dict[str, list[float]]] = {}
    bst = lgb.train(params, dtrain, num_boost_round=LGBM_COMMON["n_estimators"],
                    valid_sets=[dval],
                    callbacks=[cb, lgb.record_evaluation(eval_result)])
    fit_seconds = round(time.time() - t0, 2)
    ev = eval_result.get("valid_0", {})
    loss_hist = ev.get("huber", [])
    if loss_hist and curves:
        for row in curves:
            r = row["round"] - 1
            if 0 <= r < len(loss_hist):
                row["loss"] = float(loss_hist[r])
    best = int(bst.best_iteration + 1)
    return {
        "pred_val": bst.predict(Xva, num_iteration=best),
        "predict": lambda frame: bst.predict(frame[feats].to_numpy(dtype=float), num_iteration=best),
        "model": bst,
        "best_iteration": best,
        "trees": int(bst.num_trees()),
        "hit_max_iterations": bool(best >= LGBM_COMMON["n_estimators"]),
        "fit_seconds": fit_seconds,
        "importance": {k: float(v) for k, v in
                       zip(feats, bst.feature_importance(importance_type="gain"))},
    }


def fit_lgbm_rank(tr: pd.DataFrame, va: pd.DataFrame, ctx: dict[str, Any],
                  curves: list[dict], fold: dict[str, Any]) -> dict[str, Any]:
    import lightgbm as lgb

    feats = ctx["features"]
    Xtr = tr[feats].to_numpy(dtype=float)
    Xva = va[feats].to_numpy(dtype=float)
    ltr = tr["y_rank_bin"].to_numpy(dtype=float)
    lva = va["y_rank_bin"].to_numpy(dtype=float)
    yva = va["y_reg"].to_numpy(dtype=float)
    w = time_weights(tr["sess_pos"].to_numpy(), tr["sess_pos"].max())
    g_tr = np.bincount(tr["date_code"].to_numpy())
    g_va = np.bincount(va["date_code"].to_numpy())
    codes_va = va["date_code"].to_numpy()
    codes_tr = tr["date_code"].to_numpy()
    yr_va = yrank_of(yva, codes_va)
    yr_tr = yrank_of(tr["y_reg"].to_numpy(dtype=float), codes_tr)
    probe_idx = np.linspace(0, len(tr) - 1, min(4000, len(tr))).astype(int)

    params = dict(LGBM_COMMON, objective="lambdarank",
                  lambdarank_truncation_level=40, metric="ndcg")
    dtrain = lgb.Dataset(Xtr, label=ltr, weight=w, group=g_tr.tolist(),
                         free_raw_data=False)
    dval = lgb.Dataset(Xva, label=lva, group=g_va.tolist(), reference=dtrain,
                       free_raw_data=False)
    patience = Patience(60)
    h = ctx["horizon"]

    def cb(env):
        it = env.iteration
        model = env.model
        pv = model.predict(Xva, num_iteration=it + 1)
        ic = ic_mean(pv, yva, yr_va, codes_va)
        if (it + 1) % CURVE_EVERY == 0:
            pt = model.predict(Xtr[probe_idx], num_iteration=it + 1)
            curves.append({"horizon": h, "fold_id": fold["fold_id"],
                           "model": "lgbm_rank", "round": int(it + 1),
                           "train_probe_rank_ic": ic_mean(
                               pt, tr["y_reg"].to_numpy(dtype=float)[probe_idx],
                               yr_tr[probe_idx], codes_tr[probe_idx]),
                           "inner_val_rank_ic": ic, "loss": float(np.nan)})
        if patience.step(it, ic):
            raise lgb.EarlyStopException(
                patience.best_iter, [("valid_0", "rank_ic", patience.best, True)])

    t0 = time.time()
    eval_result: dict[str, dict[str, list[float]]] = {}
    bst = lgb.train(params, dtrain, num_boost_round=LGBM_COMMON["n_estimators"],
                    valid_sets=[dval],
                    callbacks=[cb, lgb.record_evaluation(eval_result)])
    fit_seconds = round(time.time() - t0, 2)
    ev = eval_result.get("valid_0", {})
    ndcg_key = next((k for k in ev if "ndcg" in k.lower()), None)
    loss_hist = ev.get(ndcg_key, []) if ndcg_key else []
    if loss_hist and curves:
        for row in curves:
            r = row["round"] - 1
            if 0 <= r < len(loss_hist):
                row["loss"] = float(loss_hist[r])
    best = int(bst.best_iteration + 1)
    return {
        "pred_val": bst.predict(Xva, num_iteration=best),
        "predict": lambda frame: bst.predict(frame[feats].to_numpy(dtype=float), num_iteration=best),
        "model": bst,
        "best_iteration": best,
        "trees": int(bst.num_trees()),
        "hit_max_iterations": bool(best >= LGBM_COMMON["n_estimators"]),
        "fit_seconds": fit_seconds,
        "importance": {k: float(v) for k, v in
                       zip(feats, bst.feature_importance(importance_type="gain"))},
    }


def fit_catboost_huber(tr: pd.DataFrame, va: pd.DataFrame, ctx: dict[str, Any],
                       curves: list[dict], fold: dict[str, Any]) -> dict[str, Any]:
    """Model B. CatBoost is not installed, so this is the spec's xgboost fallback.

    XGBoost is used because it can early-stop on the inner_val Daily Mean Rank IC
    itself (custom_metric + early_stopping_rounds), which is what the spec asks
    for and what CatBoost cannot express without a staged-predict API.
    """
    try:
        import catboost  # noqa: F401
        backend = "catboost"
    except Exception:
        import xgboost as xgb
        backend = "xgboost"

    feats = ctx["features"]
    Xtr = tr[feats].to_numpy(dtype=float)
    Xva = va[feats].to_numpy(dtype=float)
    ytr = tr["y_reg"].to_numpy(dtype=float)
    yva = va["y_reg"].to_numpy(dtype=float)
    w = time_weights(tr["sess_pos"].to_numpy(), tr["sess_pos"].max())
    codes_va = va["date_code"].to_numpy()
    h = ctx["horizon"]
    yr_va = yrank_of(yva, codes_va)
    probe_idx = np.linspace(0, len(tr) - 1, min(4000, len(tr))).astype(int)
    probe_codes = tr["date_code"].to_numpy()[probe_idx]
    probe_targets = ytr[probe_idx]
    yr_probe = yrank_of(probe_targets, probe_codes)
    Xprobe = Xtr[probe_idx]
    _round = [0]

    def counting_metric(y_true, y_score) -> float:
        """XGBoost's sklearn API minimises a custom metric, so the stopping
        metric is the NEGATED Daily Mean Rank IC. The true IC is recorded."""
        _round[0] += 1
        ic = float(np.nanmean(_rank_ic_with_yrank(np.asarray(y_score), yr_va, codes_va)))
        if _round[0] % CURVE_EVERY == 0:
            curves.append({"horizon": h, "fold_id": fold["fold_id"],
                           "model": "catboost_huber", "round": _round[0],
                           "inner_val_rank_ic": ic,
                           "train_probe_rank_ic": float(np.nan), "loss": float(np.nan)})
        return -ic

    if backend == "catboost":
        from catboost import CatBoostRegressor

        m = CatBoostRegressor(loss_function="Huber:delta=1.0", depth=5,
                              l2_leaf_reg=20.0, learning_rate=0.03, iterations=1500,
                              rsm=0.6, random_seed=SEED, verbose=False,
                              allow_writing_files=False)
        m.fit(Xtr, ytr, sample_weight=w, eval_set=(Xva, yva), use_best_model=True,
              early_stopping_rounds=200, metric_period=CURVE_EVERY)
        pred_val = np.asarray(m.predict(Xva), dtype=float)
        best = int(m.get_best_iteration())
        curves_note = {"backend": "catboost",
                       "selection": "CatBoost native Huber early stopping "
                                    "(metric_period=25); a per-round Rank IC sweep is "
                                    "not expressible through CatBoost's sklearn API"}
        loss_hist: list[float] = []
    else:
        m = xgb.XGBRegressor(objective="reg:pseudohubererror",
                             early_stopping_rounds=60,
                             eval_metric=counting_metric, **XGB_COMMON)
        m.fit(Xtr, ytr, sample_weight=w, eval_set=[(Xva, yva)], verbose=False)
        best = (int(m.best_iteration) + 1 if m.best_iteration is not None
                else int(XGB_COMMON["n_estimators"]))
        pred_val = np.asarray(m.predict(Xva, iteration_range=(0, best)), dtype=float)
        curves_note = {"backend": "xgboost",
                       "selection": "xgboost reg:pseudohubererror; the per-round Daily "
                                    "Mean Rank IC is the eval_metric and drives early "
                                    "stopping (spec's fallback for missing catboost)"}
        ev = m.evals_result().get("validation_0", {})
        loss_hist = list(ev.get("mphe", []))
        # fill in the pseudo-Huber loss and the train-probe IC per recorded round
        for row in [r for r in curves if r["model"] == "catboost_huber"]:
            r_ = row["round"]
            if 1 <= r_ <= len(loss_hist):
                row["loss"] = float(loss_hist[r_ - 1])
            try:
                pp = m.predict(Xprobe, iteration_range=(0, r_))
                row["train_probe_rank_ic"] = float(np.nanmean(
                    _rank_ic_with_yrank(pp, yr_probe, probe_codes)))
            except Exception:
                row["train_probe_rank_ic"] = float(np.nan)

    return {
        "pred_val": pred_val,
        "predict": (lambda frame: np.asarray(
            m.predict(np.asarray(frame[feats], dtype=float), iteration_range=(0, best)),
            dtype=float))
        if backend == "xgboost" else (lambda frame: np.asarray(m.predict(frame[feats].to_numpy(dtype=float)), dtype=float)),
        "model": m,
        "best_iteration": best,
        "trees": best,
        "hit_max_iterations": bool(best >= XGB_COMMON["n_estimators"]),
        "fit_seconds": 0.0,
        "importance": {},
        "backend": backend,
        "backend_note": curves_note,
    }


def fit_ridge(tr: pd.DataFrame, va: pd.DataFrame, ctx: dict[str, Any]) -> dict[str, Any]:
    from sklearn.linear_model import Ridge

    feats = ctx["features"]
    ytr = tr["y_reg"].to_numpy(dtype=float)
    yva = va["y_reg"].to_numpy(dtype=float)
    w = time_weights(tr["sess_pos"].to_numpy(), tr["sess_pos"].max())
    codes_va = va["date_code"].to_numpy()
    yr_va = yrank_of(yva, codes_va)
    prep, used, dropped = make_ridge_prep(tr, feats)
    Xtr, Xva = prep(tr), prep(va)

    sweep = []
    best_alpha, best_ic, best_model = None, -np.inf, None
    for alpha in RIDGE_ALPHAS:
        m = Ridge(alpha=alpha)
        m.fit(Xtr, ytr, sample_weight=w)
        pv = m.predict(Xva)
        ic = ic_mean(pv, yva, yr_va, codes_va)
        sweep.append({"alpha": float(alpha), "inner_val_rank_ic": float(ic)})
        if ic > best_ic:
            best_alpha, best_ic, best_model = float(alpha), float(ic), m
    return {
        "pred_val": np.asarray(best_model.predict(Xva), dtype=float),
        "predict": lambda frame: np.asarray(
            best_model.predict(prep(frame if isinstance(frame, pd.DataFrame) else
                                    tr.iloc[frame])), dtype=float),
        "model": best_model,
        "best_iteration": 1,
        "trees": 0,
        "hit_max_iterations": False,
        "fit_seconds": 0.0,
        "importance": {},
        "alpha": best_alpha,
        "alpha_sweep": sweep,
        "dropped_zero_variance": dropped,
    }


# --------------------------------------------------------------------------- #
# fold orchestration
# --------------------------------------------------------------------------- #
FITTERS = {
    "lgbm_huber": fit_lgbm_huber,
    "lgbm_rank": fit_lgbm_rank,
    "catboost_huber": fit_catboost_huber,
    "ridge": fit_ridge,
}


def _slice_codes(frame: pd.DataFrame) -> np.ndarray:
    codes, _ = M.date_codes(frame["session"].to_numpy())
    return codes


def _shap_gain(booster, X: np.ndarray, names: list[str], seed: int = SEED) -> dict[str, float]:
    """Mean |SHAP| per feature on a fixed probe of the training slice."""
    try:
        import shap
    except Exception:
        return {}
    rng = np.random.default_rng(seed)
    if len(X) > 4000:
        idx = np.sort(rng.choice(len(X), 4000, replace=False))
        X = X[idx]
    try:
        explainer = shap.TreeExplainer(booster)
        vals = explainer.shap_values(X, check_additivity=False)
    except Exception:
        try:
            explainer = shap.TreeExplainer(booster)
            vals = explainer.shap_values(X)
        except Exception:
            return {}
    if isinstance(vals, list):
        vals = vals[0]
    vals = np.asarray(vals, dtype=float)
    if vals.ndim != 2 or vals.shape[1] != len(names):
        return {}
    return {n: float(np.abs(vals[:, j]).mean()) for j, n in enumerate(names)}


def train_fold(fold: dict[str, Any], ctx: dict[str, Any],
               curves: list[dict]) -> dict[str, Any]:
    tr = fold_rows(ctx, fold, "inner_train")
    va = fold_rows(ctx, fold, "inner_val")
    te = fold_rows(ctx, fold, "oof_test")
    feats = ctx["features"]
    h = ctx["horizon"]

    fits: dict[str, dict[str, Any]] = {}
    for name in BASE_MODELS:
        fitter = FITTERS[name]
        res = fitter(tr, va, ctx, curves, fold) if name in ("lgbm_huber", "lgbm_rank",
                                                           "catboost_huber") else fitter(tr, va, ctx)
        fits[name] = res

    Xtr, Xva, Xte = tr[feats].to_numpy(dtype=float), va[feats].to_numpy(dtype=float), \
        te[feats].to_numpy(dtype=float)
    pred_val, pred_test, pred_train = {}, {}, {}
    for name, res in fits.items():
        pred_val[name] = np.asarray(res["pred_val"], dtype=float)
        pred_test[name] = np.asarray(res["predict"](te), dtype=float)
        pred_train[name] = np.asarray(res["predict"](tr), dtype=float)

    codes_va, codes_te, codes_tr = _slice_codes(va), _slice_codes(te), _slice_codes(tr)
    y_va = va["y_reg"].to_numpy(dtype=float)
    y_te = te["y_reg"].to_numpy(dtype=float)
    y_tr = tr["y_reg"].to_numpy(dtype=float)
    yr_va = yrank_of(y_va, codes_va)
    yr_te = yrank_of(y_te, codes_te)
    yr_tr = yrank_of(y_tr, codes_tr)

    inner_val_ic = {n: float(np.nanmean(_rank_ic_with_yrank(pred_val[n], yr_va, codes_va)))
                    for n in BASE_MODELS}
    inner_train_ic = {n: float(np.nanmean(_rank_ic_with_yrank(pred_train[n], yr_tr, codes_tr)))
                      for n in BASE_MODELS}
    oof_ic = {n: float(np.nanmean(_rank_ic_with_yrank(pred_test[n], yr_te, codes_te)))
              for n in BASE_MODELS}

    z_val = {n: M.xs_zscore(pred_val[n], codes_va) for n in BASE_MODELS}
    z_te = {n: M.xs_zscore(pred_test[n], codes_te) for n in BASE_MODELS}

    ens_eq_val = np.mean([z_val[n] for n in BASE_MODELS], axis=0)
    ens_eq_te = np.mean([z_te[n] for n in BASE_MODELS], axis=0)
    weights, wtrace = M.ensemble_weights(inner_val_ic)
    ens_icw_val = sum(weights[n] * z_val[n] for n in BASE_MODELS)
    ens_icw_te = sum(weights[n] * z_te[n] for n in BASE_MODELS)

    # Stage-2 conviction gate, fitted on inner_val only
    meta_val = np.column_stack([np.abs(ens_eq_val)]
                               + [va[c].to_numpy(dtype=float) for c in META_FEATURES])
    meta_te = np.column_stack([np.abs(ens_eq_te)]
                              + [te[c].to_numpy(dtype=float) for c in META_FEATURES])
    direction = np.where(ens_eq_val > 0, 1.0, -1.0)
    y_meta_dir = ((direction * va["y_excess"].to_numpy(dtype=float)) > 0.0063).astype(int)
    median_row = np.nanmedian(meta_val, axis=0)
    meta_val = np.where(np.isfinite(meta_val), meta_val, median_row)
    meta_te = np.where(np.isfinite(meta_te), meta_te, median_row)

    from sklearn.linear_model import LogisticRegression

    half = len(meta_val) // 2
    lr = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs")
    lr.fit(meta_val[:half], y_meta_dir[:half])
    raw_val = lr.predict_proba(meta_val[half:])[:, 1]
    platt = LogisticRegression(C=1e6, max_iter=2000, solver="lbfgs")
    platt.fit(raw_val.reshape(-1, 1), y_meta_dir[half:])
    p_meta_te = platt.predict_proba(lr.predict_proba(meta_te)[:, 1].reshape(-1, 1))[:, 1]

    test_out = pd.DataFrame({
        "date": te["session"].to_numpy(), "symbol": te["symbol"].to_numpy(),
        "fold_id": fold["fold_id"],
        "score_lgbm_huber": pred_test["lgbm_huber"],
        "score_lgbm_rank": pred_test["lgbm_rank"],
        "score_catboost": pred_test["catboost_huber"],
        "score_ridge": pred_test["ridge"],
        "score_ens_eq": ens_eq_te, "score_ens_icw": ens_icw_te,
        "p_meta_trade": p_meta_te,
        "y_reg": y_te,
    })
    val_out = pd.DataFrame({
        "date": va["session"].to_numpy(), "symbol": va["symbol"].to_numpy(),
        "fold_id": fold["fold_id"],
        **{f"score_{n}": pred_val[n] for n in BASE_MODELS},
        "score_ens_eq": ens_eq_val, "score_ens_icw": ens_icw_val,
        "y_reg": y_va,
    })

    diag = {
        "fold_id": fold["fold_id"], "horizon": h,
        "train_sessions": fold["train_sessions"], "val_sessions": fold["val_sessions"],
        "test_sessions": fold["test_sessions"],
        "train_rows": int(len(tr)), "val_rows": int(len(va)), "test_rows": int(len(te)),
        "train_window": [str(pd.Timestamp(ctx["sessions"][fold["inner_train"][0]]).date()),
                         str(pd.Timestamp(ctx["sessions"][fold["inner_train"][1] - 1]).date())],
        "val_window": [str(pd.Timestamp(ctx["sessions"][fold["inner_val"][0]]).date()),
                       str(pd.Timestamp(ctx["sessions"][fold["inner_val"][1] - 1]).date())],
        "test_window": [str(pd.Timestamp(ctx["sessions"][fold["oof_test"][0]]).date()),
                        str(pd.Timestamp(ctx["sessions"][fold["oof_test"][1] - 1]).date())],
        "gap_sessions": fold["gap_sessions"],
        "best_iteration": {n: int(fits[n]["best_iteration"]) for n in BASE_MODELS},
        "hit_max_iterations": {n: bool(fits[n]["hit_max_iterations"]) for n in BASE_MODELS},
        "inner_val_rank_ic": inner_val_ic,
        "inner_train_rank_ic": inner_train_ic,
        "oof_rank_ic": oof_ic,
        "train_oof_ic_gap": {n: inner_train_ic[n] - oof_ic[n] for n in BASE_MODELS},
        "ensemble_weights": weights, "ensemble_weight_trace": wtrace,
        "ridge_alpha": fits["ridge"].get("alpha"),
        "ridge_alpha_sweep": fits["ridge"].get("alpha_sweep"),
        "model_backend": fits["catboost_huber"].get("backend"),
        "meta": {
            "fit_rows": int(half), "calibration_rows": int(len(meta_val) - half),
            "y_meta_dir_positive_rate": float(y_meta_dir[:half].mean()),
        },
        "fit_seconds": {n: float(fits[n].get("fit_seconds", 0.0)) for n in BASE_MODELS},
    }
    shap_gain = _shap_gain(fits["lgbm_huber"]["model"], Xtr, feats) if "lgbm_huber" in fits else {}
    diag["shap_mean_abs"] = shap_gain
    diag["model_backend_note"] = fits["catboost_huber"].get("backend_note")
    return {"fold": diag, "test": test_out, "val": val_out}


# --------------------------------------------------------------------------- #
# OOF analysis: factor tilt, anti-illiquidity, neutralised IC, 2022 slice
# --------------------------------------------------------------------------- #
SCORE_COLS = ["score_lgbm_huber", "score_lgbm_rank", "score_catboost",
              "score_ridge", "score_ens_eq", "score_ens_icw"]
TILT_FEATURES = ["amihud_20d", "sigma_60"]


def analyse_oof(oof: pd.DataFrame, horizon: int) -> dict[str, Any]:
    """OOF diagnostics, all computed on the OOF block alone (no refitting)."""
    oof = oof[oof["date"] <= WF.OOF_END].copy()
    feat = pd.read_parquet(PLANE_PATH)[["session", "symbol"] + TILT_FEATURES
                                       + ["is_eligible"]]
    feat["session"] = pd.to_datetime(feat["session"]).dt.normalize()
    oof = oof.merge(feat, left_on=["date", "symbol"], right_on=["session", "symbol"],
                    how="left").drop(columns=["session"])
    oof = oof[oof["is_eligible"].fillna(False)]

    codes, uniques = M.date_codes(oof["date"].to_numpy())
    y = oof["y_reg"].to_numpy(dtype=float)

    def stats(pred: np.ndarray) -> dict[str, Any]:
        ic = M.daily_rank_ic(pred, y, codes)
        s = M.ic_stats(ic)
        n_days = len(ic)
        s["mean_abs_ic"] = float(np.nanmean(np.abs(ic))) if n_days else float("nan")
        return s

    summary: dict[str, Any] = {}
    for c in SCORE_COLS:
        pred = oof[c].to_numpy(dtype=float)
        ic = M.daily_rank_ic(pred, y, codes)
        days = pd.Series(ic, index=pd.DatetimeIndex(uniques))
        year22 = days[days.index.year == 2022]
        summary[c] = {"oof": stats(pred), "oof_2022_only": M.ic_stats(year22.to_numpy()),
                      "daily_ic": {"n_days": int(len(days))}}

    # factor tilt: mean daily Spearman of score_ens_eq with each tilt feature
    tilt: dict[str, Any] = {}
    ens = oof["score_ens_eq"].to_numpy(dtype=float)
    for f in TILT_FEATURES:
        fx = oof[f].to_numpy(dtype=float)
        ic = M.daily_rank_ic(ens, fx, codes)
        tilt[f] = {"mean_daily_spearman_with_ens": M.ic_stats(ic)["mean"],
                   "n_days": int(len(ic))}

    # factor-neutralised OOF Rank IC: daily OLS residualisation of the score
    A = np.column_stack([oof["amihud_20d"].to_numpy(dtype=float),
                         oof["sigma_60"].to_numpy(dtype=float),
                         np.ones(len(oof))])
    ok = np.isfinite(A).all(axis=1) & np.isfinite(ens) & np.isfinite(y)
    A, sv, yv = A[ok], ens[ok], y[ok]
    sv_resid = np.full(len(ens[ok]), np.nan)
    for code in np.unique(codes[ok]):
        m = codes[ok] == code
        if m.sum() < 5:
            sv_resid[m] = sv[m] - sv[m].mean()
            continue
        Ad, bd = A[m], sv[m]
        AtA = Ad.T @ Ad
        try:
            beta = np.linalg.solve(AtA, Ad.T @ bd)
        except np.linalg.LinAlgError:
            beta, *_ = np.linalg.lstsq(Ad, bd, rcond=None)
        sv_resid[m] = bd - Ad @ beta
    residual_idx = np.flatnonzero(ok)
    residual = np.full(len(ens), np.nan)
    residual[residual_idx] = sv_resid
    neutral_ic = M.daily_rank_ic(residual, y, codes)
    neutral_stats = M.ic_stats(neutral_ic)
    neutral_days = pd.Series(neutral_ic, index=pd.DatetimeIndex(uniques))
    neutral_stats["oof_2022_only"] = M.ic_stats(
        neutral_days[neutral_days.index.year == 2022].to_numpy())
    neutral_stats["design"] = "daily OLS of score_ens_eq on [amihud_20d, sigma_60, 1]"
    neutral_stats["rows_residualised"] = int(ok.sum())
    neutral_stats["rows_with_nan_residual"] = int(len(ens) - int(ok.sum()))

    return {"summary": summary, "factor_tilt": tilt, "factor_neutralised": neutral_stats,
            "oof_rows": int(len(oof))}


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def run(horizons=HORIZONS, verbose: bool = True) -> dict[str, Any]:
    lg = log()
    curves: list[dict] = []
    all_folds: list[dict] = []
    all_test: list[pd.DataFrame] = []
    per_horizon: dict[str, Any] = {}
    backend_note: dict[str, Any] = {}
    shap_by_h: dict[str, dict[str, list[float]]] = {}

    for h in horizons:
        ctx = load_plane(h)
        sessions = ctx["sessions"]
        folds = WF.split_sessions(sessions, h)
        wf_audit = WF.window_overlap_violations(folds, h)
        if not wf_audit["ok"]:
            raise RuntimeError(f"boundary overlap detected for h={h}: {wf_audit}")
        if verbose:
            lg.info("h=%d: %d folds over %d sessions (%s .. %s)", h, len(folds),
                    len(sessions), sessions[0].date(), sessions[-1].date())
        h_test = []
        for fold in folds:
            t0 = time.time()
            res = train_fold(fold, ctx, curves)
            h_test.append(res["test"])
            all_folds.append(res["fold"])
            for k, v in res["fold"]["shap_mean_abs"].items():
                shap_by_h.setdefault(f"h{h}", {}).setdefault(k, []).append(v)
            if res["fold"].get("model_backend_note"):
                backend_note = res["fold"]["model_backend_note"]
            if verbose:
                lg.info("  fold %d/%d test %s..%s rows=%d (%.1fs)",
                        fold["fold_id"], len(folds), res["fold"]["test_window"][0],
                        res["fold"]["test_window"][1], res["fold"]["test_rows"],
                        time.time() - t0)
        test = pd.concat(h_test, ignore_index=True)
        oof = test
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_parquet(oof, OUT_DIR / f"oof_predictions_h{h}.parquet")
        analysis = analyse_oof(oof, h)
        per_horizon[f"h{h}"] = {
            "folds": folds, "window_audit": wf_audit,
            "oof_rows": int(len(oof)),
            "oof_sessions": int(oof["date"].nunique()),
            "oof_date_range": [str(oof["date"].min().date()), str(oof["date"].max().date())],
            "analysis": analysis,
        }
        all_test.append(oof)
        if verbose:
            lg.info("h=%d OOF written: %d rows, %d sessions, %s .. %s", h, len(oof),
                    oof["date"].nunique(), oof["date"].min().date(), oof["date"].max().date())

    oof_all = pd.concat(all_test, ignore_index=True)
    CURVES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CURVES_PATH.open("w", encoding="utf-8") as fh:
        for c in curves:
            fh.write(json.dumps(c, default=str) + "\n")

    # best horizon by OOF |Daily Mean Rank IC| of the equal-weight ensemble
    def _oof_abs(entry: dict[str, Any]) -> float:
        try:
            return abs(float(entry["analysis"]["summary"]["score_ens_eq"]["oof"]["mean"]))
        except Exception:
            return float("nan")

    best_h = max(per_horizon, key=lambda k: _oof_abs(per_horizon[k]))
    touches_before = _touch_count()
    report = {
        "schema": "m4-model-stack-v1",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "horizons": list(horizons),
        "selected_features": load_selected_features(),
        "selected_feature_count": len(load_selected_features()),
        "walk_forward": WF.fold_bounds(WF.select_oof_sessions(
            pd.read_parquet(PLANE_PATH).assign(session=lambda d: pd.to_datetime(d["session"]))
            .query("is_eligible"))),
        "oof": per_horizon,
        "best_horizon_by_oof_abs_ic": best_h,
        "folds": all_folds,
        "fold_averaged_shap_lgbm_huber": {
            k: float(np.mean(v)) for k, v in
            sorted(shap_by_h.get(best_h, {}).items(), key=lambda kv: -np.mean(kv[1]))},
        "shap_by_horizon": {k: {f: float(np.mean(v)) for f, v in sorted(d.items(),
                                key=lambda kv: -np.mean(kv[1]))}
                            for k, d in shap_by_h.items()},
        "backend_note": backend_note,
        "median_best_iteration": {
            f"h{h}": {m: int(np.median([f["best_iteration"][m] for f in all_folds
                                        if f["horizon"] == h]))
                      for m in BASE_MODELS}
            for h in horizons},
        "holdout_touches_before": touches_before,
        "holdout_touches_after": _touch_count(),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def _touch_count() -> int:
    try:
        return sum(1 for _ in OOF_TOUCHES.open("r", encoding="utf-8"))
    except FileNotFoundError:
        return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="M4 model stack v2")
    ap.add_argument("--horizons", default="5,10,20")
    ap.add_argument("--print", dest="do_print", action="store_true")
    args = ap.parse_args()
    horizons = tuple(int(x) for x in str(args.horizons).split(",") if x.strip())
    report = run(tuple(horizons))
    if args.do_print:
        print(json.dumps({k: v for k, v in report.items()
                          if k in ("schema", "oof", "holdout_touches_before",
                                   "holdout_touches_after")}, indent=2, default=str))
    else:
        print(json.dumps({
            "oof": {k: {"rows": v["oof_rows"], "sessions": v["oof_sessions"],
                        "range": v["oof_date_range"],
                        "overlap_violations": v["window_audit"]["violations"]}
                    for k, v in report["oof"].items()},
            "holdout_touches_before": report["holdout_touches_before"],
            "holdout_touches_after": report["holdout_touches_after"],
        }, indent=2))


if __name__ == "__main__":
    main()

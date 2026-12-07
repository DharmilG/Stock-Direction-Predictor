"""M5: institutional evaluation suite for the v2 model stack.

Everything here is computed strictly on the frozen M4 out-of-fold block
(2022-01-06 .. 2025-11-28): no retraining, no refitting, and nothing on or after
2025-12-01 is ever read.

The suite produces the numbers the G1-G5 gates are judged on:

  * daily Rank IC with Newey-West HAC t-stats and non-overlapping h-day IC
  * factor tilt (amihud_20d, sigma_60) and factor-neutralised Rank IC
  * 5-quintile monotonicity of realised excess and raw returns
  * year-by-year and India-VIX-regime breakdowns
  * 3-class classification diagnostics against balanced y_cls3
  * Diebold-Mariano vs the frozen v1 baseline and a momentum baseline
  * Deflated Sharpe Ratio and Combinatorial Purged CV overfitting probability
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..models import v2_metrics as M
from ..validation import v2_walk_forward as WF

OOF_DIR = ROOT / "data" / "v2"
TARGETS_PATH = ROOT / "data" / "v2" / "targets_v2.parquet"
FEATURES_PATH = ROOT / "data" / "v2" / "features_v2.parquet"
V1_PRED_PATH = ROOT / "results" / "predictions.parquet"
V1_BASELINE = ROOT / "results" / "v1_baseline_frozen.json"
VIX_PATH = ROOT / "data" / "raw_v2" / "IDX_INDIAVIX_DAILY.parquet"

HORIZONS = (5, 10, 20)
CANDIDATES = ["score_ens_3m", "score_ridge", "score_catboost", "score_ens_icw"]
ACTIVE_BASE = ["score_lgbm_huber", "score_catboost", "score_ridge"]
TILT_FEATURES = ["amihud_20d", "sigma_60"]
COST_2X_BPS = 63.0
V1_MCC = 0.0372
TRADING_DAYS = 252.0
MIN_DSR_DAYS = 900            # a DSR trial needs a real series, not a 51-day artefact


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def newey_west_t(series: np.ndarray, maxlags: int) -> dict[str, float]:
    """Newey-West HAC t-statistic for the mean of a time series.

    Bartlett weights (1 - l/(L+1)), maxlags = h for an h-day return horizon,
    which is the standard lag length when the observations overlap.
    """
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"mean": float("nan"), "t_stat": float("nan"), "n": int(n),
                "hac_var": float("nan"), "std": float("nan")}
    xc = x - x.mean()
    gamma0 = float(np.mean(xc * xc))
    lrv = gamma0
    for lag in range(1, max(1, int(maxlags)) + 1):
        w = 1.0 - lag / (maxlags + 1.0)
        g = float(np.mean(xc[lag:] * xc[:-lag]))
        lrv += 2.0 * w * g
    lrv = max(lrv, 1e-18)
    mean = float(x.mean())
    se = math.sqrt(lrv / n)
    t = mean / se if se > 0 else float("nan")
    return {"mean": mean, "t_stat": t, "n": int(n), "hac_var": float(lrv),
            "std": float(x.std(ddof=1)), "se": float(se), "maxlags": int(maxlags)}


def nonoverlapping_ic(ic: np.ndarray, h: int) -> dict[str, Any]:
    """Statistical properties of the h-day, non-overlapping sub-samples.

    Averaging over all h phase offsets (0..h-1) uses every trading day exactly
    once across the h passes, so the reported number is not a single arbitrary
    offset's luck.
    """
    ic = np.asarray(ic, dtype=float)
    ic = ic[np.isfinite(ic)]
    h = int(h)
    means, tstats = [], []
    for offset in range(h):
        sub = ic[offset::h]
        if len(sub) < 3:
            continue
        means.append(float(sub.mean()))
        sd = sub.std(ddof=1)
        tstats.append(float(sub.mean() / (sd / math.sqrt(len(sub)))) if sd > 0 else float("nan"))
    if not means:
        return {"mean": float("nan"), "t_stat": float("nan"), "n_offsets": 0,
                "phase_means": []}
    return {
        "mean": float(np.mean(means)),
        "t_stat": float(np.nanmean(tstats)),
        "n_offsets": len(means),
        "phase_means": means,
        "per_offset_min": float(np.min(means)),
        "per_offset_max": float(np.max(means)),
    }


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, maxlags: int) -> dict[str, float]:
    """DM test on the loss differential d = e1 - e2 (Newey-West corrected)."""
    d = np.asarray(e1, dtype=float) - np.asarray(e2, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return {"stat": float("nan"), "p_value": float("nan"), "n": int(len(d))}
    dc = d - d.mean()
    T = len(d)
    lrv = float(np.mean(dc * dc))
    for lag in range(1, max(1, int(maxlags)) + 1):
        w = 1.0 - lag / (maxlags + 1.0)
        lrv += 2.0 * w * float(np.mean(dc[lag:] * dc[:-lag]))
    lrv = max(lrv, 1e-18)
    denom = math.sqrt(lrv)
    # the t-statistic is on the mean of d, never on the demeaned copy
    stat = float(d.mean()) * math.sqrt(T) / denom if denom > 0 else float("nan")
    from scipy.stats import norm

    return {"stat": float(stat), "p_value": float(2 * norm.sf(abs(stat))), "n": int(T),
            "mean_differential": float(d.mean()), "maxlags": int(maxlags)}


def deflated_sharpe_ratio(trial_sharpes: list[float], best_idx: int, n_obs: int) -> dict[str, float]:
    """Bailey/Lopez de Prado Deflated Sharpe Ratio.

    trial_sharpes are the annualised Sharpes of every configuration tried, so
    the selected best is judged against the distribution the search produced.
    """
    sr = np.asarray([s for s in trial_sharpes if np.isfinite(s)], dtype=float)
    n = len(sr)
    if n < 2 or n_obs < 10:
        return {"dsr": float("nan"), "p_value": float("nan"), "n_trials": int(n)}
    sr_best = float(sr[best_idx]) if 0 <= best_idx < n else float(sr.max())
    sr_mean = float(sr.mean())
    # unbiased cross-sectional variance of the trial Sharpes
    var = float(sr.var(ddof=1)) * n / (n - 1.0)
    gamma = 0.5772156649015329
    from scipy.stats import norm

    def _expected_max(n_trials: int) -> float:
        return ((1 - gamma) * norm.ppf(1 - 1.0 / n_trials)
                + gamma * norm.ppf(1 - 1.0 / (n_trials * math.e)))

    sr0 = math.sqrt(max(var, 1e-18)) * (n / (n - 1.0)) * _expected_max(n)
    skew_term = 0.0
    kurt_term = 0.0
    try:
        vals = np.asarray(trial_sharpes, dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) >= 8:
            m = vals.mean()
            sd = vals.std(ddof=1)
            if sd > 0:
                centred = (vals - m) / sd
                skew_term = float(np.mean(centred ** 3))
                kurt_term = float(np.mean(centred ** 4))
    except Exception:
        pass
    denom = math.sqrt(max(1.0 - skew_term * sr_best + (kurt_term - 1.0) / 4.0 * sr_best ** 2,
                          1e-12))
    z = (sr_best - sr0) * math.sqrt(max(n_obs - 1, 1)) / denom
    from scipy.stats import norm as _norm

    d = _norm.cdf(z)
    return {"dsr": float(d), "p_value": float(1.0 - d), "n_trials": int(n),
            "best_sharpe": sr_best, "expected_sharpe_under_null": float(sr0),
            "trial_sharpe_mean": sr_mean, "trial_sharpe_std": math.sqrt(var),
            "z": float(z), "skew": skew_term, "kurtosis": kurt_term}


def pbo_cpcv(returns: np.ndarray, n_blocks: int = 8, max_combinations: int = 128
             ) -> dict[str, Any]:
    """Combinatorial Symmetric Purged CV probability of backtest overfitting.

    Each column of `returns` is one configuration's daily OOF return series. For
    every way of splitting the timeline into in-sample and out-of-sample halves,
    the trial that looks best in-sample is located in the out-of-sample ranking;
    PBO is how often it lands in the OOS worse half.
    """
    from itertools import combinations

    T, N = returns.shape
    if N < 2 or T < 4 * n_blocks:
        return {"pbo": float("nan"), "n_trials": int(N), "n_blocks": int(n_blocks),
                "n_combinations": 0}
    blocks = np.array_split(np.arange(T), n_blocks)
    total = math.comb(n_blocks, n_blocks // 2)
    combos = list(combinations(range(n_blocks), n_blocks // 2))
    if len(combos) > max_combinations:
        step = max(1, len(combos) // max_combinations)
        combos = combos[::step]
    worse = 0
    n_done = 0
    ranks: list[float] = []
    for test_blocks in combos:
        test_idx = np.concatenate([blocks[i] for i in test_blocks])
        train_idx = np.concatenate([blocks[i] for i in range(n_blocks)
                                    if i not in test_blocks])
        is_sr = returns[train_idx].mean(axis=0) / np.where(
            returns[train_idx].std(axis=0, ddof=1) > 0,
            returns[train_idx].std(axis=0, ddof=1), np.nan)
        oos_sr = returns[test_idx].mean(axis=0) / np.where(
            returns[test_idx].std(axis=0, ddof=1) > 0,
            returns[test_idx].std(axis=0, ddof=1), np.nan)
        if not np.isfinite(is_sr).any() or not np.isfinite(oos_sr).any():
            continue
        cand = np.nanargmax(is_sr)
        order = np.argsort(np.argsort(oos_sr))
        r = float(order[cand] + 1) / float(np.isfinite(oos_sr).sum())
        ranks.append(r)
        if r < 0.5:
            worse += 1
        n_done += 1
    if not n_done:
        return {"pbo": float("nan"), "n_trials": int(N), "n_blocks": int(n_blocks),
                "n_combinations": 0}
    return {"pbo": float(worse / n_done), "n_trials": int(N),
            "n_blocks": int(n_blocks), "n_combinations": int(n_done),
            "possible_combinations": int(total),
            "mean_oos_rank_of_is_best": float(np.mean(ranks))}


# --------------------------------------------------------------------------- #
# classification helpers
# --------------------------------------------------------------------------- #
def multiclass_mcc(cm: np.ndarray) -> float:
    """Multiclass Matthews correlation from a K x K confusion matrix."""
    t_k = cm.sum(axis=1).astype(float)      # actual class totals
    p_k = cm.sum(axis=0).astype(float)      # predicted class totals
    c = float(np.trace(cm))
    s = float(cm.sum())
    num = c * s - float((p_k * t_k).sum())
    den = math.sqrt(max(
        (s ** 2 - float((p_k ** 2).sum())) * (s ** 2 - float((t_k ** 2).sum())), 1e-18))
    return float(num / den) if den > 0 else float("nan")


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           n_classes: int = 3) -> dict[str, Any]:
    cm = np.zeros((n_classes, n_classes), dtype=float)
    for a, b in zip(y_true.astype(int), y_pred.astype(int)):
        cm[a, b] += 1
    out: dict[str, Any] = {"confusion_matrix": cm.tolist(),
                           "support": cm.sum(axis=1).astype(int).tolist()}
    row_norm = np.divide(cm, cm.sum(axis=1, keepdims=True), out=np.zeros_like(cm),
                         where=cm.sum(axis=1, keepdims=True) > 0)
    out["confusion_matrix_row_pct"] = (row_norm * 100).round(3).tolist()
    names = ["DOWN", "FLAT", "UP"][:n_classes]
    per = {}
    for i, name in enumerate(names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        per[name] = {"precision": float(prec), "recall": float(rec), "f1": float(f1),
                     "support": int(cm[i, :].sum()), "predicted": int(cm[:, i].sum())}
    out["per_class"] = per
    out["macro_precision"] = float(np.mean([per[n]["precision"] for n in names]))
    out["macro_recall"] = float(np.mean([per[n]["recall"] for n in names]))
    out["macro_f1"] = float(np.mean([per[n]["f1"] for n in names]))
    weights = np.array([per[n]["support"] for n in names], dtype=float)
    weights = weights / weights.sum() if weights.sum() else weights
    out["weighted_f1"] = float(np.sum(weights * [per[n]["f1"] for n in names]))
    out["mcc"] = multiclass_mcc(cm)
    # active directional accuracy on non-flat predictions / non-flat actuals
    nonflat_pred = np.isin(y_pred, [0, 2])
    nonflat_true = np.isin(y_true, [0, 2])
    traded = nonflat_pred & nonflat_true
    if traded.sum():
        hits = int((y_true[traded] == y_pred[traded]).sum())
        out["active_traded_rows"] = int(traded.sum())
        out["active_directional_precision"] = float(hits / traded.sum())
        cm_a = np.zeros((2, 2), dtype=float)
        m = {0: 0, 2: 1}
        for a, b in zip(y_true[traded], y_pred[traded]):
            cm_a[m[int(a)], m[int(b)]] += 1
        out["active_confusion_matrix"] = cm_a.tolist()
        out["active_binary_mcc"] = multiclass_mcc(cm_a)
    else:
        out["active_traded_rows"] = 0
        out["active_directional_precision"] = float("nan")
        out["active_binary_mcc"] = float("nan")
    # precision restricted to each directional call
    for cls in (0, 2):
        mask = y_pred == cls
        out[f"precision_when_pred_{names[cls]}"] = float(
            (y_true[mask] == cls).mean()) if mask.sum() > 0 else float("nan")
        out[f"coverage_{names[cls]}"] = float(mask.mean())
    out["trade_coverage_pct"] = float(nonflat_pred.mean())
    out["nonflat_true_share"] = float(nonflat_true.mean())
    return out


def calibration_bits(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if len(p) < 50:
        return {"brier": float("nan"), "ece": float("nan"), "bins": []}
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    rows = []
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            rows.append({"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]),
                         "n": 0, "mean_p": None, "win_rate": None})
            continue
        mp, wy = float(p[m].mean()), float(y[m].mean())
        ece += m.mean() * abs(mp - wy)
        rows.append({"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]),
                     "n": int(m.sum()), "mean_p": mp, "win_rate": wy})
    return {"brier": brier, "ece": float(ece), "bins": rows, "n": int(len(p))}


# --------------------------------------------------------------------------- #
# data assembly
# --------------------------------------------------------------------------- #
def load_eval_frame(horizon: int, candidate_cols: list[str]) -> pd.DataFrame:
    oof = pd.read_parquet(OOF_DIR / f"oof_predictions_h{horizon}.parquet")
    oof["date"] = pd.to_datetime(oof["date"]).dt.normalize()
    targets = pd.read_parquet(TARGETS_PATH)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    keep = ["session", "symbol", "is_eligible", f"y_excess_h{horizon}",
            f"r_raw_h{horizon}", f"y_cls3_h{horizon}", f"dq_quarantined_h{horizon}"]
    t = targets[keep].rename(columns={
        "session": "date",
        f"y_excess_h{horizon}": "y_excess",
        f"r_raw_h{horizon}": "r_raw",
        f"y_cls3_h{horizon}": "y_cls3",
        f"dq_quarantined_h{horizon}": "quarantined",
    })
    feats = pd.read_parquet(FEATURES_PATH)
    feats["session"] = pd.to_datetime(feats["session"]).dt.normalize()
    f = feats[["session", "symbol"] + TILT_FEATURES + ["sigma_20", "india_vix_level"]]
    f = f.rename(columns={"session": "date"})
    frame = oof.merge(t, on=["date", "symbol"], how="inner").merge(
        f, on=["date", "symbol"], how="left")
    frame = frame[frame["is_eligible"] & frame["y_excess"].notna()
                  & ~frame["quarantined"].fillna(False).astype(bool)]
    frame = frame[frame["date"] <= WF.OOF_END]
    frame = frame.sort_values(["date", "symbol"]).reset_index(drop=True)
    return frame


def add_ens_3m(frame: pd.DataFrame) -> pd.DataFrame:
    """Daily cross-sectional mean of the z-scored active trio (no lgbm_rank)."""
    codes, _ = M.date_codes(frame["date"].to_numpy())
    z = {c: M.xs_zscore(np.nan_to_num(frame[c].to_numpy(dtype=float), nan=0.0), codes)
         for c in ACTIVE_BASE}
    frame = frame.copy()
    frame["score_ens_3m"] = np.nanmean([z[c] for c in ACTIVE_BASE], axis=0)
    return frame


def load_vix_regime(dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, float]:
    """India VIX level per date and the Low/High regime split at the median.

    Only forward-filled, max 2 sessions, exactly as M3 built it.
    """
    v = pd.read_parquet(VIX_PATH)
    v.index = pd.DatetimeIndex(pd.to_datetime(v.index)).tz_localize(None)
    dates = pd.DatetimeIndex(dates)
    s = pd.Series(pd.to_numeric(v["close"], errors="coerce").to_numpy(dtype=float),
                  index=v.index)
    s = s.reindex(dates).ffill(limit=2)
    out = pd.DataFrame({"date": dates, "india_vix_level": s.to_numpy()})
    med = float(np.nanmedian(out["india_vix_level"]))
    out["vix_regime"] = np.where(out["india_vix_level"] >= med, "High", "Low")
    return out, med


# --------------------------------------------------------------------------- #
# per-signal block: quintiles, tilt, regimes, classification
# --------------------------------------------------------------------------- #
def quintile_table(frame: pd.DataFrame, score: str, h: int) -> dict[str, Any]:
    """Daily 5-quintile ladder on the eligible cross-section."""
    g = frame[frame[score].notna() & frame["y_excess"].notna()]
    if g.empty:
        return {}
    part = pd.DataFrame({"date": g["date"].to_numpy(),
                         "score": g[score].to_numpy(dtype=float),
                         "y_excess": g["y_excess"].to_numpy(dtype=float),
                         "r_raw": g["r_raw"].to_numpy(dtype=float)})
    part["bucket"] = np.ceil(part.groupby("date")["score"].rank(pct=True) * 5.0)
    part["bucket"] = part["bucket"].clip(1, 5).astype(int)
    rows = []
    for b in range(1, 6):
        sel = part[part["bucket"] == b]
        rows.append({
            "bucket": b, "n": int(len(sel)),
            "mean_y_excess": float(sel["y_excess"].mean()),
            "mean_y_excess_bps_per_period": float(sel["y_excess"].mean() * 1e4),
            "mean_r_raw": float(sel["r_raw"].mean()),
            "mean_r_raw_bps_per_period": float(sel["r_raw"].mean() * 1e4),
            "mean_r_raw_bps_annualised": float(sel["r_raw"].mean() * 1e4 * (TRADING_DAYS / h)),
            "hit_rate": float((sel["y_excess"] > 0).mean()),
        })
    q5q1 = rows[4]["mean_y_excess"] - rows[0]["mean_y_excess"]
    q5q1_raw = rows[4]["mean_r_raw"] - rows[0]["mean_r_raw"]
    # monotonicity across the 5 pooled buckets: Spearman(bucket, realised excess)
    sc = part["bucket"].astype(float).rank().to_numpy()
    yy = part["y_excess"].astype(float).rank().to_numpy()
    ok = np.isfinite(sc) & np.isfinite(yy)
    sc, yy = sc[ok], yy[ok]
    mono = float(np.corrcoef(sc, yy)[0, 1]) if sc.std() > 0 and yy.std() > 0 else float("nan")
    means = [r["mean_y_excess"] for r in rows]
    return {
        "buckets": rows,
        "q5_minus_q1_bps_per_period": float(q5q1 * 1e4),
        "q5_minus_q1_bps_annualised": float(q5q1 * 1e4 * (TRADING_DAYS / h)),
        "q5_minus_q1_raw_bps_per_period": float(q5q1_raw * 1e4),
        "q5_minus_q1_raw_bps_annualised": float(q5q1_raw * 1e4 * (TRADING_DAYS / h)),
        "spearman_monotonicity": mono,
        "staircase_monotone": bool(all(means[i] < means[i + 1] for i in range(4))),
        "round_trip_cost_bps": COST_2X_BPS,
        "spread_over_cost_x": float((q5q1 * 1e4) / COST_2X_BPS) if COST_2X_BPS else float("nan"),
    }


def tilt_and_neutral(frame: pd.DataFrame, score: str) -> dict[str, Any]:
    """Daily correlation with the two tilt features plus neutralised Rank IC."""
    out: dict[str, Any] = {}
    for f in TILT_FEATURES:
        d = frame[frame[score].notna() & frame[f].notna()]
        if d.empty:
            out[f] = {"mean_daily_spearman": float("nan"), "n_days": 0}
            continue
        codes, _ = M.date_codes(d["date"].to_numpy())
        icf = M.daily_rank_ic(d[score].to_numpy(dtype=float),
                              d[f].to_numpy(dtype=float), codes)
        out[f] = {"mean_daily_spearman": float(np.nanmean(icf)),
                  "n_days": int(len(icf))}
    d = frame[frame[score].notna() & frame["y_excess"].notna()].copy()
    for f in TILT_FEATURES:
        d[f] = pd.to_numeric(d[f], errors="coerce")
    d = d.dropna(subset=TILT_FEATURES + ["y_excess"])
    if d.empty:
        out["neutralised"] = {"ic_mean": float("nan")}
        return out
    resid = np.full(len(d), np.nan)
    A_base = np.column_stack([d[f].to_numpy(dtype=float) for f in TILT_FEATURES]
                             + [np.ones(len(d))])
    codes, _ = M.date_codes(d["date"].to_numpy())
    y = d["y_excess"].to_numpy(dtype=float)
    yc = d[score].to_numpy(dtype=float)
    for c in np.unique(codes):
        m = codes == c
        if m.sum() < 8:
            resid[m] = yc[m] - yc[m].mean()
            continue
        A = A_base[m]
        try:
            beta = np.linalg.solve(A.T @ A, A.T @ yc[m])
        except np.linalg.LinAlgError:
            beta, *_ = np.linalg.lstsq(A, yc[m], rcond=None)
        resid[m] = yc[m] - A @ beta
    icn = M.daily_rank_ic(resid, y, codes)
    st = M.ic_stats(icn)
    # A score that is a linear copy of the factors leaves a residual at the
    # level of floating-point noise. Ranking that would report numerical dust
    # as alpha, so the neutral IC is set to zero and flagged.
    resid_scale = float(np.nanstd(resid))
    score_scale = float(np.nanstd(yc))
    degenerate = bool(not np.isfinite(resid_scale) or resid_scale <= 1e-9 * max(score_scale, 1e-18))
    out["neutralised"] = {
        "ic_mean": 0.0 if degenerate else st["mean"],
        "icir": 0.0 if degenerate else st["icir"],
        "n_days": st["n_days"],
        "rows_residualised": int(len(d)),
        "residual_is_numerically_zero": degenerate,
        "residual_std": resid_scale,
        "score_std": score_scale,
        "design": "daily OLS of the score on [" + ", ".join(TILT_FEATURES) + ", 1]",
        "newey_west_t": (0.0 if degenerate else newey_west_t(icn, 5)["t_stat"]),
    }
    return out


def _rank_cut(rank_pct: pd.Series, top_bottom: float) -> np.ndarray:
    """Exact top/bottom q% by count, so 10 of 10 names is one name on each side.

    Using a fractional threshold instead would treat the 9th decile point as
    part of the top decile whenever the cross-section is exactly 10 names.
    """
    n = len(rank_pct)
    q = max(1, int(round(n * top_bottom)))
    order = rank_pct.argsort().to_numpy()
    pred = np.ones(n, dtype=float)
    pred[order[:q]] = 0.0                              # worst q names are DOWN
    pred[order[n - q:]] = 2.0                          # best q names are UP
    return pred


def active_precision(frame: pd.DataFrame, score: str, h: int,
                     top_bottom: float = 0.10) -> dict[str, Any]:
    """Directional precision on the Top/Bottom q% policy (default 10%)."""
    g = frame[frame[score].notna() & frame["y_cls3"].notna()].copy()
    if g.empty:
        return {}
    out_parts = []
    for d, sub in g.groupby("date", sort=False):
        pred = _rank_cut(sub[score].rank(pct=True, method="first"), top_bottom)
        out_parts.append(pd.DataFrame({"y_cls3": sub["y_cls3"].to_numpy(dtype=float),
                                       "pred": pred}))
    allp = pd.concat(out_parts, ignore_index=True)
    return classification_metrics(allp["y_cls3"].to_numpy(dtype=float),
                                  allp["pred"].to_numpy(dtype=float))


def signal_block(frame: pd.DataFrame, h: int, score: str) -> dict[str, Any]:
    codes, uniques = M.date_codes(frame["date"].to_numpy())
    y = frame["y_excess"].to_numpy(dtype=float)
    pred = frame[score].to_numpy(dtype=float)
    ic = M.daily_rank_ic(pred, y, codes)
    st = M.ic_stats(ic)
    dates = pd.DatetimeIndex(uniques)
    per_year = {}
    for yr in sorted({int(d.year) for d in dates}):
        sub = ic[[int(d.year) == yr for d in dates]]
        per_year[int(yr)] = {"ic_mean": float(np.nanmean(sub)),
                             "n_days": int(len(sub)),
                             "t_stat": newey_west_t(sub, h)["t_stat"],
                             "positive_days": int((sub > 0).sum())}
    vix, med = load_vix_regime(dates)
    regime_map = dict(zip(vix["date"], vix["vix_regime"]))
    row_regime = pd.Series(frame["date"].map(regime_map))
    regimes = {}
    for reg in ("Low", "High"):
        sub_frame = frame[row_regime.to_numpy() == reg]
        if sub_frame.empty:
            regimes[reg] = {"ic_mean": float("nan"), "n_days": 0}
            continue
        c2, _ = M.date_codes(sub_frame["date"].to_numpy())
        ic2 = M.daily_rank_ic(sub_frame[score].to_numpy(dtype=float),
                              sub_frame["y_excess"].to_numpy(dtype=float), c2)
        q = quintile_table(sub_frame, score, h)
        act = active_precision(sub_frame, score, h, top_bottom=0.10)
        regimes[reg] = {
            "ic_mean": float(np.nanmean(ic2)), "n_days": int(len(ic2)),
            "q5_minus_q1_bps_per_period": q.get("q5_minus_q1_bps_per_period"),
            "active_directional_precision": act.get("active_directional_precision"),
        }
    return {
        "score": score, "horizon": h,
        "rank_ic": {
            "mean": st["mean"], "icir_daily": st["icir"], "t_stat_daily": st["t_stat"],
            "n_days": st["n_days"], "std": st["std"],
            "pct_days_positive": float(np.nanmean(ic > 0)),
            "annualised_non_overlapping_icir": (
                float(st["icir"] * math.sqrt(TRADING_DAYS / h))
                if np.isfinite(st["icir"]) else float("nan")),
            "newey_west_t": newey_west_t(ic, h)["t_stat"],
            "non_overlapping": nonoverlapping_ic(ic, h),
        },
        "factor_tilt": tilt_and_neutral(frame, score),
        "quintiles": quintile_table(frame, score, h),
        "per_year": per_year,
        "vix_regime": regimes,
        "vix_median": med,
    }


def policies_block(frame: pd.DataFrame, h: int, score: str,
                   meta_threshold: float = 0.55) -> dict[str, Any]:
    """Policy A (30/40/30) and Policy B (top/bottom 10%, plus the gated variant)."""
    g = frame[frame[score].notna() & frame["y_cls3"].notna()].copy()
    if g.empty:
        return {}
    y = g["y_cls3"].to_numpy(dtype=float)

    # Policy A: exact 30/40/30 by count, per date
    preds_a, preds_b, preds_bg = [], [], []
    pg = pd.to_numeric(g["p_meta_trade"], errors="coerce")
    for d, sub in g.groupby("date", sort=False):
        order = sub[score].rank(pct=True, method="first").argsort().to_numpy()
        n = len(sub)
        a = np.ones(n, dtype=float)
        q30 = max(1, int(round(n * 0.30)))
        a[order[:q30]] = 0.0
        a[order[n - q30:]] = 2.0
        preds_a.append(a)
        b = _rank_cut(sub[score].rank(pct=True, method="first"), 0.10)
        preds_b.append(b)
        pg_sub = pg.loc[sub.index].to_numpy(dtype=float)
        bg = np.ones(n, dtype=float)
        hot = pg_sub >= meta_threshold
        bg[np.asarray(b == 2.0) & hot] = 2.0
        bg[np.asarray(b == 0.0) & hot] = 0.0
        preds_bg.append(bg)
    policy_a = classification_metrics(y, np.concatenate(preds_a))
    policy_b = classification_metrics(y, np.concatenate(preds_b))
    policy_bg = classification_metrics(y, np.concatenate(preds_bg))

    # Calibration is evaluated on the SAME rows the gated policy trades on: the
    # Policy-B active rows. Scoring all rows gives every flat row a win of 0
    # (0 * y_excess is not > 0) and reports a calibration error that belongs to
    # the 80% of rows the policy never trades.
    pb = np.concatenate(preds_b)
    active = pb != 1
    pg_active = pg.to_numpy(dtype=float)[active]
    win_active = (np.where(pb[active] == 2, 1.0, -1.0)
                  * g["y_excess"].to_numpy(dtype=float)[active] > 0).astype(float)
    cal = calibration_bits(pg_active, win_active)
    cal["rows_scored"] = int(active.sum())
    cal["rows_total"] = int(len(y))
    cal["note"] = ("Policy-B active rows only (top/bottom 10%); the flat rows the "
                   "policy never trades are excluded")
    # calibrated gated metrics at the thresholds the policy is tuned on
    gated = {}
    for thr in (0.52, 0.54, 0.55):
        mask = pg.to_numpy(dtype=float) >= thr
        pred = np.where(mask & (pb == 2), 2.0, np.where(mask & (pb == 0), 0.0, 1.0))
        m = classification_metrics(y, pred)
        gated[f"threshold_{thr:.2f}"] = {
            "active_directional_precision": m["active_directional_precision"],
            "active_binary_mcc": m["active_binary_mcc"],
            "trade_coverage_pct": m["trade_coverage_pct"],
            "active_traded_rows": m["active_traded_rows"],
        }
    cal["calibrated_policy_b_gated"] = gated
    return {"policy_a_matched_30_40_30": policy_a,
            "policy_b_top_bottom_10pct": policy_b,
            "policy_b_gated_on_meta": policy_bg,
            "meta_threshold": meta_threshold,
            "calibration_of_p_meta_trade": cal}


def baselines_block(frame: pd.DataFrame, h: int, score: str) -> dict[str, Any]:
    """DM test against the frozen v1 predictions and a 20-day momentum baseline."""
    codes, dates = M.date_codes(frame["date"].to_numpy())
    y = frame["y_excess"].to_numpy(dtype=float)
    pred = frame[score].to_numpy(dtype=float)
    ic_v2 = M.daily_rank_ic(pred, y, codes)

    # momentum baseline: ret_20d_vol, sign-stable, same cross-section
    mom = frame["ret_20d_vol"].to_numpy(dtype=float) if "ret_20d_vol" in frame.columns else None
    if mom is None:
        feats = pd.read_parquet(FEATURES_PATH)[["session", "symbol", "ret_20d_vol"]]
        feats["session"] = pd.to_datetime(feats["session"]).dt.normalize()
        feats = feats.rename(columns={"session": "date"})
        merged = frame[["date", "symbol"]].merge(feats, on=["date", "symbol"], how="left")
        mom = merged["ret_20d_vol"].to_numpy(dtype=float)
    ok = np.isfinite(mom) & np.isfinite(y)
    if ok.any():
        ic_mom = M.daily_rank_ic(mom, y, codes)
    else:
        ic_mom = np.array([])

    # v1 baseline: per-day cross-sectional IC of p_up against realised_return
    out: dict[str, Any] = {}
    try:
        v1 = pd.read_parquet(V1_PRED_PATH).reset_index(drop=True)
        v1["timestamp"] = pd.to_datetime(v1["timestamp"]).dt.normalize()
        v1["symbol"] = v1["symbol"].astype(str).str.replace(".NS", "", regex=False)
        keep = v1[["timestamp", "symbol", "p_up", "realized_return"]].rename(
            columns={"timestamp": "date", "realized_return": "v1_ret"})
        j = frame[["date", "symbol"]].merge(keep, on=["date", "symbol"], how="left")
        ic_v1 = M.daily_rank_ic(j["p_up"].to_numpy(dtype=float),
                                j["v1_ret"].to_numpy(dtype=float), codes)
        both = np.isfinite(ic_v1) & np.isfinite(ic_v2)
        n_both = int(np.count_nonzero(both))
        if n_both > 20:
            # lower "loss" = higher IC, so the loss differential is -IC
            dm = diebold_mariano(-ic_v2[both], -ic_v1[both], h)
            dm["v2_ic_mean"] = float(np.nanmean(ic_v2[both]))
            dm["v1_ic_mean"] = float(np.nanmean(ic_v1[both]))
            overlap_dates = pd.DatetimeIndex([d for d, okk in
                                              zip(dates, both) if okk])
            dm["overlap_start"] = str(overlap_dates[0].date())
            dm["overlap_end"] = str(overlap_dates[-1].date())
            dm["overlap_days"] = n_both
            dm["universe"] = "NIFTY 50 overlap (v1 predictions)"
            out["vs_v1_baseline"] = dm
    except Exception as exc:                                    # pragma: no cover
        out["vs_v1_baseline"] = {"error": str(exc)}
    if len(ic_mom) and np.isfinite(ic_mom).sum() > 20:
        out["vs_ret_20d_vol_momentum"] = diebold_mariano(-ic_v2, -ic_mom, h)
        out["vs_ret_20d_vol_momentum"]["v2_ic_mean"] = float(np.nanmean(ic_v2))
        out["vs_ret_20d_vol_momentum"]["momentum_ic_mean"] = float(np.nanmean(ic_mom))
    else:
        out["vs_ret_20d_vol_momentum"] = {"error": "momentum baseline unavailable"}
    return out


# --------------------------------------------------------------------------- #
# trial grid for the overfitting statistics
# --------------------------------------------------------------------------- #
def trial_return_series(frame: pd.DataFrame, score: str, policy: str,
                         meta_threshold: float = 0.55) -> np.ndarray:
    """Daily return of one trial: the policy's spread between its two tails.

    Deliberately cost-free and cost-agnostic: DSR and PBO ask whether the
    ranking is stable, which is a question about the signal, not about fees.
    """
    g = frame[frame[score].notna() & frame["y_excess"].notna()].copy()
    dates = pd.DatetimeIndex(sorted(g["date"].unique()))
    out = np.full(len(dates), np.nan)
    idx = {d: i for i, d in enumerate(dates)}
    if g.empty:
        return out
    r = g.groupby("date")[score].rank(pct=True)
    if policy == "A":
        hi, lo = 0.70, 0.30
    elif policy == "B":
        hi, lo = 0.90, 0.10
    else:
        hi, lo = 0.90, 0.10
    top = (r >= hi).to_numpy()
    bot = (r <= lo).to_numpy()
    if policy == "B_gated":
        pg = pd.to_numeric(g["p_meta_trade"], errors="coerce").to_numpy(dtype=float) >= meta_threshold
        top &= pg
        bot &= pg
    ye = g["y_excess"].to_numpy(dtype=float)
    dd = g["date"].to_numpy()
    for d, i in idx.items():
        m = dd == d
        t, b = m & top, m & bot
        if t.sum() and b.sum():
            out[i] = float(ye[t].mean() - ye[b].mean())
    return out


def overfitting_block(frames: dict[int, pd.DataFrame],
                      daily_net_returns: dict[str, pd.Series] | None = None) -> dict[str, Any]:
    """DSR and combinatorial purged CV.

    If realized daily net backtest returns are supplied they are used and the
    trial is judged on one clock: the Sharpe is mean/std of the DAILY series x
    sqrt(252), with no horizon scaling, and any series shorter than
    MIN_DSR_DAYS is skipped and logged rather than fed to DSR. Without them the
    cost-free spread returns fall back to the M6 grid, which is why M6.5 keeps
    the honest numbers in v2_backtest_m65.honest_overfitting instead.
    """
    if daily_net_returns:
        clean = {k: v.dropna() for k, v in daily_net_returns.items()
                 if len(v.dropna()) >= MIN_DSR_DAYS}
        skipped = {k: int(len(v.dropna())) for k, v in daily_net_returns.items()
                   if k not in clean}
        if not clean:
            return {"n_trials": 0, "skipped": skipped,
                    "reason": f"no trial with at least {MIN_DSR_DAYS} daily observations"}
        common = None
        for v in clean.values():
            common = v.index if common is None else common.intersection(v.index)
        common = pd.DatetimeIndex(sorted(common))
        mat = np.vstack([v.reindex(common).to_numpy(dtype=float)
                         for v in clean.values()]).T
        mat = np.where(np.isfinite(mat), mat, 0.0)
        sharpes = [float(mat[:, j].mean() / mat[:, j].std(ddof=1) * math.sqrt(TRADING_DAYS))
                   for j in range(mat.shape[1])]
        best = int(np.argmax(sharpes))
        return {
            "n_trials": len(clean), "skipped": skipped,
            "trial_names": list(clean), "trial_days": int(mat.shape[0]),
            "annualised_sharpes": dict(zip(clean, sharpes)),
            "pbo": E_pbo(mat) if False else pbo_cpcv(mat, n_blocks=8),
            "deflated_sharpe_ratio": deflated_sharpe_ratio(sharpes, best, mat.shape[0]),
            "definition": "realized daily net backtest returns, n_days >= "
                          f"{MIN_DSR_DAYS}, Sharpe = mean/std x sqrt(252); no horizon "
                          "scaling and no sparse gated artifacts",
        }
    trials: list[dict[str, Any]] = []
    series: list[np.ndarray] = []
    for h in (5, 10, 20):
        frame = frames[h]
        for score in CANDIDATES:
            for policy in ("A", "B", "B_gated"):
                s = trial_return_series(frame, score, policy)
                if not np.isfinite(s).any():
                    continue
                n_days = int(np.isfinite(s).sum())
                if n_days < MIN_DSR_DAYS:
                    continue
                mu, sd = float(np.nanmean(s)), float(np.nanstd(s, ddof=1))
                # these are h-day spread returns, so the daily-clock Sharpe is
                # sqrt(252/h), never sqrt(252)
                sharpe = mu / sd * math.sqrt(TRADING_DAYS / h) if sd > 0 else float("nan")
                trials.append({"score": score, "horizon": h, "policy": policy,
                               "sharpe": sharpe, "mean_daily": mu, "std": sd,
                               "n_days": n_days,
                               "note": "cost-free h-day spread; see "
                                       "v2_backtest_m65.honest_overfitting for the "
                                       "realized-return version"})
                series.append(s)
    if not trials:
        return {"n_trials": 0, "n_trials_skipped_short_series": int(sum(
            1 for h in (5, 10, 20) for sc in CANDIDATES for p in ("A", "B", "B_gated")
            if int(np.isfinite(trial_return_series(frames[h], sc, p)).sum()) < MIN_DSR_DAYS)),
            "min_dsr_days": MIN_DSR_DAYS}
    intended = 4 * 3 * 3
    mat = np.vstack([np.where(np.isfinite(s), s, 0.0) for s in series]).T
    best = int(np.nanargmax([t["sharpe"] for t in trials]))
    n_obs = trials[best]["n_days"]
    dsr = deflated_sharpe_ratio([t["sharpe"] for t in trials], best, n_obs)
    pbo = pbo_cpcv(mat, n_blocks=8)
    skipped = []
    seen = {(t["score"], t["horizon"], t["policy"]) for t in trials}
    for score in CANDIDATES:
        for h in HORIZONS:
            for policy in ("A", "B", "B_gated"):
                if (score, h, policy) not in seen:
                    skipped.append({"score": score, "horizon": h, "policy": policy,
                                    "reason": "no day had both tails populated"})
    return {
        "n_trials": len(trials),
            "n_trials_skipped_short_series": int(sum(
                1 for h in (5, 10, 20) for sc in CANDIDATES for p in ("A", "B", "B_gated")
                if int(np.isfinite(trial_return_series(frames[h], sc, p)).sum()) < MIN_DSR_DAYS)),
            "min_dsr_days": MIN_DSR_DAYS,
        "n_trials_intended": intended,
        "n_trials_skipped": len(skipped),
        "skipped_trials": skipped,
        "n_trials_definition": "4 candidates x 3 horizons x 3 policies "
                               "(A matched 30/40/30, B top/bottom 10%, B gated on "
                               "p_meta_trade >= 0.55)",
        "trials": trials,
        "best_trial": trials[best],
        "deflated_sharpe_ratio": dsr,
        "pbo": pbo,
        "n_obs_per_trial": int(n_obs),
    }


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run_eval() -> dict[str, Any]:
    frames: dict[int, pd.DataFrame] = {}
    for h in HORIZONS:
        frames[h] = add_ens_3m(load_eval_frame(h, CANDIDATES))
    signals: dict[str, Any] = {}
    for h in HORIZONS:
        for score in CANDIDATES:
            signals[f"h{h}::{score}"] = signal_block(frames[h], h, score)

    # best candidate per horizon, then the diagnostics that need a single signal
    best: dict[str, str] = {}
    for h in HORIZONS:
        best[f"h{h}"] = max(CANDIDATES,
                            key=lambda s: abs(signals[f"h{h}::{s}"]["rank_ic"]["mean"]))
    classification: dict[str, Any] = {}
    for h in HORIZONS:
        classification[f"h{h}"] = {
            "score": best[f"h{h}"],
            "signals": {score: policies_block(frames[h], h, score)
                        for score in CANDIDATES},
        }
    baselines: dict[str, Any] = {}
    for h in HORIZONS:
        baselines[f"h{h}"] = baselines_block(frames[h], h, best[f"h{h}"])
    overfit = overfitting_block(frames)

    report = {
        "schema": "m5-eval-v1",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "oof_span": ["2022-01-06", "2025-11-28"],
        "holdout_seal": {"note": "no date >= 2025-12-01 was read",
                         "holdout_touches_lines": _touch_count()},
        "candidates": CANDIDATES,
        "active_base_models": ACTIVE_BASE,
        "ens_3m_definition": "daily cross-sectional mean of the z-scored "
                             "[lgbm_huber, score_catboost, score_ridge]",
        "lgbm_rank_excluded_reason": "inverted at h=5 (OOF IC -0.00754) and flat "
                                     "at h=10/h=20 (-0.00023/-0.00078)",
        "rows_per_horizon": {f"h{h}": int(len(frames[h])) for h in HORIZONS},
        "signals": signals,
        "best_score_per_horizon": best,
        "classification": classification,
        "baselines_dm": baselines,
        "overfitting": overfit,
        "v1_reference": {"mcc": V1_MCC,
                         "directional_precision_when_model_takes_direction": 0.5132107123599544},
    }
    return report


def _touch_count() -> int:
    p = ROOT / "results" / "holdout_touches.jsonl"
    try:
        return sum(1 for _ in p.open("r", encoding="utf-8"))
    except FileNotFoundError:
        return 0


def best_of(report: dict[str, Any], h: int) -> str:
    """The candidate with the highest |OOF Rank IC| at one horizon."""
    return report["best_score_per_horizon"][f"h{h}"]
"""M6.7: ONE-SHOT SEALED HOLDOUT CONFIRMATION (2025-12-01 .. 2026-12-04).

This is the only module in the programme allowed to read a date on or after
2025-12-01, and it reads it exactly once, for the frozen champion only. No
hyperparameter is searched, no feature is edited, no candidate is shopped and
there is no retry: whatever the numbers are, they are reported.

The deployment picture is mirrored, not simulated:

  * quarterly production walk-forward: every 63 holdout sessions the model is
    retrained on an expanding window with the exact M4 feature set, the exact
    M4 purge + embargo (h + 5 sessions on BOTH the inner_train -> inner_val and
    the inner_val -> holdout boundaries), the exact M4 two-year-half-life decay
    and the exact M4 model specs,
  * the champion score is 0.70 * z(ridge_h20) + 0.30 * z(ens_3m_h5), then a
    strictly backward 5-day EMA seeded from the final 20 pre-holdout OOF days
    so the first holdout week carries no cold-start jump,
  * the holdout is scored once and graded against the pre-registered criteria
    H1-H5, and the single official touch is appended to
    results/holdout_touches.jsonl with the champion config's SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..backtest import v2_backtest as B
from ..backtest import v2_backtest_m65 as M65
from ..evaluation import v2_eval as E
from ..models import v2_metrics as M
from ..validation import v2_walk_forward as WF

FEATURES = ROOT / "data" / "v2" / "features_v2.parquet"
TARGETS = ROOT / "data" / "v2" / "targets_v2.parquet"
M4_H5 = ROOT / "data" / "v2" / "oof_predictions_h5.parquet"
M4_H20 = ROOT / "data" / "v2" / "oof_predictions_h20.parquet"
CHAMPION_CFG = ROOT / "config" / "champion_v2.yaml"
SELECTED_FEATURES = ROOT / "config" / "features_v2_selected.yaml"
VERDICT = ROOT / "results" / "v2_holdout_verdict.json"
VERDICT_MD = ROOT / "results" / "v2_holdout_verdict.md"
HOLDOUT_PRED = ROOT / "data" / "v2" / "holdout_predictions_champion.parquet"
TOUCHES = ROOT / "results" / "holdout_touches.jsonl"

HOLDOUT_START = pd.Timestamp("2025-12-01")
OOF_END = WF.OOF_END
HOLIZONS = (5, 20)
EMA_SPAN = 5
EMA_SEED_SESSIONS = 20
W_H20, W_H5 = 0.70, 0.30

# the frozen champion's pre-registered pass/fail bars
CRITERIA = {
    "H1": "Daily Mean Rank IC >= +0.015 AND Factor-Neutralized IC > 0.00",
    "H2": "Q5 - Q1 spread > +30 bps per 20d period (Q5 > Q1)",
    "H3": "Policy B Active Directional Precision >= 51.5% AND Active Binary MCC > 0.03",
    "H4": "netted_K15_1.0x beats EW NIFTY 200 (Excess CAGR > 0%, IR > 0) AND "
          "netted_K15_1.5x Excess CAGR > -1.0%",
    "H5": "long_short_decile_1.0x Gross CAGR > 0%",
}


# --------------------------------------------------------------------------- #
# context: the M4 feature set over the whole pre-holdout + holdout era
# --------------------------------------------------------------------------- #
def selected_features() -> list[str]:
    import yaml

    cfg = yaml.safe_load(SELECTED_FEATURES.read_text(encoding="utf-8"))
    return list(cfg["features_v2"])


def load_ctx(h: int) -> dict[str, Any]:
    """One row per (session, symbol) with the M4 features and the h targets."""
    feats = selected_features()
    plane = pd.read_parquet(FEATURES)
    plane["session"] = pd.to_datetime(plane["session"]).dt.normalize()
    targets = pd.read_parquet(TARGETS)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    t = targets[["session", "symbol", "is_eligible", f"dq_quarantined_h{h}",
                 f"y_reg_h{h}", f"y_excess_h{h}", f"y_rank_bin_h{h}",
                 "open", "median_20d_turnover_inr"]].rename(
        columns={f"dq_quarantined_h{h}": "quarantined", f"y_reg_h{h}": "y_reg",
                 f"y_excess_h{h}": "y_excess", f"y_rank_bin_h{h}": "y_rank_bin"})
    df = plane.drop(columns=["is_eligible"], errors="ignore").merge(
        t, on=["session", "symbol"], how="inner")
    df = df[df["is_eligible"] & df["y_reg"].notna()]
    df = df[~df["quarantined"].fillna(False).astype(bool)]
    df = df.sort_values(["session", "symbol"]).reset_index(drop=True)
    sessions = pd.DatetimeIndex(sorted(df["session"].unique()))
    pos = {s: i for i, s in enumerate(sessions)}
    df["sess_pos"] = df["session"].map(pos).astype(int)
    df["date_code"] = M.date_codes(df["session"].to_numpy())[0]
    df["sigma"] = pd.to_numeric(df["sigma_20"], errors="coerce").fillna(0.005).clip(lower=0.005)
    return {"df": df, "features": feats, "sessions": sessions, "horizon": h}


def holdout_folds(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    """Four quarterly folds across the holdout era, with the M4 purge structure."""
    sessions = ctx["sessions"]
    hold = sessions[sessions >= HOLDOUT_START]
    if len(hold) == 0:
        return []
    start = sessions.get_loc(hold[0])
    gap = WF.purge_gap(ctx["horizon"])
    folds = []
    k = 0
    while True:
        f0 = start + k * 63
        if f0 >= len(sessions):
            break
        f1 = min(f0 + 63, len(sessions))
        val_end = f0 - gap
        val_start = val_end - WF.INNER_VAL_SESSIONS
        train_end = val_start - gap
        folds.append({
            "fold_id": k, "inner_train": (0, train_end),
            "inner_val": (val_start, val_end), "holdout_fold": (f0, f1),
            "gap_sessions": gap, "train_sessions": int(train_end),
            "val_sessions": int(val_end - val_start), "test_sessions": int(f1 - f0),
            "train_window": [str(sessions[0].date()), str(sessions[train_end - 1].date())],
            "val_window": [str(sessions[val_start].date()), str(sessions[val_end - 1].date())],
            "holdout_window": [str(sessions[f0].date()), str(sessions[f1 - 1].date())],
        })
        k += 1
    return folds


def boundary_audit(folds: list[dict[str, Any]]) -> dict[str, Any]:
    """Zero tolerance: no label window may cross either boundary of any fold."""
    h = None
    viol = []
    checked = 0
    for f in folds:
        if h is None:
            h = f["gap_sessions"] - WF.PURGE_EXTRA
        for name, earlier_end, later_start in (
                ("inner_train|inner_val", f["inner_train"][1], f["inner_val"][0]),
                ("inner_val|holdout", f["inner_val"][1], f["holdout_fold"][0])):
            if earlier_end == 0:
                continue
            checked += 1
            _, window_end = WF.label_window(earlier_end - 1, h)
            later_start_window, _ = WF.label_window(later_start, h)
            if window_end >= later_start_window:
                viol.append({"fold_id": f["fold_id"], "boundary": name,
                             "window_end": int(window_end),
                             "later_window_start": int(later_start_window)})
    return {"horizon": h, "separations_checked": int(checked), "folds": len(folds),
            "violations": len(viol), "ok": len(viol) == 0, "detail": viol}


# --------------------------------------------------------------------------- #
# per-fold walk-forward training (M4 specs, M4 feature set, no tuning)
# --------------------------------------------------------------------------- #
def fit_fold(fold: dict[str, Any], ctx: dict[str, Any], model: str):
    """Train one M4 model on [0, fold boundary) and score the holdout fold."""
    from stockml.models import v2_train_m65 as T65

    df = ctx["df"]
    span = lambda part: df[(df["sess_pos"] >= part[0]) & (df["sess_pos"] < part[1])]
    tr, va, te = span(fold["inner_train"]), span(fold["inner_val"]), span(fold["holdout_fold"])
    if model == "ridge":
        res = T65.fit_ridge(tr, va, ctx, ctx["features"], "ridge")
    elif model == "lgbm_huber":
        res = T65.fit_lgbm(tr, va, ctx, ctx["features"], T65.LGBM_H5, [], fold, "lgbm_huber")
    elif model == "catboost_huber":
        res = T65.fit_xgb(tr, va, ctx, ctx["features"], [], fold, "catboost_huber")
    else:
        raise ValueError(model)
    pred = np.asarray(res["predict"](te), dtype=float)
    return pd.DataFrame({"session": te["session"].to_numpy(),
                         "symbol": te["symbol"].to_numpy(),
                         "fold_id": fold["fold_id"],
                         f"score_{model}": pred,
                         "y_reg": te["y_reg"].to_numpy(dtype=float),
                         "y_excess": te["y_excess"].to_numpy(dtype=float),
                         "y_rank_bin": te["y_rank_bin"].to_numpy(dtype=float)}), res


def holdout_scores(ctx_h: dict[str, Any], models: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    """All holdout scores for one horizon, folded across the 4 quarterly folds."""
    folds = holdout_folds(ctx_h)
    audit = boundary_audit(folds)
    if not audit["ok"]:
        raise RuntimeError(f"holdout boundary overlap at h={ctx_h['horizon']}: {audit}")
    parts, diags = [], []
    for fold in folds:
        per_model = {}
        diag_row = {"fold_id": fold["fold_id"], "holdout_window": fold["holdout_window"],
                    "train_window": fold["train_window"], "val_window": fold["val_window"],
                    "train_sessions": fold["train_sessions"],
                    "test_sessions": fold["test_sessions"], "models": {}}
        for model in models:
            part, res = fit_fold(fold, ctx_h, model)
            per_model[model] = part
            diag_row["models"][model] = {"best_iteration": int(res["best_iteration"]),
                                         "rows": int(len(part))}
        base = per_model[models[0]][["session", "symbol", "y_reg", "y_excess", "y_rank_bin"]].copy()
        for m, part in per_model.items():
            base = base.merge(part[["session", "symbol", f"score_{m}"]],
                              on=["session", "symbol"], how="left")
        parts.append(base)
        diags.append(diag_row)
    return pd.concat(parts, ignore_index=True), {"folds": diags, "audit": audit}


def build_champion(sc20: pd.DataFrame, sc5: pd.DataFrame) -> pd.DataFrame:
    """0.70 * z(h20) + 0.30 * z(h5), blended on the daily cross-section."""
    a = sc20[["session", "symbol", "score_ridge"]].rename(columns={"score_ridge": "s20"})
    b = sc5[["session", "symbol", "score_ens_3m"]].rename(columns={"score_ens_3m": "s5"})
    m = a.merge(b, on=["session", "symbol"], how="inner")
    codes, _ = M.date_codes(m["session"].to_numpy())
    z20 = M.xs_zscore(m["s20"].to_numpy(dtype=float), codes)
    z5 = M.xs_zscore(m["s5"].to_numpy(dtype=float), codes)
    m["score_champion_raw"] = W_H20 * z20 + W_H5 * z5
    return m


def seed_from_oof(holdout_raw: pd.DataFrame) -> pd.DataFrame:
    """Seed the EMA with the final 20 pre-holdout OOF days, then run the EMA.

    The seed comes from the frozen M4 OOF scores on sessions <= 2025-11-28 only,
    so the first holdout week is a continuation, never a cold start, and no
    future value is ever used.
    """
    o5 = pd.read_parquet(M4_H5)
    o5["date"] = pd.to_datetime(o5["date"]).dt.normalize()
    o20 = pd.read_parquet(M4_H20)
    o20["date"] = pd.to_datetime(o20["date"]).dt.normalize()
    codes5, _ = M.date_codes(o5["date"].to_numpy())
    ens5 = M.xs_zscore(np.nanmean([M.xs_zscore(o5[c].to_numpy(dtype=float), codes5)
                                   for c in E.ACTIVE_BASE], axis=0), codes5)
    z20 = M.xs_zscore(o20["score_ridge"].to_numpy(dtype=float),
                      M.date_codes(o20["date"].to_numpy())[0])
    # the two horizons do not share a row count (h20 needs 21 more sessions), so
    # the seed is built on the inner join, exactly like the holdout blend
    a = pd.DataFrame({"session": o5["date"].to_numpy(), "symbol": o5["symbol"].to_numpy(),
                      "s5": ens5})
    b = pd.DataFrame({"session": o20["date"].to_numpy(), "symbol": o20["symbol"].to_numpy(),
                      "s20": z20})
    m = a.merge(b, on=["session", "symbol"], how="inner")
    codes, _ = M.date_codes(m["session"].to_numpy())
    z20m = M.xs_zscore(m["s20"].to_numpy(dtype=float), codes)
    z5m = M.xs_zscore(m["s5"].to_numpy(dtype=float), codes)
    seed = pd.DataFrame({"session": m["session"].to_numpy(),
                         "symbol": m["symbol"].to_numpy(),
                         "score_champion_raw": W_H20 * z20m + W_H5 * z5m})
    seed = seed[seed["session"] <= OOF_END]
    keep = pd.DatetimeIndex(sorted(seed["session"].unique()))[-EMA_SEED_SESSIONS:]
    seed = seed[seed["session"].isin(keep)]

    both = pd.concat([seed[["session", "symbol", "score_champion_raw"]],
                      holdout_raw[["session", "symbol", "score_champion_raw"]]],
                     ignore_index=True)
    both = both.sort_values(["symbol", "session"]).reset_index(drop=True)
    both["score_champion"] = both.groupby("symbol")["score_champion_raw"].transform(
        lambda s: s.ewm(span=EMA_SPAN, adjust=False).mean())
    return both[both["session"] >= HOLDOUT_START].copy()


# --------------------------------------------------------------------------- #
# holdout context frame for the meta / backtest
# --------------------------------------------------------------------------- #
def holdout_context(scored: pd.DataFrame) -> pd.DataFrame:
    """Holdout frame with score, sigma, adv, sector, open and open-to-open rets."""
    h = 20
    targets = pd.read_parquet(TARGETS)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    t = targets[["session", "symbol", "is_eligible", "open", "y_excess_h20",
                 "y_excess_h5", "y_excess_h10", "r_raw_h20", "y_cls3_h20",
                 "median_20d_turnover_inr", f"dq_quarantined_h{h}"]].rename(
        columns={f"dq_quarantined_h{h}": "quarantined"})
    feats = pd.read_parquet(FEATURES)[["session", "symbol", "sigma_20", "amihud_20d",
                                       "sigma_60", "india_vix_level"]]
    feats = feats.rename(columns={"session": "session"})
    frame = scored.merge(t, on=["session", "symbol"], how="inner")
    frame = frame.merge(feats, on=["session", "symbol"], how="left")
    frame = frame[frame["is_eligible"] & frame["y_excess_h20"].notna()]
    frame["sigma"] = pd.to_numeric(frame["sigma_20"], errors="coerce").fillna(0.005).clip(lower=0.005)
    frame["adv"] = pd.to_numeric(frame["median_20d_turnover_inr"], errors="coerce")
    frame["sector"] = frame["symbol"].map(M65._sector_map())
    frame["y_excess"] = frame["y_excess_h20"]
    frame["r_raw"] = frame["r_raw_h20"]
    frame["y_cls3"] = frame["y_cls3_h20"]
    frame["p_meta_trade"] = 0.5          # the frozen champion uses no meta gating
    # the engine family marks open-to-open returns; it keys on "date"
    frame = frame.rename(columns={"session": "date", "score_champion_score": "score"})
    frame = frame.sort_values(["symbol", "date"]).reset_index(drop=True)
    return B.attach_returns(frame)


def vix_regime(frame: pd.DataFrame) -> dict[str, str]:
    vix = frame[["date", "india_vix_level"]].drop_duplicates("date").sort_values("date")
    med = float(np.nanmedian(vix["india_vix_level"]))
    mapping = {r.date: ("High" if (r.india_vix_level or 0) >= med else "Low")
               for r in vix.itertuples()}
    return mapping, med


def run_backtest(frame: pd.DataFrame, score: str) -> list[dict]:
    """The fixed M6.6 netted-tranche engine over the holdout, all the variants."""
    engine = B.engine_inputs(frame)
    bench = B.benchmarks(frame)
    rows = []
    dailies = {}
    h = 20
    for k, mult, size, label in ((15, 1.0, B.REF_PORTFOLIO_INR, "netted_K15_1.0x"),
                                 (15, 1.5, B.REF_PORTFOLIO_INR, "netted_K15_1.5x"),
                                 (15, 2.0, B.REF_PORTFOLIO_INR, "netted_K15_2.0x"),
                                 (10, 1.0, B.REF_PORTFOLIO_INR, "netted_K10_1.0x"),
                                 (15, 1.5, B.STRESS_PORTFOLIO_INR, "netted_K15_1cr_1.5x")):
        b = M65.baskets(engine["frame"], score, k, "long")
        tgt = M65.netted_tranche_targets(b, engine["dates"], h)
        daily = M65.netted_engine(tgt, engine, B.CostCfg(mult, size))
        rows.append(M65.summarise(daily, label, bench, h))
        if label == "netted_K15_1.0x":
            dailies["net"] = daily.set_index("date")["net"]
    # one-day execution delay
    b = M65.baskets(engine["frame"], score, 15, "long")
    tgt = M65.netted_tranche_targets(b, engine["dates"], h)
    dates = engine["dates"]
    delayed = {dates[min(i + 1, len(dates) - 1)]: v
               for i, (_, v) in enumerate(sorted(tgt.items()))}
    daily = M65.netted_engine(delayed, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    rows.append(M65.summarise(daily, "netted_K15_delay1", bench, h))
    # the long-short decile
    bls = M65.baskets(engine["frame"], score, 0, "long_short")
    tgt_ls = M65.netted_tranche_targets(bls, engine["dates"], h, gross=2.0)
    daily = M65.netted_engine(tgt_ls, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    rows.append(M65.summarise(daily, "long_short_decile_1.0x", bench, h))
    dailies["bench_ew"] = bench["ew_nifty200"]
    return rows, dailies, bench


def run_backtest(frame: pd.DataFrame, score: str) -> list[dict]:
    """The fixed M6.6 netted-tranche engine over the holdout, all the variants."""
    engine = B.engine_inputs(frame)
    bench = B.benchmarks(frame)
    rows = []
    dailies = {}
    h = 20
    for k, mult, size, label in ((15, 1.0, B.REF_PORTFOLIO_INR, "netted_K15_1.0x"),
                                 (15, 1.5, B.REF_PORTFOLIO_INR, "netted_K15_1.5x"),
                                 (15, 2.0, B.REF_PORTFOLIO_INR, "netted_K15_2.0x"),
                                 (10, 1.0, B.REF_PORTFOLIO_INR, "netted_K10_1.0x"),
                                 (15, 1.5, B.STRESS_PORTFOLIO_INR, "netted_K15_1cr_1.5x")):
        b = M65.baskets(engine["frame"], score, k, "long")
        tgt = M65.netted_tranche_targets(b, engine["dates"], h)
        daily = M65.netted_engine(tgt, engine, B.CostCfg(mult, size))
        rows.append(M65.summarise(daily, label, bench, h))
        if label == "netted_K15_1.0x":
            dailies["net"] = daily.set_index("date")["net"]
    # one-day execution delay
    b = M65.baskets(engine["frame"], score, 15, "long")
    tgt = M65.netted_tranche_targets(b, engine["dates"], h)
    dates = engine["dates"]
    delayed = {dates[min(i + 1, len(dates) - 1)]: v
               for i, (_, v) in enumerate(sorted(tgt.items()))}
    daily = M65.netted_engine(delayed, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    rows.append(M65.summarise(daily, "netted_K15_delay1", bench, h))
    # the long-short decile
    bls = M65.baskets(engine["frame"], score, 0, "long_short")
    tgt_ls = M65.netted_tranche_targets(bls, engine["dates"], h, gross=2.0)
    daily = M65.netted_engine(tgt_ls, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    rows.append(M65.summarise(daily, "long_short_decile_1.0x", bench, h))
    dailies["bench_ew"] = bench["ew_nifty200"]
    return rows, dailies, bench


def holdout_eval(frame: pd.DataFrame, score: str) -> dict[str, Any]:
    fr = frame.copy()
    fr = fr.rename(columns={"score": "score_ens_3m"})
    blk = E.signal_block(fr, 20, "score_ens_3m")
    blk["classification"] = E.policies_block(fr, 20, "score_ens_3m")
    blk["factor_tilt"] = E.tilt_and_neutral(fr, "score_ens_3m")
    regime_map, med = vix_regime(fr)
    b = blk["classification"]["policy_b_top_bottom_10pct"]
    g = fr[fr["score_ens_3m"].notna()].copy()
    g["rank"] = g.groupby("date")["score_ens_3m"].rank(pct=True)
    active = g[(g["rank"] >= 0.90) | (g["rank"] <= 0.10)].copy()
    active["pred"] = np.where(active["rank"] >= 0.90, 2.0, 0.0)
    active["regime"] = active["date"].map(regime_map)
    prec_by_regime = {}
    for reg in ("Low", "High"):
        sub = active[active["regime"] == reg]
        if len(sub):
            prec_by_regime[reg] = float((sub["pred"].to_numpy(dtype=float)
                                         == sub["y_cls3"].to_numpy(dtype=float)).mean())
            prec_by_regime[f"{reg}_rows"] = int(len(sub))
    blk["active_precision_by_vix_regime"] = prec_by_regime
    blk["vix_median"] = med
    # quarterly breakdown over the valid evaluation dates
    per_q = {}
    for q, (lo, hi) in {"Q1 Dec25-Feb26": ("2025-12-01", "2026-02-28"),
                        "Q2 Mar-May26": ("2026-03-01", "2026-05-31"),
                        "Q3 Jun-Aug26": ("2026-06-01", "2026-08-31"),
                        "Q4 Sep-Nov26": ("2026-09-01", "2026-11-30")}.items():
        sub = g[(g["date"] >= lo) & (g["date"] <= hi)]
        if not len(sub):
            continue
        codes, _ = M.date_codes(sub["date"].to_numpy())
        y = sub["y_excess"].to_numpy(dtype=float)
        ic = M.daily_rank_ic(sub["score_ens_3m"].to_numpy(dtype=float), y, codes)
        per_q[q] = {"n": int(len(sub)), "ic_mean": float(np.nanmean(ic)),
                    "n_days": int(len(ic)),
                    "q5_minus_q1_bps": None}
        top = sub[sub["rank"] >= 0.90]["y_excess"].mean()
        bot = sub[sub["rank"] <= 0.10]["y_excess"].mean()
        per_q[q]["q5_minus_q1_bps"] = float((top - bot) * 1e4)
    blk["per_quarter"] = per_q
    blk["valid_eval_span"] = [str(g["date"].min().date()), str(g["date"].max().date())]
    return blk


def grade(ev: dict[str, Any], bt: list[dict]) -> dict[str, Any]:
    rc = ev["rank_ic"]
    q = ev["quintiles"]
    ft = ev["factor_tilt"]["neutralised"]
    cls = ev["classification"]["policy_b_top_bottom_10pct"]
    row = {r["label"]: r for r in bt}
    k15 = row["netted_K15_1.0x"]
    k15x = row["netted_K15_1.5x"]
    ls = row["long_short_decile_1.0x"]
    checks = {
        "H1": bool(rc["mean"] >= 0.015 and ft["ic_mean"] > 0.0),
        "H2": bool(q["q5_minus_q1_bps_per_period"] > 30.0
                   and q["buckets"][4]["mean_y_excess_bps_per_period"]
                   > q["buckets"][0]["mean_y_excess_bps_per_period"]),
        "H3": bool(cls["active_directional_precision"] >= 0.515
                   and cls["active_binary_mcc"] > 0.03),
        "H4": bool(k15["excess_cagr_vs_ew_nifty200"] > 0
                   and k15["information_ratio_vs_ew_nifty200"] > 0
                   and k15x["excess_cagr_vs_ew_nifty200"] > -0.01),
        "H5": bool(ls["gross_cagr"] > 0),
    }
    return {
        "criteria": CRITERIA,
        "checks": checks,
        "evidence": {
            "H1": {"daily_rank_ic": rc["mean"], "factor_neutralised_ic": ft["ic_mean"]},
            "H2": {"q5_q1_bps_per_period": q["q5_minus_q1_bps_per_period"],
                   "q5_bps": q["buckets"][4]["mean_y_excess_bps_per_period"],
                   "q1_bps": q["buckets"][0]["mean_y_excess_bps_per_period"],
                   "monotone": q["staircase_monotone"]},
            "H3": {"active_directional_precision": cls["active_directional_precision"],
                   "active_binary_mcc": cls["active_binary_mcc"]},
            "H4": {"k15_excess_cagr_vs_ew": k15["excess_cagr_vs_ew_nifty200"],
                   "k15_ir_vs_ew": k15["information_ratio_vs_ew_nifty200"],
                   "k15_1p5x_excess_cagr_vs_ew": k15x["excess_cagr_vs_ew_nifty200"]},
            "H5": {"long_short_gross_cagr": ls["gross_cagr"]},
        },
        "all_pass": all(checks.values()),
        "passed": [k for k, v in checks.items() if v],
        "failed": [k for k, v in checks.items() if not v],
    }


def append_touch(sha: str, rows: int, verdict: dict[str, Any]) -> None:
    """The single official holdout touch, appended exactly once."""
    entry = {
        "date": datetime.now(timezone.utc).isoformat(),
        "track": "HOLDOUT",
        "phase": "M6.7",
        "description": "one-shot sealed holdout confirmation of the frozen champion "
                       "score_mh_ridge_h5_m4_ema5 (43 M3 features, netted_K15, no "
                       "meta-gating); pre-registered criteria H1-H5",
        "champion_config_sha256": sha,
        "champion_config": "config/champion_v2.yaml",
        "rows_touched": rows,
        "oof_span": ["2022-01-06", "2025-11-28"],
        "holdout_span": ["2025-12-01", "2026-12-04"],
        "artifact_ref": "results/v2_holdout_verdict.json",
        "gates": verdict["checks"],
        "verdict": "PASS" if verdict["all_pass"] else "FAIL",
    }
    with TOUCHES.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def ens3(scores: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Equal-weight daily z-scored ensemble, exactly as M4/M6.6 defined it."""
    codes, _ = M.date_codes(scores["session"].to_numpy())
    z = [M.xs_zscore(scores[c].to_numpy(dtype=float), codes) for c in cols]
    return pd.Series(np.nanmean(z, axis=0), index=scores.index)


def main() -> None:
    sha = hashlib.sha256(CHAMPION_CFG.read_bytes()).hexdigest()
    started = datetime.now(timezone.utc)

    ctx20 = load_ctx(20)
    ctx5 = load_ctx(5)
    folds20 = holdout_folds(ctx20)
    folds5 = holdout_folds(ctx5)
    audit20 = boundary_audit(folds20)
    audit5 = boundary_audit(folds5)
    if not (audit20["ok"] and audit5["ok"]):
        raise RuntimeError("holdout boundary overlap; aborting before scoring")

    # one walk-forward pass per horizon, M4 specs only
    sc20, meta20 = holdout_scores(ctx20, ["ridge"])
    sc5, meta5 = holdout_scores(ctx5, ["lgbm_huber", "catboost_huber", "ridge"])
    sc5 = sc5.assign(score_ens_3m=ens3(sc5, ["score_lgbm_huber", "score_catboost_huber",
                                             "score_ridge"]))

    # the frozen champion blend, then the EMA seeded from the pre-holdout OOF
    champ = build_champion(sc20, sc5)
    champ = seed_from_oof(champ)
    champ = champ.rename(columns={"score_champion": "score_champion_score"})
    HOLDOUT_PRED.parent.mkdir(parents=True, exist_ok=True)
    from ..utils.io import atomic_write_parquet
    atomic_write_parquet(champ[["session", "symbol", "score_champion_raw",
                                "score_champion_score"]], HOLDOUT_PRED)

    frame = holdout_context(champ)
    ev = holdout_eval(frame, "score")
    bt, dailies, bench = run_backtest(frame, "score")
    verdict = grade(ev, bt)

    report = {
        "schema": "m67-holdout-verdict-v1",
        "built_at": started.isoformat(),
        "champion": {"config": "config/champion_v2.yaml",
                     "sha256": sha,
                     "name": "score_mh_ridge_h5_m4_ema5",
                     "feature_count": len(ctx20["features"]),
                     "horizon": 20,
                     "blend": "0.70*z(ridge_h20) + 0.30*z(ens_3m_h5), then backward 5-day EMA"},
        "walk_forward": {"holdout_start": str(HOLDOUT_START.date()),
                         "oof_end": str(OOF_END.date()),
                         "h20": meta20, "h5": meta5},
        "valid_eval_span": ev["valid_eval_span"],
        "evaluation": ev,
        "backtest": bt,
        "gates": verdict,
        "holdout_touches_before": sum(1 for _ in TOUCHES.open("r", encoding="utf-8")),
        "no_retry_policy": "single official run; metrics reported as measured",
    }
    VERDICT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    VERDICT_MD.write_text(_markdown(report), encoding="utf-8")
    append_touch(sha, len(frame), verdict)
    print(json.dumps({"verdict": verdict["all_pass"], "checks": verdict["checks"],
                      "valid_eval_span": ev["valid_eval_span"],
                      "ic": ev["rank_ic"]["mean"],
                      "touches_after": sum(1 for _ in TOUCHES.open("r", encoding="utf-8"))},
                     indent=2))


def _markdown(report: dict[str, Any]) -> str:
    ev = report["evaluation"]
    rc = ev["rank_ic"]
    lines = ["# Alpha Engine v2 - M6.7 sealed holdout verdict", "",
             f"Champion `{report['champion']['name']}`, {report['champion']['feature_count']} "
             f"M3 features, sha256 `{report['champion']['sha256'][:16]}...`", "",
             f"Valid evaluation span (y_reg_h20 needs 21 forward sessions): "
             f"**{ev['valid_eval_span'][0]} .. {ev['valid_eval_span'][1]}**", "",
             "## Registry", "",
             "| gate | criterion | evidence | verdict |", "|---|---|---|---|"]
    for g, crit in CRITERIA.items():
        ok = report["gates"]["checks"][g]
        lines.append("| %s | %s | %s | %s |" % (g, crit,
                                                json.dumps(report["gates"]["evidence"][g]),
                                                "**PASS**" if ok else "FAIL"))
    lines += ["", "## Rank IC", "",
              "Daily Mean Rank IC %+.5f, ICIR %.3f, Newey-West t %.2f, annualised "
              "non-overlapping ICIR %.3f, positive-day share %.1f%%, factor-neutralised "
              "IC %+.5f" % (
                  rc["mean"], rc["icir_daily"], rc["newey_west_t"],
                  rc["annualised_non_overlapping_icir"], rc["pct_days_positive"] * 100,
                  ev["factor_tilt"]["neutralised"]["ic_mean"]),
              "", "## Quintile ladder", "",
              "| Q1 | Q2 | Q3 | Q4 | Q5 | Q5-Q1 bps | monotone |", "|---|---|---|---|---|---|---|"]
    q = ev["quintiles"]
    lines.append("| " + " | ".join("%+.1f" % b["mean_y_excess_bps_per_period"]
                                   for b in q["buckets"])
                 + " | %+.1f | %s |" % (q["q5_minus_q1_bps_per_period"],
                                        q["staircase_monotone"]))
    lines += ["", "## Policy B (top/bottom 10%)", "",
              "Active directional precision %.4f, active binary MCC %+.4f, coverage "
              "%.1f%%" % (ev["classification"]["policy_b_top_bottom_10pct"][
                  "active_directional_precision"],
                  ev["classification"]["policy_b_top_bottom_10pct"]["active_binary_mcc"],
                  ev["classification"]["policy_b_top_bottom_10pct"]["trade_coverage_pct"] * 100)]
    lines += ["", "## Backtest (holdout)", "",
              "| variant | net CAGR | Sharpe | IR vs EW200 | turnover %/yr | cost bps | "
              "excess CAGR |", "|---|---|---|---|---|---|---|"]
    for row in report["backtest"]:
        lines.append("| %s | %+.2f%% | %.2f | %.2f | %.0f | %.0f | %+.2f%% |" % (
            row["label"], row["net_cagr"] * 100, row["sharpe_net"],
            row["information_ratio_vs_ew_nifty200"],
            row["annualised_one_way_turnover_pct"], row["cost_drag_bps_per_year"],
            row["excess_cagr_vs_ew_nifty200"] * 100))
    lines += ["", "## Quarterly breakdown", ""]
    for q_, d in ev["per_quarter"].items():
        lines.append("- %s: n=%d, IC %+.5f over %d days, Q5-Q1 %+.1f bps"
                     % (q_, d["n"], d["ic_mean"], d["n_days"], d["q5_minus_q1_bps"]))
    lines += ["", "## Overall", "",
              "**%s** (passed %s, failed %s)" % (
                  "PASS" if report["gates"]["all_pass"] else "FAIL",
                  report["gates"]["passed"], report["gates"]["failed"])]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
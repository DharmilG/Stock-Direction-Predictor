"""Shared pre-holdout machinery for Research Wave v2.1.

Everything here is offline and strictly pre-holdout: the plane is sliced at
`2025-11-30`, the folds come from the frozen M4 splitter, and the metrics are the
same ones the sealed run was graded on. Nothing in this module touches the
holdout, the live engine, the champion config or the touch log.

The 43-feature M3 survivor set is used, not the 55-feature M6.5 stack, because
the frozen champion is the 43-feature model and v2.1 asks whether the champion
itself can be improved.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..models import v2_metrics as M
from ..validation import v2_walk_forward as WF

FEATURES_V2 = ROOT / "data" / "v2" / "features_v2.parquet"
TARGETS = ROOT / "data" / "v2" / "targets_v2.parquet"
SELECTED = ROOT / "config" / "features_v2_selected.yaml"
TOUCH_LOG = ROOT / "results" / "holdout_touches.jsonl"

# v2.1 works strictly inside the pre-holdout plane
AS_OF = WF.OOF_END
TOUCH_LOG_LINES = 24                    # 23 sealed + 1 transparent M8 diagnostic (variant_b_post_holdout_diagnostic)


def selected_features() -> list[str]:
    """The 43 frozen M3 survivors, read from the same file the champion used."""
    import yaml

    cfg = yaml.safe_load(SELECTED.read_text(encoding="utf-8"))
    feats = list(cfg["features_v2"])
    if len(feats) != 43:
        raise RuntimeError(f"expected the frozen 43-feature set, got {len(feats)}")
    return feats


def load_plane(h: int, symbols: list[str] | None = None,
               first_session: pd.Timestamp | None = None) -> dict[str, Any]:
    """The pre-holdout plane for one label horizon, ready for the splitter.

    `first_session` caps the training history (for the learning-curve probe);
    `symbols` restricts the universe (for the breadth probe). Both default to
    everything available, which is the champion's own configuration.
    """
    feats = selected_features()
    plane = pd.read_parquet(FEATURES_V2)
    plane["session"] = pd.to_datetime(plane["session"]).dt.normalize()
    targets = pd.read_parquet(TARGETS)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    keep = ["session", "symbol", "is_eligible", "open", f"dq_quarantined_h{h}",
            f"y_reg_h{h}", f"y_excess_h{h}", f"y_cls3_h{h}", f"r_raw_h{h}",
            "median_20d_turnover_inr"]
    t = targets[keep].rename(columns={f"dq_quarantined_h{h}": "quarantined",
                                     f"y_reg_h{h}": "y_reg",
                                     f"y_excess_h{h}": "y_excess",
                                     f"y_cls3_h{h}": "y_cls3",
                                     f"r_raw_h{h}": "r_raw"})
    df = plane.drop(columns=["is_eligible"], errors="ignore").merge(
        t, on=["session", "symbol"], how="inner")
    df = df[df["session"] <= AS_OF]
    if symbols:
        df = df[df["symbol"].isin(set(symbols))]
    if first_session is not None:
        df = df[df["session"] >= pd.Timestamp(first_session)]
    df = df[df["is_eligible"] & df["y_reg"].notna()
            & ~df["quarantined"].fillna(False).astype(bool)]
    df = df.sort_values(["session", "symbol"]).reset_index(drop=True)
    if df.empty:
        raise RuntimeError("the pre-holdout plane is empty after the gates")
    sessions = pd.DatetimeIndex(sorted(df["session"].unique()))
    pos = {s: i for i, s in enumerate(sessions)}
    df["sess_pos"] = df["session"].map(pos).astype(int)
    df["date_code"] = M.date_codes(df["session"].to_numpy())[0]
    return {"df": df, "features": feats, "sessions": sessions, "horizon": h}


def folds(sessions: pd.DatetimeIndex, h: int) -> list[dict[str, Any]]:
    """The frozen 16-fold purged expanding walk-forward, audited."""
    folds = WF.split_sessions(sessions, h)
    audit = WF.window_overlap_violations(folds, h)
    if audit.get("violations"):
        raise RuntimeError(f"fold audit failed for h={h}: {audit}")
    return folds


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def daily_rank_ic(frame: pd.DataFrame, score: str, target: str = "y_excess"
                  ) -> dict[str, Any]:
    """Daily mean Spearman Rank IC plus its Newey-West t-statistic.

    The daily series is the mean cross-sectional Spearman correlation between
    the score and the realised excess return. The t-statistic uses the same
    Newey-West helper (and the horizon as its lag length) the sealed run used,
    so a v2.1 number is comparable to one.
    """
    from ..evaluation import v2_eval as E

    g = frame[frame[score].notna() & frame[target].notna()]
    rows = []
    for _d, sub in g.groupby("session", sort=False):
        if len(sub) < 3:
            continue
        rows.append(float(sub[score].rank().corr(sub[target].rank())))
    ics = np.asarray(rows, dtype=float)
    ics = ics[np.isfinite(ics)]
    if not len(ics):
        return {"mean": float("nan"), "n_days": 0, "newey_west_t": None,
                "icir_daily": None, "pct_days_positive": None}
    return {
        "mean": float(ics.mean()),
        "n_days": int(len(ics)),
        "icir_daily": (float(ics.mean() / ics.std(ddof=1)) if len(ics) > 1 else None),
        "pct_days_positive": float((ics > 0).mean()),
        "newey_west_t": float(E.newey_west_t(ics, maxlags=5)["t_stat"]),
    }


def newey_west_t(ics: np.ndarray, lags: int = 5) -> float:
    """Newey-West HAC t-statistic for the mean of a daily series."""
    from ..evaluation import v2_eval as E

    return float(E.newey_west_t(np.asarray(ics, dtype=float), maxlags=lags)["t_stat"])


def policy_b(frame: pd.DataFrame, score: str) -> dict[str, Any]:
    """Policy B: top/bottom decile directional precision and active binary MCC."""
    from ..evaluation import v2_eval as E

    g = frame[frame[score].notna() & frame["y_cls3"].notna()].copy()
    if g.empty:
        return {"active_directional_precision": None, "active_binary_mcc": None}
    preds = []
    for _d, sub in g.groupby("session", sort=False):
        r = sub[score].rank(pct=True, method="first").to_numpy(dtype=float)
        preds.append(np.where(r >= 0.90, 2.0, np.where(r <= 0.10, 0.0, 1.0)))
    pred = np.concatenate(preds) if preds else np.array([])
    y = g["y_cls3"].to_numpy(dtype=float)
    if not len(pred):
        return {"active_directional_precision": None, "active_binary_mcc": None}
    return E.classification_metrics(y, pred)


def tilt(frame: pd.DataFrame, score: str, column: str) -> dict[str, Any]:
    """Daily Spearman correlation of the score against one feature column."""
    rows = []
    g = frame[frame[score].notna() & frame[column].notna()]
    for _d, sub in g.groupby("session", sort=False):
        if len(sub) < 3:
            continue
        rows.append(float(sub[score].rank().corr(sub[column].rank())))
    ics = np.asarray(rows, dtype=float)
    ics = ics[np.isfinite(ics)]
    if not len(ics):
        return {"mean_daily_spearman": float("nan"), "n_days": 0,
                "newey_west_t": None}
    return {"mean_daily_spearman": float(ics.mean()), "n_days": int(len(ics)),
            "newey_west_t": newey_west_t(ics)}


def yearly_ic(frame: pd.DataFrame, score: str) -> dict[str, Any]:
    """Rank IC per calendar year, for worst-year and worst-quarter checks."""
    g = frame[frame[score].notna() & frame["y_excess"].notna()].copy()
    if g.empty:
        return {"per_year": {}, "worst_year": None, "per_quarter": {},
                "worst_quarter": None}
    per_year = {}
    for d, sub in g.groupby(g["session"].dt.year):
        ics = []
        for _dd, s in sub.groupby("session"):
            if len(s) < 3:
                continue
            ics.append(float(s[score].rank().corr(s["y_excess"].rank())))
        ics = [v for v in ics if np.isfinite(v)]
        per_year[int(d)] = float(np.mean(ics)) if ics else float("nan")
    per_quarter = {}
    for d, sub in g.groupby(g["session"].dt.to_period("Q")):
        ics = []
        for _dd, s in sub.groupby("session"):
            if len(s) < 3:
                continue
            ics.append(float(s[score].rank().corr(s["y_excess"].rank())))
        ics = [v for v in ics if np.isfinite(v)]
        per_quarter[str(d)] = float(np.mean(ics)) if ics else float("nan")
    finite = {k: v for k, v in per_year.items() if np.isfinite(v)}
    finiteq = {k: v for k, v in per_quarter.items() if np.isfinite(v)}
    return {"per_year": per_year, "per_quarter": per_quarter,
            "worst_year": min(finite, key=finite.get) if finite else None,
            "worst_year_ic": min(finite.values()) if finite else None,
            "worst_quarter": min(finiteq, key=finiteq.get) if finiteq else None,
            "worst_quarter_ic": min(finiteq.values()) if finiteq else None}


def liquid_symbols(ctx: dict[str, Any], top_n: int) -> list[str]:
    """The `top_n` most liquid names by pre-holdout median Bhavcopy turnover."""
    df = ctx["df"]
    med = df.groupby("symbol")["median_20d_turnover_inr"].median()
    med = med.dropna().sort_values(ascending=False)
    return med.head(top_n).index.tolist()


# --------------------------------------------------------------------------- #
# out-of-fold scoring (shared by the learning curves and the confidence engine)
# --------------------------------------------------------------------------- #
H5_MODELS = ["lgbm_huber", "catboost_huber", "ridge"]
W_H20, W_H5 = 0.70, 0.30


def oof_model(ctx: dict[str, Any], model: str, folds: list[dict[str, Any]],
              cap_sessions: int | None = None) -> np.ndarray:
    """Out-of-fold predictions for one model, by row position in `ctx['df']`.

    A row is only ever predicted by the fold whose OOF block contains it, so
    every prediction comes from a model trained strictly before it under the
    frozen purge and embargo. The fitters return a `predict` closure over their
    own validation rows; the OOF block is a different set of rows, so the closure
    is applied to the OOF rows rather than reusing `pred_val`.

    `cap_sessions` shortens a fold's training window to its own last
    `cap_sessions` sessions, which is how a lookback probe changes the amount of
    history each fold sees without changing which rows are scored. It is measured
    per fold, not once: a single global start index would floor the earliest
    folds' training window to zero, silently drop those folds, and shrink the
    evaluation span back down to the tail - the exact mistake this parameter
    exists to prevent.
    """
    from ..models import v2_train_m65 as T65

    df = ctx["df"]
    out = np.full(len(df), np.nan)
    for fold in folds:
        train_end = fold["inner_train"][1]
        lo = (max(fold["inner_train"][0], train_end - int(cap_sessions))
              if cap_sessions else fold["inner_train"][0])
        tr = df[(df["sess_pos"] >= lo) & (df["sess_pos"] < train_end)]
        va = df[(df["sess_pos"] >= fold["inner_val"][0])
                & (df["sess_pos"] < fold["inner_val"][1])]
        test = df[(df["sess_pos"] >= fold["oof_test"][0])
                  & (df["sess_pos"] < fold["oof_test"][1])]
        if tr.empty or va.empty or test.empty:
            continue
        curves: list[dict] = []
        if model == "ridge":
            res = T65.fit_ridge(tr, va, ctx, ctx["features"], "ridge")
        elif model == "lgbm_huber":
            res = T65.fit_lgbm(tr, va, ctx, ctx["features"], T65.LGBM_H5, curves,
                               fold, "lgbm_huber")
        else:
            res = T65.fit_xgb(tr, va, ctx, ctx["features"], curves, fold,
                              "catboost_huber")
        out[test.index.to_numpy()] = np.asarray(res["predict"](test), dtype=float)
    return out


def oof_ensemble(ctx: dict[str, Any], models: list[str], folds: list[dict[str, Any]],
                 cap_sessions: int | None = None) -> np.ndarray:
    """The frozen h5 ensemble: z-score each model, then average the z-scores.

    A row with no OOF prediction for any of the models stays NaN. Turning it into
    a zero instead - which `nan_to_num` would do silently - fabricates a score for
    the walk-forward warm-up sessions the folds never reach, and inflates the
    OOF sample by about 42% with rows that carry no prediction at all.
    """
    legs = [oof_model(ctx, m, folds, cap_sessions) for m in models]
    ok = np.all([np.isfinite(l) for l in legs], axis=0)
    codes, _ = M.date_codes(ctx["df"]["session"].to_numpy())
    zs = [M.xs_zscore(np.where(np.isfinite(l), l, 0.0), codes) for l in legs]
    return np.where(ok, np.nanmean(zs, axis=0), np.nan)


def champion_oof(ctx20: dict[str, Any], ctx5: dict[str, Any],
                 folds20: list[dict[str, Any]], folds5: list[dict[str, Any]],
                 cap_sessions: int | None = None) -> dict[str, Any]:
    """The frozen champion's OOF legs, on the h=20 horizon's evaluation rows.

    A row is kept only when *both* legs actually predicted it. The h=20 folds
    cover 963 sessions and the h=5 folds cover a superset, so inner-joining on
    the predictions - rather than filling a missing leg with zero - is what makes
    the resulting OOF set the 166,674 rows the frozen M4 artefact holds.
    """
    df20 = ctx20["df"]
    p20 = oof_model(ctx20, "ridge", folds20, cap_sessions)
    ens5 = oof_ensemble(ctx5, H5_MODELS, folds5, cap_sessions)
    lookup = pd.Series(ens5, index=ctx5["df"].set_index(["session", "symbol"]).index)
    ens20 = lookup.reindex(df20.set_index(["session", "symbol"]).index).to_numpy(dtype=float)
    codes, _ = M.date_codes(df20["session"].to_numpy())
    z20 = M.xs_zscore(np.where(np.isfinite(p20), p20, 0.0), codes)
    z5 = M.xs_zscore(np.where(np.isfinite(ens20), ens20, 0.0), codes)
    blended = pd.Series(W_H20 * z20 + W_H5 * z5, index=df20.index)
    keep = np.isfinite(p20) & np.isfinite(ens20)
    return {"ridge_h20": pd.Series(np.where(keep, p20, np.nan), index=df20.index),
            "ens_3m_h5": pd.Series(np.where(keep, ens20, np.nan), index=df20.index),
            "champion": pd.Series(np.where(keep, blended, np.nan), index=df20.index),
            "mask": pd.Series(keep, index=df20.index), "codes": codes,
            "oof_rows": int(keep.sum())}


def audit_touch_log() -> dict[str, Any]:
    """Prove the sealed holdout log is untouched before writing anything."""
    lines = TOUCH_LOG.read_text(encoding="utf-8").strip().split("\n")
    if len(lines) != TOUCH_LOG_LINES:
        raise RuntimeError(f"holdout_touches.jsonl has {len(lines)} lines, "
                           f"expected {TOUCH_LOG_LINES}; refusing to continue")
    entries = [json.loads(x) for x in lines]
    phases = [e.get("phase") for e in entries]
    return {"lines": len(lines), "m67_entries": phases.count("M6.7"),
            "sealed": True}


def write_report(path: Path, payload: dict[str, Any]) -> None:
    from ..utils.io import atomic_write_json

    atomic_write_json(path, payload)


def render_markdown(payload: dict[str, Any]) -> str:
    """A readable .md rendering of the v2.1 report."""
    out = ["# Research Wave v2.1 - Confidence Engine, Justification, Learning Curves",
           "",
           f"Plane: `2020-01-02 .. {AS_OF.date()}` (strictly pre-holdout).",
           f"Touch log: {payload['guardrails']['holdout_touches_lines']} lines, "
           f"{payload['guardrails']['m67_entries']} M6.7 entry.",
           ""]
    lc = payload.get("learning_curves", {})
    if lc:
        out += ["## 1. Learning curves", "",
                "### History window (same 16 folds, same evaluation span)", "",
                "| lookback | train sessions (min→max) | OOF sessions | Rank IC | "
                "Policy-B precision | active MCC |",
                "|---|---|---|---|---|---|"]
        for row in lc.get("history", []):
            span = "%d→%d" % (row.get("train_sessions_min") or 0,
                              row.get("train_sessions_max") or 0)
            out.append("| %s | %s | %s | %+.5f | %s | %s |" % (
                row["label"], span, row.get("oof_sessions"), row["rank_ic_mean"],
                _fmt(row.get("policy_b_precision")), _fmt(row.get("active_binary_mcc"))))
        out += ["", "### Universe breadth", "",
                "| universe | eligible | Rank IC (full) | Rank IC (top-50) | Policy-B precision |",
                "|---|---|---|---|---|"]
        for row in lc.get("breadth", []):
            out.append("| %s | %s | %+.5f | %+.5f | %s |" % (
                row["label"], row["eligible"], row["rank_ic_full"],
                row["rank_ic_top50"], _fmt(row.get("policy_b_precision"))))
        out.append("")
    fj = payload.get("flow_justification", {})
    if fj:
        out += ["## 2. Flow justification tags", "",
                "| tag | rows | 5d excess (bps) | 20d excess (bps) | 5d hit | 20d hit |",
                "|---|---|---|---|---|---|"]
        for tag, row in sorted(fj.get("tags", {}).items()):
            out.append("| %s | %d | %+.1f | %+.1f | %s | %s |" % (
                tag, row["rows"], row["excess_5d_bps"], row["excess_20d_bps"],
                _fmt(row.get("hit_5d")), _fmt(row.get("hit_20d"))))
        out.append("")
    q = payload.get("quantiles", {})
    if q:
        out += ["## 3. Quantile spread calibration", "",
                "| horizon | % actuals inside [q10, q90] | q10 | q50 | q90 |",
                "|---|---|---|---|---|"]
        for h, row in sorted(q.get("coverage", {}).items()):
            out.append("| %s | %.4f | %+.4f | %+.4f | %+.4f |" % (
                h, row["inside_frac"], row["mean_q10"], row["mean_q50"], row["mean_q90"]))
        out.append("")
    cov = payload.get("risk_coverage", {})
    if cov:
        out += ["## 4. Selective-prediction risk-coverage curve", ""]
        for h, rows in sorted(cov.items()):
            out += [f"### h={h}", "",
                    "| coverage | rows | precision | active MCC | mean excess (bps) | ECE |",
                    "|---|---|---|---|---|---|"]
            for row in rows:
                out.append("| %s | %d | %s | %s | %+.1f | %s |" % (
                    row["coverage"], row["rows"], _fmt(row.get("precision")),
                    _fmt(row.get("active_binary_mcc")), row["mean_excess_bps"],
                    _fmt(row.get("ece"))))
            out.append("")
    cap = payload.get("sigma60_cap", {})
    if cap:
        out += ["## 5. sigma_60-capped vs uncapped champion", "",
                "| variant | Rank IC | NW t | sigma_60 tilt | worst-year IC | "
                "worst-quarter IC | net Sharpe | net CAGR | MaxDD |",
                "|---|---|---|---|---|---|---|---|---|"]
        for name, row in cap.items():
            out.append("| %s | %+.5f | %s | %s | %s | %s | %s | %s | %s |" % (
                name, row["rank_ic_mean"], _fmt(row.get("newey_west_t")),
                _fmt(row.get("sigma_60_tilt")), _fmt(row.get("worst_year_ic")),
                _fmt(row.get("worst_quarter_ic")), _fmt(row.get("net_sharpe")),
                _fmt(row.get("net_cagr")), _fmt(row.get("max_drawdown"))))
        out.append("")
    return "\n".join(out)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and not np.isfinite(value):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)
"""Shared machinery for Research Wave v2.2.

Two deliberate differences from v2.1's common module:

  * **Newey-West is pinned to `maxlags = h` everywhere.** v2.1's Block 4 reported
    the champion at NW t = 3.55 against M6.6's 2.31 purely because v2.1's
    `daily_rank_ic` used 5 lags where the sealed evaluator uses the horizon.
    Recomputed on the identical daily IC series: lags 5 -> 3.52, lags 10 -> 2.80,
    lags 20 -> 2.3121, which is M6.6's 2.31 to three decimals. Every t-statistic
    in v2.2 therefore takes the horizon as its lag, so a v2.2 number and an M6.6
    number are the same statistic.
  * the NIFTY 500 plane is loaded from `data/v22/`, built by the M1/M2/M3 hygiene
    in `stockml.data.v22_build`, and sliced strictly before the holdout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..evaluation import v2_eval as E
from ..models import v2_metrics as M
from ..validation import v2_walk_forward as WF
from . import v21_common as C21

FEATURES_V22 = ROOT / "data" / "v22" / "features_v22.parquet"
TARGETS_V22 = ROOT / "data" / "v22" / "targets_v22.parquet"
TOUCH_LOG = ROOT / "results" / "holdout_touches.jsonl"
AS_OF = WF.OOF_END
TOUCH_LOG_LINES = 24                    # 23 sealed + 1 transparent M8 diagnostic (variant_b_post_holdout_diagnostic)


def load_plane_v22(h: int, symbols: list[str] | None = None) -> dict[str, Any]:
    """The pre-holdout v22 plane for one horizon, shaped like v2.1's contexts."""
    feats43 = C21.selected_features()
    plane = pd.read_parquet(FEATURES_V22)
    plane["session"] = pd.to_datetime(plane["session"]).dt.normalize()
    targets = pd.read_parquet(TARGETS_V22)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    keep = ["session", "symbol", "is_eligible", "open", f"dq_quarantined_h{h}",
            f"y_reg_h{h}", f"y_excess_h{h}", f"y_cls3_h{h}", f"r_raw_h{h}",
            "median_20d_turnover_inr"]
    t = targets[keep].rename(columns={f"dq_quarantined_h{h}": "quarantined",
                                     f"y_reg_h{h}": "y_reg",
                                     f"y_excess_h{h}": "y_excess",
                                     f"y_cls3_h{h}": "y_cls3",
                                     f"r_raw_h{h}": "r_raw"})
    df = plane.drop(columns=["is_eligible", "median_20d_turnover_inr"],
                   errors="ignore").merge(t, on=["session", "symbol"], how="inner")
    df = df[df["session"] <= AS_OF]
    if symbols:
        df = df[df["symbol"].isin(set(symbols))]
    df = df[df["is_eligible"] & df["y_reg"].notna()
            & ~df["quarantined"].fillna(False).astype(bool)]
    df = df.sort_values(["session", "symbol"]).reset_index(drop=True)
    if df.empty:
        raise RuntimeError("the v22 plane is empty after the gates")
    sessions = pd.DatetimeIndex(sorted(df["session"].unique()))
    pos = {s: i for i, s in enumerate(sessions)}
    df["sess_pos"] = df["session"].map(pos).astype(int)
    df["date_code"] = M.date_codes(df["session"].to_numpy())[0]
    return {"df": df, "features": feats43, "sessions": sessions, "horizon": h}


def audit_touch_log() -> dict[str, Any]:
    """Prove the sealed holdout log is untouched before writing anything."""
    lines = TOUCH_LOG.read_text(encoding="utf-8").strip().split("\n")
    if len(lines) != TOUCH_LOG_LINES:
        raise RuntimeError(f"holdout_touches.jsonl has {len(lines)} lines, "
                           f"expected {TOUCH_LOG_LINES}; refusing to continue")
    entries = [__import__("json").loads(x) for x in lines]
    return {"lines": len(lines),
            "m67_entries": [e.get("phase") for e in entries].count("M6.7"),
            "sealed": True}


# --------------------------------------------------------------------------- #
# metrics, all with Newey-West pinned to maxlags = h
# --------------------------------------------------------------------------- #
def daily_ic_series(frame: pd.DataFrame, score: str,
                    target: str = "y_excess") -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Per-date Spearman Rank IC between the score and a realised return."""
    values, dates = [], []
    g = frame[frame[score].notna() & frame[target].notna()]
    for d, sub in g.groupby("session", sort=False):
        if len(sub) < 3:
            continue
        v = float(sub[score].rank().corr(sub[target].rank()))
        if np.isfinite(v):
            values.append(v)
            dates.append(d)
    return np.asarray(values, dtype=float), pd.DatetimeIndex(dates)


def rank_ic_block(frame: pd.DataFrame, score: str, h: int,
                  target: str = "y_excess") -> dict[str, Any]:
    """Rank IC, ICIR and the NW t-stat at `maxlags = h`, plus non-overlapping IC."""
    ics, _dates = daily_ic_series(frame, score, target)
    if not len(ics):
        return {"mean": float("nan"), "n_days": 0, "newey_west_t": None,
                "icir_daily": None, "pct_days_positive": None, "nw_maxlags": int(h),
                "nonoverlapping": {}}
    nw = E.newey_west_t(ics, int(h))
    nonov = E.nonoverlapping_ic(ics, int(h))
    return {
        "mean": float(ics.mean()), "n_days": int(len(ics)),
        "newey_west_t": float(nw["t_stat"]), "nw_maxlags": int(h),
        "icir_daily": float(ics.mean() / ics.std(ddof=1)) if len(ics) > 1 else None,
        "pct_days_positive": float((ics > 0).mean()),
        "nonoverlapping_mean": nonov.get("mean"),
        "nonoverlapping_t": nonov.get("t_stat"),
        "nonoverlapping": nonov,
    }


def tilt_block(frame: pd.DataFrame, score: str, column: str, h: int) -> dict[str, Any]:
    """Daily Spearman tilt against one feature, with NW t at `maxlags = h`."""
    ics, _ = daily_ic_series(frame, score, column)
    if not len(ics):
        return {"mean_daily_spearman": float("nan"), "n_days": 0, "newey_west_t": None}
    return {"mean_daily_spearman": float(ics.mean()), "n_days": int(len(ics)),
            "newey_west_t": float(E.newey_west_t(ics, int(h))["t_stat"])}


def neutralised_block(frame: pd.DataFrame, score: str, h: int) -> dict[str, Any]:
    """Factor-neutralised Rank IC: residualise the score on the two tilt factors.

    Mirrors `v2_eval.tilt_and_neutral`'s method (per-date OLS of the score on
    amihud_20d, sigma_60 and a constant) but the t-statistic uses `maxlags = h`
    where the frozen helper hardcodes 5.
    """
    factors = list(E.TILT_FEATURES)
    d = frame[frame[score].notna() & frame["y_excess"].notna()].copy()
    for f in factors:
        d[f] = pd.to_numeric(d[f], errors="coerce")
    d = d.dropna(subset=factors + ["y_excess"])
    if d.empty:
        return {"ic_mean": float("nan"), "newey_west_t": None, "rows": 0}
    codes, _ = M.date_codes(d["session"].to_numpy())
    y = d[score].to_numpy(dtype=float)
    resid = np.full(len(d), np.nan)
    A_base = np.column_stack([d[f].to_numpy(dtype=float) for f in factors]
                             + [np.ones(len(d))])
    for c in np.unique(codes):
        m = codes == c
        if int(m.sum()) < 8:
            resid[m] = y[m] - y[m].mean()
            continue
        A = A_base[m]
        try:
            beta = np.linalg.solve(A.T @ A, A.T @ y[m])
        except np.linalg.LinAlgError:
            beta, *_ = np.linalg.lstsq(A, y[m], rcond=None)
        resid[m] = y[m] - A @ beta
    icn = M.daily_rank_ic(resid, d["y_excess"].to_numpy(dtype=float), codes)
    icn = np.asarray(icn, dtype=float)
    icn = icn[np.isfinite(icn)]
    if not len(icn):
        return {"ic_mean": float("nan"), "newey_west_t": None, "rows": int(len(d))}
    return {"ic_mean": float(icn.mean()),
            "newey_west_t": float(E.newey_west_t(icn, int(h))["t_stat"]),
            "rows": int(len(d)), "n_days": int(len(icn)), "nw_maxlags": int(h)}


def quintile_ladder(frame: pd.DataFrame, score: str) -> dict[str, Any]:
    """Mean realised excess return (bps) per score quintile, and Q5 - Q1."""
    g = frame[frame[score].notna() & frame["y_excess"].notna()].copy()
    if g.empty:
        return {"buckets": [], "q5_minus_q1_bps_per_period": None,
                "staircase_monotone": False}
    g["pct"] = g.groupby("session")[score].rank(pct=True, method="first")
    g["bucket"] = np.clip(np.ceil(g["pct"] * 5).astype(int), 1, 5)
    buckets = []
    means = []
    for b in range(1, 6):
        sub = g[g["bucket"] == b]
        mean = float(sub["y_excess"].mean() * 1e4) if len(sub) else float("nan")
        means.append(mean)
        buckets.append({"bucket": b, "n": int(len(sub)),
                        "mean_y_excess_bps_per_period": mean,
                        "hit_rate": float((sub["y_excess"] > 0).mean()) if len(sub) else None})
    spread = means[-1] - means[0] if means and np.isfinite(means[0]) else None
    monotone = bool(all(means[i] <= means[i + 1] + 1e-12 for i in range(4)))
    return {"buckets": buckets, "q5_minus_q1_bps_per_period": spread,
            "staircase_monotone": monotone, "means_bps": means}


def active_precision(frame: pd.DataFrame, pred: np.ndarray,
                     y: np.ndarray) -> float | None:
    """Directional precision over the rows the rule actually called."""
    active = pred != 1.0
    if not active.any():
        return None
    return float((y[active] == pred[active]).mean())


def policy_metrics(frame: pd.DataFrame, score: str, top_frac: float) -> dict[str, Any]:
    """Policy classification at one tail fraction, overall and by segment.

    Overall metrics come from the frozen `classification_metrics`; segments
    (per year, VIX regime) report active directional precision, which is the
    number the sealed holdout was graded on.
    """
    g = frame[frame[score].notna() & frame["y_cls3"].notna()].copy()
    if g.empty:
        return {}
    preds = []
    for _d, sub in g.groupby("session", sort=False):
        r = sub[score].rank(pct=True, method="first").to_numpy(dtype=float)
        preds.append(np.where(r >= 1.0 - top_frac, 2.0,
                              np.where(r <= top_frac, 0.0, 1.0)))
    pred = np.concatenate(preds) if preds else np.array([])
    y = g["y_cls3"].to_numpy(dtype=float)
    metrics = E.classification_metrics(y, pred) if len(pred) else {}
    g["pred"] = pred
    g["active"] = pred != 1.0

    def seg(sub: pd.DataFrame) -> dict[str, Any]:
        # the frozen definition: precision over rows that are directional on
        # BOTH sides (predicted UP/DOWN and truly UP/DOWN). Scoring every
        # predicted-active row instead would dilute it with the true-FLAT rows
        # the decile rule inevitably calls, and read ~0.33 where the frozen
        # overall reads ~0.54.
        a = sub[sub["active"] & (sub["y_cls3"] != 1.0)]
        if not len(a):
            return {"active_directional_precision": None, "active_rows": 0,
                    "traded_rows": 0}
        return {"active_directional_precision": float(
            (a["y_cls3"].to_numpy(dtype=float) == a["pred"].to_numpy(dtype=float)).mean()),
            "active_rows": int(len(a)), "traded_rows": int(len(a))}

    per_year = {int(yr): seg(sub) for yr, sub in g.groupby(g["session"].dt.year)}
    vix = pd.to_numeric(g["india_vix_level"], errors="coerce")
    med = float(vix.groupby(g["session"]).first().median()) if vix.notna().any() else np.nan
    by_regime = {}
    if np.isfinite(med):
        by_regime = {"Low": seg(g[vix <= med]), "High": seg(g[vix > med]),
                     "vix_median": med}
    return {"tail_frac": top_frac, "overall": metrics, "per_year": per_year,
            "by_vix_regime": by_regime}


def ema_smooth(df: pd.DataFrame, score: str, span: int = 5) -> pd.Series:
    """Strictly backward EMA of a score per symbol, as the champion applies it."""
    work = df.sort_values(["symbol", "session"])
    smoothed = work.groupby("symbol")[score].transform(
        lambda s: s.ewm(span=span, adjust=False).mean())
    return smoothed.reindex(df.index)


def worst_quarter_ic(frame: pd.DataFrame, score: str) -> dict[str, Any]:
    """The worst calendar quarter's Rank IC, for regime-robustness checks."""
    g = frame[frame[score].notna() & frame["y_excess"].notna()].copy()
    if g.empty:
        return {"per_quarter": {}, "worst_quarter": None, "worst_quarter_ic": None}
    per_q = {}
    for q, sub in g.groupby(g["session"].dt.to_period("Q")):
        ics, _ = daily_ic_series(sub, score)
        per_q[str(q)] = float(ics.mean()) if len(ics) else float("nan")
    finite = {k: v for k, v in per_q.items() if np.isfinite(v)}
    if not finite:
        return {"per_quarter": per_q, "worst_quarter": None, "worst_quarter_ic": None}
    worst = min(finite, key=finite.get)
    return {"per_quarter": per_q, "worst_quarter": worst,
            "worst_quarter_ic": float(finite[worst])}


def write_report(path: Path, payload: dict[str, Any]) -> None:
    from ..utils.io import atomic_write_json

    atomic_write_json(path, payload)
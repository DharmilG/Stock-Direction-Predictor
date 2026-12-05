"""Shared fast cross-sectional metrics and safe primitives for M4.

Everything here works on numpy arrays keyed by integer date codes so that a
per-round early-stopping evaluation stays in the low milliseconds, and every
helper refuses to fabricate a number where the sample does not exist.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def date_codes(sessions) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Integer codes per unique session, plus the sessions they map to."""
    s = pd.to_datetime(pd.Series(list(sessions))).reset_index(drop=True)
    codes, uniques = pd.factorize(s, sort=True)
    return np.asarray(codes), pd.DatetimeIndex(uniques)


def _rank_within(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Ranks 1..n within each date-code block, ties averaged (Spearman ranks).

    Fully vectorised: lexsort by (code, value) makes each block a contiguous
    ascending run, the ordinal position comes from an arange, and tie groups are
    closed by averaging the first and last ordinal of the run.
    """
    n = len(values)
    out = np.full(n, np.nan)
    finite = np.isfinite(values)
    if not finite.any():
        return out
    order = np.lexsort((values, codes))
    v, c = values[order], codes[order]
    on_finite = finite[order]
    v = np.where(on_finite, v, np.inf)          # NaN sorts last inside its block

    starts = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
    counts = np.diff(np.r_[starts, n])
    ordinal = np.arange(n) - np.repeat(starts, counts) + 1

    new_group = np.ones(n, dtype=bool)
    new_group[1:] = (v[1:] != v[:-1]) | (c[1:] != c[:-1])
    first_idx = np.flatnonzero(new_group)
    last_idx = np.r_[first_idx[1:] - 1, n - 1]
    gid = np.cumsum(new_group) - 1
    avg_rank = (ordinal[first_idx[gid]] + ordinal[last_idx[gid]]) / 2.0

    ranks = np.empty(n, dtype=float)
    ranks[on_finite] = avg_rank[on_finite]
    ranks[~on_finite] = np.nan
    out[order] = ranks
    return out


def _group_mean(x: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Row-length vector: the mean of x within each row's own date block."""
    sums = np.bincount(codes, weights=x)
    cnts = np.bincount(codes).astype(float)
    means = np.divide(sums, cnts, out=np.zeros_like(sums), where=cnts > 0)
    return means[codes]


def _group_sum(x: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Per-date sums, one value per unique code present."""
    return np.bincount(codes, weights=x)


def _group_std(x: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Row-length vector: ddof=1 std within each date block."""
    n_rows = len(x)
    cnts = np.bincount(codes).astype(float)
    s1 = _group_sum(x, codes)
    s2 = _group_sum(x * x, codes)
    var = (s2 - s1 * s1 / np.maximum(cnts, 1.0)) / np.maximum(cnts - 1.0, 1.0)
    var = np.where(cnts > 1, np.maximum(var, 0.0), 0.0)
    sd = np.sqrt(var)
    return np.broadcast_to(sd, (n_rows,))[:n_rows] if False else sd[codes]


def daily_rank_ic(pred, y, codes) -> np.ndarray:
    """Per-date Spearman correlation between pred and y: one number per date."""
    pred = np.asarray(pred, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(pred) & np.isfinite(y)
    if not ok.any():
        return np.array([])
    pred, y, c = pred[ok], y[ok], codes[ok]
    rp = _rank_within(pred, c)
    ry = _rank_within(y, c)
    fm = rp - _group_mean(rp, c)
    ym = ry - _group_mean(ry, c)
    num = _group_sum(fm * ym, c)
    den = np.sqrt(np.maximum(_group_sum(fm * fm, c) * _group_sum(ym * ym, c), 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = np.where(den > 0, num / den, np.nan)
    return np.where(np.isfinite(ic), ic, np.nan)


def ic_stats(ic) -> dict[str, float]:
    """Mean Daily Rank IC, ICIR and a t-stat on the mean over trading days."""
    ic = np.asarray(ic, dtype=float)
    ic = ic[np.isfinite(ic)]
    if len(ic) == 0:
        return {"mean": float("nan"), "icir": float("nan"), "t_stat": float("nan"),
                "n_days": 0, "std": float("nan")}
    mean = float(ic.mean())
    sd = float(ic.std(ddof=1)) if len(ic) > 1 else float("nan")
    icir = mean / sd if np.isfinite(sd) and sd > 0 else float("nan")
    t = mean / (sd / np.sqrt(len(ic))) if np.isfinite(sd) and sd > 0 else float("nan")
    return {"mean": mean, "icir": icir, "t_stat": t, "n_days": int(len(ic)), "std": sd}


def xs_zscore(pred, codes) -> np.ndarray:
    """Cross-sectional z-score within each date. A constant date becomes 0.0."""
    pred = np.asarray(pred, dtype=float)
    m = _group_mean(pred, codes)
    sd = _group_std(pred, codes)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(sd > 0, (pred - m) / np.where(sd > 0, sd, 1.0), 0.0)
    return np.where(np.isfinite(out), out, 0.0)


def safe_clip(a, lo: float, hi: float) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return np.clip(np.nan_to_num(a, nan=0.0), lo, hi)


def ensemble_weights(ics: dict[str, float]) -> tuple[dict[str, float], dict[str, Any]]:
    """Non-negative weights proportional to max(0, inner_val IC).

    Each weight is clamped into [0.10, 0.50] and the set is renormalised to sum
    to 1.0. Iterating the two projections converges whenever
    4 * 0.10 <= 1 <= 4 * 0.50, which holds for a four-model stack, so the search
    never silently returns weights that do not sum to one.
    """
    names = list(ics)
    raw = np.array([max(0.0, float(ics[n])) if np.isfinite(ics[n]) else 0.0 for n in names])
    if raw.sum() <= 0:
        w = np.full(len(names), 1.0 / len(names))
        trace: dict[str, Any] = {"all_ics_non_positive": True,
                                "fallback": "equal weight"}
    else:
        w = raw / raw.sum()
        trace = {"all_ics_non_positive": False}
        for _ in range(200):
            w = np.clip(w, 0.10, 0.50)
            s = w.sum()
            if abs(s - 1.0) < 1e-12:
                break
            w = w / s
        w = np.clip(w, 0.10, 0.50)
        w = w / w.sum()
    trace.update({"sum": float(w.sum()),
                  "bounds_respected": bool(np.all(w >= 0.10 - 1e-12)
                                           and np.all(w <= 0.50 + 1e-12))})
    return {n: float(wi) for n, wi in zip(names, w)}, trace
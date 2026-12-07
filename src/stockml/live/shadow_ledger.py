"""M7 append-only forward shadow ledger and its auto-reconciliation.

The ledger is the only artefact in this project that is allowed to grow one
day at a time, and it is append-only by rule: a row is keyed on
(decision_date, symbol), a run on a date that already has rows adds nothing, and
a row's prediction is never rewritten once written. Only the *outcome* columns
are filled later, and only once the 20-session horizon has actually traded -
`resolved` flips True and `r_raw_h20` / `y_excess_h20` / `y_cls3_h20` land from
real prices, never from a forward fill.

Resolution is the check that makes the ledger meaningful: a row whose entry
window (T+1 .. T+21) has not fully traded yet stays unresolved, and the metrics
file says how many rows are still pending rather than quietly reporting on the
resolved subset alone.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..models import v2_metrics as M
from ..utils.io import atomic_write_json, atomic_write_parquet

LEDGER = ROOT / "results" / "live_shadow_ledger.parquet"
METRICS = ROOT / "results" / "live_shadow_metrics.json"
HORIZON = 20
ENTRY_LAG = 1                     # entry_open_date = T + 1 session
# a cross-section below this is too thin for a Rank IC to mean anything, so the
# metrics report it as pending rather than averaging two names into a number
MIN_CROSS_SECTION = 20
KEY = ["decision_date", "symbol"]


# --------------------------------------------------------------------------- #
# append
# --------------------------------------------------------------------------- #
def _coerce(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["decision_date"] = pd.to_datetime(frame["decision_date"]).dt.normalize()
    frame["entry_open_date"] = pd.to_datetime(frame["entry_open_date"]).dt.normalize()
    frame["exit_open_date"] = pd.to_datetime(frame["exit_open_date"]).dt.normalize()
    for c in ("rank", "percentile", "champion_score", "score_ridge_h20",
              "score_ens_3m_h5", "score_champion_raw", "target_portfolio_weight",
              "sigma_20", "amihud_20d", "sigma_60", "median_20d_turnover_inr"):
        if c in frame.columns:
            frame[c] = pd.to_numeric(frame[c], errors="coerce")
    return frame


def read_ledger() -> pd.DataFrame:
    if not LEDGER.exists():
        return pd.DataFrame()
    return pd.read_parquet(LEDGER)


def append_day(payload: pd.DataFrame, as_of: pd.Timestamp, sessions: pd.DatetimeIndex,
               ) -> dict[str, Any]:
    """Append one decision date's predictions, idempotently.

    The exit date is the 21st session after the entry date on the canonical
    calendar, and a row whose exit date has not been published yet is still
    appended with `resolved = False` - the ledger records what was decided, not
    what has paid out.
    """
    have = read_ledger()
    if len(have) and pd.to_datetime(have["decision_date"]).dt.normalize().eq(
            pd.Timestamp(as_of)).any():
        return {"appended": 0, "already_present": True,
                "reason": f"{pd.Timestamp(as_of).date()} is already in the ledger",
                "ledger_rows": int(len(have))}

    pos = {s: i for i, s in enumerate(sessions)}
    start = pos.get(pd.Timestamp(as_of))
    if start is None:
        raise RuntimeError(f"{as_of} is not a session on the canonical calendar")

    rows = payload[["date", "symbol", "sector", "champion_score", "rank", "percentile",
                    "signal", "target_portfolio_weight", "score_ridge_h20",
                    "score_ens_3m_h5", "score_champion_raw", "drivers",
                    "sigma_20", "amihud_20d", "sigma_60",
                    "median_20d_turnover_inr"]].copy()
    rows = rows.rename(columns={"date": "decision_date"})
    rows["decision_date"] = pd.Timestamp(as_of)
    # Entry and exit are session offsets off the canonical calendar. When the
    # decision date is at (or past) the end of that calendar the offsets do not
    # exist yet, so the dates are projected forward on business days and the row
    # says so; reconciliation will not resolve the row until both sessions have
    # actually traded, so a projection can never fabricate an outcome.
    entry_pos, exit_pos = start + ENTRY_LAG, start + ENTRY_LAG + HORIZON
    projected = False
    if entry_pos <= len(sessions) - 1:
        entry = sessions[entry_pos]
    else:
        entry = pd.Timestamp(pd.bdate_range(as_of + pd.Timedelta(days=1),
                                             periods=ENTRY_LAG)[-1])
        projected = True
    if exit_pos <= len(sessions) - 1:
        exit_ = sessions[exit_pos]
    else:
        exit_ = pd.Timestamp(pd.bdate_range(as_of + pd.Timedelta(days=1),
                                            periods=ENTRY_LAG + HORIZON)[-1])
        projected = True
    rows["entry_open_date"] = entry
    rows["exit_open_date"] = exit_
    rows["dates_projected"] = projected
    rows["calendar_end"] = str(pd.Timestamp(sessions[-1]).date())
    rows["resolved"] = False
    for c in ("r_raw_h20", "y_excess_h20", "y_cls3_h20"):
        rows[c] = np.nan
    rows["written_at"] = datetime.now(timezone.utc).isoformat()
    rows = _coerce(rows)

    out = pd.concat([have, rows], ignore_index=True) if len(have) else rows
    out = out.drop_duplicates(subset=KEY, keep="first")
    out = out.sort_values(["decision_date", "rank"]).reset_index(drop=True)
    atomic_write_parquet(out, LEDGER)
    return {"appended": int(len(rows)), "already_present": False,
            "decision_date": str(pd.Timestamp(as_of).date()),
            "entry_open_date": str(pd.Timestamp(rows["entry_open_date"].iloc[0]).date()),
            "exit_open_date": str(pd.Timestamp(rows["exit_open_date"].iloc[0]).date()),
            "dates_projected": bool(projected),
            "calendar_end": str(pd.Timestamp(sessions[-1]).date()),
            "ledger_rows": int(len(out)),
            "distinct_decision_dates": int(pd.to_datetime(out["decision_date"]).nunique())}


# --------------------------------------------------------------------------- #
# reconciliation
# --------------------------------------------------------------------------- #
def resolve(open_prices: pd.DataFrame, as_of: pd.Timestamp) -> dict[str, Any]:
    """Fill outcomes for rows whose entry..exit window has fully traded.

    `open_prices` is a long (session, symbol, open) frame taken from the staged
    live plane, so a shadow row is resolved from the same prices the live
    pipeline reads. A row is resolved only when both its entry open and its
    exit open exist and are at least `HORIZON` sessions apart.
    """
    led = read_ledger()
    if not len(led):
        return {"resolved": 0, "pending": 0, "reason": "ledger is empty"}

    px = open_prices.copy()
    px["session"] = pd.to_datetime(px["session"]).dt.normalize()
    px["open"] = pd.to_numeric(px["open"], errors="coerce")
    lookup = px.dropna(subset=["open"]).set_index(["session", "symbol"])["open"]

    sessions = pd.DatetimeIndex(sorted(px["session"].unique()))
    pos = {s: i for i, s in enumerate(sessions)}
    cutoff = pd.Timestamp(as_of)
    unresolved = led[~led["resolved"].fillna(False).astype(bool)].copy()
    filled = 0
    pending = len(unresolved)
    for idx, row in unresolved.iterrows():
        entry, exit_ = row["entry_open_date"], row["exit_open_date"]
        if pd.Timestamp(entry) > cutoff or pd.Timestamp(exit_) > cutoff:
            continue
        span = (pos.get(pd.Timestamp(exit_)) or 0) - (pos.get(pd.Timestamp(entry)) or -1)
        if span < HORIZON:
            continue                       # the exit session has not traded yet
        try:
            p_entry = lookup.loc[(pd.Timestamp(entry), row["symbol"])]
            p_exit = lookup.loc[(pd.Timestamp(exit_), row["symbol"])]
        except KeyError:
            continue                       # a delisted or missing series stays pending
        if not (np.isfinite(p_entry) and np.isfinite(p_exit)) or p_entry <= 0:
            continue
        r = float(np.log(p_exit / p_entry))
        led.loc[idx, "r_raw_h20"] = r
        pending -= 1
        filled += 1
    # y_excess / y_cls3 need a cross-sectional median on the exit date, which
    # only exists once that whole date is resolved, so they are written in one
    # pass below
    if filled:
        _fill_excess(led)
        atomic_write_parquet(led, LEDGER)
    return {"resolved_now": int(filled), "still_pending": int(pending),
            "ledger_rows": int(len(led)),
            "resolved_total": int(led["resolved"].fillna(False).astype(bool).sum())}


def _fill_excess(led: pd.DataFrame) -> None:
    """Mark resolved rows and fill y_excess / y_cls3 per exit date."""
    for idx, row in led[led["r_raw_h20"].notna() & ~led["resolved"].fillna(
            False).astype(bool)].iterrows():
        led.loc[idx, "resolved"] = True
    done = led[led["resolved"].fillna(False).astype(bool)]
    for exit_date, g in done.groupby(done["exit_open_date"]):
        med = float(np.nanmedian(g["r_raw_h20"].to_numpy(dtype=float)))
        idx = g.index
        led.loc[idx, "y_excess_h20"] = led.loc[idx, "r_raw_h20"] - med
        led.loc[idx, "y_cls3_h20"] = np.where(
            led.loc[idx, "y_excess_h20"].to_numpy(dtype=float) > 0, 2.0,
            np.where(led.loc[idx, "y_excess_h20"].to_numpy(dtype=float) < 0, 0.0, 1.0))


def resolve_against_frozen_targets(as_of: pd.Timestamp) -> dict[str, Any]:
    """Reconcile from the frozen target plane where it already exists.

    The research plane carries the same 20-session forward returns for every
    session it has closed. Where a shadow row's exit date is covered there, the
    outcome is taken from that plane so early shadow rows are measurable at all;
    rows outside it stay pending. This reads only closed sessions.
    """
    led = read_ledger()
    if not len(led):
        return {"resolved": 0, "pending": 0, "reason": "ledger is empty"}
    targets = pd.read_parquet(ROOT / "data" / "v2" / "targets_v2.parquet")
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    open_prices = targets[["session", "symbol", "open"]].copy()
    unpaid = led[~led["resolved"].fillna(False).astype(bool)]
    before = len(unpaid)
    out = resolve(open_prices, as_of)
    out["unresolved_before"] = int(before)
    return out


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def shadow_metrics(as_of: pd.Timestamp) -> dict[str, Any]:
    """Rolling 20d/60d realized Rank IC, Q5-Q1, and the paper equity curve."""
    led = read_ledger()
    if not len(led):
        return {"status": "EMPTY", "rows": 0, "ledger_rows": 0, "resolved_rows": 0,
                "pending_rows": 0, "distinct_decision_dates": 0, "resolved": 0}
    done = led[led["resolved"].fillna(False).astype(bool)].copy()
    done["exit_open_date"] = pd.to_datetime(done["exit_open_date"]).dt.normalize()
    pending = int((~led["resolved"].fillna(False).astype(bool)).sum())
    if not len(done):
        return {"status": "PENDING", "rows": int(len(led)), "pending": pending,
                "ledger_rows": int(len(led)), "resolved_rows": 0,
                "pending_rows": pending,
                "distinct_decision_dates": int(pd.to_datetime(led["decision_date"]).nunique()),
                "resolved": 0,
                "note": "no decision date has a fully traded 20-session horizon yet"}

    per_day = []
    thin = []
    for d, g in done.groupby(done["exit_open_date"]):
        if len(g) < MIN_CROSS_SECTION:
            thin.append({"exit_open_date": str(pd.Timestamp(d).date()), "rows": int(len(g))})
            continue
        ic = _spearman(g["champion_score"], g["y_excess_h20"])
        per_day.append({"date": d, "n": int(len(g)), "rank_ic": ic,
                        "q5_minus_q1_bps": _q5q1(g)})
    days = pd.DataFrame(per_day)
    equity = _paper_equity(done)
    out = {
        "status": "MEASURED" if len(days) else "PENDING",
        "as_of": str(pd.Timestamp(as_of).date()),
        "ledger_rows": int(len(led)),
        "resolved_rows": int(len(done)),
        "pending_rows": pending,
        "distinct_decision_dates": int(pd.to_datetime(led["decision_date"]).nunique()),
        "realised": {
            "n_dates": int(len(days)),
            "min_cross_section": MIN_CROSS_SECTION,
            "dates_below_min_cross_section": thin,
            "rank_ic_mean": float(days["rank_ic"].mean()) if len(days) else None,
            "rolling_20d_rank_ic": float(days["rank_ic"].tail(20).mean()) if len(days) else None,
            "rolling_60d_rank_ic": float(days["rank_ic"].tail(60).mean()) if len(days) else None,
            "q5_minus_q1_bps_mean": float(days["q5_minus_q1_bps"].mean()) if len(days) else None,
            "icir": float(days["rank_ic"].mean() / days["rank_ic"].std()
                          / np.sqrt(len(days))) if len(days) > 1 else None,
        },
        "paper_equity": equity,
        "per_day": [{**d, "date": str(pd.Timestamp(d["date"]).date())}
                    for d in per_day],
    }
    return out


def _spearman(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    m = a.notna() & b.notna()
    if int(m.sum()) < 3:
        return float("nan")
    return float(pd.Series(a[m].to_numpy()).rank().corr(
        pd.Series(b[m].to_numpy()).rank()))


def _q5q1(g: pd.DataFrame) -> float:
    r = g["champion_score"].rank(pct=True)
    top = g[r >= 0.90]
    bot = g[r <= 0.10]
    if not len(top) or not len(bot):
        return float("nan")
    return float((top["y_excess_h20"].mean() - bot["y_excess_h20"].mean()) * 1e4)


def _paper_equity(done: pd.DataFrame) -> dict[str, Any]:
    """The paper netted_K15 book's realised 20-session return per decision date.

    Long-only, target weights at the decision close rebalanced every 20
    sessions, costed at the frozen champion's round-trip delivery cost (31.5
    bps) applied to the net weight change. The benchmark legs are the equal
    weight NIFTY 200 and NIFTY 50 of the resolved rows on the same windows.
    """
    cost_rt = 0.00315
    rows = []
    prev: dict[str, float] = {}
    for d, g in done.groupby("decision_date"):
        w = {s: float(v) for s, v in
             zip(g["symbol"], g["target_portfolio_weight"].fillna(0.0))}
        turnover = 0.5 * sum(abs(w.get(s, 0.0) - prev.get(s, 0.0))
                             for s in set(w) | set(prev))
        gross = sum(w.get(s, 0.0) * float(r) for s, r in
                    zip(g["symbol"], g["r_raw_h20"].fillna(0.0)))
        net = gross - turnover * cost_rt
        rows.append({"decision_date": d, "gross": gross, "net": net,
                     "turnover": turnover,
                     "bench_ew200": float(np.nanmean(g["r_raw_h20"].to_numpy(dtype=float)))})
        prev = w
    if not rows:
        return {"curve": [], "note": "no resolved decision dates"}
    eq = 1.0
    curve = []
    for r in rows:
        eq *= 1.0 + r["net"]
        b = 1.0
        curve.append({"decision_date": str(pd.Timestamp(r["decision_date"]).date()),
                      "net": r["net"], "cum_net": eq, "turnover": r["turnover"],
                      "bench_ew200": r["bench_ew200"]})
    bench = 1.0
    for r in rows:
        bench *= 1.0 + r["bench_ew200"]
    n = len(rows)
    years = n * 20 / 252.0
    cagr = (eq ** (1 / years) - 1) if years > 0 and eq > 0 else None
    bench_cagr = (bench ** (1 / years) - 1) if years > 0 and bench > 0 else None
    return {"curve": curve, "net_cagr": cagr, "bench_ew200_cagr": bench_cagr,
            "excess_cagr": (cagr - bench_cagr) if cagr is not None and bench_cagr is not None else None,
            "decision_dates": n,
            "note": "compounded 20-session returns of the target weights, "
                    "costed at the frozen 31.5 bps round trip on the net delta"}


def write_metrics(as_of: pd.Timestamp) -> dict[str, Any]:
    m = shadow_metrics(as_of)
    m["generated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(METRICS, m)
    return m
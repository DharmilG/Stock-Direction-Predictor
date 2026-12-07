"""M7 append-only forward shadow ledger and its auto-reconciliation.

The ledger is the only artefact in this project that is allowed to grow one
day at a time, and it is append-only by rule: a row is keyed on
(decision_date, symbol), a run on a date that already has rows adds nothing, and
a row's prediction is never rewritten once written. Only the *outcome* columns
are filled later, and only once a horizon has actually traded - `resolved`
flips True and `r_raw_h20` / `y_excess_h20` / `y_cls3_h20` (and the 5-session
`r_raw_h5` / `y_excess_h5` that grade the short call in a week) land from real
prices, never from a forward fill.

Resolution is the check that makes the ledger meaningful: a row whose entry
window has not fully traded yet stays unresolved, and the metrics file says how
many rows are still pending rather than quietly reporting on the resolved
subset alone.

Because the parquet is gitignored, every newly appended row is also mirrored to
an append-only JSONL backup, so a clean checkout cannot silently take the only
forward record with it.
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
HORIZON_5D = 5
ENTRY_LAG = 1                     # entry_open_date = T + 1 session
# a cross-section below this is too thin for a Rank IC to mean anything, so the
# metrics report it as pending rather than averaging two names into a number
MIN_CROSS_SECTION = 20
KEY = ["decision_date", "symbol"]


# --------------------------------------------------------------------------- #
# append
# --------------------------------------------------------------------------- #
BACKUP = ROOT / "results" / "live_shadow_ledger_backup.jsonl"
PREDICT_COLUMNS = ["date", "symbol", "sector", "champion_score", "rank", "percentile",
                   "signal", "target_portfolio_weight", "score_ridge_h20",
                   "score_ens_3m_h5", "score_champion_raw", "drivers",
                   "sigma_20", "amihud_20d", "sigma_60",
                   "median_20d_turnover_inr",
                   "score_5d", "rank_5d", "signal_5d", "alignment", "h5_top_drivers"]
HORIZONS = ((20, "exit_open_date", "resolved", "r_raw_h20", "y_excess_h20", "y_cls3_h20"),
            (5, "exit_open_date_h5", "resolved_h5", "r_raw_h5", "y_excess_h5", None))


def _coerce(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for c in ("decision_date", "entry_open_date", "exit_open_date",
              "exit_open_date_h5"):
        if c in frame.columns:
            frame[c] = pd.to_datetime(frame[c]).dt.normalize()
    for c in ("rank", "percentile", "champion_score", "score_ridge_h20",
              "score_ens_3m_h5", "score_champion_raw", "target_portfolio_weight",
              "sigma_20", "amihud_20d", "sigma_60", "median_20d_turnover_inr",
              "rank_5d", "score_5d"):
        if c in frame.columns:
            frame[c] = pd.to_numeric(frame[c], errors="coerce")
    return frame


def read_ledger() -> pd.DataFrame:
    if not LEDGER.exists():
        return pd.DataFrame()
    return pd.read_parquet(LEDGER)


def _mirror_to_backup(rows: pd.DataFrame) -> dict[str, Any]:
    """Append the new rows to the append-only JSONL backup.

    The parquet this mirrors is gitignored, so a stray `git clean` would take
    the only forward record with it. Every row is written with the key it is
    keyed on and the timestamp it was written, and a row whose key is already
    in the file is skipped, so re-running a day cannot duplicate the backup.
    """
    seen: set[tuple[str, str]] = set()
    if BACKUP.exists():
        for line in BACKUP.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen.add((str(row.get("decision_date")), str(row.get("symbol"))))
    fresh = []
    for record in json.loads(rows.to_json(orient="records", date_format="iso")):
        key = (str(record.get("decision_date")), str(record.get("symbol")))
        if key in seen:
            continue
        seen.add(key)
        fresh.append(record)
    if fresh:
        with open(BACKUP, "a", encoding="utf-8") as fh:
            for record in fresh:
                fh.write(json.dumps(record, default=str) + "\n")
    try:
        relative = str(BACKUP.relative_to(ROOT))
    except ValueError:                       # a backup path outside the repo root
        relative = str(BACKUP)
    return {"backed_up": int(len(fresh)), "backup_lines": int(len(seen)),
            "backup_path": relative}


def forward_session(as_of: pd.Timestamp, sessions: pd.DatetimeIndex, offset: int
                    ) -> tuple[pd.Timestamp, bool]:
    """The session `offset` positions after `as_of`, projected if past the end."""
    pos = {s: i for i, s in enumerate(sessions)}
    start = pos.get(pd.Timestamp(as_of), len(sessions) - 1)
    target = start + offset
    if target <= len(sessions) - 1:
        return sessions[target], False
    return pd.Timestamp(pd.bdate_range(as_of + pd.Timedelta(days=1),
                                      periods=offset)[-1]), True


def forward_window(as_of: pd.Timestamp, sessions: pd.DatetimeIndex,
                   start_offset: int, end_offset: int) -> list[str]:
    """The [start, end] of a forward session window, as ISO date strings.

    Both ends are projected forward on business days when they fall past the end
    of the canonical calendar, so a window is never silently collapsed onto the
    decision date itself.
    """
    lo, _ = forward_session(as_of, sessions, start_offset)
    hi, _ = forward_session(as_of, sessions, end_offset)
    return [str(pd.Timestamp(lo).date()), str(pd.Timestamp(hi).date())]


def append_day(payload: pd.DataFrame, as_of: pd.Timestamp, sessions: pd.DatetimeIndex,
               ) -> dict[str, Any]:
    """Append one decision date's predictions, idempotently.

    Both horizons are written from the same decision: the 20-day book's exit is
    T+21 and the 5-day call's exit is T+6, so the short call grades in a week.
    A row whose exit has not been published yet is still appended with
    `resolved = False` - the ledger records what was decided, not what paid out.
    """
    have = read_ledger()
    if len(have) and pd.to_datetime(have["decision_date"]).dt.normalize().eq(
            pd.Timestamp(as_of)).any():
        return {"appended": 0, "already_present": True,
                "reason": f"{pd.Timestamp(as_of).date()} is already in the ledger",
                "ledger_rows": int(len(have))}

    pos = {s: i for i, s in enumerate(sessions)}
    if pd.Timestamp(as_of) not in pos:
        raise RuntimeError(f"{as_of} is not a session on the canonical calendar")

    missing = [c for c in PREDICT_COLUMNS if c not in payload.columns]
    if missing:
        raise RuntimeError(f"the payload is missing ledger columns: {missing}")
    rows = payload[PREDICT_COLUMNS].copy()
    rows = rows.rename(columns={"date": "decision_date"})
    rows["decision_date"] = pd.Timestamp(as_of)

    # Entry and exit are session offsets off the canonical calendar. When the
    # decision date is at (or past) the end of that calendar the offsets do not
    # exist yet, so the dates are projected forward on business days and the row
    # says so; reconciliation will not resolve a row until both of its sessions
    # have actually traded, so a projection can never fabricate an outcome.
    entry, projected = forward_session(as_of, sessions, ENTRY_LAG)
    exit20, proj20 = forward_session(as_of, sessions, ENTRY_LAG + HORIZON)
    exit5, proj5 = forward_session(as_of, sessions, ENTRY_LAG + HORIZON_5D)
    rows["entry_open_date"] = entry
    rows["exit_open_date"] = exit20
    rows["exit_open_date_h5"] = exit5
    rows["dates_projected"] = bool(projected or proj20 or proj5)
    rows["calendar_end"] = str(pd.Timestamp(sessions[-1]).date())
    rows["resolved"] = False
    rows["resolved_h5"] = False
    for c in ("r_raw_h20", "y_excess_h20", "y_cls3_h20", "r_raw_h5", "y_excess_h5"):
        rows[c] = np.nan
    rows["written_at"] = datetime.now(timezone.utc).isoformat()
    rows = _coerce(rows)

    out = pd.concat([have, rows], ignore_index=True) if len(have) else rows
    out = out.drop_duplicates(subset=KEY, keep="first")
    out = out.sort_values(["decision_date", "rank"]).reset_index(drop=True)
    atomic_write_parquet(out, LEDGER)
    backup = _mirror_to_backup(rows)
    return {"appended": int(len(rows)), "already_present": False,
            "decision_date": str(pd.Timestamp(as_of).date()),
            "entry_open_date": str(pd.Timestamp(entry).date()),
            "exit_open_date": str(pd.Timestamp(exit20).date()),
            "exit_open_date_h5": str(pd.Timestamp(exit5).date()),
            "dates_projected": bool(rows["dates_projected"].iloc[0]),
            "calendar_end": str(pd.Timestamp(sessions[-1]).date()),
            "backup": backup,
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
    exit open exist and are at least the horizon's sessions apart.

    Both horizons are resolved in one pass over the ledger: the 20-day book and
    the 5-day call, whose exit is T+6 and which therefore grades in a week.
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

    filled: dict[str, int] = {}
    pending: dict[str, int] = {}
    for horizon, exit_col, resolved_col, r_col, _, _cls in HORIZONS:
        # a ledger written before a horizon existed has none of its columns
        if exit_col not in led.columns:
            led[exit_col] = pd.NaT
        if resolved_col not in led.columns:
            led[resolved_col] = False
        if r_col not in led.columns:
            led[r_col] = np.nan
        unresolved = led[~led[resolved_col].fillna(False).astype(bool)].copy()
        count = 0
        still = len(unresolved)
        for idx, row in unresolved.iterrows():
            exit_ = row[exit_col]
            if pd.isna(exit_):
                continue
            entry, exit_ = row["entry_open_date"], pd.Timestamp(exit_)
            if pd.isna(entry) or pd.Timestamp(entry) > cutoff or exit_ > cutoff:
                continue
            span = (pos.get(exit_) or 0) - (pos.get(pd.Timestamp(entry)) or -1)
            if span < horizon:
                continue                   # the exit session has not traded yet
            try:
                p_entry = lookup.loc[(pd.Timestamp(entry), row["symbol"])]
                p_exit = lookup.loc[(exit_, row["symbol"])]
            except KeyError:
                continue                   # a delisted or missing series stays pending
            if not (np.isfinite(p_entry) and np.isfinite(p_exit)) or p_entry <= 0:
                continue
            led.loc[idx, r_col] = float(np.log(p_exit / p_entry))
            still -= 1
            count += 1
        filled[f"h{horizon}"] = count
        pending[f"h{horizon}"] = still

    # y_excess / y_cls3 need a cross-sectional median on the exit date, which
    # only exists once that whole date is resolved, so they are written in one
    # pass below
    if any(filled.values()):
        _fill_excess(led)
        atomic_write_parquet(led, LEDGER)
    out = {"resolved_now": sum(filled.values()), "by_horizon": filled,
           "still_pending": sum(pending.values()), "pending_by_horizon": pending,
           "ledger_rows": int(len(led))}
    for horizon, _exit, resolved_col, _r, _y, _c in HORIZONS:
        out[f"resolved_total_h{horizon}"] = int(
            led[resolved_col].fillna(False).astype(bool).sum())
    out["resolved_total"] = out["resolved_total_h20"]
    return out


def _fill_excess(led: pd.DataFrame) -> None:
    """Mark resolved rows and fill y_excess / y_cls3 per exit date."""
    for horizon, exit_col, resolved_col, r_col, y_col, cls_col in HORIZONS:
        if r_col not in led.columns:
            continue
        fresh = led[led[r_col].notna() & ~led[resolved_col].fillna(False).astype(bool)]
        led.loc[fresh.index, resolved_col] = True
        done = led[led[resolved_col].fillna(False).astype(bool)]
        for exit_date, g in done.groupby(done[exit_col]):
            med = float(np.nanmedian(g[r_col].to_numpy(dtype=float)))
            idx = g.index
            led.loc[idx, y_col] = led.loc[idx, r_col] - med
            if cls_col:
                excess = led.loc[idx, y_col].to_numpy(dtype=float)
                led.loc[idx, cls_col] = np.where(excess > 0, 2.0,
                                                 np.where(excess < 0, 0.0, 1.0))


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
    """Realised Rank IC, Q5-Q1 and the paper equity curve, for both horizons.

    The 20-day block is the portfolio-grade measure; the 5-day block grades the
    short directional call and is what fills in first, because a 5-session
    horizon closes six sessions after the decision date.
    """
    led = read_ledger()
    if not len(led):
        return {"status": "EMPTY", "rows": 0, "ledger_rows": 0, "resolved_rows": 0,
                "pending_rows": 0, "distinct_decision_dates": 0, "resolved": 0}
    for col in ("resolved", "resolved_h5"):
        if col not in led.columns:
            led[col] = False
    done20 = led[led["resolved"].fillna(False).astype(bool)].copy()
    done5 = led[led["resolved_h5"].fillna(False).astype(bool)].copy()
    for frame, col in ((done20, "exit_open_date"), (done5, "exit_open_date_h5")):
        if len(frame):
            frame[col] = pd.to_datetime(frame[col]).dt.normalize()
    pending = int((~led["resolved"].fillna(False).astype(bool)).sum())
    pending5 = int((~led["resolved_h5"].fillna(False).astype(bool)).sum())
    dates = int(pd.to_datetime(led["decision_date"]).nunique())

    block20, per20, thin20 = _horizon_block(done20, "champion_score", "y_excess_h20",
                                            "exit_open_date", _q5q1)
    block5, per5, thin5 = _horizon_block(done5, "score_5d", "y_excess_h5",
                                         "exit_open_date_h5", None)
    block5["directional_hit_rate"] = _hit_rate(done5)
    block5["rise_fall_counts"] = _rise_fall(done5)

    if not len(done20) and not len(done5):
        return {"status": "PENDING", "rows": int(len(led)), "pending": pending,
                "ledger_rows": int(len(led)), "resolved_rows": 0,
                "pending_rows": pending,
                "resolved_rows_h5": 0, "pending_rows_h5": pending5,
                "distinct_decision_dates": dates,
                "resolved": 0,
                "realised_h5": _horizon_block(pd.DataFrame(), "score_5d",
                                              "y_excess_h5", "exit_open_date_h5",
                                              None)[0],
                "per_day_h5": [],
                "note": "no decision date has a fully traded horizon yet; the "
                        "5-day call grades six sessions after its decision date "
                        "and the 20-day book twenty-one"}

    equity = _paper_equity(done20)
    return {
        "status": "MEASURED" if (len(per20) or len(per5)) else "PENDING",
        "as_of": str(pd.Timestamp(as_of).date()),
        "ledger_rows": int(len(led)),
        "resolved_rows": int(len(done20)),
        "pending_rows": pending,
        "resolved_rows_h5": int(len(done5)),
        "pending_rows_h5": pending5,
        "distinct_decision_dates": dates,
        "realised": block20,
        "realised_h5": block5,
        "paper_equity": equity,
        "per_day": [{**d, "date": str(pd.Timestamp(d["date"]).date())} for d in per20],
        "per_day_h5": [{**d, "date": str(pd.Timestamp(d["date"]).date())} for d in per5],
        "thin_dates": {"h20": thin20, "h5": thin5},
    }


def _horizon_block(done: pd.DataFrame, score: str, target: str, exit_col: str,
                   spread) -> tuple[dict[str, Any], list[dict], list[dict]]:
    """Daily Rank IC (and the decile spread, when the horizon has one)."""
    if not len(done):
        return ({"n_dates": 0, "min_cross_section": MIN_CROSS_SECTION,
                 "dates_below_min_cross_section": [], "rank_ic_mean": None,
                 "rolling_20d_rank_ic": None, "rolling_60d_rank_ic": None,
                 "q5_minus_q1_bps_mean": None, "icir": None},
                [], [])
    per_day, thin = [], []
    for d, g in done.groupby(done[exit_col]):
        if len(g) < MIN_CROSS_SECTION:
            thin.append({"exit_open_date": str(pd.Timestamp(d).date()), "rows": int(len(g))})
            continue
        row = {"date": d, "n": int(len(g)),
               "rank_ic": _spearman(g[score], g[target])}
        if spread is not None:
            row["q5_minus_q1_bps"] = spread(g)
        per_day.append(row)
    days = pd.DataFrame(per_day)
    return ({
        "n_dates": int(len(days)),
        "min_cross_section": MIN_CROSS_SECTION,
        "dates_below_min_cross_section": thin,
        "rank_ic_mean": float(days["rank_ic"].mean()) if len(days) else None,
        "rolling_20d_rank_ic": float(days["rank_ic"].tail(20).mean()) if len(days) else None,
        "rolling_60d_rank_ic": float(days["rank_ic"].tail(60).mean()) if len(days) else None,
        "q5_minus_q1_bps_mean": (float(days["q5_minus_q1_bps"].mean())
                                 if len(days) and "q5_minus_q1_bps" in days else None),
        "icir": (float(days["rank_ic"].mean() / days["rank_ic"].std()
                      / np.sqrt(len(days))) if len(days) > 1 else None),
    }, per_day, thin)


def _hit_rate(done: pd.DataFrame) -> float | None:
    """How often the 5-day RISE/FALL call matched the realised direction."""
    if not len(done):
        return None
    calls = done[done["signal_5d"].isin(["RISE", "FALL"])].copy()
    if not len(calls):
        return None
    hit = ((calls["signal_5d"] == "RISE") & (calls["y_excess_h5"] > 0)) | \
          ((calls["signal_5d"] == "FALL") & (calls["y_excess_h5"] < 0))
    return float(hit.mean())


def _rise_fall(done: pd.DataFrame) -> dict[str, int]:
    if not len(done):
        return {"RISE": 0, "FALL": 0, "NEUTRAL": 0}
    counts = done["signal_5d"].value_counts().to_dict()
    return {k: int(counts.get(k, 0)) for k in ("RISE", "FALL", "NEUTRAL")}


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
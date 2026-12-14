"""v2.4 Step 2.1: NIFTY 200 announcement backfill and point-in-time dating.

Reuses the existing 50-symbol archive (`data/raw/announcements/`, read-only) and
fetches the remaining 150 symbols with the same NSE endpoint the v1 fetcher uses,
but date-bounded (`from_date`/`to_date`), so no post-2025-11-30 row is ever
returned, persisted or read. Per-symbol checkpoints land in `data/v24/raw_ann/`.

Point-in-time rule, enforced here once: a filing published after 15:30 IST on a
session belongs to the *next* trading session; a filing on a non-trading day
belongs to the next trading session. `decision_date` is therefore always a real
session on or after the filing's IST date, and filings that would map past the
last pre-holdout session are dropped and counted rather than leaked into the
holdout.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ..config import ROOT
from ..data import announcements as ANN
from ..data import filing_filter as FF
from ..utils.io import atomic_write_parquet

V24_DIR = ROOT / "data" / "v24"
RAW_ANN = V24_DIR / "raw_ann"
OUT = V24_DIR / "announcements_nifty200.parquet"
REPORT = ROOT / "results" / "v24_announcements_report.json"
ARCHIVE = ROOT / "data" / "raw" / "announcements"
CAL_PATH = ROOT / "data" / "reference" / "trading_calendar.parquet"

HOLDOUT_START = pd.Timestamp("2025-12-01")
FROM_DATE, TO_DATE = "01-01-2020", "30-11-2025"
IST = pd.Timedelta(hours=5, minutes=30)
MARKET_CLOSE = pd.Timestamp("15:30").time()


def nifty200_symbols() -> list[str]:
    cfg = yaml.safe_load((ROOT / "config" / "universe_v2.yaml").read_text(encoding="utf-8"))
    return [r["symbol"] for r in cfg["symbols"]]


def calendar() -> pd.DatetimeIndex:
    cal = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(CAL_PATH).iloc[:, 0])).tz_localize(None)
    return cal[cal < HOLDOUT_START]


def decision_dates(published_utc: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    """Map UTC timestamps to the first session they could have been traded on.

    After the 15:30 IST close on a *trading* day the filing belongs to the next
    session; on a non-trading day it belongs to the next session outright, so
    the after-close roll applies only when the IST date is itself a session.
    """
    ist = pd.to_datetime(published_utc) + IST
    pos = np.searchsorted(cal.to_numpy(), ist.dt.normalize().to_numpy(), side="left")
    ist_dates = ist.dt.normalize()
    on_session = ist_dates.isin(cal)
    after_close = (ist.dt.time > MARKET_CLOSE) & on_session
    pos = pos + after_close.to_numpy(dtype=int)
    # a filing before the open on a trading day maps to that day (searchsorted
    # left already lands on it); after the close it rolls to the next session
    out = pd.Series(pd.NaT, index=published_utc.index, dtype="datetime64[ns]")
    valid = (pos >= 0) & (pos < len(cal))
    out.loc[valid] = cal.to_numpy()[pos[valid]]
    return out


def fetch_symbol(symbol: str, session) -> pd.DataFrame:
    """Date-bounded fetch for one symbol, checkpointed under data/v24/raw_ann/."""
    RAW_ANN.mkdir(parents=True, exist_ok=True)
    path = RAW_ANN / f"{symbol}.NS.parquet"
    if path.exists():
        return pd.read_parquet(path)
    url = ANN.URL.format(symbol=symbol)
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            r = session.get(url, params={"from_date": FROM_DATE, "to_date": TO_DATE},
                            timeout=60)
            r.raise_for_status()
            payload = r.json()
            if not isinstance(payload, list):
                raise RuntimeError(f"unexpected payload: {type(payload)}")
            frame = ANN.parse_announcements(payload, f"{symbol}.NS")
            break
        except Exception as exc:                       # noqa: BLE001
            last_err = exc
            time.sleep((5, 15, 45)[min(attempt, 2)])
    else:
        raise RuntimeError(f"announcement fetch failed for {symbol}: {last_err}")
    # hard bound before anything is persisted
    frame = frame[pd.to_datetime(frame["published_utc"]) < HOLDOUT_START]
    atomic_write_parquet(frame.reset_index(drop=True), path)
    return frame


def build(fetch: bool = True) -> dict[str, Any]:
    """Assemble the dated, tagged NIFTY 200 announcement plane."""
    symbols = nifty200_symbols()
    cal = calendar()
    session = ANN._session() if fetch else None
    frames: list[pd.DataFrame] = []
    fetched, reused, failed = [], [], []
    for i, sym in enumerate(symbols):
        archive_path = ARCHIVE / f"{sym}.NS.parquet"
        checkpoint = RAW_ANN / f"{sym}.NS.parquet"
        try:
            if archive_path.exists() and not checkpoint.exists():
                f = pd.read_parquet(archive_path)
                f = f[pd.to_datetime(f["published_utc"]) < HOLDOUT_START]
                f = f[pd.to_datetime(f["published_utc"]) >= pd.Timestamp("2020-01-01")]
                RAW_ANN.mkdir(parents=True, exist_ok=True)
                atomic_write_parquet(f.reset_index(drop=True), checkpoint)
                reused.append(sym)
                frames.append(f)
            elif checkpoint.exists():
                frames.append(pd.read_parquet(checkpoint))
                reused.append(sym)
            elif fetch:
                frames.append(fetch_symbol(sym, session))
                fetched.append(sym)
                time.sleep(1.0)
            else:
                failed.append(sym)
        except Exception as exc:                       # noqa: BLE001
            failed.append((sym, str(exc)[:120]))
        if (i + 1) % 25 == 0:
            print(f"  announcements {i + 1}/{len(symbols)} ...", flush=True)

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    df["symbol"] = df["symbol"].astype(str).str.replace(".NS", "", regex=False)
    df["published_utc"] = pd.to_datetime(df["published_utc"])
    df = df[(df["published_utc"] >= pd.Timestamp("2020-01-01"))
            & (df["published_utc"] < HOLDOUT_START)]
    df["published_ist"] = df["published_utc"] + IST
    df["decision_date"] = decision_dates(df["published_utc"], cal)
    dropped_unmapped = int(df["decision_date"].isna().sum())
    df = df[df["decision_date"].notna()].copy()
    df["is_quarterly_result_filing"] = [
        FF.is_quarterly_result_filing(s, t) for s, t in zip(df["subject"], df["text"])]
    df = df.drop_duplicates(subset=["article_id", "symbol"], keep="first")
    df = df.sort_values(["decision_date", "symbol", "published_utc"]).reset_index(drop=True)
    V24_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(df, OUT)

    from . import leakage_scanner as LS

    sample = df.sample(min(2000, len(df)), random_state=42) if len(df) else df
    hits: dict[str, int] = {}
    for row in sample.itertuples():
        for hit in LS.scan_text(f"{row.subject} {row.text}", row.decision_date):
            hits[hit["class"]] = hits.get(hit["class"], 0) + 1
    # timestamp violations: a filing whose IST time is after its session's close
    # but which was still assigned to that session
    ist_time = df["published_ist"].dt.time
    same_day_close = (df["published_ist"].dt.normalize() == df["decision_date"]) \
        & (ist_time > MARKET_CLOSE)
    report = {
        "schema": "v24-announcements-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "symbols_requested": len(symbols),
        "fetched_new": fetched, "reused_archive": reused, "failed": failed,
        "rows": int(len(df)),
        "dropped_unmapped_past_holdout": dropped_unmapped,
        "per_year": {str(int(y)): int(n) for y, n in
                     df.groupby(df["decision_date"].dt.year).size().items()},
        "quarterly_result_filings": int(df["is_quarterly_result_filing"].sum()),
        "timestamp_violations": int(same_day_close.sum()),
        "leakage_scan_sample": {"sample_rows": int(len(sample)), "hits_by_class": hits,
                                "note": "text-pattern hits include legitimate forward "
                                        "references (meeting dates); the timestamp rule "
                                        "above is the binding point-in-time check"},
        "outputs": {"announcements_path": str(OUT.relative_to(ROOT))},
    }
    REPORT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="v2.4 NIFTY 200 announcement backfill")
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()
    report = build(fetch=not args.no_fetch)
    print(json.dumps({"rows": report["rows"], "per_year": report["per_year"],
                      "failed": report["failed"],
                      "timestamp_violations": report["timestamp_violations"],
                      "dropped_unmapped": report["dropped_unmapped_past_holdout"]},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
"""M1: NIFTY 200 data ingestion with point-in-time eligibility (Alpha Engine v2).

Three jobs, all writing to v2 paths so nothing in v1/ is touched:

1. OHLCV via yfinance for the NIFTY 200 symbols plus ^NSEI and ^INDIAVIX.
2. NSE sec_bhavdata_full (turnover + DELIV_PER) joined by symbol and date.
3. A strictly backward-looking eligibility flag per symbol-day:
       is_eligible = (prior_valid_sessions >= 252)
                     & (median_20d_bhavcopy_turnover_inr >= 1e8)
   "prior_valid_sessions" counts sessions strictly BEFORE day t with a valid
   close, and "median_20d" uses only the 20 sessions before t. Nothing at or
   after t is read, so the flag cannot leak the future into a given day's
   features.

Recent IPOs and demergers are NOT dropped: they simply carry
is_eligible=False until they satisfy the history and liquidity bars, and every
filtered row is counted and reported rather than deleted.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml
import yfinance as yf

from ..config import ROOT
from ..utils.io import atomic_write_parquet
from ..utils.logging import setup_logging

RAW_V2 = ROOT / "data" / "raw_v2"
META_V2 = ROOT / "data" / "reference_v2"

OHLCV_START = "2010-01-01"
BHAV_START = date(2020, 1, 1)
LIQUIDITY_MIN_INR = 1e8  # INR 10 crore, 20-session median turnover
MIN_SESSIONS = 252

BHAV_URL = "https://archives.nseindia.com/products/content/sec_bhavdata_full_{dmy}.csv"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Accept": "text/csv,*/*",
    "Referer": "https://www.nseindia.com/",
}


def load_universe() -> dict[str, Any]:
    path = ROOT / "config" / "universe_v2.yaml"
    if not path.exists():
        raise FileNotFoundError('universe_v2.yaml missing; run "python -m stockml.data.v2_universe" first')
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def fetch_ohlcv(symbols: list[str], logger) -> pd.DataFrame:
    """Per-symbol incremental fetch (resumable, mirroring the v1 run_fetch)."""
    RAW_V2.mkdir(parents=True, exist_ok=True)
    tickers = [f"{s}.NS" for s in symbols]
    ok, failed = [], []
    for sym, ticker in zip(symbols, tickers):
        dest = RAW_V2 / f"{sym}.NS.parquet"
        try:
            if dest.exists():
                existing = pd.read_parquet(dest)
                start = pd.to_datetime(existing.index).max().date()
                start = (start + pd.Timedelta(days=1)).isoformat()
            else:
                existing = None
                start = OHLCV_START
            fresh = yf.download(
                ticker,
                start=start,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if fresh is None or len(fresh) == 0:
                if existing is not None and len(existing):
                    ok.append(sym)
                else:
                    failed.append((sym, "no rows returned"))
                continue
            frame = fresh
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = frame.columns.get_level_values(0)
            frame = frame.rename(columns={c: c.lower() for c in frame.columns})
            merged = frame if existing is None else pd.concat([existing, frame[~frame.index.isin(existing.index)]])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            atomic_write_parquet(merged, dest)
            ok.append(sym)
            logger.info("ohlcv %s -> %d rows", sym, len(merged))
        except Exception as exc:  # noqa: BLE001 - one bad ticker must not kill the fetch
            logger.warning("ohlcv FAILED %s: %s", sym, exc)
            failed.append((sym, str(exc)[:200]))
    return pd.DataFrame({"symbol": ok}), failed


def _extra_name(ticker: str) -> str:
    """File-safe name for index tickers: ^NSEI -> IDX_NSEI_DAILY.parquet."""
    return ticker.replace("^", "IDX_") + "_DAILY.parquet"


def _read_csv_tolerant(payload: bytes) -> pd.DataFrame | None:
    """Parse one day of bhavcopy, whether it arrives as CSV or as a ZIP.

    The NSE archive serves both. Some dates come back labelled text/csv while
    actually being a zip buffer (PK\\x03\\x04 magic), which raises a confusing
    "Expected 1 fields, saw 2" tokenizing error in pandas. Always sniff the
    bytes first. The csv-2nd-column fallback is preserved for ragged rows.
    """
    import io
    import zipfile

    raw = payload or b""
    if raw[:2] == b"PK":
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                names = [n for n in archive.namelist() if n.lower().endswith((".csv", ".txt"))]
                if not names:
                    names = archive.namelist()
                raw = archive.read(names[0])
        except Exception:  # noqa: BLE001 - not a usable zip, fall through as text
            pass
    text = raw.decode("utf-8-sig", errors="replace")
    if text.lstrip().startswith("<?xml") or text.lstrip().startswith("<!DOCTYPE"):
        return None  # NSE served an error page, not data
    frame = _parse_csv_text(text)
    if frame is not None:
        frame = frame.rename(columns=lambda c: str(c).strip())
        for col in ("SERIES", "SYMBOL"):
            if col in frame.columns:
                frame[col] = frame[col].astype(str).str.strip()
    return frame


def _parse_csv_text(text: str) -> pd.DataFrame | None:
    """Parse CSV text, tolerating ragged rows that would otherwise kill a day.

    NSE's archive occasionally emits a stray second column (a trailing comma
    inside a quoted symbol or a duplicated delimiter); pandas' strict parser
    then rejects the whole day. Rebuild from the header schema so a malformed
    data row loses only its own junk column.
    """
    import io

    lines = text.splitlines()
    if not lines:
        return None
    header = next(csv.reader([lines[0]]))
    good: list[list[str]] = [header]
    for line in lines[1:]:
        if not line.strip():
            continue
        cells = next(csv.reader([line]))
        if len(cells) > len(header):
            cells = cells[: len(header)]  # extra fields are junk, drop them
        elif len(cells) < len(header):
            cells = cells + [""] * (len(header) - len(cells))
        good.append(cells)
    return pd.DataFrame(good[1:], columns=good[0])


def fetch_extra(ticker: str, dest: Path, start: str, logger) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_parquet(dest) if dest.exists() else None
    if existing is not None and len(existing):
        start = (pd.to_datetime(existing.index).max().date() + pd.Timedelta(days=1)).isoformat()
        if pd.Timestamp(start).date() > pd.Timestamp.today().date():
            logger.info("extra %s already current", ticker)
            return
    frame = yf.download(ticker, start=start, interval="1d", auto_adjust=True, progress=False, threads=False)
    if frame is None or len(frame) == 0:
        logger.warning("extra %s: no rows", ticker)
        return
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame = frame.rename(columns={c: c.lower() for c in frame.columns})
    merged = frame if existing is None else pd.concat([existing, frame[~frame.index.isin(existing.index)]])
    if hasattr(merged, "index") and merged.index.name is None:
        merged.index.name = "timestamp"
    atomic_write_parquet(merged, dest)
    logger.info("extra %s -> %d rows", ticker, len(merged))


def _bhav_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(_HEADERS)
    try:
        s.get("https://www.nseindia.com", timeout=20)
    except Exception:  # noqa: BLE001
        pass
    return s


def fetch_bhavcopy(session: requests.Session, start: date, logger) -> pd.DataFrame:
    """One CSV per trading day -> long frame (symbol, date, TURNOVER_LACS, DELIV_PER)."""
    RAW_V2.mkdir(parents=True, exist_ok=True)
    out_path = RAW_V2 / "nse_bhavcopy_v2.parquet"
    existing = pd.read_parquet(out_path) if out_path.exists() else None
    have = set(pd.to_datetime(existing["date"]).dt.date) if existing is not None and len(existing) else set()
    days = pd.bdate_range(start=start, end=date.today())
    new_frames: list[pd.DataFrame] = []
    _flush_every = 250  # a crash must not lose an hour of fetching
    _since_flush = 0

    def _persist() -> None:
        nonlocal existing, have
        if not new_frames:
            return
        merged = pd.concat(new_frames, ignore_index=True)
        if existing is not None and len(existing):
            merged = pd.concat([existing, merged])
        merged["symbol"] = merged["symbol"].astype(str).str.strip().str.upper()
        merged["date"] = pd.to_datetime(merged["date"])
        merged = merged.drop_duplicates(subset=["symbol", "date"], keep="last")
        merged = merged.sort_values(["date", "symbol"])
        atomic_write_parquet(merged, out_path)
        existing = merged  # next flush must build on this, not on the pre-loop read
        have |= set(pd.to_datetime(merged["date"]).dt.date)
        new_frames.clear()

    for day in days:
        d = day.date()
        if d in have:
            continue
        url = BHAV_URL.format(dmy=d.strftime("%d%m%Y"))
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code == 404:
                continue  # holidays / days before the archive starts
            resp.raise_for_status()
            frame = _read_csv_tolerant(resp.content)
            if frame is None or "SERIES" not in frame.columns:
                continue  # anti-bot block page or an empty day
            frame = frame[frame["SERIES"] == "EQ"]
            if frame.empty:
                continue
            # NSE's header is SYMBOL/SERIES/DATE1/TURNOVER_LACS/DELIV_PER. Normalise to
            # lowercase once here so every downstream path can rely on the names.
            frame = frame.rename(columns={
                "SYMBOL": "symbol", "DATE1": "date", "TURNOVER_LACS": "turnover_lacs",
                "DELIV_PER": "deliv_per",
            })
            keep = [c for c in ("symbol", "date", "turnover_lacs", "deliv_per") if c in frame.columns]
            if "date" not in keep:
                continue  # schema is not what we expect; skip rather than guess
            new_frames.append(frame[keep])
            logger.info("bhavcopy %s -> %d rows", d, len(frame))
        except Exception as exc:  # noqa: BLE001
            logger.warning("bhavcopy %s FAILED: %s", d, str(exc)[:160])
        time.sleep(1.0)
        _since_flush += 1
        if _since_flush >= _flush_every:
            _persist()
            _since_flush = 0

    _persist()
    # After _persist, everything read and fetched is on disk. Re-read so the
    # caller sees the merged truth rather than the empty in-memory buffer.
    return pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame()


def build_eligibility(ohlcv_by_symbol: dict[str, pd.DataFrame], bhav: pd.DataFrame, logger) -> pd.DataFrame:
    """Backward-only eligibility flag per symbol-day (never reads day t or later)."""
    if bhav is None or not len(bhav):
        raise RuntimeError("bhavcopy frame is empty; cannot compute eligibility")
    b = bhav.copy()
    b["symbol"] = b["symbol"].str.strip().str.upper()
    b["date"] = pd.to_datetime(b["date"]).dt.normalize()
    # Bhavcopy turnover is in lakhs of rupees -> rupees.
    b["turnover_inr"] = b["turnover_lacs"].astype(float) * 1e5

    rows: list[dict[str, Any]] = []
    for symbol, frame in ohlcv_by_symbol.items():
        if frame is None or not len(frame):
            continue
        close = pd.to_numeric(frame.get("close"), errors="coerce").dropna()
        close.index = pd.to_datetime(close.index).normalize()
        sessions = close.index.sort_values()
        bsym = b[b["symbol"] == symbol].set_index("date").sort_index()
        for i in range(len(sessions)):
            t = sessions[i]
            prior = sessions[:i]  # strictly before t
            prior_valid = len(prior)
            window = bsym.loc[: sessions[i - 1]] if i > 0 else bsym.iloc[0:0]
            window = window.tail(20)
            med_turn = float(window["turnover_inr"].median()) if len(window) else float("nan")
            rows.append(
                {
                    "symbol": symbol,
                    "date": t,
                    "prior_valid_sessions": prior_valid,
                    "median_20d_turnover_inr": med_turn,
                    "is_eligible": bool(prior_valid >= MIN_SESSIONS and med_turn >= LIQUIDITY_MIN_INR),
                    "ineligible_reason": (
                        "insufficient_history" if prior_valid < MIN_SESSIONS
                        else ("low_liquidity" if not med_turn >= LIQUIDITY_MIN_INR else "")
                    ),
                }
            )
    out = pd.DataFrame(rows)
    atomic_write_parquet(out, META_V2 / "eligibility_v2.parquet")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="M1 NIFTY 200 ingestion.")
    ap.add_argument("--skip-bhav", action="store_true")
    args = ap.parse_args()

    logger = setup_logging(ROOT / "logs" / "v2_ingest.log")
    uni = load_universe()
    symbols = [r["symbol"] for r in uni["symbols"]]
    logger.info("universe %d symbols", len(symbols))

    ok_frame, failed = fetch_ohlcv(symbols, logger)
    for ticker in ("^NSEI", "^INDIAVIX"):
        fetch_extra(ticker, RAW_V2 / _extra_name(ticker), OHLCV_START, logger)

    by_symbol = {}
    for sym in ok_frame["symbol"]:
        p = RAW_V2 / f"{sym}.NS.parquet"
        by_symbol[sym] = pd.read_parquet(p) if p.exists() else None

    session = _bhav_session()
    bhav = pd.DataFrame() if args.skip_bhav else fetch_bhavcopy(session, BHAV_START, logger)
    elig = bhav if not len(bhav) else build_eligibility(by_symbol, bhav, logger)

    report = {
        "universe": len(symbols),
        "ohlcv_ok": int(len(ok_frame)),
        "ohlcv_failed": failed,
        "bhav_rows": int(len(bhav)),
        "eligibility_rows": int(len(elig)) if isinstance(elig, pd.DataFrame) else 0,
    }
    (META_V2).mkdir(parents=True, exist_ok=True)
    (META_V2 / "m1_ingest_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
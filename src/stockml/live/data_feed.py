"""M7 data feed: stage the latest NSE sessions into data/v2/live/.

Two rules are baked in:

  * data/raw_v2 (the frozen M1-M6 research plane) and data/snapshots are only
    ever READ. The live plane is written to data/v2/live/.
  * the staged window must cover the longest feature cascade (252 sessions plus
    margin), so a live score is computed from the same history the training
    pipeline saw, never from a 21-session stub.

The fetch path uses yfinance for the recent tail only; when the network is
unavailable it stages from the frozen plane and says so explicitly in the
returned status, because a silent fallback would look identical to a live fetch.
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..utils.io import atomic_write_parquet

RAW_V2 = ROOT / "data" / "raw_v2"
LIVE_DIR = ROOT / "data" / "v2" / "live"
UNIVERSE_CFG = ROOT / "config" / "universe_v2.yaml"

# 252 sessions of feature history plus margin for the rolling windows
WINDOW_SESSIONS = 600
FETCH_TAIL_DAYS = 30


def universe_symbols() -> list[str]:
    import yaml

    cfg = yaml.safe_load(UNIVERSE_CFG.read_text(encoding="utf-8"))
    return [r["symbol"] for r in cfg["symbols"]]


def _latest_session(index: pd.DatetimeIndex) -> pd.Timestamp:
    return pd.Timestamp(index.max())


def stage_from_frozen_plane(window: int = WINDOW_SESSIONS) -> dict[str, Any]:
    """Stage the most recent `window` sessions of the frozen plane into live."""
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    syms = universe_symbols()
    frames = []
    for sym in syms:
        path = RAW_V2 / f"{sym}.NS.parquet"
        if not path.exists():
            continue
        f = pd.read_parquet(path)
        f.index = pd.DatetimeIndex(pd.to_datetime(f.index)).tz_localize(None)
        f = f[~f.index.duplicated(keep="last")].sort_index().iloc[-window:]
        f = f.reset_index().rename(columns={"index": "session", "Date": "session"})
        f.columns = [str(c).lower() for c in f.columns]
        f["symbol"] = sym
        frames.append(f)
    ohlcv = pd.concat(frames, ignore_index=True)
    ohlcv["session"] = pd.to_datetime(ohlcv["session"]).dt.normalize()
    ohlcv = ohlcv[["session", "symbol", "open", "high", "low", "close", "volume"]]
    latest = _latest_session(pd.DatetimeIndex(sorted(ohlcv["session"].unique())))

    bhav = pd.read_parquet(RAW_V2 / "nse_bhavcopy_v2.parquet")
    bhav["session"] = pd.to_datetime(bhav["date"]).dt.normalize()
    bhav["tot_trd_val_inr"] = pd.to_numeric(bhav["turnover_lacs"], errors="coerce") * 1e5
    bhav["deliv_per"] = pd.to_numeric(bhav["deliv_per"], errors="coerce")
    # keep exactly the staged session window, so the live dir stays lean
    staged_sessions = pd.DatetimeIndex(sorted(ohlcv["session"].unique()))
    bhav = bhav[bhav["session"].isin(set(staged_sessions))]
    bhav = bhav[["session", "symbol", "tot_trd_val_inr", "deliv_per"]]

    idx = {}
    for name, path in (("nifty_close", RAW_V2 / "IDX_NSEI_DAILY.parquet"),
                       ("vix_close", RAW_V2 / "IDX_INDIAVIX_DAILY.parquet")):
        d = pd.read_parquet(path)
        d.index = pd.DatetimeIndex(pd.to_datetime(d.index)).tz_localize(None)
        idx[name] = pd.Series(d["close"].to_numpy(dtype=float), index=d.index)
    market = pd.DataFrame(idx)
    market = market[market.index <= latest].iloc[-window:]
    # India VIX is only ever forward-filled, max 2 sessions, like M3
    market["vix_close"] = market["vix_close"].ffill(limit=2)

    atomic_write_parquet(ohlcv, LIVE_DIR / "ohlcv.parquet")
    atomic_write_parquet(bhav, LIVE_DIR / "bhavcopy.parquet")
    market = market.reset_index()
    market.columns = ["session", "nifty_close", "vix_close"]
    market["session"] = pd.to_datetime(market["session"]).dt.normalize()
    atomic_write_parquet(market, LIVE_DIR / "index.parquet")

    return {
        "status": "STAGED_FROM_FROZEN_PLANE",
        "latest_session": str(latest.date()),
        "symbols_staged": int(ohlcv["symbol"].nunique()),
        "sessions_staged": int(ohlcv["session"].nunique()),
        "ohlcv_rows": int(len(ohlcv)),
        "bhavcopy_rows": int(len(bhav)),
        "staged_at": datetime.now(timezone.utc).isoformat(),
        "note": "the frozen v2 raw plane is the latest available NSE data; no "
                "network fetch was performed and no frozen file was written",
    }


def stage_live_data(window: int = WINDOW_SESSIONS, fetch: bool = False) -> dict[str, Any]:
    """Stage the live window, optionally attempting a real incremental fetch.

    A fetch is an *addition* to the frozen plane, never a replacement for it: if
    the network is unavailable the runner still has a complete window and says
    which sessions it covers. The returned status always carries the same keys,
    so a caller can never mistake a fetch failure for a missing window.

    The Bhavcopy is fetched alongside the OHLCV tail, because the champion's
    liquidity features come from rupee turnover and delivery percentage: OHLCV
    alone cannot make a name eligible. Whether the decision date is actually
    scorable is decided by the Bhavcopy's latest session, not by this status.
    """
    staged = stage_from_frozen_plane(window)
    if not fetch:
        return staged
    staged["bhavcopy_fetch"] = fetch_bhavcopy_live()
    fetched = _fetch_tail()
    if fetched.get("status") != "FETCHED":
        live = pd.read_parquet(LIVE_DIR / "ohlcv.parquet")
        staged["status"] = "STAGED_FROM_FROZEN_PLANE_FETCH_FAILED"
        staged["fetch_reason"] = fetched.get("reason", "unknown")
        staged["latest_session"] = str(pd.Timestamp(live["session"].max()).date())
        staged["note"] = ("the incremental fetch failed, so the runner falls back "
                          "to the frozen NSE plane; the window is complete and "
                          "the decision date is its latest session, not today's")
        return staged
    staged.update(fetched)
    staged["status"] = "FETCHED"
    staged["note"] = ("staged from the frozen NSE plane and extended with a live "
                      "incremental fetch; no frozen file was written")
    return staged


def latest_bhavcopy_session() -> str | None:
    """The most recent Bhavcopy session staged, from the live plane only."""
    path = LIVE_DIR / "bhavcopy.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    column = "session" if "session" in frame.columns else "date"
    if column not in frame.columns:
        return None
    return str(pd.Timestamp(pd.to_datetime(frame[column]).max()).date())


def fetch_bhavcopy_live(days: int = 10) -> dict[str, Any]:
    """Fetch recent NSE Bhavcopy days into data/v2/live/ only.

    The M1 fetcher writes straight into data/raw_v2, which is the frozen
    research plane this project must never write, so the live path builds the
    same request itself and stages its own copy. A day that returns 404 is a
    holiday; a day that returns something other than the EQ schema is an
    anti-bot block page, and both are skipped rather than guessed at.
    """
    import requests

    from ..data.v2_ingest import BHAV_URL, _HEADERS

    try:
        session = requests.Session()
        session.headers.update(_HEADERS)
        try:
            session.get("https://www.nseindia.com", timeout=20)
        except Exception:                                     # noqa: BLE001
            pass
        start = (date.today() - timedelta(days=days)).isoformat()
        frames = []
        for day in pd.bdate_range(start=start, end=date.today()):
            d = day.date()
            url = BHAV_URL.format(dmy=d.strftime("%d%m%Y"))
            try:
                resp = session.get(url, timeout=30)
                if resp.status_code == 404:
                    continue
                resp.raise_for_status()
                frame = _read_bhavcopy_bytes(resp.content)
                if frame is None or "SERIES" not in frame.columns:
                    continue
                frame = frame[frame["SERIES"] == "EQ"]
                if frame.empty:
                    continue
                frame = frame.rename(columns={
                    "SYMBOL": "symbol", "DATE1": "date", "TURNOVER_LACS": "turnover_lacs",
                    "DELIV_PER": "deliv_per"})
                keep = [c for c in ("symbol", "date", "turnover_lacs", "deliv_per")
                        if c in frame.columns]
                if "date" not in keep:
                    continue
                frames.append(frame[keep])
            except Exception:                                 # noqa: BLE001
                continue
            time.sleep(0.4)
    except Exception as exc:                                   # pragma: no cover
        return {"status": "BHAVCOPY_FETCH_FAILED", "reason": str(exc)[:200]}

    if not frames:
        return {"status": "BHAVCOPY_FETCH_FAILED",
                "reason": "no Bhavcopy day returned the EQ schema in the last "
                          f"{days} business days"}
    new = pd.concat(frames, ignore_index=True)
    new["symbol"] = new["symbol"].astype(str).str.strip().str.upper()
    new["session"] = pd.to_datetime(new["date"]).dt.normalize()
    new["tot_trd_val_inr"] = pd.to_numeric(new["turnover_lacs"], errors="coerce") * 1e5
    new["deliv_per"] = pd.to_numeric(new["deliv_per"], errors="coerce")
    # the live plane's schema, so a merge with the frozen slice is a real merge
    new = new[["session", "symbol", "tot_trd_val_inr", "deliv_per"]]

    path = LIVE_DIR / "bhavcopy.parquet"
    if path.exists():
        have = pd.read_parquet(path)
        if "session" not in have.columns and "date" in have.columns:
            have = have.rename(columns={"date": "session"})
        merged = pd.concat([have, new], ignore_index=True)
    else:
        merged = new
    merged["session"] = pd.to_datetime(merged["session"]).dt.normalize()
    merged = merged.drop_duplicates(subset=["session", "symbol"], keep="last")
    merged = merged.sort_values(["session", "symbol"]).reset_index(drop=True)
    atomic_write_parquet(merged, path)
    return {"status": "BHAVCOPY_FETCHED", "fetched_rows": int(len(new)),
            "fetched_days": sorted({str(d.date()) for d in new["session"]}),
            "latest_session": str(pd.Timestamp(merged["session"].max()).date()),
            "bhavcopy_rows": int(len(merged)),
            "path": str(path.relative_to(ROOT))}


def _read_bhavcopy_bytes(payload: bytes) -> pd.DataFrame | None:
    """The M1 Bhavcopy parser, reused unchanged (CSV, ZIP and error pages)."""
    from ..data.v2_ingest import _read_csv_tolerant

    return _read_csv_tolerant(payload)
    """Stage the live window, optionally attempting a real incremental fetch.

    A fetch is an *addition* to the frozen plane, never a replacement for it: if
    the network is unavailable the runner still has a complete window and says
    which sessions it covers. The returned status always carries the same keys,
    so a caller can never mistake a fetch failure for a missing window.
    """
    staged = stage_from_frozen_plane(window)
    if not fetch:
        return staged
    fetched = _fetch_tail()
    if fetched.get("status") != "FETCHED":
        # re-read what is actually on disk rather than reporting the failure in
        # the abstract, so the operator sees the window they still have
        live = pd.read_parquet(LIVE_DIR / "ohlcv.parquet")
        staged["status"] = "STAGED_FROM_FROZEN_PLANE_FETCH_FAILED"
        staged["fetch_reason"] = fetched.get("reason", "unknown")
        staged["latest_session"] = str(pd.Timestamp(live["session"].max()).date())
        staged["note"] = ("the incremental fetch failed, so the runner falls back "
                          "to the frozen NSE plane; the window is complete and "
                          "the decision date is its latest session, not today's")
        return staged
    staged.update(fetched)
    return staged


INDEX_TICKERS = (("nifty_close", "^NSEI"), ("vix_close", "^INDIAVIX"))


def _fetch_index_tail(yf, start: str) -> dict[str, Any]:
    """Fetch ^NSEI and ^INDIAVIX and merge them into the staged index frame."""
    try:
        columns = {}
        for name, ticker in INDEX_TICKERS:
            frame = yf.download(ticker, start=start, interval="1d", auto_adjust=True,
                                progress=False, threads=False)
            if frame is None or not len(frame):
                return {"status": "INDEX_FETCH_FAILED",
                        "reason": f"yfinance returned no rows for {ticker}"}
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = frame.columns.get_level_values(0)
            frame = frame.rename(columns={c: c.lower() for c in frame.columns})
            frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).tz_localize(None)
            columns[name] = frame["close"]
        new = pd.DataFrame(columns)
        new.index.name = "session"
        new = new.reset_index()
        new["session"] = pd.to_datetime(new["session"]).dt.normalize()

        path = LIVE_DIR / "index.parquet"
        if path.exists():
            have = pd.read_parquet(path)
            have["session"] = pd.to_datetime(have["session"]).dt.normalize()
            merged = pd.concat([have, new])
        else:
            merged = new
        merged = merged.drop_duplicates(subset=["session"], keep="last")
        merged = merged.sort_values("session").reset_index(drop=True)
        merged["vix_close"] = merged["vix_close"].ffill(limit=2)
        atomic_write_parquet(merged, path)
        return {"status": "INDEX_FETCHED",
                "index_latest_session": str(pd.Timestamp(merged["session"].max()).date())}
    except Exception as exc:                                     # pragma: no cover
        return {"status": "INDEX_FETCH_FAILED", "reason": str(exc)[:200]}


def _fetch_tail() -> dict[str, Any]:
    """Attempt a real incremental fetch of the recent OHLCV tail into live/.

    Only the OHLCV is fetched here: the Bhavcopy has its own path, and re-staging
    from the frozen plane at this point would overwrite anything it just
    contributed.
    """
    try:
        import yfinance as yf
    except Exception as exc:                                    # pragma: no cover
        return {"status": "FETCH_UNAVAILABLE", "reason": f"yfinance import failed: {exc}"}
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    if not (LIVE_DIR / "ohlcv.parquet").exists():
        stage_from_frozen_plane()
    try:
        from datetime import date, timedelta

        start = (date.today() - timedelta(days=FETCH_TAIL_DAYS)).isoformat()
        frames = []
        failures = []
        for sym in universe_symbols():
            fresh = yf.download(f"{sym}.NS", start=start, interval="1d",
                                auto_adjust=True, progress=False, threads=False)
            if fresh is None or not len(fresh):
                failures.append(sym)
                continue
            if isinstance(fresh.columns, pd.MultiIndex):
                fresh.columns = fresh.columns.get_level_values(0)
            fresh = fresh.rename(columns={c: c.lower() for c in fresh.columns})
            fresh.index = pd.DatetimeIndex(pd.to_datetime(fresh.index)).tz_localize(None)
            fresh["symbol"] = sym
            fresh = fresh.reset_index()
            # yfinance names the index column Date (or Datetime) after a reset;
            # the first column is always that one, whatever it is called
            fresh = fresh.rename(columns={fresh.columns[0]: "session"})
            frames.append(fresh)
        if not frames:
            return {"status": "FETCH_UNAVAILABLE",
                    "reason": f"yfinance returned no rows for any of "
                              f"{len(universe_symbols())} symbols"}
        new = pd.concat(frames, ignore_index=True)
        new["session"] = pd.to_datetime(new["session"]).dt.normalize()
        have = pd.read_parquet(LIVE_DIR / "ohlcv.parquet")
        merged = pd.concat([have, new]).drop_duplicates(subset=["session", "symbol"],
                                                        keep="last")
        merged = merged[["session", "symbol", "open", "high", "low", "close", "volume"]]
        atomic_write_parquet(merged.sort_values(["symbol", "session"]), LIVE_DIR / "ohlcv.parquet")
        index_fetch = _fetch_index_tail(yf, start)
        return {"status": "FETCHED", "fetched_rows": int(len(new)),
                "fetched_symbols": int(new["symbol"].nunique()),
                "fetch_failures": failures,
                "index_fetch": index_fetch,
                "latest_session": str(pd.Timestamp(merged["session"].max()).date())}
    except Exception as exc:                                    # pragma: no cover
        return {"status": "FETCH_UNAVAILABLE", "reason": str(exc)}
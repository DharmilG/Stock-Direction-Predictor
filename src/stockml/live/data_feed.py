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
from datetime import datetime, timezone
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
    if fetch:
        fetched = _fetch_tail()
        if fetched["status"] == "FETCHED":
            return fetched
        return fetched
    return stage_from_frozen_plane(window)


def _fetch_tail() -> dict[str, Any]:
    """Attempt a real incremental fetch of the recent tail into data/v2/live/."""
    try:
        import yfinance as yf
    except Exception as exc:                                    # pragma: no cover
        return {"status": "FETCH_UNAVAILABLE", "reason": f"yfinance import failed: {exc}"}
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    staged = stage_from_frozen_plane()
    try:
        from datetime import date, timedelta

        start = (date.today() - timedelta(days=FETCH_TAIL_DAYS)).isoformat()
        frames = []
        for sym in universe_symbols():
            fresh = yf.download(f"{sym}.NS", start=start, interval="1d",
                                auto_adjust=True, progress=False, threads=False)
            if fresh is None or not len(fresh):
                continue
            if isinstance(fresh.columns, pd.MultiIndex):
                fresh.columns = fresh.columns.get_level_values(0)
            fresh = fresh.rename(columns={c: c.lower() for c in fresh.columns})
            fresh.index = pd.DatetimeIndex(pd.to_datetime(fresh.index)).tz_localize(None)
            fresh["symbol"] = sym
            frames.append(fresh.reset_index().rename(columns={"index": "session"}))
        if not frames:
            return {"status": "FETCH_UNAVAILABLE", "reason": "yfinance returned no rows"}
        new = pd.concat(frames, ignore_index=True)
        new["session"] = pd.to_datetime(new["session"]).dt.normalize()
        have = pd.read_parquet(LIVE_DIR / "ohlcv.parquet")
        merged = pd.concat([have, new]).drop_duplicates(subset=["session", "symbol"],
                                                       keep="last")
        merged = merged[["session", "symbol", "open", "high", "low", "close", "volume"]]
        atomic_write_parquet(merged.sort_values(["symbol", "session"]), LIVE_DIR / "ohlcv.parquet")
        staged["status"] = "FETCHED"
        staged["fetched_rows"] = int(len(new))
        staged["latest_session"] = str(pd.Timestamp(merged["session"].max()).date())
        return staged
    except Exception as exc:                                    # pragma: no cover
        return {"status": "FETCH_UNAVAILABLE", "reason": str(exc)}
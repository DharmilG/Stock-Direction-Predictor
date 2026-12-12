"""v2.2 Liquid NIFTY 500 universe extension: roster, OHLCV fetch, eligibility.

The official current NIFTY 500 roster is fetched from NSE Indices and written as
`config/universe_v22_nifty500.yaml` plus `data/reference/sector_map_v22.json`.
OHLCV is fetched only for the ~300 symbols that are not already in NIFTY 200,
into `data/v22/raw/` - the frozen `data/raw_v2/` plane is only ever read, and
the fetch is bounded `end=2025-12-01` so no holdout row is ever downloaded,
persisted or read.

Two honest caveats travel with this universe and are recorded in every output:

  * the roster is the *current* constituent list applied backwards. Eligibility
    (252 prior sessions + 10 Cr median Bhavcopy turnover) removes names that did
    not yet trade or were not liquid, but it cannot remove survivorship bias:
    names that were in the index in 2020 and later fell out are absent.
  * three RR-series REITs and one BE-series name have no EQ Bhavcopy rows, so
    they can never pass the turnover gate and are effectively excluded. That is
    disclosed below rather than silently dropped.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ..config import ROOT
from ..utils.io import atomic_write_parquet

ROSTER_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
UNIVERSE_V2 = ROOT / "config" / "universe_v2.yaml"
UNIVERSE_V22 = ROOT / "config" / "universe_v22_nifty500.yaml"
SECTOR_MAP_V22 = ROOT / "data" / "reference" / "sector_map_v22.json"
RAW_V2 = ROOT / "data" / "raw_v2"
V22_DIR = ROOT / "data" / "v22"
RAW_DIR = V22_DIR / "raw"
BHAVCOPY = RAW_V2 / "nse_bhavcopy_v2.parquet"

HOLDOUT_START = pd.Timestamp("2025-12-01")
# yfinance end is exclusive, so this never returns a holdout session
FETCH_END = "2025-12-01"
FETCH_START = "2010-01-01"
MIN_SESSIONS = 252
LIQUIDITY_MIN_INR = 100_000_000.0          # INR 10 crore, Bhavcopy turnover


def fetch_roster() -> pd.DataFrame:
    """Download the official NIFTY 500 constituent list from NSE Indices."""
    import requests

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                             "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
    resp = requests.get(ROSTER_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    frame = pd.read_csv(pd.io.common.StringIO(resp.text))
    frame.columns = [str(c).strip() for c in frame.columns]
    for col in ("Company Name", "Industry", "Symbol", "Series", "ISIN Code"):
        if col not in frame.columns:
            raise RuntimeError(f"roster is missing column {col}: {list(frame.columns)}")
    frame["Symbol"] = frame["Symbol"].astype(str).str.strip().str.upper()
    frame = frame.drop_duplicates(subset=["Symbol"], keep="first").sort_values("Symbol")
    return frame.reset_index(drop=True)


def existing_nifty200() -> set[str]:
    cfg = yaml.safe_load(UNIVERSE_V2.read_text(encoding="utf-8"))
    return {r["symbol"] for r in cfg["symbols"]}


def build_universe(roster: pd.DataFrame | None = None) -> dict[str, Any]:
    """Write the v22 universe config and sector map from the official roster."""
    if roster is None:
        roster = fetch_roster()
    have200 = existing_nifty200()
    symbols = []
    sector_map: dict[str, str] = {}
    for _, row in roster.iterrows():
        sym = str(row["Symbol"]).upper()
        sector = str(row["Industry"]).strip()
        series = str(row["Series"]).strip()
        symbols.append({
            "symbol": sym,
            "yahoo_ticker": f"{sym}.NS",
            "industry": sector,
            "isin": str(row["ISIN Code"]).strip(),
            "series": series,
            "in_nifty200": sym in have200,
            "source": "existing_raw_v2" if sym in have200 else "fetch_v22",
        })
        sector_map[sym] = sector

    cfg = {
        "model_name": "nifty500_liquid_v22",
        "source": ROSTER_URL,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "count": len(symbols),
        "survivorship_adjusted": False,
        "survivorship_note": (
            "The roster is the current NIFTY 500 constituent list applied "
            "backwards over 2010-2025. Eligibility (252 prior sessions and a "
            "median 20-day Bhavcopy turnover of at least INR 10 crore) is "
            "point-in-time correct, but names that left the index before today "
            "are absent, so the plane carries survivorship bias."),
        "extra_tickers": [],
        "symbols": symbols,
    }
    UNIVERSE_V22.parent.mkdir(parents=True, exist_ok=True)
    UNIVERSE_V22.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                            encoding="utf-8")
    SECTOR_MAP_V22.parent.mkdir(parents=True, exist_ok=True)
    SECTOR_MAP_V22.write_text(json.dumps(sector_map, indent=2, sort_keys=True),
                              encoding="utf-8")
    return {"symbols": [s["symbol"] for s in symbols],
            "sector_map": sector_map,
            "new_symbols": [s["symbol"] for s in symbols if s["source"] == "fetch_v22"],
            "existing_symbols": [s["symbol"] for s in symbols if s["in_nifty200"]],
            "non_eq": {s["symbol"]: s["series"] for s in symbols if s["series"] != "EQ"},
            "config_path": str(UNIVERSE_V22.relative_to(ROOT)),
            "sector_map_path": str(SECTOR_MAP_V22.relative_to(ROOT))}


def load_universe() -> dict[str, Any]:
    """Read the v22 universe config back (symbols, sectors, provenance)."""
    if not UNIVERSE_V22.exists():
        built = build_universe()
        return built
    cfg = yaml.safe_load(UNIVERSE_V22.read_text(encoding="utf-8"))
    sector_map = json.loads(SECTOR_MAP_V22.read_text(encoding="utf-8"))
    return {
        "symbols": [s["symbol"] for s in cfg["symbols"]],
        "sector_map": sector_map,
        "new_symbols": [s["symbol"] for s in cfg["symbols"]
                        if s.get("source") == "fetch_v22"],
        "existing_symbols": [s["symbol"] for s in cfg["symbols"] if s.get("in_nifty200")],
        "non_eq": {s["symbol"]: s.get("series") for s in cfg["symbols"]
                   if s.get("series") != "EQ"},
        "config_path": str(UNIVERSE_V22.relative_to(ROOT)),
        "sector_map_path": str(SECTOR_MAP_V22.relative_to(ROOT)),
    }


def fetch_symbol_ohlcv(symbols: list[str]) -> dict[str, Any]:
    """Fetch split/dividend-adjusted OHLCV for the new symbols, pre-holdout only.

    yfinance's MultiIndex columns (per-ticker level) are flattened the same way
    M1 did. Rows on or after the holdout start are never requested
    (`end` is exclusive) and are asserted absent before writing.
    """
    import yfinance as yf

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ok, failed, skipped = [], [], []
    for i, sym in enumerate(symbols):
        path = RAW_DIR / f"{sym}.NS.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
            if len(frame) >= 100 and pd.Timestamp(frame.index.max()) < HOLDOUT_START:
                skipped.append(sym)
                ok.append(sym)
                continue
        try:
            fresh = yf.download(f"{sym}.NS", start=FETCH_START, end=FETCH_END,
                                interval="1d", auto_adjust=True, progress=False,
                                threads=False)
        except Exception as exc:                       # noqa: BLE001
            failed.append((sym, str(exc)[:120]))
            continue
        if fresh is None or not len(fresh):
            failed.append((sym, "no rows returned"))
            continue
        if isinstance(fresh.columns, pd.MultiIndex):
            fresh.columns = fresh.columns.get_level_values(0)
        fresh = fresh.rename(columns={c: str(c).lower() for c in fresh.columns})
        fresh.index = pd.DatetimeIndex(pd.to_datetime(fresh.index)).tz_localize(None)
        if pd.Timestamp(fresh.index.max()) >= HOLDOUT_START:
            raise RuntimeError(f"{sym}: a holdout row leaked into the fetch "
                               f"(max {fresh.index.max()})")
        fresh = fresh.sort_index()
        fresh = fresh[~fresh.index.duplicated(keep="last")]
        atomic_write_parquet(fresh, path)
        ok.append(sym)
        if (i + 1) % 25 == 0:
            print(f"  fetched {i + 1}/{len(symbols)} new symbols ...", flush=True)
    return {"ok": ok, "failed": failed, "skipped_cached": skipped,
            "requested": len(symbols)}


def load_bhavcopy(symbols: list[str] | None = None) -> pd.DataFrame:
    """The frozen exchange-wide Bhavcopy slice, strictly before the holdout."""
    b = pd.read_parquet(BHAVCOPY)
    b["date"] = pd.to_datetime(b["date"]).dt.normalize()
    b = b[b["date"] < HOLDOUT_START]
    if symbols:
        b = b[b["symbol"].isin(set(symbols))]
    b["turnover_inr"] = pd.to_numeric(b["turnover_lacs"], errors="coerce") * 1e5
    return b.sort_values(["symbol", "date"]).reset_index(drop=True)


def build_eligibility(ohlcv_by_symbol: dict[str, pd.DataFrame],
                      bhav: pd.DataFrame) -> pd.DataFrame:
    """M1's eligibility rule, vectorised, on the new names' own sessions.

    Identical semantics to `v2_ingest.build_eligibility`: `prior_valid_sessions`
    counts the symbol's own sessions strictly before t, and the turnover gate
    takes the median of the last 20 Bhavcopy sessions strictly before t. The
    rolling median is precomputed per Bhavcopy row and read one row back, which
    is the same window without the per-row Python loop.
    """
    rows = []
    grouped = {s: g for s, g in bhav.groupby("symbol", sort=False)}
    for symbol, frame in ohlcv_by_symbol.items():
        if frame is None or not len(frame):
            continue
        close = pd.to_numeric(frame["close"], errors="coerce").dropna()
        close.index = pd.DatetimeIndex(pd.to_datetime(close.index)).tz_localize(None)
        close = close[~close.index.duplicated(keep="last")].sort_index()
        sessions = close.index
        if not len(sessions):
            continue
        bsym = grouped.get(symbol)
        if bsym is None or not len(bsym):
            med = np.full(len(sessions), np.nan)
        else:
            b = bsym.drop_duplicates(subset=["date"], keep="last").set_index("date")
            b = b.sort_index()
            roll = b["turnover_inr"].rolling(20, min_periods=1).median().to_numpy(dtype=float)
            # number of Bhavcopy rows strictly before each own session
            n_prior = np.searchsorted(b.index.to_numpy(), sessions.to_numpy(),
                                      side="left")
            med = np.where(n_prior > 0, roll[np.maximum(n_prior - 1, 0)], np.nan)
        prior = np.arange(len(sessions))
        eligible = (prior >= MIN_SESSIONS) & (med >= LIQUIDITY_MIN_INR)
        rows.append(pd.DataFrame({
            "symbol": symbol, "date": sessions,
            "prior_valid_sessions": prior,
            "median_20d_turnover_inr": med,
            "is_eligible": eligible,
        }))
    if not rows:
        return pd.DataFrame(columns=["symbol", "date", "prior_valid_sessions",
                                     "median_20d_turnover_inr", "is_eligible"])
    return pd.concat(rows, ignore_index=True)
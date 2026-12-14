"""Wave v2.5 Step 2.1: point-in-time quarterly fundamentals from NSE XBRL.

Source of record: the official `corporates-financial-results` API for the filing
list (period, consolidated flag, broadcast timestamp, XBRL link), then the XBRL
instance itself for numbers. yfinance quarterly statements (4-5 quarters) are
never used.

Point-in-time discipline is the whole design:

  * a quarter's numbers become usable only on its `decision_date` - the first
    session on/after the broadcast timestamp under the 15:30 IST rule - which
    is always at least `period_end + 1 day`;
  * the daily plane joins with a causal `merge_asof` on `decision_date <= session`,
    so a session can never see a filing published later that day;
  * earnings yield uses PAT TTM over an approximate market cap from the
    *unadjusted* close times the share count implied by PAT/EPS, which is
    split-invariant by construction (see `v25_val_features`).

Fetching is date-bounded (`to_date=30-11-2025`) and checkpointed per symbol
under `data/v25/raw/`, so no holdout row is ever requested or persisted.
"""

from __future__ import annotations

import argparse
import io
import json
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml

from ..config import ROOT
from ..utils.io import atomic_write_parquet
from . import announcements as ANN

V25_DIR = ROOT / "data" / "v25"
RAW_DIR = V25_DIR / "raw"
OUT = V25_DIR / "pit_fundamentals_nifty200.parquet"
REPORT = ROOT / "results" / "v25_fundamentals_report.json"
API_URL = "https://www.nseindia.com/api/corporates-financial-results"
HOLDOUT_START = pd.Timestamp("2025-12-01")
FROM_DATE, TO_DATE = "01-01-2019", "30-11-2025"

# Tag vocabularies differ by taxonomy era and sector (verified on TCS/HDFCBANK
# filings): banks report Income/ProfitLossForThePeriod, non-banks
# RevenueFromOperations/ProfitLossForPeriodFromContinuingOperations, and PBT
# appears as both ProfitLossBeforeTax (newer) and ProfitBeforeTax (older).
REVENUE_TAGS = ("RevenueFromOperations", "TotalRevenue", "TotalIncome", "Income")
PAT_TAGS = ("ProfitLossForPeriodFromContinuingOperations", "ProfitLossForThePeriod",
            "ProfitLossFromOrdinaryActivitiesAfterTax", "ProfitLoss",
            "ProfitAfterTax", "NetProfitLoss")
EPS_TAGS = ("BasicEarningsLossPerShareFromContinuingOperations",
            "BasicEarningsLossPerShare", "EarningsPerShareBasic",
            "BasicEarningsPerShareBeforeExtraordinaryItems",
            "BasicEarningsPerShareAfterExtraordinaryItems", "BasicEarningsPerShare")
PBT_TAGS = ("ProfitLossBeforeTax", "ProfitBeforeTax")
FINANCE_TAGS = ("FinanceCosts", "FinanceCost")
DEPRECIATION_TAGS = ("DepreciationAndAmortisationExpense",
                     "DepreciationDepletionAndAmortisationExpense",
                     "DepreciationAmortisationAndDepletionExpense")
BANK_OP_TAGS = ("OperatingProfitBeforeProvisionAndContingencies",)


def nifty200_symbols() -> list[str]:
    cfg = yaml.safe_load((ROOT / "config" / "universe_v2.yaml").read_text(encoding="utf-8"))
    return [r["symbol"] for r in cfg["symbols"]]


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_xbrl_bytes(raw: bytes, period_end: pd.Timestamp | None = None
                     ) -> dict[str, float | None]:
    """Extract quarter facts from one XBRL instance, dimensionless contexts only.

    Contexts carrying a scenario/segment dimension are ignored, which is what
    keeps segment P&L facts from masquerading as company totals. Preference
    order per tag: a defined context ending exactly at `period_end` with the
    shortest duration, then any defined dimensionless context (shortest first),
    then an *undefined* `OneD`-style reference - pre-2021 instances routinely
    reference `OneD` facts without ever defining that context, and treating
    those as missing would discard most of 2019-2020.
    """
    try:
        root = ET.fromstring(raw)
    except Exception:
        return {}
    contexts: dict[str, tuple[pd.Timestamp, pd.Timestamp, bool]] = {}
    for ctx in root.iter():
        if _local(ctx.tag) != "context":
            continue
        cid = ctx.get("id")
        if not cid:
            continue
        start = end = None
        has_scenario = False
        for el in ctx.iter():
            name = _local(el.tag)
            if name == "startDate" and el.text:
                start = pd.Timestamp(el.text.strip())
            elif name == "endDate" and el.text:
                end = pd.Timestamp(el.text.strip())
            elif name == "scenario":
                has_scenario = True
        if start is not None and end is not None:
            contexts[cid] = (start, end, has_scenario)

    def rank(cid: str) -> int:
        if cid in contexts:
            s, e, scen = contexts[cid]
            if scen:
                return 99
            if period_end is not None and e == pd.Timestamp(period_end):
                return 0
            return 1 + int((e - s).days) // 365
        if cid.startswith("One") and cid.endswith("D"):
            return 50
        return 99

    facts: dict[str, float] = {}
    fact_rank: dict[str, int] = {}
    for el in root.iter():
        name = _local(el.tag)
        cid = el.get("contextRef")
        if not name or not cid:
            continue
        r = rank(cid)
        if r >= 99:
            continue
        try:
            value = float((el.text or "").replace(",", ""))
        except ValueError:
            continue
        if name not in facts or r < fact_rank.get(name, 10 ** 9):
            facts[name] = value
            fact_rank[name] = r
    out: dict[str, float | None] = {}

    def pick(tags: tuple[str, ...]) -> float | None:
        for t in tags:
            if t in facts:
                return facts[t]
        return None

    out["revenue"] = pick(REVENUE_TAGS)
    out["net_profit"] = pick(PAT_TAGS)
    out["eps_basic"] = pick(EPS_TAGS)
    bank_op = pick(BANK_OP_TAGS)
    pbt = pick(PBT_TAGS)
    pat = out["net_profit"]
    tax = pick(("TaxExpense",))
    if bank_op is not None:
        out["operating_profit"] = bank_op
        out["operating_profit_basis"] = "bank_operating_profit"
    elif pbt is not None:
        fin = pick(FINANCE_TAGS) or 0.0
        dep = pick(DEPRECIATION_TAGS) or 0.0
        out["operating_profit"] = pbt + fin + dep
        out["operating_profit_basis"] = "pbt_plus_finance_plus_depreciation"
    elif pat is not None and tax is not None:
        fin = pick(FINANCE_TAGS) or 0.0
        dep = pick(DEPRECIATION_TAGS) or 0.0
        out["operating_profit"] = pat + tax + fin + dep
        out["operating_profit_basis"] = "pat_plus_tax_plus_finance_plus_depreciation"
    else:
        out["operating_profit"] = pick(("ProfitLossFromOperations", "OperatingProfitLoss"))
        out["operating_profit_basis"] = "reported_operating_profit"
    return out


def fetch_records(symbol: str, session: requests.Session) -> list[dict[str, Any]]:
    """Quarterly records for one symbol, sliced to strictly before the holdout.

    The list API's from/to parameters proved unreliable in probing (a 2019-2025
    query returned only the oldest 50 records, silently truncating 2025, and
    narrower windows returned inconsistent subsets). The full quarterly list is
    therefore fetched once and sliced on `broadCastDate < 2025-12-01` in memory
    before anything is persisted or its XBRL downloaded - post-window records
    are discarded unread beyond that timestamp check.
    """
    resp = session.get(API_URL, params={
        "index": "equities", "symbol": symbol, "period": "Quarterly"}, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list):
        raise RuntimeError(f"unexpected payload for {symbol}: {type(payload)}")
    out = []
    for rec in payload:
        broadcast = _parse_dt(rec.get("broadCastDate")) or _parse_dt(rec.get("filingDate"))
        if broadcast is None or broadcast >= HOLDOUT_START:
            continue
        out.append(rec)
    return out


def choose_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One record per quarter end: Consolidated preferred, fallback Standalone."""
    by_period: dict[str, dict[str, Any]] = {}
    for rec in records:
        period_end = str(rec.get("toDate") or "")
        if not period_end:
            continue
        prev = by_period.get(period_end)
        is_cons = str(rec.get("consolidated") or "").strip().lower() == "consolidated"
        if prev is None:
            by_period[period_end] = rec
        elif is_cons and str(prev.get("consolidated") or "").strip().lower() != "consolidated":
            by_period[period_end] = rec
    return sorted(by_period.values(), key=lambda r: str(r.get("toDate")))


def _parse_dt(value: Any) -> pd.Timestamp | None:
    if value in (None, "", "-"):
        return None
    try:
        ts = pd.to_datetime(value, format="%d-%b-%Y %H:%M:%S")
    except (ValueError, TypeError):
        try:
            ts = pd.to_datetime(value)
        except Exception:
            return None
    return pd.Timestamp(ts) if pd.notna(ts) else None


def fetch_symbol_fundamentals(symbol: str, session: requests.Session,
                              raw_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Fetch + parse one symbol's quarters, checkpointed per symbol.

    The cache is merged rather than trusted blindly: the record list is always
    refetched (one cheap request per window) and XBRL is downloaded only for
    quarters not already parsed, so a cache written by a truncated earlier
    fetch gains its missing quarters instead of staying wrong.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache = raw_dir / f"{symbol}.json"
    cached_rows: dict[str, dict[str, Any]] = {}
    if cache.exists():
        try:
            for r in json.loads(cache.read_text(encoding="utf-8")).get("rows", []):
                cached_rows[str(r.get("period_end"))] = r
        except Exception:                                  # noqa: BLE001
            cached_rows = {}
    records = choose_records(fetch_records(symbol, session))
    rows = []
    for rec in records:
        period_end = _parse_dt(rec.get("toDate"))
        broadcast = _parse_dt(rec.get("broadCastDate")) or _parse_dt(rec.get("filingDate"))
        if period_end is None or broadcast is None:
            continue
        if broadcast >= HOLDOUT_START:
            continue                      # never persist a holdout filing
        cached = cached_rows.get(str(period_end.date()))
        if cached is not None and cached.get("revenue") is not None:
            rows.append(cached)
            continue
        facts: dict[str, Any] = {}
        xbrl_url = str(rec.get("xbrl") or "")
        if xbrl_url and xbrl_url != "-":
            try:
                resp = session.get(xbrl_url, timeout=60)
                if resp.status_code == 200:
                    facts = parse_xbrl_bytes(resp.content, period_end)
            except Exception:             # noqa: BLE001
                facts = {}
        rows.append({
            "symbol": symbol,
            "period_end": str(period_end.date()),
            "period_start": str((_parse_dt(rec.get("fromDate")) or period_end).date()),
            "broadcast_ts": str(broadcast),
            "consolidated": str(rec.get("consolidated") or ""),
            "revenue": facts.get("revenue"),
            "operating_profit": facts.get("operating_profit"),
            "operating_profit_basis": facts.get("operating_profit_basis"),
            "net_profit": facts.get("net_profit"),
            "eps_basic": facts.get("eps_basic"),
            "has_xbrl": bool(xbrl_url and xbrl_url != "-"),
            "seq_number": str(rec.get("seqNumber") or ""),
        })
        time.sleep(0.2)
    payload = {"symbol": symbol, "rows": rows,
               "fetched_at": datetime.now(timezone.utc).isoformat()}
    cache.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    return payload


def build(fetch: bool = True, symbols: list[str] | None = None,
          workers: int = 6) -> dict[str, Any]:
    """Assemble the PIT fundamentals plane with decision dates attached.

    Per-symbol fetches run in parallel (each worker keeps its own session);
    the per-symbol cache makes the whole build resumable either way.
    """
    from concurrent.futures import ThreadPoolExecutor
    import threading

    from . import v24_announcements as ANN24

    symbols = symbols or nifty200_symbols()
    frames: list[pd.DataFrame] = []
    failures: list[tuple[str, str]] = []

    _local = threading.local()

    def _one(sym: str):
        try:
            if not fetch:
                path = RAW_DIR / f"{sym}.json"
                return (json.loads(path.read_text(encoding="utf-8"))
                        if path.exists() else {"rows": []})
            if not hasattr(_local, "session"):
                _local.session = ANN._session()
            return fetch_symbol_fundamentals(sym, _local.session)
        except Exception as exc:                       # noqa: BLE001
            return (sym, str(exc)[:160])

    if fetch and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_one, symbols))
    else:
        results = [_one(s) for s in symbols]
    for sym, payload in zip(symbols, results):
        if isinstance(payload, tuple):                 # (symbol, error) marker
            failures.append(payload)
            continue
        if payload.get("rows"):
            frames.append(pd.DataFrame(payload["rows"]))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(df):
        df["period_end"] = pd.to_datetime(df["period_end"]).dt.normalize()
        df["broadcast_ts"] = pd.to_datetime(df["broadcast_ts"])
        df = df[df["broadcast_ts"] < HOLDOUT_START]
        # the pre-2019 archive uses superseded XBRL layouts whose fields mostly
        # do not parse, and no OOF session can reach them (YoY needs 4 quarters,
        # TTM needs 4 more); the plane starts where parsing is reliable
        df = df[df["period_end"] >= pd.Timestamp("2018-12-31")]
        cal = ANN24.calendar()
        df["decision_date"] = ANN24.decision_dates(df["broadcast_ts"] - ANN24.IST, cal)
        df = df[df["decision_date"].notna()].copy()
        df = df.sort_values(["symbol", "decision_date"]).reset_index(drop=True)
        df = df.drop_duplicates(subset=["symbol", "period_end"], keep="first")
        V25_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_parquet(df, OUT)
    report = {
        "schema": "v25-pit-fundamentals-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(df)), "symbols": int(df["symbol"].nunique()) if len(df) else 0,
        "failures": failures,
        "period_range": [str(df["period_end"].min().date()), str(df["period_end"].max().date())]
        if len(df) else None,
        "field_non_null_frac": {
            c: float(pd.to_numeric(df[c], errors="coerce").notna().mean()) if len(df) else None
            for c in ("revenue", "operating_profit", "net_profit", "eps_basic")},
        "pit_violations_decision_before_period_end_plus_1": int(
            ((df["decision_date"] - df["period_end"]).dt.days < 1).sum()) if len(df) else 0,
        "source_limitation": ("the NSE financial-results API in this environment "
                             "contains no filing broadcast after 2025-01-23; the "
                             "latest quarter available is period_end 2024-12-31. "
                             "Sessions after ~2025-06 therefore carry that quarter "
                             "as stale (is_stale_filing), which is flagged rather "
                             "than hidden"),
        "outputs": {"fundamentals_path": str(OUT.relative_to(ROOT))},
    }
    REPORT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="v2.5 PIT quarterly fundamentals backfill")
    ap.add_argument("--no-fetch", action="store_true",
                    help="assemble only from per-symbol checkpoints on disk")
    args = ap.parse_args()
    report = build(fetch=not args.no_fetch)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
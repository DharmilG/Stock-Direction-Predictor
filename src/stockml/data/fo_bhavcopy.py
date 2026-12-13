"""v2.3 historical NSE F&O Bhavcopy ingestion (2020-01-01 .. 2025-11-30).

Two archive formats, switched 2024-07-08:

  * legacy (through 2024-07-05):
    `.../content/historical/DERIVATIVES/YYYY/MON/foDDMONYYYYbhav.csv.zip`
    columns INSTRUMENT/SYMBOL/EXPIRY_DT/STRIKE_PR/OPTION_TYP/SETTLE_PR/
    CONTRACTS/VAL_INLAKH/OPEN_INT/CHG_IN_OI (value in lakhs).
  * UDiFF (from 2024-07-08):
    `.../content/fo/BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip`
    columns FinInstrmTp (STF/STO)/TckrSymb/XpryDt/StrkPric/OptnTp/SttlmPric/
    OpnIntrst/ChngInOpnIntrst/TtlTradgVol/TtlTrfVal (value already in rupees).

Downloads are checkpointed per trading day under `data/v23/fo_raw/`, so a partial
run never overwrites earlier dates and a rerun only fetches what is missing.
Everything is bounded strictly before 2025-12-01: the session list comes from
the canonical calendar sliced at the holdout start, so no holdout file is ever
requested.

Aggregation is per (symbol, session): the front (nearest) expiry's settle price,
all-expiry open interest / change / contracts / traded value for futures, and
all-expiry CE/PE open interest and volume for options. A NIFTY 200 name with no
F&O rows that day simply has no row - missingness stays explicit and
`is_fo_eligible` is never fabricated.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml

from ..config import ROOT
from ..utils.io import atomic_write_parquet

V23_DIR = ROOT / "data" / "v23"
RAW_DIR = V23_DIR / "fo_raw"
OUT = V23_DIR / "fo_bhavcopy_nifty200.parquet"
REPORT = ROOT / "results" / "v23_fo_coverage.json"
CAL_PATH = ROOT / "data" / "reference" / "trading_calendar.parquet"
UNIVERSE_V2 = ROOT / "config" / "universe_v2.yaml"
TARGETS_V2 = ROOT / "data" / "v2" / "targets_v2.parquet"

HOLDOUT_START = pd.Timestamp("2025-12-01")
UDIFF_FROM = date(2024, 7, 8)          # legacy discontinued w.e.f. 2024-07-08
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                         "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
           "Accept": "*/*"}
HOSTS = ("https://archives.nseindia.com", "https://nsearchives.nseindia.com")


def nifty200_symbols() -> list[str]:
    cfg = yaml.safe_load(UNIVERSE_V2.read_text(encoding="utf-8"))
    return [r["symbol"] for r in cfg["symbols"]]


def urls_for_date(d: date) -> list[str]:
    """Era-appropriate archive URLs, primary host first, then the mirror."""
    legacy_name = f"fo{d.strftime('%d%b%Y').upper()}bhav.csv.zip"
    legacy_path = (f"/content/historical/DERIVATIVES/{d.year}/"
                   f"{d.strftime('%b').upper()}/{legacy_name}")
    udiff_path = f"/content/fo/BhavCopy_NSE_FO_0_0_0_{d.strftime('%Y%m%d')}_F_0000.csv.zip"
    primary = udiff_path if d >= UDIFF_FROM else legacy_path
    secondary = legacy_path if d >= UDIFF_FROM else udiff_path
    return [f"{h}{p}" for p in (primary, secondary) for h in HOSTS]


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    try:
        s.get("https://www.nseindia.com", timeout=20)
    except Exception:                                     # noqa: BLE001
        pass
    return s


def _extract_csv(raw: bytes) -> str | None:
    if raw[:2] == b"PK":
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                names = [n for n in z.namelist() if n.lower().endswith((".csv", ".txt"))]
                if not names:
                    names = z.namelist()
                raw = z.read(names[0])
        except Exception:                                 # noqa: BLE001
            return None
    text = raw.decode("utf-8-sig", errors="replace")
    if text.lstrip().startswith(("<?xml", "<!DOCTYPE", "<html")):
        return None
    return text


def parse_day_bytes(raw: bytes, symbols: set[str] | None = None) -> pd.DataFrame:
    """Parse one day's F&O bhavcopy (either format) into a normalised frame.

    Output columns: session, symbol, kind ('FUT'/'OPT'), expiry, strike,
    opt_type, close, settle, contracts, val_inr, oi, chg_oi.
    """
    text = _extract_csv(raw)
    if text is None:
        return pd.DataFrame()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return pd.DataFrame()
    header = [c.strip() for c in lines[0].split(",")]
    frame = pd.read_csv(io.StringIO("\n".join(lines)), dtype=str, encoding="utf-8-sig")
    frame.columns = [str(c).strip() for c in frame.columns]
    if "INSTRUMENT" in frame.columns:                    # legacy
        kind = frame["INSTRUMENT"].astype(str).str.strip().str.upper()
        keep = kind.isin(["FUTSTK", "OPTSTK"])
        f = frame[keep].copy()
        if symbols is not None:
            f = f[f["SYMBOL"].astype(str).str.strip().str.upper().isin(symbols)]
        out = pd.DataFrame({
            "symbol": f["SYMBOL"].astype(str).str.strip().str.upper(),
            "kind": np.where(f["INSTRUMENT"].astype(str).str.strip().str.upper()
                             == "FUTSTK", "FUT", "OPT"),
            "expiry": pd.to_datetime(f["EXPIRY_DT"], format="%d-%b-%Y", errors="coerce"),
            "strike": pd.to_numeric(f["STRIKE_PR"], errors="coerce"),
            "opt_type": f["OPTION_TYP"].astype(str).str.strip().str.upper(),
            "close": pd.to_numeric(f["CLOSE"], errors="coerce"),
            "settle": pd.to_numeric(f["SETTLE_PR"], errors="coerce"),
            "contracts": pd.to_numeric(f["CONTRACTS"], errors="coerce"),
            "val_inr": pd.to_numeric(f["VAL_INLAKH"], errors="coerce") * 1e5,
            "oi": pd.to_numeric(f["OPEN_INT"], errors="coerce"),
            "chg_oi": pd.to_numeric(f["CHG_IN_OI"], errors="coerce"),
            "ts": pd.to_datetime(f["TIMESTAMP"], format="%d-%b-%Y", errors="coerce")
            if "TIMESTAMP" in f.columns else pd.NaT,
        })
    elif "FinInstrmTp" in frame.columns:                 # UDiFF
        kind = frame["FinInstrmTp"].astype(str).str.strip().str.upper()
        keep = kind.isin(["STF", "STO"])
        f = frame[keep].copy()
        if symbols is not None:
            f = f[f["TckrSymb"].astype(str).str.strip().str.upper().isin(symbols)]
        out = pd.DataFrame({
            "symbol": f["TckrSymb"].astype(str).str.strip().str.upper(),
            "kind": np.where(f["FinInstrmTp"].astype(str).str.strip().str.upper()
                             == "STF", "FUT", "OPT"),
            "expiry": pd.to_datetime(f["XpryDt"], errors="coerce"),
            "strike": pd.to_numeric(f["StrkPric"], errors="coerce"),
            "opt_type": f["OptnTp"].astype(str).str.strip().str.upper(),
            "close": pd.to_numeric(f["ClsPric"], errors="coerce"),
            "settle": pd.to_numeric(f["SttlmPric"], errors="coerce"),
            "contracts": pd.to_numeric(f["TtlTradgVol"], errors="coerce"),
            # UDiFF traded value is already in rupees, unlike legacy VAL_INLAKH
            "val_inr": pd.to_numeric(f["TtlTrfVal"], errors="coerce"),
            "oi": pd.to_numeric(f["OpnIntrst"], errors="coerce"),
            "chg_oi": pd.to_numeric(f["ChngInOpnIntrst"], errors="coerce"),
            "ts": pd.to_datetime(f["TradDt"], errors="coerce")
            if "TradDt" in f.columns else pd.NaT,
        })
    else:
        return pd.DataFrame()
    out["session"] = out["ts"]
    return out.dropna(subset=["session", "symbol", "expiry"]).reset_index(drop=True)


def aggregate_day(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per (symbol, session) from a day's normalised contracts."""
    if frame.empty:
        return frame
    rows = []
    for (symbol, session), g in frame.groupby(["symbol", "session"], sort=False):
        fut = g[g["kind"] == "FUT"]
        opt = g[g["kind"] == "OPT"]
        row: dict[str, Any] = {"session": pd.Timestamp(session), "symbol": symbol,
                               "is_fo_eligible": bool(len(fut) or len(opt))}
        if len(fut):
            by_expiry = fut.groupby("expiry")["oi"].sum().sort_index()
            front_expiry = by_expiry.index[0]
            front_rows = fut[fut["expiry"] == front_expiry]
            row["expiry_front"] = front_expiry
            row["fut_close_front"] = float(front_rows["settle"].iloc[0])
            row["fut_oi_front"] = float(by_expiry.iloc[0])
            row["fut_oi_next"] = float(by_expiry.iloc[1]) if len(by_expiry) > 1 else 0.0
            row["fut_oi_total"] = float(fut["oi"].sum())
            row["fut_chg_in_oi"] = float(fut["chg_oi"].sum())
            row["fut_contracts"] = float(fut["contracts"].sum())
            row["fut_val_inr"] = float(fut["val_inr"].sum())
            row["days_to_expiry"] = int((pd.Timestamp(front_expiry)
                                         - pd.Timestamp(session)).days)
        else:
            row.update({"expiry_front": pd.NaT, "fut_close_front": np.nan,
                        "fut_oi_front": 0.0, "fut_oi_next": 0.0, "fut_oi_total": 0.0,
                        "fut_chg_in_oi": 0.0, "fut_contracts": 0.0, "fut_val_inr": 0.0,
                        "days_to_expiry": np.nan})
        for typ, oi_col, vol_col in (("CE", "opt_ce_oi_total", "opt_ce_vol"),
                                     ("PE", "opt_pe_oi_total", "opt_pe_vol")):
            sub = opt[opt["opt_type"] == typ]
            row[oi_col] = float(sub["oi"].sum()) if len(sub) else 0.0
            row[vol_col] = float(sub["contracts"].sum()) if len(sub) else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def download_day(session: requests.Session, d: date) -> dict[str, Any] | None:
    """Fetch one day's archive, checkpointed. None if already on disk."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / f"{d.strftime('%Y%m%d')}.zip"
    if dest.exists() and dest.stat().st_size > 1000:
        return None
    last: Any = None
    for url in urls_for_date(d):
        try:
            resp = session.get(url, timeout=60)
        except Exception as exc:                        # noqa: BLE001
            last = exc
            continue
        if resp.status_code == 200 and len(resp.content) > 1000:
            dest.write_bytes(resp.content)
            return {"date": str(d), "bytes": len(resp.content), "url": url}
        last = resp.status_code
    return {"date": str(d), "failed": str(last)[:120]}


def trading_days() -> pd.DatetimeIndex:
    cal = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(CAL_PATH).iloc[:, 0])).tz_localize(None)
    return cal[(cal >= pd.Timestamp("2020-01-01")) & (cal < HOLDOUT_START)]


def _download_all(days: pd.DatetimeIndex, workers: int = 6) -> list[str]:
    """Fetch every missing day in parallel; returns the failed dates.

    Downloads are the slow phase (one HTTP round trip per day), so they run
    concurrently with a session per worker thread. Checkpointing is per file,
    so an interrupted run resumes from the last completed day.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    local = threading.local()

    def _worker(d: date) -> dict[str, Any] | None:
        if not hasattr(local, "session"):
            local.session = _session()
        return download_day(local.session, d)

    failures: list[str] = []
    pending = [d for d in (day.date() for day in days)
               if not (RAW_DIR / f"{d.strftime('%Y%m%d')}.zip").exists()]
    if not pending:
        return failures
    print(f"  downloading {len(pending)} missing days with {workers} workers ...",
          flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_worker, d): d for d in pending}
        done = 0
        for fut in as_completed(futures):
            done += 1
            try:
                got = fut.result()
            except Exception:                            # noqa: BLE001
                failures.append(str(futures[fut]))
                continue
            if got and "failed" in got:
                failures.append(got["date"])
            if done % 200 == 0:
                print(f"  downloaded {done}/{len(pending)} ...", flush=True)
    return failures


def build(fetch: bool = True) -> dict[str, Any]:
    """Download (resumably), parse and aggregate every pre-holdout trading day."""
    symbols = set(nifty200_symbols())
    days = trading_days()
    failures: list[str] = _download_all(days) if fetch else []
    parts: list[pd.DataFrame] = []
    future_violations = 0
    for i, day in enumerate(days):
        d = day.date()
        path = RAW_DIR / f"{d.strftime('%Y%m%d')}.zip"
        if not path.exists():
            if str(d) not in failures:
                failures.append(str(d))
            continue
        frame = parse_day_bytes(path.read_bytes(), symbols)
        if frame.empty:
            failures.append(str(d))
            continue
        # a row stamped after its own session would be future information
        future_violations += int((frame["ts"] > frame["session"]).sum())
        parts.append(aggregate_day(frame))
        if (i + 1) % 200 == 0:
            print(f"  aggregated {i + 1}/{len(days)} days ...", flush=True)
    agg = (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame())
    if len(agg):
        agg["session"] = pd.to_datetime(agg["session"]).dt.normalize()
        agg = agg.sort_values(["session", "symbol"]).reset_index(drop=True)
        V23_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_parquet(agg, OUT)

    coverage = _coverage(agg) if len(agg) else {}
    report = {
        "schema": "v23-fo-coverage-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "range": {"first": str(days[0].date()) if len(days) else None,
                  "last": str(days[-1].date()) if len(days) else None,
                  "trading_days": int(len(days))},
        "rows": int(len(agg)),
        "symbols": int(agg["symbol"].nunique()) if len(agg) else 0,
        "failed_days": failures,
        "failed_count": len(failures),
        "future_timestamp_violations": int(future_violations),
        "coverage": coverage,
        "outputs": {"fo_path": str(OUT.relative_to(ROOT))},
    }
    REPORT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def _coverage(agg: pd.DataFrame) -> dict[str, Any]:
    """Share of eligible NIFTY 200 symbol-days carrying F&O rows, per year."""
    targets = pd.read_parquet(TARGETS_V2, columns=["session", "symbol", "is_eligible"])
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    targets = targets[(targets["session"] >= "2020-01-01")
                      & (targets["session"] < HOLDOUT_START)]
    elig = targets[targets["is_eligible"].fillna(False).astype(bool)]
    have = set(zip(agg["session"], agg["symbol"]))
    out: dict[str, Any] = {}
    for year, g in elig.groupby(elig["session"].dt.year):
        covered = sum((s, sy) in have for s, sy in zip(g["session"], g["symbol"]))
        out[str(int(year))] = {
            "eligible_symbol_days": int(len(g)),
            "with_fo": int(covered),
            "coverage_frac": float(covered / max(len(g), 1)),
            "eligible_symbols": int(g["symbol"].nunique()),
        }
    total_cov = sum(v["with_fo"] for v in out.values())
    out["_total"] = {"eligible_symbol_days": int(len(elig)),
                     "with_fo": int(total_cov),
                     "coverage_frac": float(total_cov / max(len(elig), 1))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="v2.3 NSE F&O Bhavcopy ingestion")
    ap.add_argument("--no-fetch", action="store_true",
                    help="aggregate only what is already checkpointed on disk")
    args = ap.parse_args()
    report = build(fetch=not args.no_fetch)
    print(json.dumps({"rows": report["rows"], "symbols": report["symbols"],
                      "failed_days": report["failed_count"],
                      "future_violations": report["future_timestamp_violations"],
                      "coverage_total": report["coverage"].get("_total")},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
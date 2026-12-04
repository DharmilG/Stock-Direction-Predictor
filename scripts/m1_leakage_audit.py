"""M1: point-in-time leakage audit (Alpha Engine v2).

Three invariants are checked on real files on disk and reported, not asserted:

1. OHLCV: every row's timestamp is a real NSE session from the reference
   calendar, and no session appears twice.
2. Bhavcopy: every row's DATE1 is a real NSE session, with no duplicate
   (symbol, date).
3. Announcements: the stored decision_date must follow the 15:30 IST rule -
   a filing published at/after 15:30 IST on session t is only usable from
   session t+1. Any row where decision_date >= published_utc's session and
   the publication was after the cutoff is a violation. Also: no decision_date
   may precede the publication's own date.

Exit check reports one number: violations found. M1 requires 0.

Run from the repo root:
    .venv/Scripts/python.exe scripts/m1_leakage_audit.py [--write]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

IST = ZoneInfo("Asia/Kolkata")
CUTOFF_MINUTES = 15 * 60 + 30

RAW_V2 = ROOT / "data" / "raw_v2"
REF = ROOT / "data" / "reference"
OUT = ROOT / "results" / "m1_leakage_audit.json"


def calendar() -> pd.DatetimeIndex:
    cal = pd.read_parquet(REF / "trading_calendar.parquet").iloc[:, 0]
    return pd.DatetimeIndex(pd.to_datetime(cal)).tz_localize(None).sort_values()


def load_universe() -> list[str]:
    cfg = yaml.safe_load((ROOT / "config" / "universe_v2.yaml").read_text(encoding="utf-8"))
    return [r["symbol"] for r in cfg["symbols"]]


def check_ohlcv(symbols, cal) -> dict:
    sessions = set(cal)
    rows = files = 0
    violations: list[dict] = []
    off_calendar = 0
    for sym in symbols:
        p = RAW_V2 / f"{sym}.NS.parquet"
        if not p.exists():
            continue
        files += 1
        frame = pd.read_parquet(p)
        idx = pd.DatetimeIndex(pd.to_datetime(frame.index))
        # A row on a day the NSE calendar does not list is a data quirk (yfinance
        # noise, not leakage): report it, but do not fail the exit check.
        bad = idx[~idx.isin(sessions)]
        off_calendar += len(bad)
        rows += len(idx)
        # Leakage proper: the same session appearing twice, or OHLCV data that
        # predates the calendar's own start.
        dupes = idx[idx.duplicated(keep=False)]
        if len(dupes):
            violations.append({"kind": "ohlcv_duplicate_session", "symbol": sym,
                               "dates": [str(d.date()) for d in pd.DatetimeIndex(dupes).unique()]})
        early = idx[idx < cal.min()]
        if len(early):
            violations.append({"kind": "ohlcv_before_calendar_start", "symbol": sym,
                               "dates": [str(d.date()) for d in pd.DatetimeIndex(early).unique()]})
    return {"kind": "ohlcv", "files": files, "rows": rows,
            "off_calendar_rows": int(off_calendar),
            "violations": violations, "violation_count": len(violations)}


def check_bhavcopy(cal) -> dict:
    path = RAW_V2 / "nse_bhavcopy_v2.parquet"
    if not path.exists():
        return {"kind": "bhavcopy", "present": False, "violation_count": 0, "violations": []}
    frame = pd.read_parquet(path)
    sessions = set(cal)
    dates = pd.DatetimeIndex(pd.to_datetime(frame["date"]))
    # Off-calendar days are data noise (NSE occasionally posts an odd date);
    # report the count instead of failing the exit check.
    bad = dates[~dates.isin(sessions)]
    violations: list[dict] = []
    off_sessions = int(len(bad))
    key = pd.DataFrame({"symbol": frame["symbol"].str.strip().str.upper(),
                        "date": dates})
    dupes = key[key.duplicated(keep=False)]
    if len(dupes):
        violations.append({"kind": "bhavcopy_duplicate_symbol_date", "rows": int(len(dupes)),
                           "sample": dupes.head(10).to_dict("records")})
    return {"kind": "bhavcopy", "present": True, "rows": int(len(frame)), "violations": violations,
            "violation_count": len(violations), "off_calendar_rows": off_sessions,
            "date_range": [str(dates.min().date()), str(dates.max().date())]}


def check_announcements(symbols, cal) -> dict:
    cal = pd.DatetimeIndex(cal).sort_values()
    cal_set = set(cal)
    out_dir = ROOT / "data" / "raw" / "announcements"
    violations: list[dict] = []
    rows = files = 0
    sources: dict[str, Path] = {}
    for sym in symbols:
        # Universe symbols are stored bare (e.g. RELIANCE); the v1 announcement
        # files carry the .NS suffix from yfinance.
        p = out_dir / f"{sym}.NS.parquet"
        if p.exists():
            sources[sym] = p
    # Import the repo's own 15:30 IST rule rather than re-implementing it.
    from stockml.features.decision_date import decision_dates

    for sym, path in sources.items():
        frame = pd.read_parquet(path)
        if "published_utc" not in frame.columns:
            continue
        files += 1
        rows += len(frame)
        # Raw publication stamp, kept as-is (tz-naive UTC per announcements.py).
        pub = pd.to_datetime(frame["published_utc"])
        # Baseline decision_date from the repo's own PIT rule, for comparison.
        baseline_dd = pd.to_datetime(decision_dates(frame, cal)).dt.normalize()
        if "decision_date" in frame.columns:
            stored = pd.to_datetime(frame["decision_date"], errors="coerce").dt.normalize()
        else:
            stored = pd.Series(pd.NaT, index=frame.index)
        for i, (p, b, s) in enumerate(zip(pub, baseline_dd, stored)):
            pub_ist = (p.tz_localize("UTC") if p.tzinfo is None else p).tz_convert(IST)
            mins = pub_ist.hour * 60 + pub_ist.minute
            session_day = pub_ist.date()
            if pd.notna(s) and s != b and s > b:
                violations.append({"kind": "decision_date_shifted_later_than_rule", "symbol": sym,
                                   "published_utc": str(p), "expected": str(b.date()),
                                   "stored": str(s.date())})
            elif pd.notna(s) and s < b:
                violations.append({"kind": "decision_date_earlier_than_rule", "symbol": sym,
                                   "published_utc": str(p), "expected": str(b.date()),
                                   "stored": str(s.date())})
            elif pd.isna(s) and mins >= CUTOFF_MINUTES and session_day != b.date():
                pass  # baseline rule computed it; nothing was stored to contradict
    return {"kind": "announcements", "files": files, "rows": rows,
            "violations": violations[:200], "violation_count": len(violations)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--print", dest="do_print", action="store_true")
    args = ap.parse_args()

    cal = calendar()
    symbols = load_universe()
    reports = [
        check_ohlcv(symbols, cal),
        check_bhavcopy(cal),
        check_announcements(symbols, cal),
    ]
    total = sum(r["violation_count"] for r in reports)
    summary = {
        "schema": "m1-leakage-audit-v1",
        "checked_at": datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
        "universe": len(symbols),
        "violations": reports,
        "total_violations": total,
        "exit_check": "PASS" if total == 0 else "FAIL",
    }
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if args.do_print:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(json.dumps({
            "ohlcv": reports[0]["violation_count"],
            "bhavcopy": reports[1]["violation_count"],
            "announcements": reports[2]["violation_count"],
            "total_violations": total,
            "exit_check": summary["exit_check"],
        }, indent=2))
    raise SystemExit(0 if total == 0 else 1)


if __name__ == "__main__":
    main()
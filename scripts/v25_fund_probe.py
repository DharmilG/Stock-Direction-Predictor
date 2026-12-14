"""Wave v2.5 Step 1 gate: 10-ticker PIT quarterly depth probe.

Fetches full quarterly history (2019-2025) for ten diverse NIFTY 200 names from
the official NSE corporates-financial-results API + XBRL, verifies the core
fields exist, cross-checks broadcast dates against the v2.4 quarterly filing
archive, and applies the pre-registered gate: average depth < 16 quarters stops
the wave before any backfill.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "src")

import numpy as np
import pandas as pd

from stockml.data import announcements as ANN
from stockml.data import pit_fundamentals as PIT
from stockml.data import v24_announcements as ANN24

TICKERS = ["TCS", "HDFCBANK", "RELIANCE", "MCX", "SUZLON", "GLENMARK", "KEI",
           "M&MFIN", "PHOENIXLTD", "APARINDS"]
ANN_PATH = Path("data/v24/announcements_nifty200.parquet")
OUT = Path("results/v25_fund_probe.json")
GATE_QUARTERS = 16


def main() -> dict:
    session = ANN._session()
    cal = ANN24.calendar()
    ann = pd.read_parquet(ANN_PATH) if ANN_PATH.exists() else pd.DataFrame()
    quarterly_ann = (ann[ann["is_quarterly_result_filing"]].copy()
                     if len(ann) else ann)
    rows_out = []
    for sym in TICKERS:
        payload = PIT.fetch_symbol_fundamentals(sym, session)
        rows = payload["rows"]
        df = pd.DataFrame(rows)
        if df.empty:
            rows_out.append({"symbol": sym, "quarters": 0})
            print(f"{sym}: 0 quarters")
            continue
        df["period_end"] = pd.to_datetime(df["period_end"])
        df["broadcast_ts"] = pd.to_datetime(df["broadcast_ts"])
        df["decision_date"] = ANN24.decision_dates(df["broadcast_ts"] - ANN24.IST, cal)
        violations = int(((df["decision_date"] - df["period_end"]).dt.days < 1).sum())
        cons = df[df["consolidated"].astype(str).str.lower() == "consolidated"]
        # cross-check against the announcement archive's quarterly filings
        matched = 0
        sub = quarterly_ann[quarterly_ann["symbol"] == sym] if len(quarterly_ann) else quarterly_ann
        if len(sub):
            ann_dates = pd.to_datetime(sub["decision_date"]).dt.normalize().sort_values().to_numpy()
            for d in pd.to_datetime(df["decision_date"]).dropna():
                j = np.searchsorted(ann_dates, np.datetime64(d))
                cand = []
                for k in (j - 1, j):
                    if 0 <= k < len(ann_dates):
                        cand.append(abs((pd.Timestamp(ann_dates[k]) - d).days))
                if cand and min(cand) <= 2:
                    matched += 1
        rec = {
            "symbol": sym,
            "quarters": int(df["period_end"].nunique()),
            "periods": [str(d.date()) for d in sorted(df["period_end"].unique())],
            "consolidated_quarters": int(cons["period_end"].nunique()) if len(cons) else 0,
            "has_xbrl_frac": float(df["has_xbrl"].mean()),
            "field_non_null_frac": {
                c: float(pd.to_numeric(df[c], errors="coerce").notna().mean())
                for c in ("revenue", "operating_profit", "net_profit", "eps_basic")},
            "operating_profit_basis_counts": df["operating_profit_basis"]
            .value_counts().to_dict() if "operating_profit_basis" in df else {},
            "announcement_match_frac": (matched / len(df)) if len(df) else 0.0,
            "announcement_matched": int(matched),
            "decision_before_period_end_plus_1": violations,
            "first_period": str(df["period_end"].min().date()),
            "last_period": str(df["period_end"].max().date()),
        }
        rows_out.append(rec)
        print("%-11s quarters=%2d cons=%2d rev=%.2f op=%.2f pat=%.2f eps=%.2f "
              "ann_match=%.2f violations=%d" % (
                  sym, rec["quarters"], rec["consolidated_quarters"],
                  rec["field_non_null_frac"]["revenue"],
                  rec["field_non_null_frac"]["operating_profit"],
                  rec["field_non_null_frac"]["net_profit"],
                  rec["field_non_null_frac"]["eps_basic"],
                  rec["announcement_match_frac"], violations))

    avg = float(np.mean([r["quarters"] for r in rows_out])) if rows_out else 0.0
    report = {
        "schema": "v25-fund-probe-v1",
        "gate_quarters": GATE_QUARTERS,
        "average_quarters": avg,
        "gate_pass": bool(avg >= GATE_QUARTERS),
        "tickers": rows_out,
        "source": PIT.API_URL,
        "schema_notes": {
            "list_endpoint_fields": ["broadCastDate", "consolidated", "toDate",
                                     "fromDate", "xbrl", "seqNumber", "period"],
            "numbers_source": "XBRL instance via xbrl link (in-bse-fin taxonomy)",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print()
    print(f"average quarters/ticker: {avg:.1f} | gate >= {GATE_QUARTERS}: "
          f"{'PASS -> Step 2' if report['gate_pass'] else 'FAIL -> STOP'}")
    return report


if __name__ == "__main__":
    main()
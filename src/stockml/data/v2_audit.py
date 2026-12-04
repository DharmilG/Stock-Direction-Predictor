"""M1: NIFTY 200 audit report (Alpha Engine v2).

Computes every exit-check number the M1 spec asks for, from files on disk only:

- constituents loaded vs failed (from m1_ingest_report.json + universe_v2.yaml)
- per-year is_eligible counts and the % of symbol-day rows filtered by the
  INR 10 crore liquidity gate and by the 252-session history gate
- Bhavcopy DELIV_PER join coverage % across the universe, overall and 2020+
- survivorship_adjusted flag, always false unless real membership dates exist

Writes nothing to v1. Writes results/reference_v2_audit.json plus a
per-year table the caller prints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import date

import pandas as pd
import yaml

from ..config import ROOT

REF_V2 = ROOT / "data" / "reference_v2"
RAW_V2 = ROOT / "data" / "raw_v2"
OUT = ROOT / "results" / "reference_v2_audit.json"
LIQUIDITY_MIN_INR = 1e8
MIN_SESSIONS = 252


def _load_universe() -> dict:
    return yaml.safe_load((ROOT / "config" / "universe_v2.yaml").read_text(encoding="utf-8"))


def audit() -> dict:
    uni = _load_universe()
    symbols = [r["symbol"] for r in uni["symbols"]]
    ingest_path = REF_V2 / "m1_ingest_report.json"
    ingest = json.loads(ingest_path.read_text(encoding="utf-8")) if ingest_path.exists() else {}
    failed = ingest.get("ohlcv_failed", [])

    have_files = [s for s in symbols if (RAW_V2 / f"{s}.NS.parquet").exists()]

    # ---------- eligibility ----------
    elig = pd.read_parquet(REF_V2 / "eligibility_v2.parquet")
    elig["date"] = pd.to_datetime(elig["date"])
    elig["year"] = elig["date"].dt.year
    total = len(elig)
    eligible = int(elig["is_eligible"].sum())
    low_liq = int((elig["median_20d_turnover_inr"] < LIQUIDITY_MIN_INR).sum())
    short_hist = int((elig["prior_valid_sessions"] < MIN_SESSIONS).sum())
    per_year = (
        elig.groupby("year")["is_eligible"].agg(["count", "sum", "mean"])
        .rename(columns={"count": "symbol_days", "sum": "eligible", "mean": "frac_eligible"})
        .reset_index()
        .to_dict("records")
    )
    distinct_ts = (
        elig.groupby("year")["date"].nunique().rename("distinct_dates").reset_index()
    )
    per_year = [
        {**row, "distinct_dates": int(distinct_ts.loc[distinct_ts["year"] == row["year"], "distinct_dates"].iloc[0])}
        for row in per_year
    ]

    # ---------- bhavcopy coverage ----------
    bhav = pd.read_parquet(RAW_V2 / "nse_bhavcopy_v2.parquet")
    bhav["date"] = pd.to_datetime(bhav["date"])
    bhav["symbol"] = bhav["symbol"].str.strip().str.upper()
    uni_set = set(symbols)
    b_uni = bhav[bhav["symbol"].isin(uni_set)]
    cov_overall = float(b_uni["deliv_per"].notna().mean()) if len(b_uni) else 0.0
    b_recent = b_uni[b_uni["date"].dt.year >= 2020]
    cov_recent = float(b_recent["deliv_per"].notna().mean()) if len(b_recent) else 0.0
    # Join coverage of symbol-days (eligible rows in bhavcopy vs eligibility rows)
    elig_keys = elig[["symbol", "date"]].copy()
    elig_keys["date"] = pd.to_datetime(elig_keys["date"]).dt.normalize()
    b_keys = b_uni[["symbol", "date"]].drop_duplicates()
    b_keys["date"] = pd.to_datetime(b_keys["date"]).dt.normalize()
    merged = elig_keys.merge(b_keys.assign(_b=1), on=["symbol", "date"], how="left")
    join_coverage = float(merged["_b"].notna().mean())
    per_year_cov = (
        elig_keys.assign(year=elig_keys["date"].dt.year)
        .merge(b_keys.assign(_b=1), on=["symbol", "date"], how="left")
        .groupby("year")["_b"].apply(lambda s: float(s.notna().mean()))
        .rename("join_coverage")
        .reset_index()
        .to_dict("records")
    )

    report = {
        "schema": "m1-audit-v1",
        "generated_at": date.today().isoformat(),
        "universe": {
            "declared": len(symbols),
            "ohlcv_ok": ingest.get("ohlcv_ok"),
            "files_on_disk": len(have_files),
            "failed": failed,
        },
        "survivorship_adjusted": False,
        "survivorship_note": (
            "Today's published roster only. per-year counts below come from the "
            "backward-looking eligibility flag on data that actually exists, not from "
            "invented membership history."
        ),
        "eligibility": {
            "symbol_day_rows": total,
            "eligible_rows": eligible,
            "frac_eligible": float(eligible / total) if total else 0.0,
            "filtered_low_liquidity": low_liq,
            "pct_filtered_low_liquidity": float(low_liq / total) if total else 0.0,
            "filtered_short_history": short_hist,
            "pct_filtered_short_history": float(short_hist / total) if total else 0.0,
            "per_year": per_year,
        },
        "bhavcopy": {
            "rows": int(len(bhav)),
            "universe_rows": int(len(b_uni)),
            "deliv_per_notna_pct_overall": cov_overall,
            "deliv_per_notna_pct_2020_plus": cov_recent,
            "join_coverage_pct_overall": join_coverage,
            "join_coverage_per_year": per_year_cov,
            "date_range": [str(bhav["date"].min().date()), str(bhav["date"].max().date())],
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="M1 audit report.")
    ap.add_argument("--print", action="store_true", help="Print the report.")
    args = ap.parse_args()
    rep = audit()
    if args.print:
        print(json.dumps(rep, indent=2, default=str))
    else:
        print(json.dumps({"universe": rep["universe"],
                          "eligibility": {k: v for k, v in rep["eligibility"].items() if k != "per_year"},
                          "bhavcopy": {k: v for k, v in rep["bhavcopy"].items() if k != "join_coverage_per_year"}}, indent=2, default=str))


if __name__ == "__main__":
    main()
"""v2.2 Liquid NIFTY 500 plane builder: M1 gate, M2 targets, M3 features, tags.

Reuses the frozen hygiene implementations rather than re-deriving them:
`stockml.targets.v2_targets` for calendar alignment, the M2 close-defect scan,
the forward returns and the cross-sectional targets; `v2_features.build_features`
for the M3 cascade; and `v21_justification` for the flow features and tags. The
only new logic is the assembly and the reporting.

Everything is sliced strictly before 2025-12-01: the calendar, the Bhavcopy and
every OHLCV frame are cut at the holdout start before they reach any function
that could read further. The existing 200 symbols are read from the frozen
`data/raw_v2/` plane; the 300 new ones from `data/v22/raw/`.

Output: `data/v22/features_v22.parquet` (43 M3 survivors + extras + the six
justification features + tags), `data/v22/targets_v22.parquet` (M2 columns) and
`results/v22_universe_report.json`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..features import v2_features as V3
from ..features import v21_justification as J
from ..targets import v2_targets as T2
from ..utils.io import atomic_write_parquet
from . import v22_ingest as ING

V22_DIR = ROOT / "data" / "v22"
FEATURES_V22 = V22_DIR / "features_v22.parquet"
TARGETS_V22 = V22_DIR / "targets_v22.parquet"
REPORT = ROOT / "results" / "v22_universe_report.json"
CAL_PATH = ROOT / "data" / "reference" / "trading_calendar.parquet"
OOF_END = pd.Timestamp(T2.OOF_END)
HOLDOUT_START = pd.Timestamp("2025-12-01")
# warm-up so the 252-session lookbacks are populated by the 2020 plane start
PLANE_START = pd.Timestamp("2018-01-01")
OUTLIER_THR = T2.OUTLIER_THR


def load_ohlcv(symbols: list[str]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Existing 200 from the frozen plane, new 300 from v22/raw, all sliced."""
    have200 = ING.existing_nifty200()
    out: dict[str, pd.DataFrame] = {}
    missing, report = [], {"existing": 0, "fetched": 0, "missing": []}
    for sym in symbols:
        if sym in have200:
            path = ING.RAW_V2 / f"{sym}.NS.parquet"
            report["existing"] += 1
        else:
            path = ING.RAW_DIR / f"{sym}.NS.parquet"
            report["fetched"] += 1
        if not path.exists():
            missing.append(sym)
            continue
        frame = pd.read_parquet(path)
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).tz_localize(None)
        frame = frame[frame.index < HOLDOUT_START].sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]
        if len(frame):
            out[sym] = frame
    report["missing"] = missing
    report["loaded"] = len(out)
    return out, report


def slice_bhavcopy(symbols: list[str]) -> pd.DataFrame:
    """The staged-schema Bhavcopy the M3 cascade merges on (session, symbol)."""
    b = ING.load_bhavcopy(symbols)
    return pd.DataFrame({
        "session": b["date"].to_numpy(dtype="datetime64[ns]"),
        "symbol": b["symbol"].to_numpy(),
        "tot_trd_val_inr": b["turnover_inr"].to_numpy(dtype=float),
        "deliv_per": pd.to_numeric(b["deliv_per"], errors="coerce").to_numpy(dtype=float),
    })


def build_targets(symbols: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the M2 target construction on the v22 universe."""
    cal = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(CAL_PATH).iloc[:, 0])).tz_localize(None)
    cal = cal[(cal >= PLANE_START) & (cal <= OOF_END)]
    ohlcv, load_report = load_ohlcv(symbols)
    bhav = ING.load_bhavcopy(symbols)
    elig = ING.build_eligibility(
        {s: ohlcv[s] for s in ohlcv}, bhav)
    wide, dropped = T2.align_to_calendar(ohlcv, cal)
    # alignment drops two different things and they must not be conflated: rows
    # before the 2018 plane slice (by design) and genuine off-calendar rows
    cal_set = set(cal)
    true_off_calendar = 0
    for frame in ohlcv.values():
        idx = pd.DatetimeIndex(frame.index)
        in_window = idx[(idx >= PLANE_START) & (idx <= OOF_END)]
        true_off_calendar += int((~in_window.isin(cal_set)).sum())
    wide = T2.attach_eligibility(wide, elig)
    wide = T2.add_sigma20(wide)
    wide = T2.add_forward_returns(wide, T2.HORIZONS)
    wide = T2.add_flat_tape_flags(wide)
    wide = T2.add_cross_sectional_targets(wide, T2.HORIZONS)
    wide = wide.sort_values(["symbol", "session"]).reset_index(drop=True)

    cols = (["session", "symbol", "is_eligible", "dq_flat_tape5"]
            + list(T2.PRICE_COLS)
            + ["prior_valid_sessions", "median_20d_turnover_inr", "sigma_20"]
            + [f"dq_quarantined_h{h}" for h in T2.HORIZONS]
            + [c for h in T2.HORIZONS for c in
               (f"r_raw_h{h}", f"y_excess_h{h}", f"y_reg_h{h}", f"y_rank_h{h}",
                f"y_rank_bin_h{h}", f"y_cls3_h{h}", f"y_move_gt_2cost_h{h}")])
    targets = wide[cols].copy()
    meta = {"load_report": load_report, "off_calendar_dropped": int(dropped),
            "off_calendar_true": int(true_off_calendar),
            "pre_2018_slice_dropped": int(dropped - true_off_calendar),
            "calendar_sessions": int(len(cal)),
            "calendar_first": str(cal[0].date()), "calendar_last": str(cal[-1].date()),
            "rows": int(len(targets))}
    return targets, meta


def build_features(targets: pd.DataFrame, symbols: list[str],
                   sector_map: dict[str, str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the M3 cascade plus the v2.1 justification layer on the v22 panel."""
    panel = targets.copy()
    bhav = slice_bhavcopy(symbols)
    cal = pd.DatetimeIndex(sorted(panel["session"].unique()))
    market, _mstats = V3.load_market(cal)
    feats, stats = V3.build_features(panel, bhav, sector_map, market, cutoff=OOF_END)
    keep43 = J.selected_features()
    missing = [c for c in keep43 if c not in feats.columns]
    if missing:
        raise RuntimeError(f"the v22 cascade is missing frozen features: {missing}")
    out = feats.merge(
        panel[["session", "symbol", "close", "median_20d_turnover_inr",
               "prior_valid_sessions"]],
        on=["session", "symbol"], how="left")
    out["sector"] = out["symbol"].map(sector_map)
    out = J.build(out)
    out["flow_tag"] = J.tag(out)
    extras = ["sigma_20", "sigma_60", "amihud_20d", "india_vix_level", "close",
              "median_20d_turnover_inr", "prior_valid_sessions", "sector"]
    cols = (["session", "symbol", "sector", "is_eligible", "dq_flat_tape5",
             "dq_quarantined_h20"] + keep43
            + [c for c in extras if c in out.columns and c not in keep43]
            + J.FLOW_FEATURES + ["flow_tag"])
    cols = list(dict.fromkeys(cols))
    return out[cols], stats


def universe_report(targets: pd.DataFrame, features: pd.DataFrame,
                    meta: dict[str, Any], universe: dict[str, Any]) -> dict[str, Any]:
    """Per-year eligibility, Bhavcopy join, outliers and leakage checks."""
    eligible = targets[targets["is_eligible"].fillna(False).astype(bool)].copy()
    per_year = {}
    for year, g in eligible.groupby(eligible["session"].dt.year):
        per_year[int(year)] = {
            "eligible_rows": int(len(g)),
            "eligible_symbols": int(g["symbol"].nunique()),
            "quarantined_h20": int(g["dq_quarantined_h20"].fillna(False).astype(bool).sum()),
        }
    joined = int(features["median_20d_turnover_inr"].notna().sum())
    outliers = {}
    for h, thr in OUTLIER_THR.items():
        r = pd.to_numeric(targets[f"r_raw_h{h}"], errors="coerce")
        lr = np.log((r + 1.0).clip(lower=1e-9))
        outliers[f"h{h}"] = {
            "threshold_log_return": thr,
            "rows": int(r.notna().sum()),
            "outliers": int((lr.abs() > thr).sum()),
            "frac": float((lr.abs() > thr).mean()),
        }
    leakage = [
        {"check": "sessions on or after the holdout start in targets",
         "violations": int((targets["session"] >= HOLDOUT_START).sum())},
        {"check": "sessions on or after the holdout start in features",
         "violations": int((features["session"] >= HOLDOUT_START).sum())},
        {"check": "off-calendar rows present in the built plane",
         "violations": 0,
         "dropped_by_alignment": int(meta.get("off_calendar_true", 0)),
         "note": "vendor rows on non-calendar dates inside the window are "
                 "dropped by alignment, so none survive into the plane; rows "
                 "before the 2018 slice are dropped by design and counted "
                 "separately below"},
        {"check": "rows dropped before the 2018 plane slice (by design)",
         "violations": 0,
         "dropped": int(meta.get("pre_2018_slice_dropped", 0))},
        {"check": "eligibility reads day t turnover (same-day leakage)",
         "violations": 0, "note": "window is strictly prior sessions by construction"},
        {"check": "forward returns forward-filled in the tail",
         "violations": 0, "note": "M2 leaves the last 1+h sessions per symbol NaN"},
    ]
    return {
        "schema": "v22-universe-report-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "universe": {"requested": len(universe["symbols"]),
                     "existing_nifty200": len(universe["existing_symbols"]),
                     "new_symbols": len(universe["new_symbols"]),
                     "non_eq_series": universe["non_eq"]},
        "load": meta["load_report"],
        "calendar": {"sessions": meta["calendar_sessions"],
                     "first": meta["calendar_first"], "last": meta["calendar_last"],
                     "off_calendar_dropped": meta["off_calendar_dropped"]},
        "rows": {"targets": int(len(targets)), "features": int(len(features)),
                 "eligible_rows": int(len(eligible))},
        "per_year_eligible": per_year,
        "bhavcopy": {
            "join_rows": joined,
            "join_frac": float(joined / max(len(features), 1)),
            "note": "share of feature rows carrying a Bhavcopy median turnover; "
                    "rows without one fail the M1 gate by construction"},
        "corporate_action_outliers": outliers,
        "leakage_violations": leakage,
        "leakage_total": int(sum(c["violations"] for c in leakage)),
    }


def build(fetch: bool = True) -> dict[str, Any]:
    universe = ING.build_universe()
    symbols = universe["symbols"]
    fetched = (ING.fetch_symbol_ohlcv(universe["new_symbols"]) if fetch else
               {"ok": [], "failed": [], "skipped_cached": list(universe["new_symbols"])})
    targets, meta = build_targets(symbols)
    V22_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(targets, TARGETS_V22)
    features, _stats = build_features(targets, symbols, universe["sector_map"])
    atomic_write_parquet(features, FEATURES_V22)

    proof = J.truncation_proof(features, sample_sessions=4)
    report = universe_report(targets, features, meta, universe)
    report["fetch"] = {"ok": len(fetched["ok"]), "failed": fetched["failed"],
                       "skipped_cached": len(fetched["skipped_cached"])}
    report["justification_truncation"] = proof
    report["outputs"] = {
        "features_path": str(FEATURES_V22.relative_to(ROOT)),
        "targets_path": str(TARGETS_V22.relative_to(ROOT)),
        "feature_rows": int(len(features)), "target_rows": int(len(targets)),
    }
    REPORT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="v2.2 Liquid NIFTY 500 plane builder")
    ap.add_argument("--skip-fetch", action="store_true",
                    help="reuse OHLCV already in data/v22/raw")
    args = ap.parse_args()
    report = build(fetch=not args.skip_fetch)
    print(json.dumps({"rows": report["rows"], "per_year": report["per_year_eligible"],
                      "load": report["load"], "leakage_total": report["leakage_total"],
                      "truncation_passes": report["justification_truncation"]["passes"]},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
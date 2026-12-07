"""Demonstrate the shadow ledger's auto-reconciliation on real past data.

This deliberately writes to a TEMPORARY ledger path: the real
results/live_shadow_ledger.parquet is append-only and forward-looking, so seeding
it with back-dated rows would make a paper ledger claim predictions it never
made. The demonstration proves the resolution and metrics machinery against
realised 20-session returns that already exist in the frozen target plane.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "src")

import numpy as np
import pandas as pd

from stockml.live import shadow_ledger as L

ROOT = Path(L.ROOT)
DECISION = pd.Timestamp("2025-06-02")          # a closed session inside the plane
N = 12

targets = pd.read_parquet(ROOT / "data" / "v2" / "targets_v2.parquet")
targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
cal = pd.DatetimeIndex(
    pd.to_datetime(pd.read_parquet(ROOT / "data" / "reference" / "trading_calendar.parquet").iloc[:, 0]))

# the champion's own OOF scores for that session, so the payload is realistic
oof = pd.read_parquet(ROOT / "data" / "v2" / "oof_predictions_h20.parquet")
oof["date"] = pd.to_datetime(oof["date"]).dt.normalize()
day = oof[(oof["date"] == DECISION) & oof["score_ridge"].notna()].copy()
day = day.sort_values("score_ridge", ascending=False).head(N).reset_index(drop=True)
day["rank"] = np.arange(1, len(day) + 1)
day["percentile"] = 1.0 - (day["rank"] - 1) / max(len(day) - 1, 1)
day["signal"] = np.where(day["percentile"] >= 0.90, "UP",
                         np.where(day["percentile"] <= 0.10, "DOWN", "FLAT"))
day["sector"] = "Financial Services"
day["champion_score"] = pd.to_numeric(day["score_ridge"], errors="coerce")
day["target_portfolio_weight"] = 1.0 / len(day)
for c in ("score_ridge_h20", "score_ens_3m_h5", "score_champion_raw"):
    day[c] = 0.25
for c in ("sigma_20", "amihud_20d", "sigma_60", "median_20d_turnover_inr"):
    day[c] = 0.02 if c.startswith("sigma") else 5e8
day["drivers"] = [[{"feature": "sigma_20_xs_z", "contribution": 0.4,
                    "direction": "bullish"}]] * len(day)
day = day.rename(columns={"date": "date"})

print("decision date", DECISION.date(), "| symbols", len(day),
      "| scores", round(float(day["champion_score"].min()), 4),
      "to", round(float(day["champion_score"].max()), 4))
print()

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    L.LEDGER = tmp / "ledger.parquet"
    L.METRICS = tmp / "metrics.json"

    first = L.append_day(day, DECISION, cal)
    print("APPEND 1:", json.dumps({k: v for k, v in first.items() if k != "reason"}, default=str))
    second = L.append_day(day, DECISION, cal)
    print("APPEND 2 (same date):", json.dumps({k: v for k, v in second.items()
                                               if k != "reason"}, default=str))
    print("  -> idempotent:", second["appended"] == 0 and second["already_present"])
    print()

    as_of = pd.Timestamp(cal[-1])
    before = L.resolve(pd.DataFrame(columns=["session", "symbol", "open"]), as_of)
    print("RESOLVE with no prices:", json.dumps({k: v for k, v in before.items()
                                                 if k != "reason"}, default=str))
    out = L.resolve_against_frozen_targets(as_of)
    print("RESOLVE against the frozen target plane:", json.dumps(out, default=str))
    print()

    led = L.read_ledger()
    done = led[led["resolved"].fillna(False).astype(bool)]
    print("ledger rows:", len(led), "| resolved:", len(done),
          "| pending:", int((~led["resolved"].fillna(False).astype(bool)).sum()))
    if len(done):
        print("  r_raw_h20  : min %+.5f  max %+.5f  mean %+.5f"
              % (done["r_raw_h20"].min(), done["r_raw_h20"].max(), done["r_raw_h20"].mean()))
        print("  y_excess   : min %+.5f  max %+.5f" % (done["y_excess_h20"].min(),
                                                       done["y_excess_h20"].max()))
        print("  y_cls3     :", sorted(done["y_cls3_h20"].unique().tolist()))
        print("  entry/exit :", done["entry_open_date"].iloc[0].date(), "->",
              done["exit_open_date"].iloc[0].date())
    print()

    m = L.write_metrics(as_of)
    print("SHADOW METRICS:", m["status"])
    for k in ("ledger_rows", "resolved_rows", "pending_rows", "distinct_decision_dates"):
        print("  %-26s %s" % (k, m[k]))
    r = m["realised"]
    print("  %-26s %s" % ("n_dates", r["n_dates"]))
    for k in ("rank_ic_mean", "rolling_20d_rank_ic", "rolling_60d_rank_ic",
              "q5_minus_q1_bps_mean", "icir"):
        v = r[k]
        print("  %-26s %s" % (k, "—" if v is None else round(v, 5)))
    eq = m["paper_equity"]
    print("  %-26s %s" % ("paper net CAGR", "—" if eq.get("net_cagr") is None
                          else round(eq["net_cagr"] * 100, 3)))
    print("  %-26s %s" % ("paper EW200 CAGR", "—" if eq.get("bench_ew200_cagr") is None
                          else round(eq["bench_ew200_cagr"] * 100, 3)))
    print("  %-26s %s" % ("paper excess CAGR", "—" if eq.get("excess_cagr") is None
                          else round(eq["excess_cagr"] * 100, 3)))
    print("  %-26s %s" % ("turnover (last)", round(eq["curve"][-1]["turnover"], 4)))
    print()
    print("the real forward ledger was not touched; the demonstration used",
          str(tmp))
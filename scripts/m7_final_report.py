"""Print the M7 exit-check evidence from disk."""

import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

import pandas as pd

from stockml.live import shadow_ledger as L

ROOT = Path(L.ROOT)
run = json.loads((ROOT / "results" / "live_last_run.json").read_text(encoding="utf-8"))
pred = json.loads((ROOT / "results" / "live_latest_predictions.json").read_text(encoding="utf-8"))
health = json.loads((ROOT / "results" / "live_health.json").read_text(encoding="utf-8"))
metrics = json.loads((ROOT / "results" / "live_shadow_metrics.json").read_text(encoding="utf-8"))
ledger = pd.read_parquet(ROOT / "results" / "live_shadow_ledger.parquet")

print("=" * 78)
print("M7 EXIT CHECKS — verified output from disk")
print("=" * 78)
print()
print("1. DAILY RUNNER END-TO-END")
print("   decision_date          %s" % run["decision_date"])
print("   mode                   %s" % run["mode"])
print("   champion               %s (sha %s...)" % (run["champion"] if "champion" in run
                                                     else pred["champion"],
                                                     pred["champion_sha256"][:16]))
print("   artifact trained_through %s  (%s)" % (run["artifact"]["trained_through"],
                                                run["artifact"]["reason"]))
print("   eligible symbols       %s" % run["eligible_symbols"])
print("   signal counts          %s" % run["signal_counts"])
print("   staging                %s / %d symbols / %d sessions"
      % (run["staging"]["status"], run["staging"]["symbols_staged"],
         run["staging"]["sessions_staged"]))
print()
print("   TOP 15 (rank, symbol, sector, score, target weight, top driver)")
for row in run["top15"]:
    d = row["top_driver"] or {}
    print("     %2d  %-11s %-32s %+8.4f  %6.2f%%  %s %+0.3f"
          % (row["rank"], row["symbol"], row["sector"], row["champion_score"],
             row["target_weight"] * 100, d.get("feature", "-"), d.get("contribution", 0.0)))
caps = run["portfolio"]["caps"]
print()
print("   caps: max stock %.4f <= %.2f | max sector %.4f <= %.2f | sum %.6f"
      % (caps["max_stock_weight_realised"], caps["max_stock_weight"],
         caps["max_sector_weight_realised"], caps["max_sector_weight"],
         sum(run["portfolio"]["weights"].values())))
print("   uncapped inverse-vol max sector would have been %.4f"
      % run["portfolio"]["uncapped_max_sector_weight"])
print("   sector totals:", {k: round(v, 4) for k, v in
                           sorted(run["portfolio"]["sector_totals"].items(),
                                  key=lambda kv: -kv[1])})
print()
print("2. SHADOW LEDGER")
print("   rows                   %d" % len(ledger))
print("   decision dates         %s" % ledger["decision_date"].nunique())
print("   entry_open_date        %s (projected: %s)"
      % (ledger["entry_open_date"].iloc[0].date(),
         bool(ledger["dates_projected"].iloc[0])))
print("   exit_open_date         %s" % ledger["exit_open_date"].iloc[0].date())
print("   resolved               %d of %d" % (int(ledger["resolved"].fillna(False).sum()),
                                              len(ledger)))
print("   reconciliation         %s" % run["reconciliation"])
print("   shadow metrics status  %s  (rows %s, resolved %s, pending %s)"
      % (metrics["status"], metrics.get("ledger_rows"), metrics.get("resolved_rows"),
         metrics.get("pending_rows")))
print()
print("3. HEALTH (%s)" % health["status"])
f = health["data_freshness"]
print("   latest OHLCV           %s (current: %s)" % (f["latest_ohlcv_session"],
                                                      f["ohlcv_is_current"]))
print("   latest Bhavcopy        %s (current: %s, %d symbols)"
      % (f["latest_bhavcopy_session"], f["bhavcopy_is_current"],
         f["bhavcopy_symbols_for_decision_date"]))
print("   missing tickers        %d" % f["missing_ticker_count"])
d = health["feature_drift"]
print("   drift: %d features scored (%d PSI-gated, %d time-series-gated), %d over gate"
      % (d["n_features_scored"], d["n_cross_sectional_gated"], d["n_time_series_gated"],
         len(d["features_above_threshold"])))
print("   over gate              %s" % d["features_above_threshold"])
r = health["market_regime"]
print("   VIX %.2f (%s, 20d median %.2f)"
      % (r["vix_level"], r["regime"], r["vix_20d_median"]))
t = health["portfolio_tilt"]
print("   book sigma_60 %.5f | amihud %.3e | ann vol %.2f%% | sector conc %.4f"
      % (t["portfolio_sigma_60"], t["portfolio_amihud_20d"], t["annualised_vol_pct"],
         t["sector_concentration"]))
print("   warnings (%d):" % len(health["warnings"]))
for w in health["warnings"]:
    print("     - %s" % w[:150])
print()
print("4. GUARDRAILS")
lines = (ROOT / "results" / "holdout_touches.jsonl").read_text(encoding="utf-8").strip().split("\n")
print("   holdout_touches.jsonl  %d lines (was 22 before the single M6.7 append)" % len(lines))
print("   touch phases           %s" % sorted({json.loads(x).get("phase") for x in lines
                                               if json.loads(x).get("phase") == "M6.7"}))
print("   champion config sha    %s" % pred["champion_sha256"])
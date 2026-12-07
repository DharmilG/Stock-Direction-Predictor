"""M7.1 exit-check evidence from disk."""

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

from stockml.live import shadow_ledger as L

ROOT = Path(L.ROOT)
run = json.loads((ROOT / "results" / "live_last_run.json").read_text(encoding="utf-8"))
pred = json.loads((ROOT / "results" / "live_latest_predictions.json").read_text(encoding="utf-8"))
health = json.loads((ROOT / "results" / "live_health.json").read_text(encoding="utf-8"))
led = pd.read_parquet(ROOT / "results" / "live_shadow_ledger.parquet")

print("=" * 78)
print("M7.1 EXIT CHECKS — verified output from disk")
print("=" * 78)
print()
print("1. LIVE NETWORK END-TO-END  (python -m stockml.live.daily_runner --force-stage)")
s = run["staging"]
print("   staging status          %s" % s["status"])
print("   OHLCV latest session    %s" % s.get("latest_session"))
if s.get("fetched_symbols"):
    print("   OHLCV fetch             %d symbols, %d new rows"
          % (s["fetched_symbols"], s["fetched_rows"]))
    print("   fetch failures          %s" % (s.get("fetch_failures") or "none"))
    print("   index fetch             %s" % json.dumps(s.get("index_fetch")))
if s.get("bhavcopy_fetch"):
    b = s["bhavcopy_fetch"]
    print("   Bhavcopy fetch          %s -> latest %s (%d new rows)"
          % (b.get("status"), b.get("latest_session"), b.get("fetched_rows", 0)))
print("   decision_date           %s" % run["decision_date"])
print("   next 5 sessions window  %s" % run["next_5_sessions_window"])
print("   eligible symbols        %s" % run["eligible_symbols"])
print("   ledger decision dates   %s (rows %d)"
      % (sorted(set(str(pd.Timestamp(d).date()) for d in led["decision_date"])), len(led)))
for d in sorted(set(str(pd.Timestamp(x).date()) for x in led["decision_date"])):
    print("     %s rows %d" % (d, int((pd.to_datetime(led["decision_date"])
                                      == pd.Timestamp(d)).sum())))
print()
print("2. SUMMARY COUNTS")
for k, v in run["summary_counts"].items():
    print("   %-14s %s" % (k, v))
print()
print("3. TOP 10 LIKELY TO RISE (next 5 sessions)")
print("   %-4s %-11s %-30s %10s %8s %-13s %s"
      % ("#", "symbol", "sector", "close", "score", "5d+20d", "top driver"))
for r in run["top10_risers"]:
    d = r["top_driver"] or {}
    print("   %-4d %-11s %-30s %10.2f %8.4f %-13s %s %+0.2f"
          % (r["rank_5d"], r["symbol"], r["sector"], r["last_close"], r["score_5d"],
             r["alignment"], d.get("feature", "-"), d.get("contribution", 0.0)))
print()
print("   TOP 10 LIKELY TO FALL")
print("   %-4s %-11s %-30s %10s %8s %-13s %s"
      % ("#", "symbol", "sector", "close", "score", "5d+20d", "top driver"))
for r in run["top10_fallers"]:
    d = r["top_driver"] or {}
    print("   %-4d %-11s %-30s %10.2f %8.4f %-13s %s %+0.2f"
          % (r["rank_5d"], r["symbol"], r["sector"], r["last_close"], r["score_5d"],
             r["alignment"], d.get("feature", "-"), d.get("contribution", 0.0)))
print()
print("4. HIGH-CONVICTION ALIGNED (both horizons agree)")
up = [r for r in run["high_conviction_aligned"] if r["alignment"] == "ALIGNED_UP"]
down = [r for r in run["high_conviction_aligned"] if r["alignment"] == "ALIGNED_DOWN"]
print("   ALIGNED_UP (%d):   %s" % (len(up), ", ".join(r["symbol"] for r in up)))
print("   ALIGNED_DOWN (%d): %s" % (len(down), ", ".join(r["symbol"] for r in down)))
print()
print("5. BOOK VOLATILITY (covariance)")
t = health["portfolio_tilt"]
print("   method                   %s" % t["vol_method"])
print("   portfolio sigma_60       %.6f" % t["portfolio_sigma_60"])
print("   annualised vol           %.3f%%" % t["annualised_vol_pct"])
print("   independent-variance sum %.3f%%  (the zero-correlation special case)"
      % t["annualised_vol_pct_independent"])
print("   correlation uplift       %.3fx" % t["correlation_uplift"])
print("   covariance window        %d sessions x %d names"
      % (t["covariance_window_sessions"], t["covariance_names"]))
print()
print("6. SHADOW LEDGER (5-day and 20-day)")
print("   rows                     %d" % len(led))
print("   5-day columns            %s"
      % [c for c in ("score_5d", "rank_5d", "signal_5d", "alignment",
                     "exit_open_date_h5", "resolved_h5", "r_raw_h5") if c in led.columns])
print("   exit_open_date_h5        %s" % str(led["exit_open_date_h5"].iloc[0].date()))
print("   resolved (h20 / h5)      %d / %d"
      % (int(led["resolved"].fillna(False).sum()), int(led["resolved_h5"].fillna(False).sum())))
b = ROOT / "results" / "live_shadow_ledger_backup.jsonl"
lines = [json.loads(x) for x in b.read_text(encoding="utf-8").splitlines() if x.strip()]
keys = [(str(l["decision_date"])[:10], l["symbol"]) for l in lines]
print("   backup JSONL             %d lines, %d unique keys, %d rows in parquet"
      % (len(lines), len(set(keys)), len(led)))
print("   backup covers the ledger %s"
      % (set(keys) >= set((str(pd.Timestamp(d).date()), s_) for d, s_ in
                          zip(led["decision_date"], led["symbol"]))))
print()
print("7. GUARDRAILS")
tl = (ROOT / "results" / "holdout_touches.jsonl").read_text(encoding="utf-8").strip().split("\n")
print("   holdout_touches.jsonl    %d lines" % len(tl))
print("   champion sha256          %s" % pred["champion_sha256"])
print("   health status            %s (blocking=%s)"
      % (health["status"], health["blocking"]))
print("   drift features over gate %d of %d"
      % (len(health["feature_drift"]["features_above_threshold"]),
         health["feature_drift"]["n_features_scored"]))
print("   regime                   VIX %.2f %s"
      % (health["market_regime"]["vix_level"], health["market_regime"]["regime"]))
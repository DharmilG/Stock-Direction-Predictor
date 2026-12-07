"""Print the M6.6 champion comparison."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
r = json.loads(open("results/v2_m66_champion_check.json", encoding="utf-8").read())

print("SCHEMA", r["schema"], "| holdout touches", r["holdout_touches_lines"])
print("OOF span", r["oof_span"])
print()
meta = {"score_mh_ridge_h5_m4": "43", "score_mh_ridge_h5_m4_ema5": "43",
        "score_mh_ridge_h5_ema5": "55"}
print("%-30s %-5s %9s %7s %10s %9s %10s %8s %10s" % (
    "candidate", "feats", "IC", "NWt", "neutralIC", "Q5-Q1bps", "netCAGR", "Sharpe", "turn%/yr"))
for name, blk in r["candidates"].items():
    rc = blk["eval"]["rank_ic"]
    q = blk["eval"]["quintiles"]
    ft = blk["eval"]["factor_tilt"]["neutralised"]
    bt = next(x for x in blk["backtest"] if x["label"] == "netted_K15_1.0x")
    print("%-30s %-5s %+9.5f %7.2f %+10.5f %9.1f %+9.2f%% %8.2f %10.0f" % (
        name, meta.get(name, "?"), rc["mean"], rc["newey_west_t"], ft["ic_mean"],
        q["q5_minus_q1_bps_per_period"], bt["net_cagr"] * 100, bt["sharpe_net"],
        bt["annualised_one_way_turnover_pct"]))
print()
print("COST / DELAY STRESS (netted K15)")
for name, blk in r["candidates"].items():
    print(" ", name)
    for row in blk["backtest"]:
        print("    %-28s CAGR %+7.2f%% Sharpe %6.2f IR200 %6.2f turn %7.0f%% cost %7.0fbps"
              % (row["label"], row["net_cagr"] * 100, row["sharpe_net"],
                 row["information_ratio_vs_ew_nifty200"],
                 row["annualised_one_way_turnover_pct"], row["cost_drag_bps_per_year"]))
print()
print("QUINTILE LADDERS")
for name, blk in r["candidates"].items():
    q = blk["eval"]["quintiles"]
    print("  %-30s %s | Q5-Q1 %+.1f bps (%.2fx cost) mono=%s"
          % (name, " ".join("%+.1f" % b["mean_y_excess_bps_per_period"]
                            for b in q["buckets"]),
             q["q5_minus_q1_bps_per_period"], q["spread_over_cost_x"],
             q["staircase_monotone"]))
print()
print("POLICY B (top/bottom 10%) ACTIVE METRICS")
for name, blk in r["candidates"].items():
    c = blk["eval"]["classification"]
    b = c["policy_b_top_bottom_10pct"]
    a = c["policy_a_matched_30_40_30"]
    cal = c["calibration_of_p_meta_trade"]
    print("  %-30s B: prec %.4f MCC %+.4f cov %.1f%% | A: prec %.4f MCC %+.4f"
          % (name, b["active_directional_precision"], b["active_binary_mcc"],
             b["trade_coverage_pct"] * 100, a["active_directional_precision"],
             a["active_binary_mcc"]))
    print("      calibration (active rows only): ECE %.4f Brier %.4f rows=%d/%d"
          % (cal["ece"], cal["brier"], cal["rows_scored"], cal["rows_total"]))
print()
print("PART 4 - ACTIVE-ALPHA PBO (excess vs equal-weight NIFTY 200)")
pa = r["part4_active_alpha"]
ao = pa["excess_pbo_dsr"]
ro = pa["raw_return_pbo_dsr"]
print("  active: trials %d days %d PBO %.4f DSR p %.3e best Sharpe %.3f null %.3f"
      % (ao["n_trials"], ao.get("trial_days", 0), ao["pbo"]["pbo"],
         ao["deflated_sharpe_ratio"]["p_value"], ao["deflated_sharpe_ratio"]["best_sharpe"],
         ao["deflated_sharpe_ratio"]["expected_sharpe_under_null"]))
print("  raw   : trials %d days %d PBO %.4f DSR p %.3e best Sharpe %.3f null %.3f"
      % (ro["n_trials"], ro.get("trial_days", 0), ro["pbo"]["pbo"],
         ro["deflated_sharpe_ratio"]["p_value"], ro["deflated_sharpe_ratio"]["best_sharpe"],
         ro["deflated_sharpe_ratio"]["expected_sharpe_under_null"]))
print("  skipped:", ao.get("skipped_trials"))
print()
print("ISOTONIC META (block4 fix reference)")
iso = r["part2_isotonic"]
print("  raw ECE %.4f -> calibrated ECE %.4f  ECE<0.05: %s"
      % (iso["raw_ece"], iso["calibrated_ece"], iso["ece_below_0p05"]))
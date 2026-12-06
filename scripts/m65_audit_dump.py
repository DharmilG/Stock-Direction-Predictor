"""Print the M6.5 audit summary from results/v2_m65_eval_report.json."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
r = json.loads(open("results/v2_m65_eval_report.json", encoding="utf-8").read())

print("SCHEMA", r["schema"], "| holdout touches", r["holdout_touches_lines"])
print("signals", r["signals"])
print()
print("BLOCK 1 - NEW FEATURE UNIVARIATE IC")
rows5 = {x["feature"]: x for x in r["block1_new_features"].get("h5", [])}
rows20 = {x["feature"]: x for x in r["block1_new_features"].get("h20", [])}
print("  %-26s %9s %9s %8s" % ("feature", "h5 IC", "h20 IC", "+days h20"))
for f in sorted(set(rows5) | set(rows20)):
    a = rows5.get(f, {})
    b = rows20.get(f, {})
    print("  %-26s %+9.5f %+9.5f %7.1f%%" % (
        f, a.get("ic_mean", float("nan")), b.get("ic_mean", float("nan")),
        (b.get("pct_days_positive", 0) or 0) * 100))
print("  dropped as redundant copies:")
for d in r["block1_dropped_redundant"]:
    print("    ", d)
t = r["block1_truncation_proof"]
print("  truncation:", t.get("all_ok"), "worst", t.get("worst_abs_difference"))
print()
print("BLOCK 2 - RANK IC / NW t / NON-OVERLAP / NEUTRALISED")
print("  %-26s %-4s %9s %7s %10s %26s" % ("signal", "h", "IC", "NWt",
                                          "nonOverlap", "neutral IC (NW t)"))
for key, blk in r["block2_eval"].items():
    rc = blk["rank_ic"]
    ft = blk["factor_tilt"]["neutralised"]
    print("  %-26s h%-3s %+9.5f %7.2f %+10.5f %+12.5f (%.2f)"
          % (key.split("::")[1], key.split("::")[0][1:], rc["mean"],
             rc["newey_west_t"], rc["non_overlapping"]["mean"], ft["ic_mean"],
             ft["newey_west_t"]))
print()
print("BLOCK 3 - QUINTILE LADDER (mean y_excess bps per period)")
for key, q in r["block3_quintiles"].items():
    b = q["buckets"]
    print("  %-26s h%-3s %s | Q5-Q1 %+.1f bps (%.2fx cost) mono=%s"
          % (key.split("::")[1], key.split("::")[0][1:],
             " ".join("%+.1f" % x["mean_y_excess_bps_per_period"] for x in b),
             q["q5_minus_q1_bps_per_period"], q["spread_over_cost_x"],
             q["staircase_monotone"]))
print()
print("BLOCK 4 - CLASSIFICATION (Policy B top/bottom 10%)")
for key, c in r["block4_classification"].items():
    b = c["policy_b_top_bottom_10pct"]
    a = c["policy_a_matched_30_40_30"]
    print("  %-26s h%-3s active prec %.4f | active MCC %+.4f | 3class MCC %+.4f "
          "| macroF1 %.4f | cov %.1f%%"
          % (key.split("::")[1], key.split("::")[0][1:],
             b["active_directional_precision"], b["active_binary_mcc"],
             b["mcc"], b["macro_f1"], b["trade_coverage_pct"] * 100))
    print("      Policy A: active prec %.4f active MCC %+.4f macroF1 %.4f"
          % (a["active_directional_precision"], a["active_binary_mcc"],
             a["macro_f1"]))
    print("      confusion (row %%): %s" % b["confusion_matrix_row_pct"])
iso = r["block4_isotonic_meta"]
print()
print("BLOCK 4b - ISOTONIC p_meta FIX")
print("  raw ECE %.4f -> calibrated ECE %.4f (Brier %.4f -> %.4f)"
      % (iso["raw_ece"], iso["calibrated_ece"], iso["raw_brier"],
         iso["calibrated_brier"]))
print("  active rows %d, calibrated rows %d, folds %s"
      % (iso["active_rows"], iso["calibrated_rows"], iso["folds_calibrated"]))
print("  ECE below 0.05:", iso["ece_below_0p05"])
print()
print("BLOCK 5 - NETTED vs WEEKLY HYSTERESIS: TURNOVER AND COST DRAG")
print("  %-28s %-32s %9s %9s %10s %9s %8s" % ("config", "label", "turn %/yr",
                                              "cost bps", "bps/100%turn", "netCAGR",
                                              "Sharpe"))
for row in r["block5_turnover_cost"]:
    print("  %-28s %-32s %9.0f %9.0f %10.2f %+8.2f%% %8.2f"
          % (row["config"], row["label"],
             row["annualised_one_way_turnover_pct"], row["cost_drag_bps_per_year"],
             row["cost_bps_per_100pct_turnover"], row["net_cagr"] * 100,
             row["sharpe_net"]))
print()
print("BLOCK 6 - HONEST G5")
o = r["block6_overfitting"]
print("  trials %d (M6 trials added %d), days %d"
      % (o["n_trials"], r["block6_m6_trials_added"], o.get("trial_days", 0)))
print("  PBO %.4f  combos %d/%d" % (o["pbo"]["pbo"], o["pbo"]["n_combinations"],
                                   o["pbo"]["possible_combinations"]))
d = o["deflated_sharpe_ratio"]
print("  DSR p %.3e  best Sharpe %.3f  null %.3f  trials %d"
      % (d["p_value"], d["best_sharpe"], d["expected_sharpe_under_null"],
         d["n_trials"]))
print("  skipped (n_days<900): %s" % o.get("skipped_trials"))
print("  definition:", o.get("definition"))
print()
print("BLOCK 7 - GATES")
for g in r["block7_gates"]:
    print("  h%s %s" % (g["horizon"], g["score"]))
    for gate in g["gates"]:
        print("    %-4s %s" % ("PASS" if gate["pass"] else "FAIL", gate["name"]))
        print("        " + json.dumps({k: v for k, v in gate.items()
                                    if k not in ("name", "rule", "pass")})[:180])
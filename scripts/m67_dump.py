"""Print the M6.7 holdout verdict."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
r = json.loads(open("results/v2_holdout_verdict.json", encoding="utf-8").read())

c = r["champion"]
print("SCHEMA", r["schema"])
print("champion:", c["name"], "| feats", c["feature_count"], "| sha", c["sha256"][:16], "...")
print("blend:", c["blend"])
print("holdout touches before:", r["holdout_touches_before"])
print("valid eval span:", r["valid_eval_span"])
print()
wf = r["walk_forward"]
print("WALK-FORWARD FOLDS")
for key in ("h20", "h5"):
    a = wf[key]["audit"]
    print(f"  {key}: folds {a['folds']} separations {a['separations_checked']} "
          f"violations {a['violations']} ok {a['ok']}")
    for f in wf[key]["folds"]:
        print(f"    fold {f['fold_id']}: train {f['train_window']} ({f['train_sessions']}s) | "
              f"val {f['val_window']} | holdout {f['holdout_window']} ({f['test_sessions']}s) | "
              f"{f['models']}")
print()
g = r["gates"]
print("GATES")
for k, crit in g["criteria"].items():
    print("  %-3s %-8s %s" % (k, "PASS" if g["checks"][k] else "FAIL", crit))
    print("       evidence:", json.dumps(g["evidence"][k]))
print("  overall:", "PASS" if g["all_pass"] else "FAIL", "| passed", g["passed"], "failed", g["failed"])
print()
ev = r["evaluation"]
rc = ev["rank_ic"]
print("RANK IC")
print("  mean %+.5f  ICIR %.3f  NWt %.2f  annICIR %.3f  +days %.1f%%  n_days %d"
      % (rc["mean"], rc["icir_daily"], rc["newey_west_t"], rc["annualised_non_overlapping_icir"],
         rc["pct_days_positive"] * 100, rc["n_days"]))
print("  non-overlapping:", {k: round(v, 5) if isinstance(v, float) else v
                             for k, v in rc["non_overlapping"].items() if k != "phase_means"})
ft = ev["factor_tilt"]
print("  tilt amihud %.4f  sigma_60 %.4f  neutral IC %+.5f (%.2f)"
      % (ft["amihud_20d"]["mean_daily_spearman"], ft["sigma_60"]["mean_daily_spearman"],
         ft["neutralised"]["ic_mean"], ft["neutralised"]["newey_west_t"]))
q = ev["quintiles"]
print()
print("QUINTILE LADDER (mean y_excess bps per 20d period)")
for b in q["buckets"]:
    print("  Q%d n=%7d  %8.1f bps  hit %.3f" % (b["bucket"], b["n"],
                                                b["mean_y_excess_bps_per_period"],
                                                b["hit_rate"]))
print("  Q5-Q1 %+.1f bps (%.2fx cost) monotone %s" % (q["q5_minus_q1_bps_per_period"],
                                                     q["spread_over_cost_x"],
                                                     q["staircase_monotone"]))
print()
cl = ev["classification"]
b = cl["policy_b_top_bottom_10pct"]
a = cl["policy_a_matched_30_40_30"]
print("POLICY B (top/bottom 10%)")
print("  coverage %.1f%%  active prec %.4f  active MCC %+.4f  3class MCC %+.4f  macroF1 %.4f"
      % (b["trade_coverage_pct"] * 100, b["active_directional_precision"],
         b["active_binary_mcc"], b["mcc"], b["macro_f1"]))
print("  per-class:", {k: {kk: round(vv, 4) for kk, vv in v.items()}
                       for k, v in b["per_class"].items()})
print("  confusion (row %):", b["confusion_matrix_row_pct"])
print("  active precision by VIX regime:", ev["active_precision_by_vix_regime"],
      "(vix median %.1f)" % ev["vix_median"])
print("  Policy A: active prec %.4f active MCC %+.4f macroF1 %.4f"
      % (a["active_directional_precision"], a["active_binary_mcc"], a["macro_f1"]))
print()
print("QUARTERLY BREAKDOWN")
for q_, d in ev["per_quarter"].items():
    print("  %-16s n=%7d IC %+.5f over %3d days  Q5-Q1 %+.1f bps"
          % (q_, d["n"], d["ic_mean"], d["n_days"], d["q5_minus_q1_bps"]))
print()
print("BACKTEST (holdout, Rs 10 lakh unless noted)")
for row in r["backtest"]:
    print("  %-28s netCAGR %+7.2f%% gross %+7.2f%% Sharpe %6.2f IR200 %6.2f "
          "turn %6.0f%% cost %6.0fbps excess %+6.2f%%"
          % (row["label"], row["net_cagr"] * 100, row["gross_cagr"] * 100, row["sharpe_net"],
             row["information_ratio_vs_ew_nifty200"], row["annualised_one_way_turnover_pct"],
             row["cost_drag_bps_per_year"], row["excess_cagr_vs_ew_nifty200"] * 100))
    print("      bench EW200 %+.2f%% nifty50 %+.2f%% years %s"
          % (row["benchmark_ew_nifty200_cagr"] * 100, row["benchmark_nifty50_cagr"] * 100,
             {k: round(v, 4) for k, v in row["year_by_year_net"].items()}))
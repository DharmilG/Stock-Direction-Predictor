"""Print the M5/M6 audit table from results/v2_eval_report.json."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
r = json.loads(open("results/v2_eval_report.json", encoding="utf-8").read())
ev = r["evaluation"]
bt = r["backtest"]

print("SCHEMA", r["schema"], "| holdout touches", r["holdout_touches_lines"])
print("OOF span", r["oof_span"], "| candidates", r["evaluation"]["candidates"])
print("rows per horizon", ev["rows_per_horizon"])
print("active base", ev["active_base_models"], "| ens3m:", ev["ens_3m_definition"])

print()
print("BLOCK 1 - OOF RANK IC")
print("  %-24s %-4s %9s %7s %7s %9s %8s" % ("signal", "h", "IC", "ICIR", "NWt", "annICIR", "+days"))
for k in sorted(ev["signals"]):
    rc = ev["signals"][k]["rank_ic"]
    print("  %-24s h%-3s %+9.5f %7.3f %7.2f %9.3f %7.1f%%"
          % (k.split("::")[1], k.split("::")[0][1:], rc["mean"], rc["icir_daily"],
             rc["newey_west_t"], rc["annualised_non_overlapping_icir"],
             rc["pct_days_positive"] * 100))

print()
print("BLOCK 2 - NON-OVERLAPPING IC + TILT + NEUTRALISED")
print("  %-24s %-4s %9s %8s %28s %26s" % ("signal", "h", "IC", "t", "tilt amihud/sigma60",
                                          "neutral IC (NW t)"))
for k in sorted(ev["signals"]):
    b = ev["signals"][k]
    rc = b["rank_ic"]["non_overlapping"]
    ft = b["factor_tilt"]
    n = ft["neutralised"]
    print("  %-24s h%-3s %+9.5f %8.2f  %+.3f / %+.3f%12s %+.5f (%.2f)"
          % (k.split("::")[1], k.split("::")[0][1:], rc["mean"], rc["t_stat"],
             ft["amihud_20d"]["mean_daily_spearman"],
             ft["sigma_60"]["mean_daily_spearman"], "",
             n["ic_mean"], n["newey_west_t"]))

print()
print("BLOCK 3 - 5-QUINTILE LADDER (mean y_excess bps per period)")
for k in sorted(ev["signals"]):
    q = ev["signals"][k]["quintiles"]
    print("  %-24s h%-3s " % (k.split("::")[1], k.split("::")[0][1:]),
          " ".join("%+.1f" % b["mean_y_excess_bps_per_period"] for b in q["buckets"]),
          "| Q5-Q1 %+.1f bps (x%.2f cost) mono=%s"
          % (q["q5_minus_q1_bps_per_period"], q["spread_over_cost_x"],
             q["staircase_monotone"]))
print("  (annualised spreads and raw-return ladders are in the JSON)")

print()
print("BLOCK 4 - YEAR-BY-YEAR OOF RANK IC")
for k in sorted(ev["signals"]):
    v = ev["signals"][k]["per_year"]
    print("  %-24s h%-3s " % (k.split("::")[1], k.split("::")[0][1:]),
          " ".join("%s:%+.4f" % (y, d["ic_mean"]) for y, d in sorted(v.items())))
print()
print("BLOCK 5 - INDIA VIX REGIME (median split)")
for k in sorted(ev["signals"]):
    v = ev["signals"][k]["vix_regime"]
    print("  %-24s h%-3s Low %+.5f (%d days)  High %+.5f (%d days)"
          % (k.split("::")[1], k.split("::")[0][1:], v["Low"]["ic_mean"],
             v["Low"]["n_days"], v["High"]["ic_mean"], v["High"]["n_days"]))

print()
print("BLOCK 6 - CLASSIFICATION (best signal per horizon, Policy B top/bottom 10%)")
for h, block in ev["classification"].items():
    score = block["score"]
    for pol in ("policy_b_top_bottom_10pct", "policy_b_gated_on_meta",
                "policy_a_matched_30_40_30"):
        m = block["signals"][score][pol]
        print("  %s score=%s policy=%s" % (h, score, pol))
        print("     coverage %.1f%%  active prec %.4f  active rows %d  "
              "active MCC %+.4f  3-class MCC %+.4f  macro F1 %.4f"
              % (m["trade_coverage_pct"] * 100, m["active_directional_precision"],
                 m["active_traded_rows"], m["active_binary_mcc"], m["mcc"],
                 m["macro_f1"]))
        print("     precision UP %.3f DOWN %.3f | recall UP %.3f DOWN %.3f FLAT %.3f"
              % (m["precision_when_pred_UP"], m["precision_when_pred_DOWN"],
                 m["per_class"]["UP"]["recall"], m["per_class"]["DOWN"]["recall"],
                 m["per_class"]["FLAT"]["recall"]))
        cm = m["confusion_matrix_row_pct"]
        print("     confusion (row %%): %s" % cm)
    cal = block["signals"][score]["calibration_of_p_meta_trade"]
    print("     p_meta calibration: Brier %.4f ECE %.4f n=%d"
          % (cal["brier"], cal["ece"], cal["n"]))

print()
print("BLOCK 7 - DM BASELINES")
for h, v in ev["baselines_dm"].items():
    for name in ("vs_v1_baseline", "vs_ret_20d_vol_momentum"):
        d = v.get(name, {})
        print("  %s %-28s stat %+8.3f p %.4f | v2 %+.5f vs base %+.5f | n %d"
              % (h, name, d.get("stat", float("nan")), d.get("p_value", float("nan")),
                 d.get("v2_ic_mean", float("nan")),
                 d.get("v1_ic_mean", d.get("momentum_ic_mean", float("nan"))),
                 d.get("n", 0)))
    print("     overlap", v.get("vs_v1_baseline", {}).get("overlap_start"),
          v.get("vs_v1_baseline", {}).get("overlap_end"),
          "days", v.get("vs_v1_baseline", {}).get("overlap_days"))

print()
ov = ev["overfitting"]
print("BLOCK 8 - OVERFITTING")
print("  trials", ov["n_trials"], "intended", ov.get("n_trials_intended"),
      "skipped", ov.get("n_trials_skipped"))
print("  PBO %.4f  combos %d/%d" % (ov["pbo"]["pbo"], ov["pbo"]["n_combinations"],
                                   ov["pbo"]["possible_combinations"]))
d = ov["deflated_sharpe_ratio"]
print("  DSR %.6f  p %.3e  best Sharpe %.3f  null SR %.3f  trials %d"
      % (d["dsr"], d["p_value"], d["best_sharpe"], d["expected_sharpe_under_null"],
         d["n_trials"]))
print("  best trial", ov["best_trial"])

print()
print("BLOCK 9 - BACKTEST (headline long top-15 tranche)")
for k in sorted(bt):
    for row in bt[k]:
        if row["label"] != "long_top15_tranche":
            continue
        print("  %-24s netCAGR %+7.2f%% gross %+7.2f%% Sharpe %6.2f IR200 %6.2f "
              "IRnifty %6.2f cost %6.0fbps turn %6.0f%% maxDD %6.2f%%"
              % (k, row["net_cagr"] * 100, row["gross_cagr"] * 100, row["sharpe_net"],
                 row["information_ratio_vs_ew_nifty200"],
                 row["information_ratio_vs_nifty50"], row["cost_drag_bps_per_year"],
                 row["annualised_one_way_turnover_pct"], row["max_drawdown"] * 100))
        print("      bench EW200 %+.2f%% nifty50 %+.2f%% years %s"
              % (row["benchmark_ew_nifty200_cagr"] * 100,
                 row["benchmark_nifty50_cagr"] * 100, row["year_by_year_net"]))

print()
print("BLOCK 10 - COST / DELAY STRESS (h5 ens_3m)")
for row in bt.get("h5::score_ens_3m", []):
    print("  %-34s netCAGR %+7.2f%% Sharpe %6.2f IR200 %6.2f cost %6.0fbps "
          "turn %6.0f%% blowup %s"
          % (row["label"], row["net_cagr"] * 100, row["sharpe_net"],
             row["information_ratio_vs_ew_nifty200"], row["cost_drag_bps_per_year"],
             row["annualised_one_way_turnover_pct"], row.get("equity_blow_up")))

print()
print("BLOCK 11 - PORTFOLIO MODES (h5 ens_3m and h20 ridge)")
for k in ("h5::score_ens_3m", "h20::score_ridge"):
    print(" ", k)
    for row in bt.get(k, []):
        print("    %-36s netCAGR %+7.2f%% Sharpe %6.2f IR200 %6.2f turn %6.0f%% "
              "maxDD %6.2f%% names %.0f"
              % (row["label"], row["net_cagr"] * 100, row["sharpe_net"],
                 row["information_ratio_vs_ew_nifty200"],
                 row["annualised_one_way_turnover_pct"], row["max_drawdown"] * 100,
                 row["avg_names"]))

print()
print("BLOCK 12 - GATES")
for g in r["gates"]:
    print("  h%s score=%s" % (g["horizon"], g["score"]))
    for gate in g["gates"]:
        print("    %-4s %-3s %s" % ("PASS" if gate["pass"] else "FAIL", gate["name"],
                                    json.dumps({k: v for k, v in gate.items()
                                                if k not in ("name", "rule", "pass")})))
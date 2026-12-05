"""Print the M3 diagnostics report as a compact audit table (read-only)."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
r = json.loads(open("results/v2_m3_feature_diagnostics.json", encoding="utf-8").read())

print("HOLDOUT SEAL")
print(f"  OOF end {r['holdout_seal']['oof_end']} | holdout starts {r['holdout_seal']['holdout_start']}")
print(f"  {r['holdout_seal']['note']}")

print()
print("INPUTS")
for k, v in r["inputs"].items():
    if k == "market":
        print("  market:")
        for mk, mv in v.items():
            print(f"    {mk:<45} {mv}")
    else:
        print(f"  {k:<40} {v}")

xs = r["build"]["cross_sectional"]
print()
print("CROSS-SECTIONAL")
print(f"  rows used                       {xs['cross_section_rows']:,} over {xs['sessions_in_cross_section']} sessions")
print(f"  sectors                         {len(xs['sectors'])}")
print(f"  sector fallback (n<{xs['sector_fallback_min_n']}) groups   {xs['sector_fallback_group_triggers']:,}")
print(f"  sector fallback rows            {xs['sector_fallback_rows']:,}")
print(f"  sector sizes (eligible rows)    {xs['sector_counts']}")

print()
print("REDUNDANCY PRUNING  (threshold |Spearman rho| > 0.85, pre-holdout only)")
for p in r["dropped_pairs"]:
    print(f"  {p['a']:<24} {p['b']:<24} rho = {p['spearman_rho']:+.4f}")
print()
for d in r["dropped_detail"]:
    print(f"  DROP {d['dropped']:<22} KEEP {d['kept_instead']:<22} "
          f"mean|IC| keep {d['mean_abs_ic_kept']:.5f} vs drop {d['mean_abs_ic_dropped']:.5f}")

print()
print("FEATURE COUNTS")
print(f"  engineered {r['engineered_count']}  surviving {r['surviving_count']}  dropped {r['dropped_count']}")

print()
print("ALIGNMENT / NaN / INF (eligible rows)")
a = r["alignment"]
print(f"  rows_match_exactly            {a['rows_match_exactly']}  ({a['rows_features']:,} vs {a['rows_targets']:,})")
print(f"  rows only in features/targets {a['rows_only_in_features']} / {a['rows_only_in_targets']}")
print(f"  eligible rows                 {a['eligible_rows']:,}")
print(f"  total inf across survivors    {a['any_inf']}")
print(f"  raw non-stationary cols       {a['raw_non_stationary_price_columns']}")
print(f"  {'feature':<26} {'nan%':>7} {'inf':>5} {'min':>9} {'max':>9} {'mean':>9} {'std':>9}")
for c, v in a["per_feature"].items():
    print(f"  {c:<26} {v['nan_rate_eligible']*100:>6.2f}% {v['inf_count_eligible']:>5} "
          f"{v['min']:>9.4f} {v['max']:>9.4f} {v['mean']:>9.4f} {v['std']:>9.4f}")

print()
print("TRUNCATION LEAKAGE PROOF")
t = r["truncation_proof"]
print(f"  dates {t['truncation_dates']}  tolerance {t['tolerance']}")
print(f"  all_ok {t['all_ok']}  worst abs difference {t['worst_abs_difference']}")
for d in t["detail"]:
    print(f"   {d}")

print()
print("TOP 15 SURVIVING FEATURES BY PRE-HOLDOUT |DAILY RANK IC| (mean of h5/h10/h20)")
rows = [x for x in r["diagnostics"]["ic_table"]]
surv = [x for x in rows if x["feature"] in set(r["surviving_features"])]
surv.sort(key=lambda x: -abs(x["mean_abs_ic"]))
print(f"  {'rank':<5}{'feature':<26}{'mean|IC|':>10}{'h5':>10}{'h10':>10}{'h20':>10}"
      f"{'ICIR h5':>10}{'ICIR h10':>10}{'ICIR h20':>10}")
for i, x in enumerate(surv[:15], 1):
    print(f"  {i:<5}{x['feature']:<26}{abs(x['mean_abs_ic']):>10.5f}"
          f"{x['ic_mean_y_reg_h5']:>10.5f}{x['ic_mean_y_reg_h10']:>10.5f}{x['ic_mean_y_reg_h20']:>10.5f}"
          f"{x['icir_y_reg_h5']:>10.3f}{x['icir_y_reg_h10']:>10.3f}{x['icir_y_reg_h20']:>10.3f}")
print()
print("ALL SURVIVING FEATURES, ordered")
for i, x in enumerate(surv, 1):
    print(f"  {i:>3}. {x['feature']:<26} mean|IC|={abs(x['mean_abs_ic']):.5f}")
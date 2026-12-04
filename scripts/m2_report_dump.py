"""Print the M2 target report as a compact audit table (read-only)."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")

r = json.loads(open("results/v2_targets_report.json", encoding="utf-8").read())

print("PLANE")
print(f"  rows_total                      {r['plane']['rows_total']:>10,}")
print(f"  rows_eligible                   {r['plane']['rows_eligible']:>10,}")
print(f"  symbols / sessions              {r['plane']['symbols']} / {r['plane']['sessions']:,}")
print(f"  date_range_all                  {r['plane']['date_range_all'][0]} .. {r['plane']['date_range_all'][1]}")
print(f"  date_range_eligible             {r['plane']['date_range_eligible'][0]} .. {r['plane']['date_range_eligible'][1]}")
print(f"  rows_valid_by_horizon           {r['plane']['rows_valid_by_horizon']}")
print(f"  rows_quarantined (eligible)     {r['plane']['rows_quarantined_eligible_by_horizon']}")
print(f"  off_calendar_rows_dropped       {r['inputs']['off_calendar_rows_dropped']:,} of "
      f"{r['inputs']['raw_ohlcv_rows']:,} raw rows on {r['inputs']['calendar_sessions']:,} sessions")

print()
print("SUMMARY STATS  (clip = % of |y| clipped at +/-3, gt63 = % |y_excess| > 63bps)")
for k, v in r["summary_stats"].items():
    line = (f"  {k:<14} n={v['n']:>7,} mean={v['mean']:+.6f} std={v['std']:.4f} "
            f"min={v['min']:+.4f} max={v['max']:+.4f} clip={v.get('pct_abs_clipped_at_3', float('nan')):.5f}")
    if "pct_abs_gt_63bps" in v:
        line += f" gt63={v['pct_abs_gt_63bps']:.5f}"
    print(line)

print()
print("CLASS BALANCE PER YEAR (target DOWN 30% / FLAT 40% / UP 30%)")
for h in ("h5", "h10", "h20"):
    print(f"  {h}:")
    for y, d in r["class_balance_per_year"][h].items():
        print(f"    {y}  n={d['n']:>6,}  DOWN={d['down_pct']:.4f}  FLAT={d['flat_pct']:.4f}  UP={d['up_pct']:.4f}")
for h, v in r["class_balance_check"].items():
    print(f"  check {h}: max_abs_deviation={v['max_abs_deviation_from_30_40_30']:.6f} within_1pct={v['within_1pct']}")

print()
print("EXTREME OUTLIERS")
t = r["extreme_outlier_tally"]
print(f"  total={t['total']} eligible={t['eligible']} flat_tape_artifacts={t['flat_tape_artifacts']} "
      f"genuine_moves={t['genuine_moves']}")
print(f"  {'hz':<4} {'ticker':<10} {'date':<12} {'r_raw':>9}  verdict")
for o in r["extreme_outliers"]:
    if o["eligible"] or o["verdict"] == "flat_tape_artifact":
        print(f"  h{o['horizon']:<3} {o['ticker']:<10} {o['date']:<12} {o['r_raw']:>9.3f}  {o['verdict']}")
printed = sum(1 for o in r["extreme_outliers"]
              if o["eligible"] or o["verdict"] == "flat_tape_artifact")
print(f"  ({printed} of {r['extreme_outlier_tally']['total']} outlier rows shown: eligible ones "
      f"plus quarantined artifacts)")

print()
print("FLAT-TAPE (yfinance repeated-close) RUNS")
for f in r["flat_tape_runs"]:
    print(f"  {f['ticker']:<10} {f['from']} .. {f['to']}  sessions={f['run_sessions']:>3}  "
          f"eligible_rows={f['eligible_rows']}")

print()
print("OTHER DQ")
print(f"  rows with volume == 0            {r['dq_volume_zero']['rows_volume_zero']}")
print(f"  eligible rows with volume == 0   {r['dq_volume_zero']['eligible_rows_volume_zero']}  "
      f"(bhavcopy turnover > 0 on "
      f"{r['dq_volume_zero']['eligible_zero_volume_with_positive_exchange_turnover']} of "
      f"{r['dq_volume_zero']['eligible_zero_volume_with_bhavcopy_match']} matched)")
print(f"  plane sha256                     {r['outputs']['plane_sha256']}")

print()
print("TIMELINE LOCK")
tl = r["timeline"]
print(f"  oof rows (<= {r['config']['oof_end']})      {tl['oof_rows']:,}  eligible+valid h5: {tl['oof_eligible_valid_h5']:,}")
print(f"  holdout rows (>= {r['config']['holdout_start']}) {tl['holdout_rows']:,}  eligible+valid h5: {tl['holdout_eligible_valid_h5']:,}")
print(f"  holdout sessions                 {tl['holdout_sessions']}  {tl['holdout_date_range'][0]} .. {tl['holdout_date_range'][1]}")

print()
print("LEAKAGE VERIFICATION")
v = r["verification"]
rec = v["m1_reconciliation"]
print(f"  M1 eligible rows {rec['m1_eligible_rows']:,} - off-calendar {rec['eligible_rows_off_calendar']} "
      f"= plane {rec['plane_eligible_rows']:,}  reconciles={rec['reconciles']}")
print(f"  eligible rows with NaN/<=0 open : {v['price_sanity_eligible']['open']}")
print(f"  sigma20 max abs diff vs indep.   {v['sigma20_backward_only']['max_abs_diff_vs_independent_recompute']:.3e}")
print(f"  sigma20 truncation test ok       {v['sigma20_backward_only']['truncation_test_ok']}")
print(f"  entry/exit identity max err      "
      f"{ {k: x['max_abs_err'] for k, x in v['entry_exit_identity'].items()} }")
print(f"  tail rule all-NaN per horizon    "
      f"{ {k: x['tail_all_nan'] for k, x in v['tail_rule'].items()} }")
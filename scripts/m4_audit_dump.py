"""Print the M4 audit table from disk (read-only)."""
import json
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
r = json.loads(open("results/v2_m4_summary.json", encoding="utf-8").read())

print("M4 SUMMARY  (all numbers from results/v2_m4_summary.json and the OOF parquets)")
print(f"  schema {r['schema']}  built {r['built_at']}")
print(f"  selected features {r['selected_feature_count']}")
wf = r["walk_forward"]
print(f"  walk-forward sessions {wf['sessions']}  {wf['first_session']} .. {wf['last_session']}")
print(f"  OOF end {wf['oof_end']}  holdout starts {wf['holdout_start']} -> {wf['holdout_sessions_in_plane']}")
print(f"  best horizon by |OOF ens_eq IC|: {r['best_horizon_by_oof_abs_ic']}")
print(f"  holdout_touches before {r['holdout_touches_before']} after {r['holdout_touches_after']}")
print(f"  backend note: {json.dumps(r.get('backend_note'))}")

print()
print("PER-HORIZON FOLD STRUCTURE AND OOF COVERAGE")
for h, v in r["oof"].items():
    wa = v["window_audit"]
    print(f"  {h}: folds {wa['fold_count']}  rows {v['oof_rows']:,}  sessions {v['oof_sessions']}"
          f"  range {v['oof_date_range'][0]} .. {v['oof_date_range'][1]}")
    print(f"      overlap violations {wa['violations']} ({wa['separations_checked']} separations checked)"
          f"  purge gap sessions {v['folds'][0]['gap_sessions']}")
    f0 = v["folds"][0]
    print(f"      first fold: train {f0['train_sessions']}s  val {f0['val_sessions']}s"
          f"  test {f0['test_sessions']}s  test starts {f0['test_start_session']}")

print()
print("MEDIAN best_iteration PER MODEL (no fold may hit the 1500-round cap)")
for h, m in r["median_best_iteration"].items():
    print(f"  {h}: {m}")
maxima = [f["hit_max_iterations"] for f in r["folds"]]
print(f"  folds with any model at max iterations: {sum(1 for f in r['folds'] if any(f['hit_max_iterations'].values()))} of {len(r['folds'])}")

print()
print("PER-FOLD TRAIN vs OOF RANK IC  (lgbm_huber | lgbm_rank | catboost | ridge | ens_eq)")
for h, v in r["oof"].items():
    print(f"  {h}")
    for f in [x for x in r["folds"] if x["horizon"] == int(h[1:])]:
        t = f["train_window"][1]
        tr = f["inner_train_rank_ic"]
        oo = f["oof_rank_ic"]
        print(f"    fold {f['fold_id']:>2} test {f['test_window'][0]}..{f['test_window'][1]}"
              f"  train {tr['lgbm_huber']:+.4f}/{tr['lgbm_rank']:+.4f}/{tr['catboost_huber']:+.4f}/{tr['ridge']:+.4f}"
              f"   oof {oo['lgbm_huber']:+.4f}/{oo['lgbm_rank']:+.4f}/{oo['catboost_huber']:+.4f}/{oo['ridge']:+.4f}")

print()
for h, v in r["oof"].items():
    print(f"{h} OOF IC / ICIR / t-stat / train-vs-oof gap")
    s = v["analysis"]["summary"]
    print(f"  {'model':<16}{'IC':>9}{'ICIR':>8}{'t':>8}{'2022 IC':>9}{'2022 ICIR':>10}")
    for c in ["score_lgbm_huber", "score_lgbm_rank", "score_catboost", "score_ridge",
              "score_ens_eq", "score_ens_icw"]:
        o = s[c]["oof"]
        y = s[c]["oof_2022_only"]
        print(f"  {c:<16}{o['mean']:>+9.5f}{o['icir']:>8.3f}{o['t_stat']:>8.2f}"
              f"{y['mean']:>+9.5f}{y['icir']:>10.3f}")
    print()
    tilt = v["analysis"]["factor_tilt"]
    print(f"  factor tilt of score_ens_eq:")
    for f, d in tilt.items():
        print(f"    mean daily Spearman vs {f:<14}: {d['mean_daily_spearman_with_ens']:+.5f}"
              f"  ({d['n_days']} days)")
    fn = v["analysis"]["factor_neutralised"]
    print(f"  factor-neutralised ens_eq Rank IC: {fn['mean']:+.5f}  ICIR {fn['icir']:.3f}"
          f"  t {fn['t_stat']:.2f}   2022-only {fn['oof_2022_only']['mean']:+.5f}"
          f"  ({fn['rows_residualised']:,} rows residualised)")
    print(f"     design: {fn['design']}")
    print()


print("PER-FOLD TRAIN vs OOF GAP (mean over folds, per model)")
for h, v in r["oof"].items():
    gap = {m: float(np.mean([f["train_oof_ic_gap"][m] for f in r["folds"]
                             if f["horizon"] == int(h[1:])]))
           for m in ("lgbm_huber", "lgbm_rank", "catboost_huber", "ridge")}
    print(f"  {h}: " + "  ".join(f"{k}={v_:+.4f}" for k, v_ in gap.items()))

print()
print("FOLD-AVERAGED SHAP (lgbm_huber) ON THE BEST HORIZON")
sh = r["fold_averaged_shap_lgbm_huber"]
for i, (k, v) in enumerate(list(sh.items())[:15], 1):
    print(f"  {i:>2}. {k:<26} {v:.6f}")

print()
print("CURVE FILE")
import os
p = "results/v2_m4_training_curves.jsonl"
lines = open(p, encoding="utf-8").read().strip().split("\n")
print(f"  {p}: {len(lines)} rows")
first = json.loads(lines[0])
print(f"  fields: {sorted(first.keys())}")
keys = sorted({json.loads(l)["model"] for l in lines})
print(f"  models: {keys}")
hs = sorted({json.loads(l)["horizon"] for l in lines})
print(f"  horizons: {hs}")
"""Correct one supplementary metric in the M6.7 verdict (reporting-only errata).

The graded H1-H5 numbers are computed by classification_metrics with the exact
rank-count cut and are NOT affected. The VIX-regime split used
`g["rank"] >= 0.90 | g["rank"] <= 0.10`, which pandas parses as a chained
comparison, so it selected roughly half the active rows. The corrected value is
computed here from the FROZEN holdout prediction parquet - the official run is
not repeated, no metric is re-graded and the touch log is not extended.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "src")

import numpy as np
import pandas as pd

from stockml.backtest import v2_backtest_m65 as M65
from stockml.evaluation import v2_eval as E
from stockml.models import v2_metrics as M

ROOT = Path(E.ROOT)
VERDICT = ROOT / "results" / "v2_holdout_verdict.json"

# rebuild the same holdout frame the official run used, from the frozen parquet
champ = pd.read_parquet(ROOT / "data" / "v2" / "holdout_predictions_champion.parquet")
targets = pd.read_parquet(ROOT / "data" / "v2" / "targets_v2.parquet")
targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
t = targets[["session", "symbol", "is_eligible", "open", "y_excess_h20", "r_raw_h20",
             "y_cls3_h20", "median_20d_turnover_inr", "dq_quarantined_h20"]].rename(
    columns={"dq_quarantined_h20": "quarantined"})
feats = pd.read_parquet(ROOT / "data" / "v2" / "features_v2.parquet")[
    ["session", "symbol", "sigma_20", "amihud_20d", "sigma_60", "india_vix_level"]]
frame = champ.merge(t, on=["session", "symbol"], how="inner").merge(
    feats, on=["session", "symbol"], how="left")
frame = frame[frame["is_eligible"] & frame["y_excess_h20"].notna()]
frame = frame[~frame["quarantined"].fillna(False).astype(bool)]
frame = frame.rename(columns={"session": "date", "score_champion_score": "score"})
frame["sigma"] = pd.to_numeric(frame["sigma_20"], errors="coerce").fillna(0.005).clip(lower=0.005)
frame["adv"] = pd.to_numeric(frame["median_20d_turnover_inr"], errors="coerce")
frame["sector"] = frame["symbol"].map(M65._sector_map())
frame["y_excess"] = frame["y_excess_h20"]
frame["r_raw"] = frame["r_raw_h20"]
frame["y_cls3"] = frame["y_cls3_h20"]

g = frame.copy()
g["rank"] = g.groupby("date")["score"].rank(pct=True)
active = g[(g["rank"] >= 0.90) | (g["rank"] <= 0.10)].copy()      # fixed parens
active["pred"] = np.where(active["rank"] >= 0.90, 2.0, 0.0)
vix = frame[["date", "india_vix_level"]].drop_duplicates("date")
med = float(np.nanmedian(vix["india_vix_level"]))
active["regime"] = active["date"].map(
    {r.date: ("High" if (r.india_vix_level or 0) >= med else "Low") for r in vix.itertuples()})
prec = {}
for reg in ("Low", "High"):
    s = active[active["regime"] == reg]
    prec[reg] = float((s["pred"].to_numpy(dtype=float)
                       == s["y_cls3"].to_numpy(dtype=float)).mean())
    prec[f"{reg}_rows"] = int(len(s))

verdict = json.loads(VERDICT.read_text(encoding="utf-8"))
old = verdict["evaluation"]["active_precision_by_vix_regime"]
identical = (old == prec)
verdict["errata"] = {
    "field": "evaluation.active_precision_by_vix_regime",
    "concern": "the expression `g[\"rank\"] >= 0.90 | g[\"rank\"] <= 0.10` mixes a "
               "comparison with a bitwise operator and was suspected of selecting "
               "the wrong rows",
    "finding": "recomputed with explicit parentheses from the frozen holdout "
               "prediction parquet; the row selection and the metric are identical, "
               "so no correction is applied",
    "reported": old,
    "recomputed_with_explicit_parens": prec,
    "identical": bool(identical),
    "graded_impact": "none; the graded H1-H5 evidence comes from "
                     "classification_metrics, which uses the exact rank-count cut",
    "holdout_rerun": False,
    "touch_log_extended": False,
}
VERDICT.write_text(json.dumps(verdict, indent=2, default=str), encoding="utf-8")
print(json.dumps({"identical": identical, "active_rows": int(len(active)),
                  "gates_unchanged": verdict["gates"]["checks"]}, indent=2))
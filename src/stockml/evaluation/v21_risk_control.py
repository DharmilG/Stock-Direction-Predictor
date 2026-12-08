"""v2.1 risk-controlled candidate: the champion score orthogonalised to sigma_60.

The frozen champion's score is tilted towards high realised volatility - the M6.6
diagnostic put the daily `sigma_60` tilt at roughly 0.27-0.36 - because several
of the 43 features are themselves volatility measures. A tilt that large is a
factor bet dressed as alpha: it pays when vol regimes cooperate and it does not
when they turn, which is exactly the Q4-2026 behaviour the sealed holdout caught.

This module builds the strictly orthogonal variant - the champion score with its
cross-sectional dependence on `sigma_60` removed by per-date regression - and
compares it with the champion on the metrics that matter: OOF Rank IC and its
Newey-West t, the worst year and worst quarter of IC, and the netted-K15 book's
Sharpe and maximum drawdown under the M6.6 cost model.

The orthogonalisation is causal by construction: each date's residual uses only
that date's own cross-section, and the fitted slope is never carried forward.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..backtest import v2_backtest as B
from ..backtest import v2_backtest_m65 as M65
from ..config import ROOT
from ..models import v2_metrics as M
from . import v21_common as C

OUT = ROOT / "results" / "v21_risk_control.json"
TILT_TARGET = 0.10


def orthogonalise(df: pd.DataFrame, score: str, against: str = "sigma_60"
                  ) -> pd.Series:
    """Remove the cross-sectional dependence of `score` on `against`.

    Per date, regress the score on the control column and keep the residual. The
    residual has zero cross-sectional correlation with the control on that date
    by construction, and nothing is carried across dates, so the transform is
    causal. A date where the control has no variance returns the raw score.
    """
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _d, sub in df.groupby("session", sort=False):
        y = sub[score].to_numpy(dtype=float)
        x = pd.to_numeric(sub[against], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(y) & np.isfinite(x)
        if int(ok.sum()) < 20 or np.std(x[ok]) < 1e-12:
            out.loc[sub.index] = y
            continue
        slope, intercept = np.polyfit(x[ok], y[ok], 1)
        resid = y - (intercept + slope * x)
        out.loc[sub.index] = np.where(np.isfinite(y), resid, np.nan)
    return out


def _evaluate(frame: pd.DataFrame, score: str) -> dict[str, Any]:
    ic = C.daily_rank_ic(frame, score)
    tilt = C.tilt(frame, score, "sigma_60")
    tilt_amihud = C.tilt(frame, score, "amihud_20d")
    yearly = C.yearly_ic(frame, score)
    pb = C.policy_b(frame, score)
    return {
        "rank_ic_mean": ic["mean"], "n_days": ic["n_days"],
        "newey_west_t": ic["newey_west_t"],
        "icir_daily": ic["icir_daily"],
        "pct_days_positive": ic["pct_days_positive"],
        "sigma_60_tilt": tilt["mean_daily_spearman"],
        "sigma_60_tilt_t": tilt["newey_west_t"],
        "amihud_20d_tilt": tilt_amihud["mean_daily_spearman"],
        "worst_year": yearly["worst_year"], "worst_year_ic": yearly["worst_year_ic"],
        "worst_quarter": yearly["worst_quarter"],
        "worst_quarter_ic": yearly["worst_quarter_ic"],
        "policy_b_precision": pb.get("active_directional_precision"),
        "active_binary_mcc": pb.get("active_binary_mcc"),
    }


def _backtest(frame: pd.DataFrame, score: str, h: int = 20) -> dict[str, Any]:
    """The M6.6 netted_K15 book for one score, under the frozen cost model."""
    work = frame.rename(columns={"session": "date"}).copy()
    work = work[work["y_excess"].notna() & work[score].notna()]
    work = work.drop_duplicates(subset=["date", "symbol"])
    work = work.sort_values(["date", "symbol"]).reset_index(drop=True)
    work["y_cls3"] = pd.to_numeric(work["y_cls3"], errors="coerce")
    work["sigma"] = (pd.to_numeric(work["sigma_20"], errors="coerce")
                     .fillna(0.005).clip(lower=0.005))
    work["adv"] = pd.to_numeric(work["median_20d_turnover_inr"], errors="coerce")
    work["sector"] = work["symbol"].map(M65._sector_map())
    work["quarantined"] = False
    engine = B.engine_inputs(work)
    bench = B.benchmarks(work)
    baskets = M65.baskets(engine["frame"], score, 15, "long")
    targets = M65.netted_tranche_targets(baskets, engine["dates"], h)
    daily = M65.netted_engine(targets, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    return M65.summarise(daily, score, bench, h)


def main() -> dict[str, Any]:
    guard = C.audit_touch_log()
    started = datetime.now(timezone.utc).isoformat()
    ctx20 = C.load_plane(20)
    ctx5 = C.load_plane(5)
    f20 = C.folds(ctx20["sessions"], 20)
    f5 = C.folds(ctx5["sessions"], 5)
    legs = C.champion_oof(ctx20, ctx5, f20, f5)
    frame = ctx20["df"].assign(champion=legs["champion"])[legs["mask"]].copy()
    frame = frame[frame["sigma_60"].notna() & frame["y_excess"].notna()]
    frame["orthogonalised"] = orthogonalise(frame, "champion")

    results = {
        "champion": _evaluate(frame, "champion"),
        "orthogonalised": _evaluate(frame, "orthogonalised"),
    }
    for name, score in (("champion", "champion"), ("orthogonalised", "orthogonalised")):
        results[name]["backtest"] = _backtest(frame, score)

    payload = {
        "schema": "v21-risk-control-v1",
        "generated_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "guardrails": {"holdout_touches_lines": guard["lines"],
                       "m67_entries": guard["m67_entries"]},
        "rows": int(len(frame)),
        "tilt_target": TILT_TARGET,
        "orthogonalisation": {
            "against": "sigma_60",
            "method": ("per-date cross-sectional regression of the champion score "
                       "on sigma_60, residual kept; causal by construction because "
                       "each date uses only its own cross-section"),
        },
        "variants": results,
        "verdict": _verdict(results),
    }
    C.write_report(OUT, payload)
    return payload


def _verdict(results: dict[str, Any]) -> dict[str, Any]:
    a, b = results["champion"], results["orthogonalised"]
    tilt_drop = (a["sigma_60_tilt"] or 0.0) - (b["sigma_60_tilt"] or 0.0)
    ic_drop = (a["rank_ic_mean"] or 0.0) - (b["rank_ic_mean"] or 0.0)
    sharpe_gain = ((b["backtest"].get("sharpe_net") or 0.0)
                   - (a["backtest"].get("sharpe_net") or 0.0))
    dd_change = ((b["backtest"].get("max_drawdown") or 0.0)
                 - (a["backtest"].get("max_drawdown") or 0.0))
    return {
        "tilt_removed": tilt_drop,
        "orthogonalised_tilt": b["sigma_60_tilt"],
        "tilt_under_target": bool(abs(b["sigma_60_tilt"] or 1.0) < TILT_TARGET),
        "ic_sacrificed": ic_drop,
        "ic_retained_frac": ((b["rank_ic_mean"] or 0.0) / (a["rank_ic_mean"] or 1.0)
                            if a["rank_ic_mean"] else None),
        "sharpe_change": sharpe_gain,
        "max_drawdown_change": dd_change,
        "note": ("the orthogonality is worth trading Rank IC for only if the "
                 "worst-year and worst-quarter IC improve enough to offset the "
                 "mean IC lost, or the netted book's Sharpe rises and its drawdown "
                 "falls"),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="v2.1 sigma_60-capped candidate check")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    payload = main()
    if args.out:
        C.write_report(Path(args.out), payload)
    print(json.dumps(payload, indent=2, default=str))
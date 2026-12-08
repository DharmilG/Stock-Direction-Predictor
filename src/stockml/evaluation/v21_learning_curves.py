"""v2.1 diagnostic learning curves: is the champion data-starved or feature-starved?

Two orthogonal probes over the frozen 16-fold purged walk-forward, both OOF and
strictly pre-holdout:

  * **History window** - cap the training lookback at 1.5 / 2.5 / 4.0 years and
    against the full expanding history. If IC keeps rising with history the model
    is data-starved and the fix is more data; if it plateaus early the model is
    feature-starved and the fix is better features.
  * **Universe breadth** - restrict the universe to the 50 / 100 most liquid
    names and the full 200, then score each on the full restricted cross-section
    *and* on the common top-50, so breadth is compared like with like.

The champion's own specification is used for the models: the h=20 ridge and the
h=5 [lgbm_huber, catboost_huber, ridge] trio on the 43 frozen features, with the
M4 purge, embargo and two-year decay. Nothing is searched here.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..models import v2_metrics as M
from . import v21_common as C

OUT = ROOT / "results" / "v21_learning_curves.json"

# lookback caps in years; `None` is the full expanding history
HISTORY_WINDOWS = [1.5, 2.5, 4.0, None]
# universe sizes, ranked by pre-holdout median Bhavcopy turnover
BREADTH = [50, 100, 200]
# trading sessions per year, for turning a lookback in years into a session count
SESSIONS_PER_YEAR = 252


# --------------------------------------------------------------------------- #
# probes
# --------------------------------------------------------------------------- #
def _cap_sessions(cap_years: float | None) -> tuple[int | None, str]:
    """The training-window length a lookback cap asks for, in sessions.

    The cap is measured back from *each fold's own* training end, so a fold with
    less history than the cap is simply unconstrained by it and every fold still
    scores its own OOF block. What the cap must never do is change which rows are
    scored: trimming the plane instead - or flooring every fold to one global
    start index - would shrink the evaluation span back to the tail, and a
    "1.5 years" probe that quietly reports an IC from the last 333 sessions says
    nothing about lookback length at all.
    """
    if cap_years is None:
        return None, "expanding_all"
    return int(round(cap_years * SESSIONS_PER_YEAR)), f"{cap_years:g}yr"


def history_curve() -> list[dict[str, Any]]:
    """OOF Rank IC and Policy-B precision at each training-history cap.

    Every row uses the same 16 frozen folds and therefore the same 963-session
    evaluation span; only the length of each fold's training window moves.
    """
    ctx20 = C.load_plane(20)
    ctx5 = C.load_plane(5)
    f20 = C.folds(ctx20["sessions"], 20)
    f5 = C.folds(ctx5["sessions"], 5)
    rows = []
    for cap in HISTORY_WINDOWS:
        cap_sessions, label = _cap_sessions(cap)
        legs = C.champion_oof(ctx20, ctx5, f20, f5, cap_sessions)
        scored = ctx20["df"].assign(score=legs["champion"])[legs["mask"]]
        row = _evaluate(scored)
        ridge = C.oof_model(ctx20, "ridge", f20, cap_sessions)
        spans = [max(0, f["inner_train"][1] - max(f["inner_train"][0],
                                                  f["inner_train"][1] - (cap_sessions
                                                                         or 10 ** 9)))
                 for f in f20]
        row.update({
            "label": label,
            "cap_years": cap,
            "folds": len(f20),
            "oof_rows": int(len(scored)),
            "oof_sessions": int(scored["session"].nunique()),
            "train_sessions_min": int(min(spans)),
            "train_sessions_max": int(max(spans)),
            "ridge_rows_scored": int(np.isfinite(ridge).sum()),
            "last_oof_session": str(scored["session"].max().date()),
        })
        rows.append(row)
    return rows


def _evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    ic = C.daily_rank_ic(frame, "score")
    pb = C.policy_b(frame, "score")
    return {
        "rank_ic_mean": ic["mean"], "n_days": ic["n_days"],
        "newey_west_t": ic["newey_west_t"],
        "policy_b_precision": pb.get("active_directional_precision"),
        "active_binary_mcc": pb.get("active_binary_mcc"),
        "trade_coverage_pct": pb.get("trade_coverage_pct"),
    }


def breadth_curve() -> list[dict[str, Any]]:
    """OOF Rank IC at each universe breadth, scored on full and top-50 sets."""
    ctx20_full = C.load_plane(20)
    universe = C.liquid_symbols(ctx20_full, 200)
    top50 = set(universe[:50])
    rows = []
    for n in BREADTH:
        symbols = universe[:n]
        ctx20 = C.load_plane(20, symbols=symbols)
        ctx5 = C.load_plane(5, symbols=symbols)
        f20 = C.folds(ctx20["sessions"], 20)
        f5 = C.folds(ctx5["sessions"], 5)
        legs = C.champion_oof(ctx20, ctx5, f20, f5)
        scored = ctx20["df"].assign(score=legs["champion"])[legs["mask"]]
        row = _evaluate(scored)
        sub = scored[scored["symbol"].isin(top50)]
        top = _evaluate(sub) if len(sub) else {}
        row.update({
            "label": f"top_{n}" if n < 200 else "full_200",
            "eligible": int(len(scored)),
            "rank_ic_full": row.pop("rank_ic_mean"),
            "rank_ic_top50": top.get("rank_ic_mean"),
            "top50_rows": int(len(sub)),
            "top50_precision": top.get("policy_b_precision"),
            "top50_active_mcc": top.get("active_binary_mcc"),
            "policy_b_precision": row.get("policy_b_precision"),
            "active_binary_mcc": row.get("active_binary_mcc"),
            "n_days": row.get("n_days"),
            "newey_west_t_full": row.get("newey_west_t"),
        })
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _ok(value: Any) -> bool:
    return isinstance(value, float) and np.isfinite(value)


def _verdict(hist: list[dict[str, Any]], breadth: list[dict[str, Any]]) -> dict[str, Any]:
    """Data-starved or feature-starved, from the shape of the two curves."""
    finite = [r for r in hist if _ok(r["rank_ic_mean"])]
    history_gain = None
    if len(finite) >= 2:
        history_gain = finite[-1]["rank_ic_mean"] - finite[0]["rank_ic_mean"]
    breadth_finite = [r for r in breadth if _ok(r["rank_ic_full"])]
    breadth_gain = None
    if len(breadth_finite) >= 2:
        breadth_gain = breadth_finite[-1]["rank_ic_full"] - breadth_finite[0]["rank_ic_full"]
    return {
        "history_ic_gain_full_over_shortest": history_gain,
        "breadth_ic_gain_full_over_top50": breadth_gain,
        "data_starved": bool(history_gain is not None and history_gain > 0.004),
        "breadth_limited": bool(breadth_gain is not None and breadth_gain > 0.004),
        "note": ("a history gain above 0.004 means more history still pays and the "
                 "model is data-starved; a breadth gain above 0.004 means a wider "
                 "universe still pays. Below both, the binding constraint is the "
                 "feature set, not the data"),
    }


def main() -> dict[str, Any]:
    guard = C.audit_touch_log()
    started = datetime.now(timezone.utc).isoformat()
    hist = history_curve()
    breadth = breadth_curve()
    payload = {
        "schema": "v21-learning-curves-v1",
        "generated_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "plane": {"as_of": str(C.AS_OF.date()),
                  "features": len(C.selected_features()),
                  "splitter": "M4 16-fold purged expanding walk-forward"},
        "guardrails": {"holdout_touches_lines": guard["lines"],
                       "m67_entries": guard["m67_entries"],
                       "sealed": guard["sealed"]},
        "history": hist,
        "breadth": breadth,
        "verdict": _verdict(hist, breadth),
    }
    C.write_report(OUT, payload)
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="v2.1 diagnostic learning curves")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    payload = main()
    if args.out:
        C.write_report(Path(args.out), payload)
    print(json.dumps({"history": payload["history"], "breadth": payload["breadth"],
                      "verdict": payload["verdict"]}, indent=2, default=str))
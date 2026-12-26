"""M7 daily shadow runner.

    python -m stockml.live.daily_runner            # today's latest staged session
    python -m stockml.live.daily_runner --force-stage
    python -m stockml.live.daily_runner --as-of 2026-12-04

The order is deliberate: stage, gate, score, append, reconcile, health. Scoring
happens last in the chain of frozen definitions and first in the chain of
forward-looking ones, so nothing downstream can influence the score.

Nothing here retrains or re-tunes. The artifact is the newest bundle under
artifacts/v2_live that is within the 63-session refresh window; outside that
window the runner retrains the frozen champion exactly once on resolved data and
says so. A day inside the window reuses the existing bundle.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import ROOT
from ..data import v2_ingest as ING
from ..data import trading_calendar as CAL
from ..utils.io import atomic_write_json
from . import data_feed as F
from . import health as H
from . import score_live as S
from . import shadow_ledger as L
from .train_live_artifact import (RETRAIN_INTERVAL_SESSIONS, features_list,
                                  load_latest_models, latest_bundle, train)

PRED_PARQUET = ROOT / "results" / "live_latest_predictions.parquet"
PRED_JSON = ROOT / "results" / "live_latest_predictions.json"
REFRESH_STATE = ROOT / "results" / "live_refresh_state.json"


def universe_symbols() -> list[str]:
    import yaml

    cfg = yaml.safe_load((ROOT / "config" / "universe_v2.yaml").read_text(encoding="utf-8"))
    return [r["symbol"] for r in cfg["symbols"]]


def calendar() -> pd.DatetimeIndex:
    """The session index the live engine works on.

    The canonical calendar is a frozen research artefact and ends before today,
    so it is extended with the sessions the live staging actually holds. A
    session is only added when NSE data exists for it, which is what makes it a
    trading session; nothing is invented.
    """
    cal = pd.read_parquet(ROOT / "data" / "reference" / "trading_calendar.parquet")
    index = pd.DatetimeIndex(pd.to_datetime(cal.iloc[:, 0])).tz_localize(None)
    live = F.LIVE_DIR / "ohlcv.parquet"
    if live.exists():
        staged = pd.read_parquet(live, columns=["session"])
        staged = pd.DatetimeIndex(pd.to_datetime(staged["session"]).unique())
        index = index.append(staged[~staged.isin(index)]).unique().sort_values()
    return index


def _artifact_is_fresh(manifest: dict[str, Any], sessions: pd.DatetimeIndex) -> tuple[bool, str]:
    trained = pd.Timestamp(manifest["trained_through"])
    pos = sessions.get_indexer([trained])[0]
    last = len(sessions) - 1
    age = last - pos
    return age < RETRAIN_INTERVAL_SESSIONS, f"artifact is {age} sessions old"


def load_or_train(sessions: pd.DatetimeIndex, force: bool = False) -> dict[str, Any]:
    """Reuse the newest bundle, or train once when the cadence says so."""
    bundle = latest_bundle()
    if bundle is not None and not force:
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        fresh, why = _artifact_is_fresh(manifest, sessions)
        if fresh:
            return {"manifest": manifest, "trained_now": False, "reason": why}
    manifest = train()
    return {"manifest": manifest, "trained_now": True,
            "reason": "quarterly cadence reached or no artifact present"}


def run(force_stage: bool = False, as_of: str | None = None,
        skip_ledger: bool = False, challenger_b: bool = True,
        with_kev_context: bool = True) -> dict[str, Any]:
    staged = F.stage_live_data(fetch=force_stage)
    sessions = calendar()
    decision = pd.Timestamp(as_of) if as_of else pd.Timestamp(staged["latest_session"])
    # the window a RISE/FALL call is graded over: entry is T+1 and the h=5
    # horizon closes five sessions after the entry
    next_window = L.forward_window(decision, sessions, L.ENTRY_LAG,
                                   L.ENTRY_LAG + L.HORIZON_5D)

    # The decision date is only scorable if the Bhavcopy for it has posted. The
    # champion's liquidity features come from rupee turnover and delivery
    # percentage, and a missing day is indistinguishable from a zero one, so the
    # run stops here with an explicit status rather than scoring a stale book.
    bhav_latest = F.latest_bhavcopy_session()
    if as_of is None and (bhav_latest is None
                          or pd.Timestamp(bhav_latest) < decision):
        gate = H.evaluate(decision, pd.DataFrame(), features_list(),
                          universe_symbols(), {})
        out = {
            "schema": "m7-daily-run-v1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": "SHADOW / PAPER RESEARCH MODE",
            "staging": staged,
            "decision_date": str(decision.date()),
            "status": gate["status"],
            "message": gate["message"],
            "latest_bhavcopy_session": bhav_latest,
            "latest_ohlcv_session": staged.get("latest_session"),
            "next_5_sessions_window": next_window,
            "scored": False,
            "health": {"status": gate["status"], "warnings": gate.get("warnings", []),
                       "blocking": gate.get("blocking", False)},
            "touch_log_untouched": True,
        }
        atomic_write_json(ROOT / "results" / "live_last_run.json", out)
        return out

    art = load_or_train(sessions)
    scored = S.latest_predictions(decision)
    payload = scored["payload"]

    # ---- predictions artefact -------------------------------------------- #
    atomic_write_json(PRED_JSON, {
        "schema": "m7-live-predictions-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "decision_date": scored["decision_date"],
        "champion": scored["champion"],
        "champion_sha256": scored["champion_sha256"],
        "trained_through": scored["trained_through"],
        "mode": "SHADOW / PAPER RESEARCH MODE",
        "eligible_symbols": scored["eligible"],
        "signal_counts": {k: int(v) for k, v in
                          payload["signal"].value_counts().items()},
        "summary_counts": scored["summary_counts"],
        "next_5_sessions_window": next_window,
        "portfolio": {
            "members": scored["portfolio"]["members"],
            "weights": scored["portfolio"]["weights"],
            "sector_totals": scored["portfolio"]["sector_totals"],
            "caps": scored["portfolio"]["caps"],
            "uncapped_max_sector_weight":
                scored["portfolio"]["uncapped_max_sector_weight"],
        },
        "predictions": json.loads(payload.to_json(orient="records")),
    })
    from ..utils.io import atomic_write_parquet
    atomic_write_parquet(payload, PRED_PARQUET)

    # ---- shadow ledger --------------------------------------------------- #
    ledger = ({"skipped": True} if skip_ledger else
              L.append_day(payload, decision, sessions))
    open_prices = pd.read_parquet(F.LIVE_DIR / "ohlcv.parquet")[
        ["session", "symbol", "open"]]
    open_prices["session"] = pd.to_datetime(open_prices["session"]).dt.normalize()
    resolved = ({"skipped": True} if skip_ledger else
                L.resolve(open_prices, decision))
    shadow = ({"skipped": True} if skip_ledger else L.write_metrics(decision))

    # ---- health ---------------------------------------------------------- #
    live = H.write(decision, payload, features_list(), universe_symbols(), shadow,
                   feature_frame=scored["feature_frame"],
                   basket_feasibility=scored["portfolio"].get("basket_feasibility"))

    out = {
        "schema": "m7-daily-run-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "SHADOW / PAPER RESEARCH MODE",
        "staging": staged,
        "artifact": {"trained_now": art["trained_now"], "reason": art["reason"],
                     "trained_through": art["manifest"]["trained_through"],
                     "features": art["manifest"]["feature_count"],
                     "champion": art["manifest"]["champion"]},
        "decision_date": scored["decision_date"],
        "next_5_sessions_window": next_window,
        "eligible_symbols": scored["eligible"],
        "top15": [{"rank": int(r["rank"]), "symbol": r["symbol"], "sector": r["sector"],
                   "champion_score": float(r["champion_score"]),
                   "target_weight": float(r["target_portfolio_weight"]),
                   "top_driver": (r["drivers"][0] if r["drivers"] else None)}
                  for _, r in payload.head(15).iterrows()],
        "top10_risers": [_summary_row(r) for _, r in
                         payload.sort_values("rank_5d").head(10).iterrows()],
        "top10_fallers": [_summary_row(r) for _, r in
                          payload.sort_values("rank_5d", ascending=False).head(10).iterrows()],
        "high_conviction_aligned": [
            _summary_row(r) for _, r in
            payload[payload["alignment"].isin(["ALIGNED_UP", "ALIGNED_DOWN"])]
            .sort_values("rank_5d").iterrows()],
        "summary_counts": scored["summary_counts"],
        "signal_counts": {k: int(v) for k, v in payload["signal"].value_counts().items()},
        "portfolio": scored["portfolio"],
        "ledger": ledger,
        "reconciliation": resolved,
        "shadow_metrics_status": (shadow if isinstance(shadow, dict) else {}).get("status"),
        "health": {"status": live["status"], "warnings": live.get("warnings", []),
                   "blocking": live.get("blocking", False),
                   "book_vol": (live.get("portfolio_tilt") or {}).get("annualised_vol_pct")},
        "touch_log_untouched": True,
    }
    # Variant B primary engine (M8 promotion; opt out with --no-challenger-b).
    # The Variant A pass above has already written its artefacts unchanged;
    # Variant B writes only its own files, reconciles its own ledger at both
    # horizons, and attaches read-only justification context. A Variant B
    # failure is recorded rather than allowed to fail the completed A pass.
    if challenger_b and not skip_ledger:
        try:
            from . import challenger_v22b as CH

            out["challenger_b"] = CH.run_challenger(
                pd.Timestamp(decision), sessions,
                with_kev_context=with_kev_context)
            out["primary_engine"] = "variant_b"
        except Exception as exc:                       # noqa: BLE001
            out["challenger_b"] = {"error": str(exc)[:300]}
    atomic_write_json(ROOT / "results" / "live_last_run.json", out)
    return out


def _summary_row(r: pd.Series) -> dict[str, Any]:
    """One row of the 5-day outlook summary, drivers included."""
    top = (r["h5_top_drivers"] or [None])[0]
    return {"rank_5d": int(r["rank_5d"]), "symbol": r["symbol"], "sector": r["sector"],
            "last_close": None if pd.isna(r["close"]) else float(r["close"]),
            "score_5d": float(r["score_5d"]),
            "alignment": r["alignment"], "signal_5d": r["signal_5d"],
            "top_driver": top}


def main() -> None:
    ap = argparse.ArgumentParser(description="M7 live shadow daily runner")
    ap.add_argument("--as-of", default=None, help="decision date (default: latest staged)")
    ap.add_argument("--force-stage", action="store_true",
                    help="attempt a live incremental fetch before running")
    ap.add_argument("--skip-ledger", action="store_true",
                    help="score and health only; do not touch the ledger")
    ap.add_argument("--challenger-b", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="run Variant B (M8 primary engine) into its own "
                         "separate files (default on; use --no-challenger-b "
                         "for a Variant A only run)")
    ap.add_argument("--with-kev-context", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="attach read-only Kev-4B catalyst pills for the "
                         "highlighted names (default on, graceful offline "
                         "fallback; use --no-with-kev-context to skip)")
    args = ap.parse_args()
    out = run(force_stage=args.force_stage, as_of=args.as_of,
              skip_ledger=args.skip_ledger, challenger_b=args.challenger_b,
              with_kev_context=args.with_kev_context)
    print(json.dumps({
        "decision_date": out["decision_date"],
        "next_5_sessions_window": out["next_5_sessions_window"],
        "mode": out["mode"],
        "status": out.get("status"),
        "message": out.get("message"),
        "latest_bhavcopy_session": out.get("latest_bhavcopy_session"),
        "eligible": out.get("eligible_symbols"),
        "summary_counts": out.get("summary_counts"),
        "top10_risers": out.get("top10_risers"),
        "top10_fallers": out.get("top10_fallers"),
        "high_conviction_aligned": out.get("high_conviction_aligned"),
        "health": out["health"],
        "ledger": out.get("ledger"),
        "reconciliation": out.get("reconciliation"),
        "shadow_metrics_status": out.get("shadow_metrics_status"),
        "challenger_b": out.get("challenger_b"),
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
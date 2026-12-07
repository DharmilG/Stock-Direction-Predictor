"""Read-only `/dashboard/v2/live/*` routes for the M7 shadow engine.

This router is a view. Nothing on it trains, scores, retrains or appends: every
endpoint reads the artefacts the daily runner wrote, so the page can show the
same numbers the operator saw when they ran. Each response carries the mode
badge (`SHADOW / PAPER RESEARCH MODE`) and a `metric_contract` entry, because a
number without the computation behind it is not a number a page may present.

The v1 and v2 research routers are untouched and keep their own prefixes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException

from ..config import ROOT
from .dashboard_support import file_meta, frame_file, json_file, json_safe, now_ist, to_iso

router = APIRouter(prefix="/dashboard/v2/live", tags=["dashboard-v2-live"])

MODE = "SHADOW / PAPER RESEARCH MODE"
LATEST_PARQUET = ROOT / "results" / "live_latest_predictions.parquet"
LATEST_JSON = ROOT / "results" / "live_latest_predictions.json"
LEDGER_PARQUET = ROOT / "results" / "live_shadow_ledger.parquet"
SHADOW_METRICS = ROOT / "results" / "live_shadow_metrics.json"
HEALTH = ROOT / "results" / "live_health.json"
HOLDOUT = ROOT / "results" / "v2_holdout_verdict.json"
OOF_REPORT = ROOT / "results" / "v2_eval_report.json"

METRIC_CONTRACT: dict[str, dict[str, str]] = {
    "champion_score": {
        "denominator": "0.70*z(ridge h20) + 0.30*z(ens h5), then a 5-day EMA",
        "decision": "Which names the frozen champion ranks highest today.",
    },
    "rank": {
        "denominator": "1..N over the eligible cross-section",
        "decision": "The cross-sectional standing of one name, not its return.",
    },
    "signal": {
        "denominator": "UP = top decile, DOWN = bottom decile, FLAT = middle 80%",
        "decision": "The coarse directional label a reader can act on.",
    },
    "target_portfolio_weight": {
        "denominator": "inverse-vol, 10% single-stock cap, 25% single-sector cap",
        "decision": "The paper book's intended exposure, not a trade.",
    },
    "rolling_20d_rank_ic": {
        "denominator": "mean daily Rank IC / resolved shadow rows only",
        "decision": "Whether the live ranking is working on resolved forward data.",
    },
    "q5_minus_q1_bps": {
        "denominator": "top decile - bottom decile realised excess return / 20 sessions",
        "decision": "Whether the spread the OOF promised is showing up live.",
    },
}


def _envelope(data: Any, artifacts: list[str], *, as_of: Any = None,
              warnings: list[str] | None = None) -> dict[str, Any]:
    return {
        "data": json_safe(data),
        "as_of": to_iso(as_of),
        "generated_at": now_ist().isoformat(),
        "mode": MODE,
        "source": {"kind": "live-shadow", "artifacts": artifacts,
                   "metric_contract": METRIC_CONTRACT},
        "warnings": warnings or [],
    }


def _artifacts(*paths: Path) -> list[str]:
    return [str(p.relative_to(ROOT)) if p.is_absolute() else str(p) for p in paths]


@router.get("/latest")
def live_latest(limit: int = 200) -> dict[str, Any]:
    """Today's scored cross-section: rank, signal, weight, top drivers."""
    payload = json_file(LATEST_JSON)
    if not payload:
        return _envelope(None, _artifacts(LATEST_JSON),
                         warnings=["no live predictions yet: run "
                                   "`python -m stockml.live.daily_runner`"])
    warnings: list[str] = []
    if payload.get("generated_at"):
        meta = file_meta(LATEST_JSON)
        if not meta.get("available"):
            warnings.append("the predictions file has disappeared since it was written")
    rows = payload.get("predictions") or []
    if limit and len(rows) > limit:
        rows = rows[:limit]
    cap = (payload.get("portfolio") or {}).get("caps") or {}
    if cap and cap.get("max_sector_weight_realised", 0) > cap.get("max_sector_weight", 1.0):
        warnings.append("the realised sector weight exceeds the configured cap")
    data = {
        "decision_date": payload.get("decision_date"),
        "generated_at": payload.get("generated_at"),
        "champion": payload.get("champion"),
        "champion_sha256": payload.get("champion_sha256"),
        "trained_through": payload.get("trained_through"),
        "eligible_symbols": payload.get("eligible_symbols"),
        "signal_counts": payload.get("signal_counts"),
        "portfolio_caps": cap,
        "predictions": rows,
        "rows_returned": len(rows),
    }
    return _envelope(data, _artifacts(LATEST_JSON), as_of=payload.get("generated_at"),
                     warnings=warnings)


@router.get("/portfolio")
def live_portfolio() -> dict[str, Any]:
    """The target book: weights, sector totals, and the caps that shaped them."""
    payload = json_file(LATEST_JSON)
    if not payload:
        return _envelope(None, _artifacts(LATEST_JSON),
                         warnings=["no live predictions yet"])
    book = payload.get("portfolio") or {}
    frame = frame_file(LATEST_PARQUET)
    members = []
    if frame is not None and len(frame):
        held = frame[pd.to_numeric(frame.get("target_portfolio_weight"),
                                   errors="coerce").fillna(0) > 0]
        members = json_safe(held[["rank", "symbol", "sector", "champion_score",
                                 "target_portfolio_weight", "drivers"]]
                            .to_dict(orient="records"))
    data = {
        "decision_date": payload.get("decision_date"),
        "members": book.get("members"),
        "weights": book.get("weights"),
        "sector_totals": book.get("sector_totals"),
        "caps": book.get("caps"),
        "uncapped_inverse_vol_max_sector_weight": book.get("uncapped_max_sector_weight"),
        "member_detail": members,
        "sizing_note": ("weights start from the frozen inverse-vol book and are then "
                        "capped by stockml.live.portfolio_live, because the frozen "
                        "sizer's sector cap is not applied"),
    }
    return _envelope(data, _artifacts(LATEST_JSON, LATEST_PARQUET))


@router.get("/shadow-performance")
def live_shadow_performance() -> dict[str, Any]:
    """The forward shadow ledger: resolved IC, spread, and the paper curve."""
    metrics = json_file(SHADOW_METRICS)
    if not metrics:
        return _envelope(None, _artifacts(SHADOW_METRICS),
                         warnings=["no shadow metrics yet: the first 20-session "
                                   "horizon has not elapsed"])
    data = {
        "status": metrics.get("status"),
        "ledger_rows": metrics.get("ledger_rows"),
        "resolved_rows": metrics.get("resolved_rows"),
        "pending_rows": metrics.get("pending_rows"),
        "distinct_decision_dates": metrics.get("distinct_decision_dates"),
        "realised": metrics.get("realised"),
        "paper_equity": (metrics.get("paper_equity") or {}).get("curve"),
        "paper_cagr": metrics.get("paper_equity", {}).get("net_cagr"),
        "paper_bench_cagr": metrics.get("paper_equity", {}).get("bench_ew200_cagr"),
        "per_day": metrics.get("per_day"),
        "note": metrics.get("note"),
    }
    return _envelope(data, _artifacts(SHADOW_METRICS, LEDGER_PARQUET))


@router.get("/health")
def live_health() -> dict[str, Any]:
    """Freshness, drift, tilt, regime, and the degradation status."""
    health = json_file(HEALTH)
    if not health:
        return _envelope(None, _artifacts(HEALTH),
                         warnings=["no health report yet"])
    return _envelope(health, _artifacts(HEALTH), as_of=health.get("as_of"),
                     warnings=health.get("warnings"))


@router.get("/stock/{symbol}")
def live_stock(symbol: str) -> dict[str, Any]:
    """One symbol's live score, its drivers, and its shadow history."""
    frame = frame_file(LATEST_PARQUET)
    payload = json_file(LATEST_JSON)
    row = None
    if frame is not None and len(frame):
        hit = frame[frame["symbol"].astype(str).str.upper() == symbol.upper()]
        if len(hit):
            row = json_safe(hit.iloc[0].to_dict())
    ledger = frame_file(LEDGER_PARQUET)
    history = []
    if ledger is not None and len(ledger):
        hit = ledger[ledger["symbol"].astype(str).str.upper() == symbol.upper()]
        if len(hit):
            history = json_safe(hit[["decision_date", "rank", "champion_score",
                                     "signal", "target_portfolio_weight",
                                     "r_raw_h20", "y_excess_h20", "resolved"]]
                                .to_dict(orient="records"))
    if row is None and not history:
        raise HTTPException(status_code=404, detail=f"{symbol} is not in the live shadow")
    return _envelope({
        "symbol": symbol.upper(),
        "decision_date": payload.get("decision_date"),
        "today": row,
        "shadow_history": history,
    }, _artifacts(LATEST_PARQUET, LEDGER_PARQUET))


@router.get("/benchmarks")
def live_benchmarks() -> dict[str, Any]:
    """The OOF and sealed-holdout numbers the live shadow is being judged against."""
    data: dict[str, Any] = {}
    oof = json_file(OOF_REPORT)
    if oof:
        data["oof_span"] = oof.get("oof_span")
        data["comparison"] = oof.get("comparison")
    holdout = json_file(HOLDOUT)
    if holdout:
        data["holdout_valid_span"] = holdout.get("valid_eval_span")
        data["holdout_gates"] = (holdout.get("gates") or {}).get("checks")
        data["holdout_ic"] = holdout.get("ic")
        data["holdout_verdict"] = holdout.get("verdict")
    if not data:
        return _envelope(None, _artifacts(OOF_REPORT, HOLDOUT),
                         warnings=["no benchmark artefacts found"])
    return _envelope(data, _artifacts(OOF_REPORT, HOLDOUT))
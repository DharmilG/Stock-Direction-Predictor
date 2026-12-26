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
CHALLENGER_JSON = ROOT / "results" / "live_latest_v22b.json"
CHALLENGER_LEDGER = ROOT / "results" / "live_shadow_ledger_v22b.parquet"
SHADOW_METRICS_B = ROOT / "results" / "live_shadow_metrics_v22b.json"

SUMMARY_METRIC_CONTRACT: dict[str, dict[str, str]] = {
    "score_5d": {
        "denominator": "z(ens_3m_h5), the frozen 5-session ensemble leg",
        "decision": "Which names the short horizon ranks highest for the next five sessions.",
    },
    "signal_5d": {
        "denominator": "RISE = top decile, FALL = bottom decile, NEUTRAL = middle 80%",
        "decision": "The 5-day directional label, for monitoring and timing only.",
    },
    "alignment": {
        "denominator": "ALIGNED_* when both horizons share a tail; 5D_ONLY_* when only the short one is in a tail",
        "decision": "Whether the fast call and the slow book agree, which is where conviction comes from.",
    },
    "shadow_5d_accuracy": {
        "denominator": "RISE/FALL calls matched against realised y_excess_h5 / resolved rows only",
        "decision": "Whether the 5-day call is actually working on resolved forward data.",
    },
    "flow_tag": {
        "denominator": "v2.1 flow-justification rule on the decision date (5d move vs delivery confirmation)",
        "decision": "READ-ONLY context overlay: whether the recent move was flow-justified. Never alters score or rank.",
    },
    "catalyst_context": {
        "denominator": "latest NSE filing decided in the last 5 sessions, scored by local kev-4b when online",
        "decision": "READ-ONLY context overlay (kev-4b pill). KEV_OFFLINE / NO_RECENT_FILING are explicit fallbacks; never alters score or rank.",
    },
}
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


def _normalise_variant(variant: str) -> str:
    v = str(variant or "a").lower()
    if v in ("b", "v22b", "variant_b", "champion"):
        return "b"
    return "a"


def _b_row(row: dict[str, Any]) -> dict[str, Any]:
    """Map one Variant B prediction row onto the page's shared row shape."""
    return {
        "symbol": row.get("symbol"),
        "sector": row.get("sector"),
        "champion_score": row.get("score_b"),
        "score_b": row.get("score_b"),
        "rank": row.get("rank_b"),
        "rank_b": row.get("rank_b"),
        "percentile": row.get("percentile_b"),
        "signal": row.get("signal_b"),
        "signal_b": row.get("signal_b"),
        "target_portfolio_weight": row.get("target_weight_b"),
        "target_weight_b": row.get("target_weight_b"),
        "score_5d": row.get("score_5d_b"),
        "score_5d_b": row.get("score_5d_b"),
        "rank_5d": row.get("rank_5d_b"),
        "rank_5d_b": row.get("rank_5d_b"),
        "percentile_5d": row.get("percentile_5d_b"),
        "signal_5d": row.get("signal_5d_b"),
        "signal_5d_b": row.get("signal_5d_b"),
        "alignment": row.get("alignment_b"),
        "alignment_b": row.get("alignment_b"),
        "rank_20d": row.get("rank_b"),
        "signal_20d": row.get("signal_b"),
        "flow_tag": row.get("flow_tag") or "NEUTRAL",
        "catalyst_context": row.get("catalyst_context"),
        "drivers": row.get("drivers") or [],
        "h5_top_drivers": row.get("h5_top_drivers") or [],
        "top_driver": row.get("top_driver"),
        "last_close": row.get("close"),
    }


def _attach_context(rows: list[dict[str, Any]],
                    payload_b: dict[str, Any]) -> list[dict[str, Any]]:
    ctx = (payload_b.get("justification_context") or {}).get("by_symbol") or {}
    for r in rows:
        entry = ctx.get(r.get("symbol")) or {}
        r.setdefault("flow_tag", entry.get("flow_tag") or "NEUTRAL")
        if r.get("catalyst_context") is None:
            r["catalyst_context"] = entry.get("catalyst_context")
    return rows


@router.get("/latest")
def live_latest(limit: int = 200, variant: str = "a") -> dict[str, Any]:
    """Today's scored cross-section: rank, signal, weight, top drivers.

    `variant=b` (M8 primary) serves Variant B's cross-section mapped onto the
    same row shape, including its read-only flow_tag / catalyst_context
    pills; the default stays Variant A for backward compatibility.
    """
    if _normalise_variant(variant) == "b":
        payload_b = json_file(CHALLENGER_JSON)
        if not payload_b:
            return _envelope(None, _artifacts(CHALLENGER_JSON),
                             warnings=["no Variant B live run yet: run "
                                       "`python -m stockml.live.daily_runner`"])
        rows_b = _fill_b_enrichment(
            [_b_row(r) for r in (payload_b.get("predictions") or [])])
        if limit and len(rows_b) > limit:
            rows_b = rows_b[:limit]
        cap_b = (payload_b.get("portfolio") or {}).get("caps") or {}
        data_b = {
            "variant": "b",
            "decision_date": payload_b.get("decision_date"),
            "generated_at": payload_b.get("generated_at"),
            "champion": payload_b.get("variant"),
            "champion_sha256": None,
            "trained_through": None,
            "eligible_symbols": payload_b.get("eligible"),
            "signal_counts": {**(payload_b.get("signal_counts") or {}),
                              "eligible": payload_b.get("eligible")},
            "summary_counts": payload_b.get("summary_counts"),
            "portfolio_caps": cap_b,
            "predictions": rows_b,
            "rows_returned": len(rows_b),
        }
        return _envelope(data_b, _artifacts(CHALLENGER_JSON),
                         as_of=payload_b.get("generated_at"))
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
def live_portfolio(variant: str = "a") -> dict[str, Any]:
    """The target book: weights, sector totals, and the caps that shaped them."""
    if _normalise_variant(variant) == "b":
        payload_b = json_file(CHALLENGER_JSON)
        if not payload_b:
            return _envelope(None, _artifacts(CHALLENGER_JSON),
                             warnings=["no Variant B live run yet"])
        book_b = payload_b.get("portfolio") or {}
        members_b = _fill_b_enrichment(
            [_b_row(r) for r in (payload_b.get("predictions") or [])[:15]])
        return _envelope({
            "variant": "b",
            "decision_date": payload_b.get("decision_date"),
            "members": book_b.get("members"),
            "weights": book_b.get("weights"),
            "sector_totals": book_b.get("sector_totals"),
            "caps": book_b.get("caps"),
            "uncapped_inverse_vol_max_sector_weight": None,
            "member_detail": members_b,
            "sizing_note": ("M7 alternating-projection caps (10% stock / 25% "
                            "sector) on Variant B's top-15; flow_tag and "
                            "catalyst_context are read-only overlays"),
        }, _artifacts(CHALLENGER_JSON))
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
        "member_detail": _attach_context(
            members, json_file(CHALLENGER_JSON) or {}),
        "sizing_note": ("weights start from the frozen inverse-vol book and are then "
                        "capped by stockml.live.portfolio_live, because the frozen "
                        "sizer's sector cap is not applied"),
    }
    return _envelope(data, _artifacts(LATEST_JSON, LATEST_PARQUET))


def _driver_maps() -> tuple[dict[str, Any], dict[str, Any]]:
    """Per-symbol driver attribution from the shared staged cross-section.

    Variant B's challenger payload does not store attribution; the Variant A
    predictions parquet (same staged feature frame, same decision date)
    does. Rows are enriched read-only so the UI never shows a blank driver
    where attribution exists on disk.
    """
    frame = frame_file(LATEST_PARQUET)
    drivers: dict[str, Any] = {}
    h5_drivers: dict[str, Any] = {}
    if frame is None or not len(frame):
        return drivers, h5_drivers
    cols = [c for c in ("drivers", "h5_top_drivers") if c in frame.columns]
    for rec in frame[["symbol"] + cols].to_dict(orient="records"):
        sym = str(rec.get("symbol"))
        if "drivers" in cols:
            drivers[sym] = rec.get("drivers")
        if "h5_top_drivers" in cols:
            h5_drivers[sym] = rec.get("h5_top_drivers")
    return drivers, h5_drivers


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    try:
        return list(value)
    except TypeError:
        return []


def _fill_b_enrichment(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fill last_close + drivers on Variant B rows from the staged parquet."""
    closes = _close_map()
    drivers, h5 = _driver_maps()
    for r in rows:
        sym = str(r.get("symbol"))
        if r.get("last_close") is None:
            r["last_close"] = closes.get(sym)
        if not _as_list(r.get("drivers")):
            r["drivers"] = json_safe(_as_list(drivers.get(sym)))
        if not _as_list(r.get("h5_top_drivers")):
            r["h5_top_drivers"] = json_safe(_as_list(h5.get(sym)))
        if r.get("top_driver") is None and _as_list(r.get("h5_top_drivers")):
            r["top_driver"] = _as_list(r.get("h5_top_drivers"))[0]
    return rows


def _close_map() -> dict[str, float]:
    """Last closes by symbol from the Variant A predictions parquet.

    Variant B's challenger payload does not carry a close column; the same
    staged cross-section does, so B rows can display a last close without
    the ledger schema changing.
    """
    frame = frame_file(LATEST_PARQUET)
    if frame is None or not len(frame) or "close" not in frame.columns:
        return {}
    out: dict[str, float] = {}
    for sym, close in zip(frame["symbol"].astype(str),
                          pd.to_numeric(frame["close"], errors="coerce")):
        if close == close:                       # not NaN
            out[sym] = float(close)
    return out


def _tracker_aggregates(variant: str, paper_curve: list[dict[str, Any]] | None
                        ) -> dict[str, Any]:
    """Additive tracker aggregates for /shadow-performance (M9 frontend).

    Backward-compatible: every pre-existing response field is returned
    unchanged; these keys only ever appear additionally. All values are
    computed read-only from the variant's own append-only ledger.
    """
    v = _normalise_variant(variant)
    ledger = frame_file(CHALLENGER_LEDGER if v == "b" else LEDGER_PARQUET)
    out: dict[str, Any] = {"next_resolution_date": None, "graded_log": [],
                           "quintile_outcome": [], "equity_series": [],
                           "first_gradeable_h5_date": None}
    if ledger is None or not len(ledger):
        return out
    cols = {
        "a": {5: ("signal_5d", "score_5d"), 20: ("signal", "champion_score")},
        "b": {5: ("signal_5d_b", "score_5d_b"), 20: ("signal_b", "score_b")},
    }[v]
    led = ledger.copy()
    led["decision_date"] = pd.to_datetime(led["decision_date"]).dt.normalize()

    # first gradeable h5 date: earliest pending h5 exit whose row actually
    # stored a 5-day score (pre-M8 Variant B rows did not)
    _sig5, _score5 = cols[5]
    if ("resolved_h5" in led.columns and "exit_open_date_h5" in led.columns
            and _score5 in led.columns):
        pending_scored = led[~led["resolved_h5"].fillna(False).astype(bool)]
        pending_scored = pending_scored[pd.to_numeric(
            pending_scored[_score5], errors="coerce").notna()]
        dates = pd.to_datetime(pending_scored["exit_open_date_h5"],
                               errors="coerce").dropna()
        if len(dates):
            out["first_gradeable_h5_date"] = str(dates.min().date())

    # nextResolutionDate = earliest exit still pending (5d first, then 20d)
    for resolved_col, exit_col in (("resolved_h5", "exit_open_date_h5"),
                                   ("resolved", "exit_open_date")):
        if resolved_col in led.columns and exit_col in led.columns:
            pending = led[~led[resolved_col].fillna(False).astype(bool)]
            dates = pd.to_datetime(pending[exit_col], errors="coerce").dropna()
            if len(dates):
                out["next_resolution_date"] = str(dates.min().date())
                break

    log: list[dict[str, Any]] = []
    for horizon in (5, 20):
        resolved_col = f"resolved_h{horizon}"
        r_col, y_col = f"r_raw_h{horizon}", f"y_excess_h{horizon}"
        if resolved_col not in led.columns or r_col not in led.columns:
            continue
        sig_col, score_col = cols[horizon]
        done = led[led[resolved_col].fillna(False).astype(bool)]
        for rec in done.to_dict(orient="records"):
            signal = rec.get(sig_col)
            score = rec.get(score_col)
            y = rec.get(y_col)
            outcome = None
            if signal in ("RISE", "UP") and y is not None and y == y:
                outcome = "Hit" if y > 0 else "Miss"
            elif signal in ("FALL", "DOWN") and y is not None and y == y:
                outcome = "Hit" if y < 0 else "Miss"
            log.append({
                "decision_date": str(pd.Timestamp(rec["decision_date"]).date()),
                "horizon": horizon,
                "symbol": str(rec.get("symbol")),
                "signal": signal,
                "score": None if score is None or score != score else float(score),
                "actual_return_pct": float(rec[r_col] * 100) if rec.get(r_col) == rec.get(r_col) else None,
                "outcome": outcome,
            })
    log.sort(key=lambda r: (r["decision_date"], r["horizon"], r["symbol"]))
    out["graded_log"] = log[-500:]

    # quintile outcome on resolved 5d rows (score quintile within decision date)
    if "resolved_h5" in led.columns and "y_excess_h5" in led.columns:
        sig_col, score_col = cols[5]
        done = led[led["resolved_h5"].fillna(False).astype(bool)].copy()
        if score_col in done.columns and len(done):
            done = done[pd.to_numeric(done[score_col], errors="coerce").notna()]
            if len(done):
                done["pct"] = done.groupby("decision_date")[score_col].rank(pct=True)
                done["quintile"] = (done["pct"] * 5).apply(
                    lambda x: int(min(5, max(1, x if x == int(x) else int(x) + 1) if x > 0 else 1)))
                buckets = []
                for q in range(1, 6):
                    sub = done[done["quintile"] == q]
                    buckets.append({
                        "quintile": q, "rows": int(len(sub)),
                        "mean_excess_bps": (float(sub["y_excess_h5"].mean() * 1e4)
                                            if len(sub) else None)})
                out["quintile_outcome"] = buckets

    # equity series: cumulative paper vs EW200 (and NIFTY50 where windows map)
    if paper_curve:
        ew_cum, fifty_cum = 1.0, 1.0
        windows: dict[str, tuple] = {}
        if "entry_open_date" in led.columns and "exit_open_date" in led.columns:
            for d, g in led.groupby("decision_date"):
                windows[str(pd.Timestamp(d).date())] = (
                    pd.Timestamp(g["entry_open_date"].iloc[0]),
                    pd.Timestamp(g["exit_open_date"].iloc[0]))
        fifty_closes: pd.Series | None = None
        try:
            idx = pd.read_parquet(ROOT / "data" / "raw_v2" / "IDX_NSEI_DAILY.parquet")
            fifty_closes = pd.Series(
                pd.to_numeric(idx["close"], errors="coerce").to_numpy(dtype=float),
                index=pd.DatetimeIndex(pd.to_datetime(idx.index)).tz_localize(None))
        except Exception:                                        # noqa: BLE001
            fifty_closes = None
        for row in paper_curve:
            bench = row.get("bench_ew200")
            if bench is not None and bench == bench:
                ew_cum *= 1.0 + float(bench)
            fifty_ret = None
            win = windows.get(str(row.get("decision_date"))[:10])
            if fifty_closes is not None and win:
                try:
                    p0 = fifty_closes.loc[:win[0]].iloc[-1]
                    p1 = fifty_closes.loc[:win[1]].iloc[-1]
                    if p0 and p1 == p1 and p0 > 0:
                        fifty_ret = float(p1 / p0 - 1.0)
                        fifty_cum *= 1.0 + fifty_ret
                except Exception:                                # noqa: BLE001
                    fifty_ret = None
            out["equity_series"].append({
                "date": str(row.get("decision_date"))[:10],
                "paper_cum_pct": (float(row["cum_net"] - 1) * 100
                                  if row.get("cum_net") is not None else None),
                "ew200_cum_pct": (ew_cum - 1.0) * 100,
                "nifty50_cum_pct": ((fifty_cum - 1.0) * 100
                                    if fifty_ret is not None else None),
            })
    return out


@router.get("/shadow-performance")
def live_shadow_performance(variant: str = "a") -> dict[str, Any]:
    """The forward shadow ledger: resolved IC, spread, and the paper curve."""
    if _normalise_variant(variant) == "b":
        metrics_b = json_file(SHADOW_METRICS_B)
        if not metrics_b:
            return _envelope(None, _artifacts(SHADOW_METRICS_B),
                             warnings=["no Variant B shadow metrics yet"])
        curve_b = (metrics_b.get("paper_equity") or {}).get("curve")
        data_b = {
            "variant": "b",
            "status": metrics_b.get("status"),
            "ledger_rows": metrics_b.get("ledger_rows"),
            "resolved_rows": metrics_b.get("resolved_rows"),
            "pending_rows": metrics_b.get("pending_rows"),
            "resolved_rows_h5": metrics_b.get("resolved_rows_h5"),
            "pending_rows_h5": metrics_b.get("pending_rows_h5"),
            "distinct_decision_dates": metrics_b.get("distinct_decision_dates"),
            "realised": metrics_b.get("realised"),
            "realised_h5": metrics_b.get("realised_h5"),
            "paper_equity": curve_b,
            "paper_cagr": (metrics_b.get("paper_equity") or {}).get("net_cagr"),
            "paper_bench_cagr": (metrics_b.get("paper_equity") or {}).get("bench_ew200_cagr"),
            "per_day": metrics_b.get("per_day"),
            "per_day_h5": metrics_b.get("per_day_h5"),
            "note": metrics_b.get("note"),
        }
        data_b.update(_tracker_aggregates("b", curve_b))
        return _envelope(data_b, _artifacts(SHADOW_METRICS_B, CHALLENGER_LEDGER))
    metrics = json_file(SHADOW_METRICS)
    if not metrics:
        return _envelope(None, _artifacts(SHADOW_METRICS),
                         warnings=["no shadow metrics yet: the first 20-session "
                                   "horizon has not elapsed"])
    curve_a = (metrics.get("paper_equity") or {}).get("curve")
    data = {
        "status": metrics.get("status"),
        "ledger_rows": metrics.get("ledger_rows"),
        "resolved_rows": metrics.get("resolved_rows"),
        "pending_rows": metrics.get("pending_rows"),
        "resolved_rows_h5": metrics.get("resolved_rows_h5"),
        "pending_rows_h5": metrics.get("pending_rows_h5"),
        "distinct_decision_dates": metrics.get("distinct_decision_dates"),
        "realised": metrics.get("realised"),
        "realised_h5": metrics.get("realised_h5"),
        "paper_equity": curve_a,
        "paper_cagr": metrics.get("paper_equity", {}).get("net_cagr"),
        "paper_bench_cagr": metrics.get("paper_equity", {}).get("bench_ew200_cagr"),
        "per_day": metrics.get("per_day"),
        "per_day_h5": metrics.get("per_day_h5"),
        "note": metrics.get("note"),
    }
    data.update(_tracker_aggregates("a", curve_a))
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


def _summary_row(row: dict[str, Any]) -> dict[str, Any]:
    """One row of the 5-day outlook, in the shape the page renders."""
    drivers = row.get("h5_top_drivers") or []
    top = drivers[0] if drivers else None
    return {
        "symbol": row.get("symbol"),
        "sector": row.get("sector"),
        "last_close": row.get("close"),
        "score_5d": row.get("score_5d"),
        "rank_5d": row.get("rank_5d"),
        "percentile_5d": row.get("percentile_5d"),
        "signal_5d": row.get("signal_5d"),
        "alignment": row.get("alignment"),
        "rank_20d": row.get("rank"),
        "signal_20d": row.get("signal"),
        "top_driver": top,
        "top_drivers": drivers,
        "flow_tag": row.get("flow_tag") or "NEUTRAL",
        "catalyst_context": row.get("catalyst_context"),
    }


@router.get("/summary-5d")
def live_summary_5d(variant: str = "a") -> dict[str, Any]:
    """The 5-day rise/fall outlook and its agreement with the 20-day book.

    The 5-day leg is the frozen `ens_3m_h5` on its own, ranked cross-sectionally,
    with no smoothing: the champion's 5-day EMA is an execution choice for the
    20-day book, and the short call is the unsmoothed, faster quantity.
    `variant=b` serves the same shape from Variant B (M8 primary), with its
    rolling-2yr orthogonalised scores and read-only context pills.
    """
    if _normalise_variant(variant) == "b":
        payload_b = json_file(CHALLENGER_JSON)
        health_b = json_file(HEALTH)
        metrics_b = json_file(SHADOW_METRICS_B)
        if not payload_b:
            return _envelope(None, _artifacts(CHALLENGER_JSON, SHADOW_METRICS_B),
                             warnings=["no Variant B live run yet: run "
                                       "`python -m stockml.live.daily_runner`"])
        rows_b = _fill_b_enrichment(
            [_b_row(r) for r in (payload_b.get("predictions") or [])])
        risers_b = sorted([r for r in rows_b if r.get("signal_5d") == "RISE"],
                          key=lambda r: r.get("rank_5d") or 10 ** 9)
        fallers_b = sorted([r for r in rows_b if r.get("signal_5d") == "FALL"],
                           key=lambda r: r.get("rank_5d") or 10 ** 9, reverse=True)
        aligned_up_b = sorted(
            [r for r in rows_b if r.get("alignment") == "ALIGNED_UP"],
            key=lambda r: r.get("rank_5d") or 10 ** 9)
        aligned_down_b = sorted(
            [r for r in rows_b if r.get("alignment") == "ALIGNED_DOWN"],
            key=lambda r: r.get("rank_5d") or 10 ** 9, reverse=True)
        realised5_b = (metrics_b or {}).get("realised_h5") or {}
        resolved5_b = (metrics_b or {}).get("resolved_rows_h5") or 0
        if resolved5_b and realised5_b.get("n_dates"):
            accuracy_b = {
                "status": "MEASURED", "resolved_rows": resolved5_b,
                "n_dates": realised5_b["n_dates"],
                "directional_hit_rate": realised5_b.get("directional_hit_rate"),
                "rank_ic_mean": realised5_b.get("rank_ic_mean"),
                "rolling_20d_rank_ic": realised5_b.get("rolling_20d_rank_ic"),
                "rise_fall_counts": realised5_b.get("rise_fall_counts"),
            }
        else:
            accuracy_b = {
                "status": "PENDING", "resolved_rows": resolved5_b,
                "pending_rows": (metrics_b or {}).get("pending_rows_h5") or 0,
                "directional_hit_rate": None, "rank_ic_mean": None,
                "note": "Variant B's 5-day call grades six sessions after "
                        "its decision date; pre-M8 rows resolved their "
                        "returns but did not store the 5-day leg, so the "
                        "first gradeable B 5d IC comes from the first "
                        "post-M8 decision date",
            }
        data_b5 = {
            "variant": "b",
            "decision_date": payload_b.get("decision_date"),
            "next_5_sessions_window": None,
            "mode": payload_b.get("mode") or MODE,
            "champion": payload_b.get("variant"),
            "market_regime": {
                "vix_level": ((health_b or {}).get("market_regime") or {}).get("vix_level"),
                "regime": ((health_b or {}).get("market_regime") or {}).get("regime"),
                "drift_status": (health_b or {}).get("status"),
                "drift_features_over_gate": len(
                    ((health_b or {}).get("feature_drift") or {})
                    .get("features_above_threshold") or []),
                "book_annualised_vol_pct": ((health_b or {}).get("portfolio_tilt") or {}).get("annualised_vol_pct"),
                "book_vol_method": ((health_b or {}).get("portfolio_tilt") or {}).get("vol_method"),
            },
            "summary_counts": payload_b.get("summary_counts"),
            "top_risers": risers_b[:15],
            "top_fallers": fallers_b[:15],
            "aligned_high_conviction": {
                "ALIGNED_UP": aligned_up_b,
                "ALIGNED_DOWN": aligned_down_b,
            },
            "shadow_5d_accuracy": accuracy_b,
            "interpretation": (
                "Variant B (M8 primary): the 5-day leg is Variant B's "
                "ens_3m_h5 under its rolling 2.0yr lookback, ranked "
                "cross-sectionally with no smoothing; the 20-day book is "
                "sigma_60-orthogonalised and EMA5-smoothed. Flow-tag and "
                "Kev catalyst pills are read-only context overlays - they "
                "never alter the score or the rank."),
        }
        return _envelope(data_b5, _artifacts(CHALLENGER_JSON, SHADOW_METRICS_B),
                         as_of=payload_b.get("generated_at"),
                         warnings=(health_b or {}).get("warnings"))
    payload = json_file(LATEST_JSON)
    health = json_file(HEALTH)
    metrics = json_file(SHADOW_METRICS)
    if not payload:
        return _envelope(None, _artifacts(LATEST_JSON, HEALTH, SHADOW_METRICS),
                         warnings=["no live predictions yet: run "
                                   "`python -m stockml.live.daily_runner`"])
    rows = payload.get("predictions") or []
    risers = sorted([r for r in rows if r.get("signal_5d") == "RISE"],
                    key=lambda r: r.get("rank_5d") or 10 ** 9)
    fallers = sorted([r for r in rows if r.get("signal_5d") == "FALL"],
                     key=lambda r: r.get("rank_5d") or 10 ** 9, reverse=True)
    aligned = [r for r in rows if r.get("alignment") in ("ALIGNED_UP", "ALIGNED_DOWN")]
    aligned_up = [r for r in aligned if r["alignment"] == "ALIGNED_UP"]
    aligned_down = [r for r in aligned if r["alignment"] == "ALIGNED_DOWN"]

    realised = (metrics or {}).get("realised_h5") or {}
    resolved5 = (metrics or {}).get("resolved_rows_h5") or 0
    pending5 = (metrics or {}).get("pending_rows_h5") or 0
    if resolved5 and realised.get("n_dates"):
        accuracy = {
            "status": "MEASURED",
            "resolved_rows": resolved5,
            "n_dates": realised["n_dates"],
            "directional_hit_rate": realised.get("directional_hit_rate"),
            "rank_ic_mean": realised.get("rank_ic_mean"),
            "rolling_20d_rank_ic": realised.get("rolling_20d_rank_ic"),
            "rise_fall_counts": realised.get("rise_fall_counts"),
        }
    else:
        accuracy = {
            "status": "PENDING",
            "resolved_rows": resolved5,
            "pending_rows": pending5,
            "directional_hit_rate": None,
            "rank_ic_mean": None,
            "note": "the 5-day call grades six sessions after its decision date; "
                    "no resolved 5-session horizon exists yet",
        }

    data = {
        "decision_date": payload.get("decision_date"),
        "next_5_sessions_window": payload.get("next_5_sessions_window"),
        "mode": payload.get("mode"),
        "champion": payload.get("champion"),
        "market_regime": {
            "vix_level": ((health or {}).get("market_regime") or {}).get("vix_level"),
            "regime": ((health or {}).get("market_regime") or {}).get("regime"),
            "drift_status": (health or {}).get("status"),
            "drift_features_over_gate": len(((health or {}).get("feature_drift") or {})
                                            .get("features_above_threshold") or []),
            "book_annualised_vol_pct": ((health or {}).get("portfolio_tilt") or {}).get(
                "annualised_vol_pct"),
            "book_vol_method": ((health or {}).get("portfolio_tilt") or {}).get("vol_method"),
        },
        "summary_counts": payload.get("summary_counts"),
        "top_risers": [_summary_row(r) for r in risers[:15]],
        "top_fallers": [_summary_row(r) for r in fallers[:15]],
        "aligned_high_conviction": {
            "ALIGNED_UP": [_summary_row(r) for r in sorted(
                aligned_up, key=lambda r: r.get("rank_5d") or 10 ** 9)],
            "ALIGNED_DOWN": [_summary_row(r) for r in sorted(
                aligned_down, key=lambda r: r.get("rank_5d") or 10 ** 9, reverse=True)],
        },
        "shadow_5d_accuracy": accuracy,
        "interpretation": (
            "The 5-day leg is a timing and monitoring signal. Traded standalone it "
            "turns over roughly every five sessions, and on Indian delivery equity a "
            "round trip costs about 31.5 bps, so a standalone 5-day book gives back a "
            "large share of its gross edge to cost. The 20-day netted_K15 book is the "
            "cost-efficient portfolio; use this view to anticipate and to monitor, not "
            "as a trading instruction."),
    }
    _payload_b = json_file(CHALLENGER_JSON)
    if _payload_b:
        for _key in ("top_risers", "top_fallers"):
            data[_key] = _attach_context(data.get(_key) or [], _payload_b)
        for _key in ("ALIGNED_UP", "ALIGNED_DOWN"):
            data["aligned_high_conviction"][_key] = _attach_context(
                data["aligned_high_conviction"].get(_key) or [], _payload_b)
    return _envelope(data, _artifacts(LATEST_JSON, HEALTH, SHADOW_METRICS),
                     as_of=payload.get("generated_at"),
                     warnings=(health or {}).get("warnings"))


@router.get("/challenger")
def live_challenger() -> dict[str, Any]:
    """Variant B shadow challenger (v2.3 Part 1), compared with Variant A.

    Read-only and separate from the frozen champion's artefacts: it reads only
    the challenger's own latest predictions and ledger counts, plus Variant A's
    published book for the overlap comparison.
    """
    payload = json_file(CHALLENGER_JSON)
    if not payload:
        return _envelope(
            None, _artifacts(CHALLENGER_JSON, CHALLENGER_LEDGER),
            warnings=["no challenger run yet: pass --challenger-b to the daily "
                      "runner (Variant A artefacts are unaffected)"])
    ledger_rows = 0
    ledger = frame_file(CHALLENGER_LEDGER)
    if ledger is not None:
        ledger_rows = int(len(ledger))
    champion_a = json_file(LATEST_JSON)
    members_a = ((champion_a.get("portfolio") or {}).get("members") or [])
    book_b = payload.get("portfolio") or {}
    members_b = book_b.get("members") or [
        r["symbol"] for r in (payload.get("predictions") or [])[:15]]
    overlap = sorted(set(members_a) & set(members_b))
    data = {
        "variant": payload.get("variant"),
        "decision_date": payload.get("decision_date"),
        "eligible": payload.get("eligible"),
        "signal_counts": payload.get("signal_counts"),
        "top15": (payload.get("predictions") or [])[:15],
        "weights": book_b.get("weights"),
        "sector_totals": book_b.get("sector_totals"),
        "caps": book_b.get("caps"),
        "ledger_b_rows": ledger_rows,
        "comparison_vs_a": {
            "a_top15": members_a,
            "b_top15": members_b,
            "overlap": overlap,
            "overlap_count": len(overlap),
            "a_only": sorted(set(members_a) - set(members_b)),
            "b_only": sorted(set(members_b) - set(members_a)),
        },
        "note": payload.get("note"),
    }
    return _envelope(data, _artifacts(CHALLENGER_JSON, CHALLENGER_LEDGER),
                     as_of=payload.get("generated_at"))


POST_MORTEM_FILES = {
    "a": ROOT / "results" / "live_post_mortem_a.json",
    "b": ROOT / "results" / "live_post_mortem_b.json",
}


@router.get("/post-mortem")
def live_post_mortem(variant: str = "b") -> dict[str, Any]:
    """M8.1 automated error autopsy for one engine (read-only).

    Serves the pre-built post-mortem artefact; builds it lazily (read-only
    over the ledgers) when absent so a fresh checkout still answers.
    """
    v = _normalise_variant(variant)
    payload = json_file(POST_MORTEM_FILES[v])
    artifacts = [POST_MORTEM_FILES[v]]
    if not payload:
        try:
            from ..live import post_mortem as PM

            payload = PM.build_variant(
                PM.LEDGER_B if v == "b" else PM.LEDGER_A, v)
        except Exception as exc:                             # noqa: BLE001
            return _envelope(None, artifacts,
                             warnings=[f"post-mortem unavailable: {exc}"])
    return _envelope(payload, artifacts)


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
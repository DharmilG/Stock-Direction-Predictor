"""M7 live health, drift and regime guardrails.

Every check here answers one question a shadow operator would actually ask:
is today's data really today's, has the feature distribution moved, is the book
sitting in a liquidity or volatility regime the champion was never validated in,
and - the one that matters most - has the engine stopped rather than started
lying.

The degradation rule is explicit. If the Bhavcopy for the decision date is not
posted, the run reports `AWAITING_BHAVCOPY` and exits non-zero rather than
scoring a book off a stale or fabricated flow input, because the champion's
liquidity features come from rupee turnover and delivery percentage and a silent
zero there is indistinguishable from a real one.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..utils.io import atomic_write_json

HEALTH = ROOT / "results" / "live_health.json"
LIVE_DIR = ROOT / "data" / "v2" / "live"
PSI_WARN = 0.20
SHIFT_WARN = 4.0                     # sigmas of the cross-sectional mean's history
VIX_HIGH = 20.0
VIX_ELEVATED = 18.0


def _psi(reference: np.ndarray, live: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index on quantile bins of the training column."""
    ref = pd.to_numeric(pd.Series(reference), errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(pd.Series(live), errors="coerce").dropna().to_numpy()
    if len(ref) < 50 or len(cur) < 50:
        return float("nan")
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return float("nan")
    a = np.histogram(ref, bins=edges)[0] / max(len(ref), 1)
    b = np.histogram(cur, bins=edges)[0] / max(len(cur), 1)
    a = np.clip(a, 1e-6, None)
    b = np.clip(b, 1e-6, None)
    return float(np.sum((b - a) * np.log(b / a)))


def data_freshness(as_of: pd.Timestamp, universe: list[str]) -> dict[str, Any]:
    ohlcv = pd.read_parquet(LIVE_DIR / "ohlcv.parquet")
    ohlcv["session"] = pd.to_datetime(ohlcv["session"]).dt.normalize()
    bhav = pd.read_parquet(LIVE_DIR / "bhavcopy.parquet")
    bhav["session"] = pd.to_datetime(bhav["session"]).dt.normalize()
    latest_ohlcv = pd.Timestamp(ohlcv["session"].max())
    latest_bhav = pd.Timestamp(bhav["session"].max())
    todays = bhav[bhav["session"] == pd.Timestamp(as_of)]
    per_symbol = ohlcv[ohlcv["session"] == pd.Timestamp(as_of)]
    missing = sorted(set(universe) - set(per_symbol["symbol"]))
    return {
        "decision_date": str(pd.Timestamp(as_of).date()),
        "latest_ohlcv_session": str(latest_ohlcv.date()),
        "latest_bhavcopy_session": str(latest_bhav.date()),
        "ohlcv_is_current": bool(latest_ohlcv == pd.Timestamp(as_of)),
        "bhavcopy_is_current": bool(latest_bhav == pd.Timestamp(as_of)),
        "bhavcopy_rows_for_decision_date": int(len(todays)),
        "bhavcopy_symbols_for_decision_date": int(todays["symbol"].nunique()),
        "universe_size": int(len(universe)),
        "ohlcv_symbols_for_decision_date": int(per_symbol["symbol"].nunique()),
        "missing_tickers": missing,
        "missing_ticker_count": int(len(missing)),
    }


def feature_drift(feats: pd.DataFrame, as_of: pd.Timestamp,
                  features: list[str], window_sessions: int = 252) -> dict[str, Any]:
    """Drift of each champion feature between the live cross-section and history.

    Two tests, because the champion mixes two kinds of column:

    * a cross-sectional feature varies across names on a date, so its drift is a
      distributional question - PSI between the pooled cross-sections of the
      recent window and today's cross-section;
    * a session-level feature (`india_vix_level`, `nifty_ret_60d`,
      `xs_return_dispersion_5d`, `mkt_breadth_50dma`) is one number stamped onto
      every row of a date, so it has no cross-sectional distribution and a PSI on
      it is degenerate - one point against a range. Its drift is its position in
      its own time series: today's value in units of the window's daily spread.

    Pooling a window rather than the whole training history matters for the
    first kind: one cross-section against a multi-year pooled distribution
    measures breadth, not drift. Each feature is gated by the test that applies
    to it, and the verdict records which.
    """
    col = "session" if "session" in feats.columns else "date"
    as_of = pd.Timestamp(as_of)
    plane = pd.read_parquet(ROOT / "data" / "v2" / "features_v2.parquet")
    plane["session"] = pd.to_datetime(plane["session"]).dt.normalize()
    plane = plane[plane["session"] <= as_of]
    live = feats[pd.to_datetime(feats[col]).dt.normalize() == as_of]
    recent = plane[plane["session"] >= as_of - pd.Timedelta(days=window_sessions * 2)]

    out: dict[str, dict[str, Any]] = {}
    for c in features:
        if c not in live.columns:
            continue
        today = pd.to_numeric(live[c], errors="coerce").to_numpy(dtype=float)
        today = today[np.isfinite(today)]
        ref = pd.to_numeric(recent[c], errors="coerce")
        if not len(today) or int(ref.notna().sum()) < 100:
            continue
        within = ref.groupby(recent["session"]).std()
        pooled_sd = float(ref.std(ddof=1))
        session_level = (float(within.median()) / pooled_sd) < 1e-6 if pooled_sd > 0 else True
        daily = ref.groupby(recent["session"]).mean().dropna()
        row: dict[str, Any] = {"gate": "time_series_shift" if session_level
                               else "cross_sectional_psi",
                               "session_level": bool(session_level)}
        if session_level:
            sd = float(daily.std(ddof=1))
            if np.isfinite(sd) and sd > 1e-12:
                row["shift_sigmas"] = float((float(np.mean(today)) - float(daily.mean())) / sd)
                row["cross_sectional_psi"] = None
        else:
            row["cross_sectional_psi"] = _psi(ref.to_numpy(dtype=float), today)
            sd = float(daily.std(ddof=1))
            if np.isfinite(sd) and sd > 1e-12:
                row["shift_sigmas"] = float((float(np.mean(today)) - float(daily.mean())) / sd)
        out[c] = row

    over = []
    for c, row in out.items():
        if row["gate"] == "cross_sectional_psi":
            if row.get("cross_sectional_psi") is not None and row["cross_sectional_psi"] > PSI_WARN:
                over.append(c)
        elif abs(row.get("shift_sigmas", 0.0)) > SHIFT_WARN:
            over.append(c)
    worst = sorted([(c, r["cross_sectional_psi"]) for c, r in out.items()
                    if r.get("cross_sectional_psi") is not None],
                   key=lambda kv: -abs(kv[1]))[:10]
    worst_shift = sorted([(c, r["shift_sigmas"]) for c, r in out.items()
                          if r.get("shift_sigmas") is not None],
                         key=lambda kv: -abs(kv[1]))[:5]
    return {
        "by_feature": out,
        "psi_warn_threshold": PSI_WARN,
        "shift_warn_threshold_sigmas": SHIFT_WARN,
        "features_above_threshold": sorted(over),
        "n_features_scored": int(len(out)),
        "n_cross_sectional_gated": int(sum(1 for r in out.values()
                                           if r["gate"] == "cross_sectional_psi")),
        "n_time_series_gated": int(sum(1 for r in out.values()
                                       if r["gate"] == "time_series_shift")),
        "worst_10_psi": [{"feature": k, "psi": float(v)} for k, v in worst],
        "worst_5_shift": [{"feature": k, "shift_sigmas": float(v)} for k, v in worst_shift],
        "reference_window_sessions": int(recent["session"].nunique()),
        "live_session": str(as_of.date()),
        "note": ("each feature is gated by the test that fits its shape: PSI for "
                 "cross-sectional columns, and the cross-sectional mean's position "
                 "in its own daily history for the session-level columns that have "
                 "no cross-sectional distribution"),
    }


def _book_vol(held: pd.DataFrame, window: int = 60) -> dict[str, Any]:
    """True portfolio volatility `sqrt(w' Sigma w)` from trailing returns.

    The independent-variance sum this replaces assumes every pair of names is
    uncorrelated, which is exactly wrong for a 15-name Indian large/mid-cap
    book: their correlations are typically 0.3-0.6, so the independent number
    understates the book's real risk. The covariance is estimated from the
    trailing `window` sessions of closes on the staged live plane, so it uses
    the same prices the rest of the pipeline reads.

    A 60-session window over 15 names is a small sample for a covariance
    estimate, so the independent figure is reported beside it and the ratio is
    stated: the honest claim is the direction and rough size of the gap, not
    the third decimal place.
    """
    w = held["target_portfolio_weight"].to_numpy(dtype=float)
    w = w / w.sum()
    sigma_i = pd.to_numeric(held["sigma_60"], errors="coerce").fillna(0.02
                                                                     ).to_numpy(dtype=float)
    independent = float(np.sqrt(np.sum((w * sigma_i) ** 2)))

    try:
        px = pd.read_parquet(LIVE_DIR / "ohlcv.parquet")
        px["session"] = pd.to_datetime(px["session"]).dt.normalize()
        px["close"] = pd.to_numeric(px["close"], errors="coerce")
        wide = (px[px["symbol"].isin(held["symbol"])]
                .pivot_table(index="session", columns="symbol", values="close")
                .sort_index().tail(window + 1))
        rets = np.log(wide).diff().dropna(how="any")
        rets = rets[[c for c in wide.columns if rets[c].notna().all()]]
        if rets.shape[0] < 20 or rets.shape[1] < 2:
            raise ValueError(f"too few overlapping sessions ({rets.shape[0]}) or "
                             f"names ({rets.shape[1]}) for a covariance estimate")
        cov = rets.cov().to_numpy(dtype=float)
        order = {s: i for i, s in enumerate(rets.columns)}
        ww = np.array([w[held["symbol"].tolist().index(s)] for s in rets.columns])
        cov_vol = float(np.sqrt(max(ww @ cov @ ww, 0.0)))
        overlap = int(rets.shape[0])
        names = int(rets.shape[1])
    except Exception as exc:                            # pragma: no cover
        return {"held": int(len(held)), "portfolio_sigma_60": independent,
                "annualised_vol_pct": independent * np.sqrt(252) * 100,
                "vol_method": "independent_variance_sum",
                "vol_note": f"covariance unavailable: {exc}"}

    return {
        "held": int(len(held)),
        "portfolio_sigma_60": cov_vol,
        "portfolio_sigma_60_independent": independent,
        "correlation_uplift": cov_vol / independent if independent > 0 else None,
        "annualised_vol_pct": cov_vol * np.sqrt(252) * 100,
        "annualised_vol_pct_independent": independent * np.sqrt(252) * 100,
        "vol_method": "covariance_sqrt_wSigmaW",
        "covariance_window_sessions": overlap,
        "covariance_names": names,
    }


def portfolio_tilt(payload: pd.DataFrame) -> dict[str, Any]:
    held = payload[payload["target_portfolio_weight"] > 0]
    if not len(held):
        return {"held": 0}
    w = held["target_portfolio_weight"].to_numpy(dtype=float)
    w = w / w.sum()
    amihud = pd.to_numeric(held["amihud_20d"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    sectors = float(held.groupby("sector")["target_portfolio_weight"].sum().max())
    out = _book_vol(held)
    out.update({"portfolio_amihud_20d": float(np.dot(w, amihud)),
                "top_weight": float(w.max()),
                "sector_concentration": sectors})
    return out


def market_regime(as_of: pd.Timestamp, shadow_ic: float | None) -> dict[str, Any]:
    idx = pd.read_parquet(LIVE_DIR / "index.parquet")
    idx["session"] = pd.to_datetime(idx["session"]).dt.normalize()
    row = idx[idx["session"] == pd.Timestamp(as_of)]
    if not len(row):
        return {"vix_level": None, "regime": "UNKNOWN",
                "cautions": ["the decision date has no India VIX print in the "
                             "staged index frame"],
                "thresholds": {"high": VIX_HIGH, "elevated": VIX_ELEVATED},
                "shadow_rolling_20d_ic": shadow_ic}
    vix = float(pd.to_numeric(row["vix_close"].iloc[0], errors="coerce"))
    recent = idx[idx["session"] <= pd.Timestamp(as_of)].tail(20)
    med = float(pd.to_numeric(recent["vix_close"], errors="coerce").median())
    regime = "HIGH" if vix >= VIX_HIGH else ("ELEVATED" if vix >= VIX_ELEVATED else "NORMAL")
    cautions = []
    if regime != "NORMAL":
        cautions.append(f"India VIX {vix:.1f} is {regime.lower()}; the champion was "
                        "validated across its OOF regime mix, not against this one")
    if shadow_ic is not None and shadow_ic < 0:
        cautions.append(f"rolling 20d resolved shadow Rank IC is negative ({shadow_ic:.4f})")
    return {
        "vix_level": vix,
        "vix_20d_median": med,
        "regime": regime,
        "thresholds": {"high": VIX_HIGH, "elevated": VIX_ELEVATED},
        "cautions": cautions,
        "shadow_rolling_20d_ic": shadow_ic,
    }


def evaluate(as_of: pd.Timestamp, payload: pd.DataFrame, features: list[str],
             universe: list[str], shadow_metrics: dict[str, Any],
             feature_frame: pd.DataFrame | None = None) -> dict[str, Any]:
    fresh = data_freshness(as_of, universe)
    if not fresh["bhavcopy_is_current"] or fresh["bhavcopy_rows_for_decision_date"] == 0:
        return {
            "status": "AWAITING_BHAVCOPY",
            "as_of": str(pd.Timestamp(as_of).date()),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "data_freshness": fresh,
            "message": ("the NSE Bhavcopy for the decision date is not posted yet; the "
                        "run stops here rather than scoring a book off stale or zero "
                        "rupee turnover and delivery inputs"),
            "blocking": True,
        }
    shadow_ic = ((shadow_metrics.get("realised") or {}).get("rolling_20d_rank_ic")
                 if isinstance(shadow_metrics, dict) else None)
    drift = feature_drift(feature_frame if feature_frame is not None else payload,
                          as_of, features)
    tilt = portfolio_tilt(payload)
    regime = market_regime(as_of, shadow_ic)
    warnings = list(regime["cautions"])
    if drift["features_above_threshold"]:
        warnings.append("feature drift over its gate (PSI > %.2f for cross-sectional "
                        "columns, |shift| > %g sigmas for session-level columns): %s"
                        % (PSI_WARN, SHIFT_WARN,
                           ", ".join(drift["features_above_threshold"])))
    if fresh["missing_ticker_count"]:
        warnings.append(f"{fresh['missing_ticker_count']} universe ticker(s) have no row "
                        f"for {fresh['decision_date']}")
    if not fresh["ohlcv_is_current"]:
        warnings.append("the OHLCV staging is behind the decision date")
    return {
        "status": "OK" if not warnings else "WARN",
        "as_of": str(pd.Timestamp(as_of).date()),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_freshness": fresh,
        "feature_drift": drift,
        "portfolio_tilt": tilt,
        "market_regime": regime,
        "shadow_ledger": {
            "ledger_rows": shadow_metrics.get("ledger_rows"),
            "resolved_rows": shadow_metrics.get("resolved_rows"),
            "pending_rows": shadow_metrics.get("pending_rows"),
            "status": shadow_metrics.get("status"),
        },
        "warnings": warnings,
        "blocking": False,
    }


def write(as_of: pd.Timestamp, payload: pd.DataFrame, features: list[str],
          universe: list[str], shadow: dict[str, Any],
          feature_frame: pd.DataFrame | None = None,
          basket_feasibility: dict[str, Any] | None = None) -> dict[str, Any]:
    out = evaluate(as_of, payload, features, universe, shadow, feature_frame)
    if basket_feasibility:
        out["basket_feasibility"] = basket_feasibility
        if basket_feasibility.get("swapped_out"):
            note = (f"sector-crowded basket made feasible by swaps: out "
                    f"{basket_feasibility['swapped_out']} in "
                    f"{basket_feasibility['swapped_in']}")
            out.setdefault("warnings", []).append(note)
    atomic_write_json(HEALTH, out)
    return out
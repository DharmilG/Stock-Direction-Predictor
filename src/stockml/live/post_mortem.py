"""M8.1 automated post-mortem autopsy over resolved live predictions.

Read-only over the append-only shadow ledgers: for every resolved ACTIVE
prediction (RISE/FALL in the top/bottom decile) it records whether the call
was right, and for every Miss why it failed, using a deterministic priority
classifier:

  1. POST_SIGNAL_FILING_SHOCK - a material NSE filing landed inside the
     holding window [entry_open_date, exit_open_date] (kev-4b scored when
     Ollama is up; explicit fallback otherwise);
  2. SECTOR_MACRO_WAVE - the raw move went against the call but the sector
     median moved >= 2% the same way while excess return was smaller or
     right-way (the stock followed its sector, the call fought the wave);
  3. IGNORED_CONTEXT_WARNING - the decision row already carried a caution
     tag (JUSTIFIED_DOWN on a RISE, UNJUSTIFIED_SPIKE, Kev-negative, or a
     warned UI verdict);
  4. SLOW_BLEED_OR_REBOUND_FAIL - the top driver was a pullback/rebound
     feature and price kept trending against the call;
  5. MARKET_NOISE - a small miss with no filing, wave or warning.

Writes results/live_post_mortem.json (and per-variant API files consumed by
/dashboard/v2/live/post-mortem). Never writes to a ledger.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from ..config import ROOT

LEDGER_A = ROOT / "results" / "live_shadow_ledger.parquet"
LEDGER_B = ROOT / "results" / "live_shadow_ledger_v22b.parquet"
OUT = ROOT / "results" / "live_post_mortem.json"
OUT_A = ROOT / "results" / "live_post_mortem_a.json"
OUT_B = ROOT / "results" / "live_post_mortem_b.json"
ANNOUNCEMENTS = ROOT / "data" / "v24" / "announcements_nifty200.parquet"
OLLAMA_BASE = "http://localhost:11434"
MODEL_TAG = "kev-4b"

REASONS = ["POST_SIGNAL_FILING_SHOCK", "SECTOR_MACRO_WAVE",
           "IGNORED_CONTEXT_WARNING", "SLOW_BLEED_OR_REBOUND_FAIL",
           "MARKET_NOISE"]
REBOUND_DRIVERS = {"dist_from_52w_high", "max_dd_60d", "ret_5d_vol_xs_z",
                   "ret_5d_vol", "ret_5d_vol_sec_z"}


# --------------------------------------------------------------------------- #
# UI verdict (mirrors the frontend SetupVerdict rules, read-only recomputation)
# --------------------------------------------------------------------------- #
def ui_verdict(side: str, alignment: str | None, flow_tag: str | None,
               kev_direction: str | None) -> str:
    kev_negative = kev_direction in ("mildly_negative", "strongly_negative")
    if side == "RISE":
        if alignment == "ALIGNED_UP":
            if flow_tag == "UNJUSTIFIED_SPIKE":
                return "Stretched · Watch"
            if flow_tag == "JUSTIFIED_DOWN" or kev_negative:
                return "Oversold · Check Risk"
            return "Clean Bullish"
        return "Short-Term Bounce"
    if alignment == "ALIGNED_DOWN":
        if flow_tag == "JUSTIFIED_DOWN":
            return "Strong Avoid"
        return "Bearish Aligned"
    return "Short-Term Pullback"


def _flow_tag(row: pd.Series, tag_map: dict[tuple[str, str], str] | None = None,
              symbol: str | None = None, decision: Any = None) -> str | None:
    if "flow_tag" in row and isinstance(row["flow_tag"], str) and row["flow_tag"]:
        return row["flow_tag"]
    if tag_map and symbol and decision is not None and pd.notna(decision):
        return tag_map.get((str(symbol), str(pd.Timestamp(decision).date())))
    return None


def _flow_tag_map() -> dict[tuple[str, str], str]:
    """Decision-date flow tags recomputed from the frozen v2.1 rule.

    Variant B ledger rows never stored flow_tag (it is a read-only context
    overlay computed at score time from the feature frame). Recomputing from
    the live-runnable feature history reproduces the same tag the runner
    attached on that date for the rows within its window.
    """
    try:
        from ..features import v21_justification as J
        from . import score_live as S

        frame, _stats = S.live_feature_frame()
        if "sector" not in frame.columns:
            frame["sector"] = frame["symbol"].map(S.V3.load_sector_map())
        frame = J.build(frame)
        frame["flow_tag"] = J.tag(frame)
        out: dict[tuple[str, str], str] = {}
        for rec in frame[["session", "symbol", "flow_tag"]].to_dict(orient="records"):
            out[(str(rec["symbol"]),
                 str(pd.Timestamp(rec["session"]).date()))] = str(rec["flow_tag"])
        return out
    except Exception:                                        # noqa: BLE001
        return {}


def _top_driver_slug(row: pd.Series, side: str) -> str | None:
    for col in (("h5_top_drivers", "drivers") if side in ("RISE", "FALL")
                else ("drivers", "h5_top_drivers")):
        if col in row:
            val = row[col]
            try:
                seq = list(val) if val is not None else []
            except TypeError:
                seq = []
            if seq:
                first = seq[0]
                if isinstance(first, dict) and first.get("feature"):
                    return str(first["feature"])
    return None


# --------------------------------------------------------------------------- #
# announcement shock lookup
# --------------------------------------------------------------------------- #
def _kev_available(session: requests.Session) -> bool:
    try:
        r = session.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
        r.raise_for_status()
        return any(m.get("name", "").startswith(MODEL_TAG)
                   for m in r.json().get("models", []))
    except Exception:                                        # noqa: BLE001
        return False


def _decision_dates(published_utc: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    ist = pd.to_datetime(published_utc) + pd.Timedelta(hours=5, minutes=30)
    pos = np.searchsorted(cal.to_numpy(), ist.dt.normalize().to_numpy(), side="left")
    after_close = ((ist.dt.time > pd.Timestamp("15:30").time())
                   & ist.dt.normalize().isin(cal)).to_numpy(dtype=int)
    pos = pos + after_close
    out = pd.Series(pd.NaT, index=published_utc.index, dtype="datetime64[ns]")
    valid = (pos >= 0) & (pos < len(cal))
    out.loc[valid] = cal.to_numpy()[pos[valid]]
    return out


def _is_material_candidate(subject: str, text: str) -> bool:
    """Frozen v2.4 boilerplate filter: routine filings are never shocks."""
    from ..data import filing_filter as FF

    keep, _reason = FF.classify(subject, text)
    return bool(keep)


class ShockIndex:
    """Post-signal filing shocks per symbol, scored (or explicitly un-scored)."""

    def __init__(self, announcements: pd.DataFrame | None = None,
                 calendar: pd.DatetimeIndex | None = None,
                 session: requests.Session | None = None,
                 score_with_kev: bool = True):
        self.session = session or requests.Session()
        self.available = score_with_kev and _kev_available(self.session)
        self.by_symbol: dict[str, pd.DataFrame] = {}
        if announcements is None and ANNOUNCEMENTS.exists():
            announcements = pd.read_parquet(ANNOUNCEMENTS)
        # December 2026 holding windows postdate the backfill plane by a year:
        # fetch the live feeds for recent windows and merge them in.
        if announcements is not None and len(announcements):
            try:
                recent_max = pd.to_datetime(announcements["decision_date"]).max()
                if recent_max < pd.Timestamp("2026-01-01"):
                    live = _fetch_live_announcements(_window_symbols())
                    if len(live):
                        announcements = pd.concat([announcements, live],
                                                  ignore_index=True)
            except Exception:                                # noqa: BLE001
                pass
        if announcements is not None and len(announcements):
            ann = announcements.copy()
            if calendar is None:
                cal_raw = pd.read_parquet(
                    ROOT / "data" / "reference" / "trading_calendar.parquet")
                calendar = pd.DatetimeIndex(
                    pd.to_datetime(cal_raw.iloc[:, 0])).tz_localize(None)
                # live sessions beyond the frozen calendar end ride along
                self._extra = _live_sessions()
                calendar = calendar.append(
                    self._extra[~self._extra.isin(calendar)]).sort_values()
            else:
                self._extra = pd.DatetimeIndex([])
            ann["decision_date"] = _decision_dates(
                pd.to_datetime(ann["published_utc"]), calendar)
            ann = ann[ann["decision_date"].notna()]
            for sym, g in ann.groupby("symbol"):
                self.by_symbol[str(sym)] = g.sort_values("decision_date")

    def shock(self, symbol: str, entry: pd.Timestamp, exit_: pd.Timestamp,
              cache: dict[str, Any]) -> dict[str, Any] | None:
        frame = self.by_symbol.get(symbol)
        if frame is None:
            return None
        win = frame[(frame["decision_date"] >= entry)
                    & (frame["decision_date"] <= exit_)]
        if len(win):
            win = win[[_is_material_candidate(str(s or ""), str(t or ""))
                       for s, t in zip(win["subject"], win["text"])]]
        if not len(win):
            return None
        latest = win.iloc[-1]
        article_id = str(latest.get("article_id"))
        if article_id in cache:
            scored = dict(cache[article_id])
        elif self.available:
            try:
                from ..data import kev_scoring as KEV

                ans = KEV.score_text(
                    self.session,
                    f"{latest.get('subject') or ''}. {latest.get('text') or ''}")
                scored = {
                    "kev_direction": ans.get("catalyst_direction"),
                    "materiality": (round(float(ans["materiality_prob"]), 3)
                                    if ans.get("materiality_prob") is not None else None),
                    "catalyst_type": ans.get("catalyst_type"),
                    "kev_status": "SCORED",
                }
            except Exception as exc:                         # noqa: BLE001
                scored = {"kev_direction": None, "materiality": None,
                          "catalyst_type": None, "kev_status": "KEV_OFFLINE",
                          "error": str(exc)[:120]}
            cache[article_id] = scored
        else:
            scored = {"kev_direction": None, "materiality": None,
                      "catalyst_type": None, "kev_status": "KEV_OFFLINE"}
        return {"filing_date": str(pd.Timestamp(latest["decision_date"]).date()),
                "headline": str(latest.get("subject") or "")[:160],
                **scored}


def _fetch_live_announcements(symbols: list[str]) -> pd.DataFrame:
    """Fresh NSE announcements for the holding-window symbols (read-only fetch).

    The backfilled plane ends 2025-11-28, so December 2026 windows would
    otherwise always read empty. Fetches each symbol's current announcement
    feed, keeps only filings decided within the last 45 sessions, and returns
    them in the backfill plane's shape. Any failure degrades to an empty
    frame (shocks simply stay unattached, never fabricated).
    """
    try:
        from ..data import announcements as ANN

        session = ANN._session()
        frames: list[pd.DataFrame] = []
        for sym in symbols:
            try:
                payload = ANN.fetch_symbol_announcements(sym, session)
                frame = ANN.parse_announcements(payload, f"{sym}.NS")
                if len(frame):
                    frames.append(frame)
            except Exception:                                # noqa: BLE001
                continue
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        out["symbol"] = out["symbol"].astype(str).str.replace(".NS", "", regex=False)
        return out
    except Exception:                                        # noqa: BLE001
        return pd.DataFrame()


def _window_symbols() -> list[str]:
    """Symbols with resolved active windows in Dec 2026 (shock-scan scope)."""
    syms: set[str] = set()
    for path in (LEDGER_A, LEDGER_B):
        if path.exists():
            try:
                frame = pd.read_parquet(path, columns=["symbol", "decision_date"])
                frame = frame[pd.to_datetime(frame["decision_date"])
                              >= pd.Timestamp("2026-12-01")]
                syms.update(frame["symbol"].astype(str).unique().tolist())
            except Exception:                                # noqa: BLE001
                continue
    return sorted(syms)


def _live_sessions() -> pd.DatetimeIndex:
    try:
        ohlcv = pd.read_parquet(ROOT / "data" / "v2" / "live" / "ohlcv.parquet",
                                columns=["session"])
        return pd.DatetimeIndex(sorted(
            pd.to_datetime(ohlcv["session"]).dt.normalize().unique()))
    except Exception:                                        # noqa: BLE001
        return pd.DatetimeIndex([])


# --------------------------------------------------------------------------- #
# classification
# --------------------------------------------------------------------------- #
def classify_miss(row: dict[str, Any], sector_ret: float | None,
                  shock: dict[str, Any] | None) -> tuple[str, str]:
    """Priority classifier returning (reason, one-line plain-English why)."""
    side = row["side"]
    r_raw = row["r_raw"]
    y_exc = row["y_excess"]
    if shock:
        mat = shock.get("materiality")
        if shock.get("kev_status") == "SCORED" and mat is not None and mat < 0.5:
            pass                       # scored but immaterial: not a shock
        else:
            kev = shock.get("kev_direction")
            return ("POST_SIGNAL_FILING_SHOCK",
                    f"A material filing landed {shock['filing_date']}: "
                    f"{shock['headline']}"
                    + (f" (Kev: {kev})" if kev else "")[:200])
    if sector_ret is not None and abs(sector_ret) >= 0.02:
        # stock raw against the call, sector median sharply the same way,
        # excess smaller or right-way: the wave, not the stock, decided it
        if side == "RISE" and sector_ret < 0 and r_raw < 0 and (y_exc is None or y_exc > r_raw):
            return ("SECTOR_MACRO_WAVE",
                    f"Its sector fell {abs(sector_ret) * 100:.1f}% with it — the call fought a market wave.")
        if side == "FALL" and sector_ret > 0 and r_raw > 0 and (y_exc is None or y_exc < r_raw):
            return ("SECTOR_MACRO_WAVE",
                    f"Its sector rose {abs(sector_ret) * 100:.1f}% with it — the call fought a market wave.")
    if row.get("warned"):
        detail = []
        if row.get("flow_tag") == "JUSTIFIED_DOWN" and side == "RISE":
            detail.append("delivery confirmed selling into a Rise call")
        if row.get("flow_tag") == "UNJUSTIFIED_SPIKE":
            detail.append("the rise had no delivery/volume confirmation")
        if row.get("kev_direction") in ("mildly_negative", "strongly_negative"):
            detail.append("recent Kev filing read negative")
        if row.get("verdict") in ("Oversold · Check Risk", "Stretched · Watch"):
            detail.append(f"the setup was flagged “{row['verdict']}”")
        return ("IGNORED_CONTEXT_WARNING",
                "Warning was visible before the trade: "
                + ("; ".join(d for d in detail if d) or "caution tag present") + ".")
    driver = row.get("top_driver_slug")
    if driver in REBOUND_DRIVERS:
        return ("SLOW_BLEED_OR_REBOUND_FAIL",
                "The bet leaned on a pullback/rebound signal and price kept "
                "trending the other way.")
    if r_raw is not None and abs(r_raw) < 0.015:
        return ("MARKET_NOISE",
                "Small miss with no filing, sector wave or warning flag.")
    return ("MARKET_NOISE",
            "No filing, sector wave or warning explains this miss.")


def _driver_plain(slug: str | None) -> str:
    if not slug:
        return "No driver stored"
    known = {
        "dist_from_52w_high": "Pullback from 52W high",
        "max_dd_60d": "60-day drawdown rebound",
        "ret_5d_vol_xs_z": "5-day momentum reversal",
        "ret_5d_vol": "5-day momentum",
        "ret_5d_vol_sec_z": "5-day sector-relative momentum",
        "ret_20d_vol_xs_z": "20-day relative strength",
        "ret_20d_vol_sec_z": "20-day sector-relative strength",
        "ret_60d_vol_xs_z": "60-day relative strength",
        "ret_60d_vol_sec_z": "60-day sector-relative strength",
        "deliv_per_z20": "Delivery volume surge",
        "amihud_z60": "Tightening liquidity",
        "amihud_20d": "Trading liquidity",
        "sigma_20_xs_z": "Elevated 20D volatility",
        "sigma_20_sec_z": "Volatility vs sector peers",
        "sigma_20": "20-day volatility",
        "sigma_60": "60-day volatility",
        "log_turnover_z20": "Turnover rising vs its own history",
        "ret_252_20_vol_xs_z": "Long-term relative strength",
        "ret_252_20_vol": "Long-term trend",
        "dist_from_sma_50": "Distance from 50-day average",
        "dist_from_sma_200": "Distance from 200-day average",
        "nifty_ret_60d": "Market-wide 60-day trend",
        "signed_deliv_shock_5d": "Delivery shock (5D)",
        "vol_ratio_20_60": "Recent volatility pickup",
        "sigma_5": "5-day volatility",
        "downside_vol_20": "Downside volatility",
        "atr_pct_14": "Daily trading range",
        "overnight_gap_z20": "Overnight gap pattern",
        "ret_1d_vol": "1-day move",
    }
    if slug in known:
        return known[slug]
    s = slug
    for suffix in ("_xs_z", "_z20", "_z60", "_vol_xs_z", "_vol"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    text = " ".join(s.split("_"))
    return text[:1].upper() + text[1:]


# --------------------------------------------------------------------------- #
# autopsy build
# --------------------------------------------------------------------------- #
def _driver_lookup() -> dict[str, dict[str, Any]]:
    """Per-symbol drivers from the staged Variant A predictions parquet.

    Variant B ledger rows never stored attribution (they were scored by the
    challenger path); the same cross-section's Variant A parquet does, keyed
    by symbol for the latest decision date. Read-only enrichment only.
    """
    path = ROOT / "results" / "live_latest_predictions.parquet"
    if not path.exists():
        return {}
    try:
        frame = pd.read_parquet(path)
    except Exception:                                        # noqa: BLE001
        return {}
    out: dict[str, dict[str, Any]] = {}
    for rec in frame.to_dict(orient="records"):
        sym = str(rec.get("symbol"))
        entry: dict[str, Any] = {}
        for col in ("drivers", "h5_top_drivers"):
            val = rec.get(col)
            try:
                seq = list(val) if val is not None else []
            except TypeError:
                seq = []
            if seq and isinstance(seq[0], dict):
                entry[col] = seq
        if entry:
            out[sym] = entry
    return out


def _frame_rows(ledger: pd.DataFrame, variant: str,
                driver_lookup: dict[str, dict[str, Any]] | None = None,
                flow_tags: dict[tuple[str, str], str] | None = None
                ) -> list[dict[str, Any]]:
    cols = {
        "a": {"signal": "signal_5d", "score": "score_5d",
              "res": "resolved_h5", "r": "r_raw_h5", "y": "y_excess_h5"},
        "b": {"signal": "signal_5d_b", "score": "score_5d_b",
              "res": "resolved_h5", "r": "r_raw_h5", "y": "y_excess_h5"},
    }[variant]
    if cols["signal"] not in ledger.columns or cols["res"] not in ledger.columns:
        return []
    done = ledger[ledger[cols["res"]].fillna(False).astype(bool)].copy()
    done = done[done[cols["signal"]].isin(["RISE", "FALL"])]
    for c in ("decision_date", "entry_open_date", "exit_open_date_h5"):
        if c in done.columns:
            done[c] = pd.to_datetime(done[c]).dt.normalize()
    # sector median raw return per (decision_date, sector) over resolved rows
    sector_med: dict[tuple[str, str], float] = {}
    if cols["r"] in ledger.columns:
        led = ledger.copy()
        if cols["res"] in led.columns:
            led = led[led[cols["res"]].fillna(False).astype(bool)]
        led["decision_date"] = pd.to_datetime(led["decision_date"]).dt.normalize()
        for (d, sec), g in led.groupby([led["decision_date"].dt.date, "sector"]):
            sector_med[(str(d), str(sec))] = float(
                pd.to_numeric(g[cols["r"]], errors="coerce").median())

    out: list[dict[str, Any]] = []
    for _idx, row in done.iterrows():
        side = str(row[cols["signal"]])
        r_raw = row.get(cols["r"])
        y_exc = row.get(cols["y"])
        dec = row.get("decision_date")
        sec = str(row.get("sector") or "")
        correct = bool(
            (side == "RISE" and y_exc is not None and pd.notna(y_exc) and y_exc > 0)
            or (side == "FALL" and y_exc is not None and pd.notna(y_exc) and y_exc < 0))
        flow = _flow_tag(row, flow_tags, str(row.get("symbol")), row.get("decision_date"))
        alignment = str(row.get("alignment") or row.get("alignment_b") or "") or None
        verdict = ui_verdict(side, alignment, flow, None)
        if driver_lookup:
            extra = driver_lookup.get(str(row.get("symbol"))) or {}
            merged = dict(row)
            for col, seq in extra.items():
                if col not in merged or merged.get(col) is None:
                    merged[col] = seq
            try:
                if not list(merged.get("drivers") or []):
                    pass
            except TypeError:
                pass
            row = pd.Series(merged)
        score = row.get(cols["score"]) if cols["score"] in row else None
        out.append({
            "variant": variant,
            "decision_date": str(pd.Timestamp(dec).date()) if pd.notna(dec) else None,
            "entry_date": str(pd.Timestamp(row["entry_open_date"]).date())
            if "entry_open_date" in row and pd.notna(row["entry_open_date"]) else None,
            "exit_date": str(pd.Timestamp(row["exit_open_date_h5"]).date())
            if "exit_open_date_h5" in row and pd.notna(row["exit_open_date_h5"]) else None,
            "symbol": str(row.get("symbol")),
            "sector": sec or None,
            "side": side,
            "signal": side,
            "score": None if score is None or (isinstance(score, float) and np.isnan(score)) else float(score),
            "actual_return_pct": None if r_raw is None or pd.isna(r_raw) else float(r_raw * 100),
            "r_raw": None if r_raw is None or pd.isna(r_raw) else float(r_raw),
            "y_excess": None if y_exc is None or pd.isna(y_exc) else float(y_exc),
            "sector_ret": sector_med.get((str(pd.Timestamp(dec).date()), sec)),
            "outcome": "Hit" if correct else "Miss",
            "correct": correct,
            "flow_tag": flow,
            "verdict": verdict,
            "top_driver_slug": _top_driver_slug(row, side),
            "top_driver": _driver_plain(_top_driver_slug(row, side)),
        })
    return out


def _summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    hits = [r for r in records if r["correct"]]
    misses = [r for r in records if not r["correct"]]
    def _shocky(r: dict[str, Any]) -> bool:
        s = r.get("post_signal_shock")
        if not s:
            return False
        if s.get("kev_status") == "SCORED" and s.get("materiality") is not None \
                and s["materiality"] < 0.5:
            return False
        return True

    normal = [r for r in records if not _shocky(r)]
    def rate(rows: list[dict[str, Any]]) -> float | None:
        return round(100.0 * sum(r["correct"] for r in rows) / len(rows), 2) if rows else None

    # records keep actual_return_pct (r_raw is popped before summarising)
    def mean_bps_pct(rows: list[dict[str, Any]]) -> float | None:
        vals = [r["actual_return_pct"] for r in rows
                if r.get("actual_return_pct") is not None]
        return round(float(np.mean(vals) * 100.0), 1) if vals else None

    # daily rank IC over resolved dates (score vs excess)
    ics: list[float] = []
    by_date: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_date.setdefault(str(r["decision_date"]), []).append(r)
    for _d, rows in by_date.items():
        pairs = [(r["score"], r["y_excess"]) for r in rows
                 if r["score"] is not None and r["y_excess"] is not None]
        if len(pairs) >= 20:
            s = pd.Series([p[0] for p in pairs])
            y = pd.Series([p[1] for p in pairs])
            ic = float(s.rank().corr(y.rank()))
            if np.isfinite(ic):
                ics.append(ic)
    shock_rows = len(records) - len(normal)
    verdict_groups: dict[str, Any] = {}
    for label, rows in (
            ("clean_vs_strong", [r for r in records if r["verdict"] in ("Clean Bullish", "Strong Avoid")]),
            ("warned", [r for r in records if r["verdict"] in ("Oversold · Check Risk", "Stretched · Watch")]),
            ("other", [r for r in records if r["verdict"] not in
                        ("Clean Bullish", "Strong Avoid", "Oversold · Check Risk", "Stretched · Watch")])):
        verdict_groups[label] = {"rows": len(rows),
                                 "correct": int(sum(r["correct"] for r in rows)),
                                 "hit_rate_pct": rate(rows)}
    blame: dict[str, dict[str, int]] = {}
    for r in records:
        b = blame.setdefault(r["top_driver"], {"hits": 0, "misses": 0})
        b["hits" if r["correct"] else "misses"] += 1
    reason_counts = {reason: 0 for reason in REASONS}
    for m in misses:
        reason_counts[m["reason"]] = reason_counts.get(m["reason"], 0) + 1
    return {
        "total_resolved_active": len(records),
        "correct_count": len(hits),
        "wrong_count": len(misses),
        "hit_rate_pct": rate(records),
        "all_days_hit_rate_pct": rate(records),
        "normal_days_hit_rate_pct": rate(normal),
        "normal_days_rows": len(normal),
        "shock_days_rows": shock_rows,
        "mean_hit_return_bps": mean_bps_pct(hits),
        "mean_miss_return_bps": mean_bps_pct(misses),
        "rank_ic": round(float(np.mean(ics)), 4) if ics else None,
        "rank_ic_days": len(ics),
        "verdict_breakdown": verdict_groups,
        "miss_reason_counts": reason_counts,
        "driver_blame": dict(sorted(blame.items(),
                                    key=lambda kv: -(kv[1]["hits"] + kv[1]["misses"]))),
        "decision_dates": sorted({str(r["decision_date"]) for r in records}),
    }


def build_variant(ledger_path: Path, variant: str,
                  shocks: ShockIndex | None = None,
                  cache: dict[str, Any] | None = None) -> dict[str, Any]:
    if not ledger_path.exists():
        return {"variant": variant, "generated_at": datetime.now(timezone.utc).isoformat(),
                "summary": _summarise([]), "records": [], "note": "ledger absent"}
    ledger = pd.read_parquet(ledger_path)
    records = _frame_rows(ledger, variant,
                          _driver_lookup() if variant == "b" else None,
                          _flow_tag_map())
    shocks = shocks or ShockIndex()
    cache = cache if cache is not None else {}
    for rec in records:
        shock = None
        if rec["entry_date"] and rec["exit_date"]:
            shock = shocks.shock(rec["symbol"], pd.Timestamp(rec["entry_date"]),
                                 pd.Timestamp(rec["exit_date"]), cache)
        rec["post_signal_shock"] = shock
        if shock and shock.get("kev_direction"):
            rec["kev_direction"] = shock["kev_direction"]
            rec["verdict"] = ui_verdict(rec["side"],
                                         "ALIGNED_UP" if rec["verdict"] == "Clean Bullish" else
                                         "ALIGNED_DOWN" if rec["verdict"] in ("Strong Avoid", "Bearish Aligned") else None,
                                         rec["flow_tag"], shock["kev_direction"])
        rec["warned"] = bool(
            (rec["flow_tag"] == "JUSTIFIED_DOWN" and rec["side"] == "RISE")
            or rec["flow_tag"] == "UNJUSTIFIED_SPIKE"
            or rec.get("kev_direction") in ("mildly_negative", "strongly_negative")
            or rec["verdict"] in ("Oversold · Check Risk", "Stretched · Watch"))
        if not rec["correct"]:
            reason, why = classify_miss(rec, rec.get("sector_ret"), shock)
            rec["reason"] = reason
            rec["why"] = why
        else:
            rec["reason"] = None
            rec["why"] = "Called correctly."
        rec.pop("r_raw", None)
        rec.pop("sector_ret", None)
        rec.pop("warned", None)
    # re-derive kept fields used by classify output for display columns
    summary = _summarise(records)
    hits_sorted = sorted((r for r in records if r["correct"]),
                         key=lambda r: -(r["actual_return_pct"] or 0))
    miss_sorted = sorted((r for r in records if not r["correct"]),
                         key=lambda r: (r["actual_return_pct"] or 0))
    return {
        "variant": variant,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "records": records,
        "top_hits": hits_sorted[:5],
        "top_misses": miss_sorted[:5],
        "note": ("Post-signal shocks exclude rows from normal_days_hit_rate_pct; "
                 "Kev direction is attached only when the local model answered."),
    }


def main() -> dict[str, Any]:
    shocks = ShockIndex()
    cache: dict[str, Any] = {}
    a = build_variant(LEDGER_A, "a", shocks, cache)
    b = build_variant(LEDGER_B, "b", shocks, cache)
    payload = {"generated_at": datetime.now(timezone.utc).isoformat(),
               "variants": {"a": a, "b": b}}
    OUT.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    OUT_A.write_text(json.dumps(a, indent=2, default=str), encoding="utf-8")
    OUT_B.write_text(json.dumps(b, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"a": a["summary"], "b": b["summary"]}, indent=2, default=str))
    return payload


if __name__ == "__main__":
    main()

"""M8: read-only justification context for the highlighted live names.

Two overlays are computed for the Top-15 risers, Top-15 fallers and Top-15
portfolio names of the live book, and NEITHER ever alters a score, a rank or
a weight - they are context pills on artefacts that already exist:

  * the v2.1 flow-justification tag (`JUSTIFIED_UP`, `UNJUSTIFIED_SPIKE`,
    `UNJUSTIFIED_DIP`, `JUSTIFIED_DOWN`, `NEUTRAL`), computed by the frozen
    `stockml.features.v21_justification` rule on the scored frame;
  * an optional Kev-4B catalyst pill: NSE announcements decided in the last
    five trading sessions for those highlighted symbols only, scored with
    the local `kev-4b` SystemOne endpoint. Ollama off, model absent, fetch
    failure or no filing degrade to explicit `KEV_OFFLINE` /
    `NO_RECENT_FILING` pills - the context layer can never fail the run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from ..config import ROOT
from ..features import v21_justification as J

CACHE_PATH = ROOT / "results" / "live_kev_context_cache.json"
OLLAMA_BASE = "http://localhost:11434"
MODEL_TAG = "kev-4b"
WINDOW_SESSIONS = 5


# --------------------------------------------------------------------------- #
# flow-justification tags (frozen v2.1 rule)
# --------------------------------------------------------------------------- #
def flow_tags(scored: pd.DataFrame, symbols: list[str],
              as_of: pd.Timestamp) -> dict[str, str]:
    """v2.1 tags for `symbols` on the decision date, from the scored frame.

    Any missing input column degrades the whole map to NEUTRAL rather than
    raising: the tag is read-only context and must never break a live run.
    """
    need = ["ret_5d_vol", "deliv_per_z20", "log_turnover_z20"]
    if any(c not in scored.columns for c in need):
        return {s: "NEUTRAL" for s in symbols}
    frame = scored.copy()
    if "sector" not in frame.columns:
        from ..features import v2_features as V3

        frame["sector"] = frame["symbol"].map(V3.load_sector_map())
    for c in ("ret_20d_vol", "dist_from_52w_high", "sigma_20", "ret_1d_vol",
              "close"):
        if c not in frame.columns:
            frame[c] = np.nan
    try:
        frame = J.build(frame)
        frame["flow_tag"] = J.tag(frame)
    except Exception:                                        # noqa: BLE001
        return {s: "NEUTRAL" for s in symbols}
    today = frame[pd.to_datetime(frame["session"]).dt.normalize()
                  == pd.Timestamp(as_of)]
    got = dict(zip(today["symbol"].astype(str), today["flow_tag"].astype(str)))
    return {s: got.get(s, "NEUTRAL") for s in symbols}


# --------------------------------------------------------------------------- #
# Kev catalyst context (last 5 sessions, highlighted symbols only)
# --------------------------------------------------------------------------- #
def _decision_dates(published_utc: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    """First session a filing could be traded on (v2.4 rule, live calendar)."""
    ist = pd.to_datetime(published_utc) + pd.Timedelta(hours=5, minutes=30)
    pos = np.searchsorted(cal.to_numpy(), ist.dt.normalize().to_numpy(), side="left")
    after_close = ((ist.dt.time > pd.Timestamp("15:30").time())
                   & ist.dt.normalize().isin(cal)).to_numpy(dtype=int)
    pos = pos + after_close
    out = pd.Series(pd.NaT, index=published_utc.index, dtype="datetime64[ns]")
    valid = (pos >= 0) & (pos < len(cal))
    out.loc[valid] = cal.to_numpy()[pos[valid]]
    return out


def _kev_available(session: requests.Session, timeout: float = 3.0) -> bool:
    try:
        r = session.get(f"{OLLAMA_BASE}/api/tags", timeout=timeout)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        return any(n.startswith(MODEL_TAG) for n in names)
    except Exception:                                        # noqa: BLE001
        return False


def _load_cache() -> dict[str, Any]:
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:                                        # noqa: BLE001
        return {}


def _save_cache(cache: dict[str, Any]) -> None:
    try:
        from ..utils.io import atomic_write_json

        atomic_write_json(CACHE_PATH, cache)
    except Exception:                                        # noqa: BLE001
        pass


def _offline_pill(headline: str | None = None) -> dict[str, Any]:
    return {"status": "KEV_OFFLINE", "direction": None, "materiality": None,
            "catalyst_type": None, "headline": headline}


def _score_pill(session: requests.Session, subject: str, text: str,
                cache: dict[str, Any], article_id: str) -> dict[str, Any]:
    if article_id in cache:
        return dict(cache[article_id])
    from ..data import kev_scoring as KEV

    ans = KEV.score_text(session, f"{subject}. {text}")
    pill = {
        "status": "SCORED",
        "direction": ans.get("catalyst_direction"),
        "materiality": (round(float(ans["materiality_prob"]), 3)
                        if ans.get("materiality_prob") is not None else None),
        "catalyst_type": ans.get("catalyst_type"),
        "headline": (subject or "")[:140] or None,
    }
    cache[article_id] = pill
    return pill


def kev_context(symbols: list[str], as_of: pd.Timestamp,
                sessions: pd.DatetimeIndex, enabled: bool = True,
                session: requests.Session | None = None,
                fetch: bool = True) -> dict[str, dict[str, Any]]:
    """One catalyst pill per symbol from its latest filing in the last 5 sessions.

    Statuses: `SCORED` (kev-4b answered), `NO_RECENT_FILING`, or
    `KEV_OFFLINE` (Ollama/model/fetch unavailable - explicit, never silent).
    """
    as_of = pd.Timestamp(as_of)
    window = pd.DatetimeIndex([s for s in sessions if s <= as_of])[-WINDOW_SESSIONS:]
    if not len(window):
        return {s: {"status": "NO_RECENT_FILING", "direction": None,
                    "materiality": None, "catalyst_type": None,
                    "headline": None} for s in symbols}
    lo = window[0]
    from ..data import announcements as ANN

    # the warmed-up NSE session (cookies + headers): a bare Session is
    # refused by the announcements endpoint and every pill degrades offline
    sess = session or ANN._session()
    available = enabled and _kev_available(sess)
    cache = _load_cache()
    dirty = False
    out: dict[str, dict[str, Any]] = {}

    from ..data import announcements as ANN

    for sym in symbols:
        pill: dict[str, Any] | None = None
        headline: str | None = None
        try:
            if fetch:
                frame = ANN.parse_announcements(
                    _fetch_payload(sess, sym), f"{sym}.NS")
            else:
                frame = pd.DataFrame()
            if len(frame):
                frame["decision_date"] = _decision_dates(
                    pd.to_datetime(frame["published_utc"]), sessions)
                recent = frame[(frame["decision_date"] >= lo)
                               & (frame["decision_date"] <= as_of)]
                if len(recent):
                    latest = recent.sort_values("published_utc").iloc[-1]
                    headline = str(latest.get("subject") or "")[:140] or None
                    article_id = str(latest.get("article_id"))
                    if not available:
                        pill = _offline_pill(headline)
                    else:
                        before = len(cache)
                        pill = _score_pill(sess, str(latest.get("subject") or ""),
                                           str(latest.get("text") or ""),
                                           cache, article_id)
                        dirty = dirty or len(cache) != before
        except Exception:                                    # noqa: BLE001
            pill = _offline_pill(headline)
        if pill is None:
            pill = {"status": "NO_RECENT_FILING", "direction": None,
                    "materiality": None, "catalyst_type": None,
                    "headline": None}
        out[sym] = pill
    if dirty:
        _save_cache(cache)
    return out


def _fetch_payload(sess: requests.Session, symbol: str) -> list[dict[str, Any]]:
    from ..data import announcements as ANN

    r = sess.get(ANN.URL.format(symbol=symbol), timeout=30,
                 headers={"Referer": "https://www.nseindia.com/"})
    r.raise_for_status()
    payload = r.json()
    if not isinstance(payload, list):
        raise RuntimeError(f"unexpected announcements payload for {symbol}")
    return payload


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
def highlighted_context(scored: pd.DataFrame, payload: pd.DataFrame,
                        as_of: pd.Timestamp, sessions: pd.DatetimeIndex,
                        with_kev: bool = True, fetch: bool = True,
                        session: requests.Session | None = None
                        ) -> dict[str, Any]:
    """Flow tags + catalyst pills for risers/fallers/portfolio names.

    `payload` is the Variant B live payload (rank_b / rank_5d_b orderings).
    The context is keyed by symbol and also returned as the three lists the
    UI renders, each row carrying its pills. Nothing here writes to the
    payload's score/rank columns.
    """
    risers = (payload.sort_values("rank_5d_b").head(15)["symbol"].tolist()
              if "rank_5d_b" in payload.columns else [])
    fallers = (payload.sort_values("rank_5d_b", ascending=False).head(15)["symbol"].tolist()
               if "rank_5d_b" in payload.columns else [])
    book = payload.sort_values("rank_b").head(15)["symbol"].tolist()
    symbols = list(dict.fromkeys(risers + fallers + book))

    tags = flow_tags(scored, symbols, pd.Timestamp(as_of))
    pills = kev_context(symbols, pd.Timestamp(as_of), sessions,
                        enabled=with_kev, session=session, fetch=fetch)

    by_symbol = {s: {"flow_tag": tags.get(s, "NEUTRAL"),
                     "catalyst_context": pills.get(s)} for s in symbols}

    def rows(syms: list[str], rank_col: str) -> list[dict[str, Any]]:
        out = []
        for s in syms:
            r = payload[payload["symbol"] == s]
            row = {"symbol": s,
                   "flow_tag": by_symbol[s]["flow_tag"],
                   "catalyst_context": by_symbol[s]["catalyst_context"]}
            if len(r):
                rec = r.iloc[0]
                row[rank_col] = int(rec[rank_col]) if rank_col in rec else None
                if "score_5d_b" in rec and rank_col == "rank_5d_b":
                    row["score_5d"] = float(rec["score_5d_b"])
                if "signal_5d_b" in rec and rank_col == "rank_5d_b":
                    row["signal_5d"] = str(rec["signal_5d_b"])
                if "sector" in rec:
                    row["sector"] = str(rec["sector"])
            out.append(row)
        return out

    return {"by_symbol": by_symbol,
            "top_risers": rows(risers, "rank_5d_b"),
            "top_fallers": rows(fallers, "rank_5d_b"),
            "top15_portfolio": rows(book, "rank_b"),
            "note": ("read-only context overlays; they never alter Variant "
                     "B's score, rank or weights")}

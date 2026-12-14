"""v2.4 standalone Kev event sleeve: polarity, decay aggregation, shock veto.

The sleeve is deliberately *separate* from Variant B's 43-feature ridge: sparse
event columns concatenated into a dense model would dilute its weights on the
99% of rows with no filing, which is the M6.5/v2.3 lesson. Instead each filing
becomes one interpretable number,

    filing_polarity = materiality * (E[direction] + 0.5 * (E[surprise] - 3))
                      - 1.5 * governance_risk

decayed forward per symbol (half-lives 3d for h=5, 10d for h=20, capped at a
20-session lookback), and only then - in the ablation - blended at the top
level on event-active rows. Non-event rows keep the pure Variant B score, so
the blend cannot dilute what it does not touch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT

LEDGER = ROOT / "data" / "v24" / "kev_event_ledger.parquet"
TRUNCATION_TOL = 1e-12
LOOKBACK_SESSIONS = 20
HALF_LIVES = {5: 3.0, 20: 10.0}
SHOCK_GOVERNANCE = 0.70
SHOCK_STRONGLY_NEGATIVE = 0.65
SHOCK_WINDOW = 5


def filing_polarity(ledger: pd.DataFrame) -> pd.DataFrame:
    """Attach the interpretable polarity score to scored filings."""
    df = ledger[ledger["status"] == "ok"].copy()
    surprise = pd.to_numeric(df["earnings_level"], errors="coerce")
    direction = pd.to_numeric(df["direction_expected"], errors="coerce")
    materiality = pd.to_numeric(df["materiality_prob"], errors="coerce").fillna(0.0)
    governance = pd.to_numeric(df["governance_prob"], errors="coerce").fillna(0.0)
    df["filing_polarity"] = (materiality * (direction + 0.5 * (surprise - 3.0))
                             - 1.5 * governance)
    df["decision_date"] = pd.to_datetime(df["decision_date"]).dt.normalize()
    return df


def _daily_polarity(filings: pd.DataFrame) -> pd.DataFrame:
    """Mean polarity per (symbol, decision_date), plus the day's max risk inputs."""
    g = filings.groupby(["symbol", "decision_date"])
    return pd.DataFrame({
        "daily_polarity": g["filing_polarity"].mean(),
        "max_governance_prob": g["governance_prob"].max() if "governance_prob" in filings else 0.0,
        "max_p_strongly_negative": g["p_strongly_negative"].max()
        if "p_strongly_negative" in filings else 0.0,
        "n_filings": g.size(),
    }).reset_index()


def build_sleeve(filings: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Decay-aggregate daily polarity onto every session of the plane.

    For each symbol and session t, `score_kev_event_h{h}` is the sum over
    filings with decision session in [t-20, t] of
    `polarity * 0.5 ** ((t - e) / half_life)`. The 20-session cap is exact (not a
    recurrence with an infinite tail), which is what makes the truncation proof
    hold to 1e-12. Rows are (session, symbol) for every calendar session from
    the first filing session onward.
    """
    sessions = pd.DatetimeIndex(sessions)
    pos = {s: i for i, s in enumerate(sessions)}
    daily = _daily_polarity(filings)
    daily = daily[daily["decision_date"].isin(sessions)].copy()
    daily["sess_pos"] = daily["decision_date"].map(pos).astype(int)

    out_rows: list[dict[str, Any]] = []
    for symbol, g in daily.groupby("symbol", sort=False):
        g = g.sort_values("sess_pos")
        for h, half_life in HALF_LIVES.items():
            decay = 0.5 ** (1.0 / half_life)
            scores = np.zeros(len(sessions))
            active = np.zeros(len(sessions), dtype=bool)
            for row in g.itertuples():
                e = int(row.sess_pos)
                last = min(e + LOOKBACK_SESSIONS, len(sessions) - 1)
                span = np.arange(e, last + 1)
                weights = decay ** (span - e)
                scores[span] += float(row.daily_polarity) * weights
                active[span] = True
            if h == 5:
                s5, a5 = scores, active
            else:
                s20, a20 = scores, active
        gov = np.zeros(len(sessions))
        strong_neg = np.zeros(len(sessions))
        for row in g.itertuples():
            e = int(row.sess_pos)
            gov[e] = max(gov[e], float(row.max_governance_prob or 0.0))
            strong_neg[e] = max(strong_neg[e], float(row.max_p_strongly_negative or 0.0))
        shock = np.zeros(len(sessions), dtype=bool)
        for t in range(len(sessions)):
            lo = max(0, t - SHOCK_WINDOW + 1)
            shock[t] = bool((gov[lo:t + 1] >= SHOCK_GOVERNANCE).any()
                            or (strong_neg[lo:t + 1] >= SHOCK_STRONGLY_NEGATIVE).any())
        part = pd.DataFrame({
            "session": sessions, "symbol": symbol,
            "score_kev_event_h5": s5, "score_kev_event_h20": s20,
            "has_active_event": a5 | a20, "shock_risk_flag": shock,
        })
        out_rows.append(part)
    if not out_rows:
        return pd.DataFrame(columns=["session", "symbol", "score_kev_event_h5",
                                     "score_kev_event_h20", "has_active_event",
                                     "shock_risk_flag"])
    return pd.concat(out_rows, ignore_index=True).sort_values(
        ["session", "symbol"]).reset_index(drop=True)


def build_from_ledger(sessions: pd.DatetimeIndex, ledger: pd.DataFrame | None = None
                      ) -> pd.DataFrame:
    if ledger is None:
        ledger = pd.read_parquet(LEDGER)
    return build_sleeve(filing_polarity(ledger), sessions)


def truncation_proof(filings: pd.DataFrame, sessions: pd.DatetimeIndex,
                     sample_cuts: int = 4) -> dict[str, Any]:
    """Rebuild on filings truncated to each cutoff; earlier rows must not move."""
    full = build_sleeve(filings, sessions)
    cuts = sessions[:: max(1, len(sessions) // sample_cuts)][:sample_cuts]
    worst = 0.0
    checks = []
    for cut in cuts:
        before = filings[filings["decision_date"] <= cut]
        rebuilt = build_sleeve(before, sessions)
        a = full[full["session"] <= cut].sort_values(
            ["session", "symbol"]).reset_index(drop=True)
        b = rebuilt[rebuilt["session"] <= cut].sort_values(
            ["session", "symbol"]).reset_index(drop=True)
        dmax = 0.0
        for col in ("score_kev_event_h5", "score_kev_event_h20"):
            merged = a[["session", "symbol"]].merge(
                b[["session", "symbol", col]], on=["session", "symbol"], how="left")
            av = pd.to_numeric(a[col], errors="coerce").to_numpy(dtype=float)
            bv = pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(av) & np.isfinite(bv)
            if ok.any():
                dmax = max(dmax, float(np.max(np.abs(av[ok] - bv[ok]))))
        fa = a.set_index(["session", "symbol"])["shock_risk_flag"].astype(bool)
        fb = b.set_index(["session", "symbol"])["shock_risk_flag"].astype(bool)
        flag_diff = int((fa.reindex(fb.index) != fb).sum()) if len(fb) else 0
        worst = max(worst, dmax)
        checks.append({"cutoff": str(pd.Timestamp(cut).date()),
                       "rows": int(len(a)), "max_abs_diff": dmax,
                       "shock_flag_disagreements": flag_diff})
    return {"tolerance": TRUNCATION_TOL, "worst_abs_diff": worst,
            "passes": bool(worst <= TRUNCATION_TOL), "cuts": checks,
            "note": ("decay contributions only ever flow forward from a filing's "
                     "decision session, capped at 20 sessions")}
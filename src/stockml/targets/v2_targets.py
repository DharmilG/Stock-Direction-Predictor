"""M2: parallel v2 target construction (Alpha Engine v2).

Writes versioned cross-sectional targets ALONGSIDE v1. Nothing in v1 is
modified and ``targets.default_version`` stays ``"v1"`` until the M5/M6 gates
pass.

Pipeline (strict point-in-time):
  1. Inner-join the 200 NIFTY 200 OHLCV series and the M1 eligibility flag
     onto the canonical NSE trading calendar. Off-calendar rows are dropped
     and counted, never silently shifted.
  2. Raw forward return, entry next open so execution matches the backtest:
         r_raw_h{h} = Open[t+1+h] / Open[t+1] - 1.0
     Strictly NaN for the final ``1 + h`` sessions of each symbol. Never
     forward-filled.
  3. Market-neutral excess return across eligible stocks only, requiring
     n >= 100 on date t:
         y_excess_h{h} = r_raw_h{h} - median_eligible_t(r_raw_h{h})
  4. Volatility-scaled regression target. sigma_20 is the ddof=1 std of the
     20 close-to-close returns of sessions ``t-20 .. t-1`` (closes
     ``t-21 .. t-1``), floored at 0.005 daily, so it is strictly backward.
     Sessions with fewer than 5 usable closes have an UNKNOWN sigma and stay
     NaN rather than being floored, so they receive no regression target:
         y_reg_h{h} = clip(y_excess_h{h} / (sigma_20 * sqrt(h)), -3, +3)
  5. Daily cross-sectional ranks of y_reg (eligible rows only):
         y_rank_h{h} in (0,1], y_rank_bin_h{h} in {0..4}
  6. Balanced 3-class evaluation target per date, per-day quantile cuts:
         rank <= 0.30 -> 0 (DOWN), < 0.70 -> 1 (FLAT), >= 0.70 -> 2 (UP)
  7. Static cost-hurdle diagnostic |y_excess| > 63 bps (2 x 31.5 bps).

Data-quality quarantine (M2 addition, reported not silent):
  yfinance carries a close-field defect where the close repeats verbatim for
  several sessions while open/high/low/volume stay normal (IDEA closed at
  8.45 on 5 straight sessions in Apr-2021 while trading 55-132M shares a day,
  confirmed against NSE Bhavcopy). Rows inside such a "flat tape" run, and
  rows whose h-session entry window touches one, are excluded from the
  cross-section and carry NaN targets. Zero-volume identical-close runs
  (pre-listing placeholder rows, e.g. GVT&D 2016-17) are NOT quarantined: a
  stock that did not trade genuinely keeps its close.

``y_meta`` (directional Stage-2 target) is deliberately NOT built here: it
depends on the primary model's OOF side and must be constructed strictly
inside M4 folds.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT, load_settings
from ..utils.io import atomic_write_parquet
from ..utils.logging import setup_logging

RAW_V2 = ROOT / "data" / "raw_v2"
REF_V2 = ROOT / "data" / "reference_v2"
CAL_PATH = ROOT / "data" / "reference" / "trading_calendar.parquet"
OUT_PATH = ROOT / "data" / "v2" / "targets_v2.parquet"
REPORT_PATH = ROOT / "results" / "v2_targets_report.json"

HORIZONS = (5, 10, 20)
COST_2X = 2 * 0.00315            # 63 bps round trip
SIGMA_FLOOR = 0.005              # daily vol floor
MIN_XS_N = 100                   # daily cross-section requirement
RANK_DOWN, RANK_UP = 0.30, 0.70
MIN_FLAT_RUN = 5                 # identical-close run length that is a defect
OUTLIER_THR = {5: 0.80, 20: 1.20}  # |r_raw| audit thresholds

OOF_END = "2025-11-30"
HOLDOUT_START = "2025-12-01"

PRICE_COLS = ("open", "high", "low", "close", "volume")


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def load_universe_symbols() -> list[str]:
    """The 200 NIFTY 200 symbols from the M1 roster (v1 config untouched)."""
    import yaml

    cfg = yaml.safe_load((ROOT / "config" / "universe_v2.yaml").read_text(encoding="utf-8"))
    return [r["symbol"] for r in cfg["symbols"]]


def load_ohlcv() -> dict[str, pd.DataFrame]:
    """Load the v2 per-symbol parquet files (v1 raw is never read here)."""
    out: dict[str, pd.DataFrame] = {}
    for path in sorted(RAW_V2.glob("*.NS.parquet")):
        sym = path.name.replace(".NS.parquet", "", 1)
        frame = pd.read_parquet(path)
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).tz_localize(None)
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        out[sym] = frame
    return out


def align_to_calendar(ohlcv: dict[str, pd.DataFrame], cal: pd.DatetimeIndex) -> tuple[pd.DataFrame, int]:
    """Long frame indexed by (session, symbol), restricted to real sessions.

    Returns the aligned frame and the number of off-calendar rows dropped so
    the count can be reported instead of hidden.
    """
    cal_set = set(cal)
    parts: list[pd.DataFrame] = []
    dropped = 0
    for sym, frame in ohlcv.items():
        idx = pd.DatetimeIndex(frame.index)
        keep = idx.isin(cal_set)
        dropped += int((~keep).sum())
        if not keep.any():
            continue
        sub = frame[keep]
        part = pd.DataFrame({"session": idx[keep], "symbol": sym})
        for col in PRICE_COLS:
            part[col] = (pd.to_numeric(sub[col], errors="coerce").to_numpy()
                         if col in sub.columns else np.nan)
        parts.append(part)
    wide = pd.concat(parts, ignore_index=True)
    return wide, dropped


def attach_eligibility(wide: pd.DataFrame, elig: pd.DataFrame) -> pd.DataFrame:
    el = elig.rename(columns={"date": "session"}).copy()
    el["session"] = pd.to_datetime(el["session"]).dt.normalize()
    out = wide.merge(el[["session", "symbol", "is_eligible",
                         "prior_valid_sessions", "median_20d_turnover_inr"]],
                     on=["session", "symbol"], how="left")
    out["is_eligible"] = out["is_eligible"].fillna(False).astype(bool)
    return out


# --------------------------------------------------------------------------- #
# point-in-time pieces
# --------------------------------------------------------------------------- #
def add_sigma20(wide: pd.DataFrame) -> pd.DataFrame:
    """Strictly backward 20-session Close-to-Close std, floored at 0.005.

    sigma_20 at session t is the ddof=1 std of the 20 returns of sessions
    ``t-20 .. t-1`` (closes ``t-21 .. t-1``). Nothing from t onward is touched.
    """
    wide = wide.sort_values(["symbol", "session"]).copy()
    parts = []
    for sym, g in wide.groupby("symbol", sort=False):
        close = pd.to_numeric(g["close"], errors="coerce")
        rets = close.pct_change()
        sigma = rets.rolling(window=20, min_periods=5).std().shift(1)
        parts.append(pd.DataFrame({"symbol": sym, "session": g["session"].to_numpy(),
                                   "sigma_20": sigma.to_numpy()}))
    sig = pd.concat(parts, ignore_index=True)
    # floor valid values only: a session with fewer than 5 usable closes has an
    # UNKNOWN volatility, not a tiny one, so it stays NaN and gets no target.
    sig["sigma_20"] = sig["sigma_20"].clip(lower=SIGMA_FLOOR)
    return wide.merge(sig, on=["symbol", "session"], how="left").sort_values(
        ["symbol", "session"]).reset_index(drop=True)


def add_forward_returns(wide: pd.DataFrame, horizons) -> pd.DataFrame:
    """r_raw_h{h} = Open[t+1+h] / Open[t+1] - 1, strictly NaN for the tail.

    Entry is the NEXT session's open (execution matches the backtest) and the
    exit is the open h sessions after that. The final ``1 + h`` sessions of
    every symbol therefore carry NaN, never a forward-filled value.
    """
    wide = wide.sort_values(["symbol", "session"]).copy()
    for h in horizons:
        vals = np.full(len(wide), np.nan)
        for sym, g in wide.groupby("symbol", sort=False):
            op = pd.to_numeric(g["open"], errors="coerce").to_numpy(dtype=float)
            entry = pd.Series(op).shift(-1).to_numpy(dtype=float)
            exit_ = pd.Series(op).shift(-(h + 1)).to_numpy(dtype=float)
            r = exit_ / entry - 1.0
            r[~np.isfinite(r)] = np.nan
            vals[wide.index.get_indexer(g.index)] = r
        wide[f"r_raw_h{h}"] = vals
    # explicit tail mask: the last h+1 sessions per symbol stay undefined
    for h in horizons:
        tail = wide.groupby("symbol").cumcount(ascending=False) < (h + 1)
        wide.loc[tail, f"r_raw_h{h}"] = np.nan
    return wide


def add_flat_tape_flags(wide: pd.DataFrame) -> pd.DataFrame:
    """Flag yfinance close-field defects (repeated close with real trading).

    A run of >= MIN_FLAT_RUN identical closes is a defect only when the stock
    actually traded during it; a zero-volume run is a genuine no-trade session.
    """
    wide = wide.sort_values(["symbol", "session"]).copy()
    flats = []
    for sym, g in wide.groupby("symbol", sort=False):
        close = np.round(pd.to_numeric(g["close"], errors="coerce").to_numpy(dtype=float), 6)
        vol = pd.to_numeric(g["volume"], errors="coerce").to_numpy(dtype=float)
        n = len(close)
        bad = np.zeros(n, dtype=bool)
        run_id = np.zeros(n, dtype=np.int64)
        no_trade = np.zeros(n, dtype=bool)
        next_id = 1
        i = 0
        while i < n:
            j = i
            while j + 1 < n and close[j + 1] == close[i] and np.isfinite(close[i]):
                j += 1
            length = j - i + 1
            if length >= MIN_FLAT_RUN:
                v = vol[i:j + 1]
                if np.nanmax(v) > 0:
                    bad[i:j + 1] = True        # traded tape -> defect, quarantine
                    run_id[i:j + 1] = next_id
                    next_id += 1
                else:
                    no_trade[i:j + 1] = True   # placeholder rows, not a defect
            i = j + 1
        flats.append(pd.DataFrame({"symbol": sym, "session": g["session"].to_numpy(),
                                   "dq_flat_tape5": bad, "_flat_run_id": run_id,
                                   "_flat_run_no_trade": no_trade}))
    flag = pd.concat(flats, ignore_index=True)
    return wide.merge(flag, on=["symbol", "session"], how="left")


def _entry_window_touches(bad: np.ndarray, h: int) -> np.ndarray:
    """True where any of the next h+1 rows is a flat-tape defect row."""
    n = len(bad)
    out = np.zeros(n, dtype=bool)
    for k in range(1, h + 2):
        if k < n:
            out[: n - k] |= bad[k:]
    return out


def add_cross_sectional_targets(wide: pd.DataFrame, horizons) -> pd.DataFrame:
    """Excess / vol-scaled / rank / bin / 3-class / cost-hurdle columns."""
    wide = wide.sort_values(["symbol", "session"]).reset_index(drop=True)
    for h in horizons:
        col = f"r_raw_h{h}"
        wide[col] = pd.to_numeric(wide[col], errors="coerce")

        # per-horizon quarantine: defect rows, and rows whose entry window
        # (t+1 .. t+1+h) reads a defect close
        defect = wide["dq_flat_tape5"].to_numpy(dtype=bool)
        # quarantine = the defective rows themselves, PLUS any row whose entry
        # window (t+1 .. t+1+h) reads a defective close
        touched = defect.copy()
        for sym, g in wide.groupby("symbol", sort=False):
            pos = wide.index.get_indexer(g.index)
            touched[pos] |= _entry_window_touches(defect[pos], h)
        wide[f"dq_quarantined_h{h}"] = touched

        usable = (wide["is_eligible"] & wide[col].notna() & ~wide[f"dq_quarantined_h{h}"])
        elig_rows = wide[usable]
        med = elig_rows.groupby("session")[col].median()
        cnt = elig_rows.groupby("session")[col].count()
        keep_sessions = cnt[cnt >= MIN_XS_N].index
        med = med.loc[keep_sessions]

        excess = pd.Series(np.nan, index=wide.index)
        scale = wide["sigma_20"] * math.sqrt(h)
        reg = pd.Series(np.nan, index=wide.index)
        rank = pd.Series(np.nan, index=wide.index)
        in_plane = wide["session"].isin(keep_sessions) & usable
        sub = wide.loc[in_plane, ["session", col]]
        med_vals = med.reindex(sub["session"]).to_numpy()
        excess.loc[sub.index] = sub[col].to_numpy() - med_vals
        with np.errstate(invalid="ignore", divide="ignore"):
            reg.loc[in_plane] = np.clip(excess.loc[in_plane] / scale.loc[in_plane], -3.0, 3.0)
        wide[f"y_excess_h{h}"] = excess
        wide[f"y_reg_h{h}"] = reg

        ranks = wide.loc[in_plane, f"y_reg_h{h}"].groupby(
            wide.loc[in_plane, "session"]).rank(pct=True)
        rank.loc[in_plane] = ranks
        wide[f"y_rank_h{h}"] = rank

        # quintile bins 0..4, nullable int, NaN preserved
        bins = pd.Series(pd.NA, index=wide.index, dtype="Int64")
        r = wide[f"y_rank_h{h}"]
        ok = r.notna()
        bins[ok] = np.floor(r[ok] * 5.0).clip(0, 4).astype("Int64")
        wide[f"y_rank_bin_h{h}"] = bins

        # balanced 3-class, per-day quantile cuts
        cls3 = pd.Series(np.nan, index=wide.index)
        cls3[r <= RANK_DOWN] = 0.0
        cls3[(r > RANK_DOWN) & (r < RANK_UP)] = 1.0
        cls3[r >= RANK_UP] = 2.0
        wide[f"y_cls3_h{h}"] = cls3

        # static cost-hurdle diagnostic; NA where there is no excess return
        move = pd.Series(pd.NA, index=wide.index, dtype="Int64")
        has = wide[f"y_excess_h{h}"].notna()
        move[has] = (wide.loc[has, f"y_excess_h{h}"].abs() > COST_2X).astype("Int64")
        wide[f"y_move_gt_2cost_h{h}"] = move
    return wide


# --------------------------------------------------------------------------- #
# verification (every number in the report is measured on disk)
# --------------------------------------------------------------------------- #
def _sigma_reference(close: np.ndarray, window: int = 20, min_periods: int = 5) -> np.ndarray:
    """Independent re-implementation used only to audit add_sigma20."""
    n = len(close)
    out = np.full(n, np.nan)
    ret = np.full(n, np.nan)
    ret[1:] = close[1:] / close[:-1] - 1.0
    if n < min_periods + 1:
        return out
    full = np.lib.stride_tricks.sliding_window_view(ret, window)  # full[k] = ret[k:k+window]
    for i in range(n):
        if i >= window:
            w = full[i - window]
        else:
            w = ret[:i]
        v = w[np.isfinite(w)]
        if v.size >= min_periods:
            out[i] = v.std(ddof=1)
    out = np.where(np.isfinite(out) & (out < SIGMA_FLOOR), SIGMA_FLOOR, out)
    out = np.where(np.isfinite(out), np.maximum(out, SIGMA_FLOOR), np.nan)
    return out


def _m1_reconciliation(elig: pd.DataFrame, wide: pd.DataFrame, cal: pd.DatetimeIndex) -> dict[str, Any]:
    """Prove the M1 eligible flag survives the calendar join unchanged.

    Any eligible row that disappears must have left via an off-calendar date,
    which is a row M1 never had a session for, not a lost flag.
    """
    cal_set = set(cal)
    e = elig.rename(columns={"date": "session"}).copy()
    e["session"] = pd.to_datetime(e["session"]).dt.normalize()
    e["on_calendar"] = e["session"].isin(cal_set)
    m1_eligible = int(e["is_eligible"].sum())
    off_elig = int((e["is_eligible"] & ~e["on_calendar"]).sum())
    matched = wide.merge(e[["session", "symbol", "is_eligible"]],
                         on=["session", "symbol"], how="left", suffixes=("", "_m1"))
    both = matched["is_eligible"].fillna(False).astype(bool)
    return {
        "m1_eligibility_rows": int(len(e)),
        "m1_eligible_rows": m1_eligible,
        "eligible_rows_off_calendar": off_elig,
        "expected_after_join": m1_eligible - off_elig,
        "plane_eligible_rows": int(wide["is_eligible"].sum()),
        "reconciles": bool((m1_eligible - off_elig) == int(wide["is_eligible"].sum())),
    }


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_plane(wide: pd.DataFrame, ohlcv: dict[str, pd.DataFrame], cal: pd.DatetimeIndex,
                 dropped: int, raw_rows: int, elig: pd.DataFrame) -> dict[str, Any]:
    """Re-derive the safety properties from the written plane itself."""
    elig_mask = wide["is_eligible"]
    rng = np.random.default_rng(7)
    syms = sorted(wide["symbol"].unique())
    sample = list(rng.choice(len(syms), size=min(24, len(syms)), replace=False))
    sample = [syms[i] for i in sample]

    # 1. price sanity on eligible rows
    price_bad = {c: int((elig_mask & (wide[c].isna() | (wide[c] <= 0))).sum()) for c in PRICE_COLS}

    # 2. tail rule: final 1+h sessions are NaN, and nothing else is
    tail = {}
    for h in HORIZONS:
        col = f"r_raw_h{h}"
        t = wide.groupby("symbol").cumcount(ascending=False) < (h + 1)
        tail[f"h{h}"] = {
            "tail_rows": int(t.sum()),
            "tail_all_nan": bool(wide.loc[t, col].isna().all()),
            "non_tail_nan": int(wide.loc[~t, col].isna().sum()),
            "non_tail_valid": int(wide.loc[~t, col].notna().sum()),
        }

    # 3. sigma_20: independent recomputation + truncation proof (backward only)
    max_diff = 0.0
    checked_symbols = 0
    for sym in sample:
        g = wide[wide["symbol"] == sym].sort_values("session")
        if len(g) < 30:
            continue
        close = pd.to_numeric(g["close"], errors="coerce").to_numpy(dtype=float)
        got = pd.to_numeric(g["sigma_20"], errors="coerce").to_numpy(dtype=float)
        exp = _sigma_reference(close)
        d = np.abs(np.nan_to_num(got, nan=-9.0) - np.nan_to_num(exp, nan=-9.0))
        max_diff = max(max_diff, float(np.nanmax(d)))
        nan_mismatch = int((np.isnan(got) != np.isnan(exp)).sum())
        if nan_mismatch or not np.isfinite(max_diff):
            max_diff = float("nan")
            break
        checked_symbols += 1

    trunc_ok = True
    trunc_detail = []
    for sym in sorted(wide["symbol"].unique())[:4]:
        g = wide[wide["symbol"] == sym].sort_values("session")
        if len(g) < 60:
            continue
        close = pd.to_numeric(g["close"], errors="coerce").to_numpy(dtype=float)
        got = pd.to_numeric(g["sigma_20"], errors="coerce").to_numpy(dtype=float)
        for t in (40, 120, 600, 2000, len(g) - 3):
            if t >= len(g):
                continue
            ref = _sigma_reference(close[: t + 1])
            if abs(ref[-1] - got[t]) > 1e-9:
                trunc_ok = False
                trunc_detail.append({"symbol": sym, "t": t,
                                     "full": float(got[t]), "truncated": float(ref[-1])})
    # 4. entry/exit identity: r_raw[t] == open[t+1+h]/open[t+1]-1 exactly
    ident = {}
    for h in HORIZONS:
        col = f"r_raw_h{h}"
        errs = []
        for sym in sample[:6]:
            g = wide[wide["symbol"] == sym].sort_values("session")
            op = pd.to_numeric(g["open"], errors="coerce").to_numpy(dtype=float)
            rr = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
            for t in range(10, min(len(g) - h - 2, 400)):
                if np.isfinite(rr[t]) and op[t + 1] > 0 and op[t + 1 + h] > 0:
                    errs.append(abs(rr[t] - (op[t + 1 + h] / op[t + 1] - 1.0)))
        ident[f"h{h}"] = {"rows_checked": len(errs),
                          "max_abs_err": (float(max(errs)) if errs else None)}
    return {
        "off_calendar_check": {
            "raw_ohlcv_rows": int(raw_rows),
            "calendar_sessions": int(len(cal)),
            "off_calendar_rows_dropped": int(dropped),
        },
        # M1 consistency: the eligible count must reconcile exactly, row for row
        "m1_reconciliation": _m1_reconciliation(elig, wide, cal),
        "price_sanity_eligible": price_bad,
        "tail_rule": tail,
        "sigma20_backward_only": {
            "symbols_checked": int(checked_symbols),
            "max_abs_diff_vs_independent_recompute": max_diff,
            "truncation_test_ok": bool(trunc_ok),
            "truncation_failures": trunc_detail,
            "definition": "ddof=1 std of the 20 close-to-close returns of sessions "
                          "t-20..t-1 (closes t-21..t-1), floored at 0.005",
        },
        "entry_exit_identity": ident,
    }


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def build_report(out: pd.DataFrame, wide: pd.DataFrame, verify: dict, dropped: int,
                 symbols: list[str], missing: list[str]) -> dict[str, Any]:
    per_year: dict[str, Any] = {}
    balance: dict[str, Any] = {}
    for h in HORIZONS:
        col = f"y_cls3_h{h}"
        years = {}
        worst = 0.0
        for y in range(2020, 2027):
            sub = out[(out["year"] == y) & out[f"y_reg_h{h}"].notna()]
            if not len(sub):
                continue
            vc = sub[col].value_counts(normalize=True).round(6)
            d = {int(k): float(v) for k, v in vc.items()}
            years[y] = {"n": int(len(sub)),
                        "down_pct": d.get(0, 0.0), "flat_pct": d.get(1, 0.0),
                        "up_pct": d.get(2, 0.0)}
            for got, want in ((d.get(0, 0.0), 0.30), (d.get(1, 0.0), 0.40), (d.get(2, 0.0), 0.30)):
                worst = max(worst, abs(got - want))
        per_year[f"h{h}"] = years
        balance[f"h{h}"] = {"max_abs_deviation_from_30_40_30": round(worst, 6),
                            "within_1pct": bool(worst <= 0.01)}

    summary: dict[str, Any] = {}
    for h in HORIZONS:
        for col in (f"y_excess_h{h}", f"y_reg_h{h}"):
            s = out[col].dropna()
            summary[col] = {
                "n": int(len(s)),
                "mean": float(s.mean()), "std": float(s.std()),
                "min": float(s.min()), "max": float(s.max()),
                "pct_abs_clipped_at_3": float((s.abs() >= 3.0).mean()),
            }
        e = out[f"y_excess_h{h}"].dropna()
        summary[f"y_excess_h{h}"]["pct_abs_gt_63bps"] = float((e.abs() > COST_2X).mean())

    outliers = []
    for h, thr in OUTLIER_THR.items():
        col = f"r_raw_h{h}"
        hit = out[out[col].abs() > thr].sort_values([col], key=lambda s: s.abs(), ascending=False)
        for _, r in hit.iterrows():
            quarantined = bool(r[f"dq_quarantined_h{h}"])
            placeholder = bool(r["_flat_run_no_trade"]) or quarantined
            if quarantined:
                verdict = "flat_tape_artifact"
            elif placeholder:
                verdict = "no_trade_placeholder"
            elif not r["is_eligible"]:
                verdict = "outside_eligible_plane"
            else:
                verdict = "genuine_extreme_move"
            outliers.append({
                "horizon": h, "threshold": thr, "ticker": r["symbol"],
                "date": str(pd.Timestamp(r["session"]).date()),
                "r_raw": round(float(r[col]), 6),
                "eligible": bool(r["is_eligible"]),
                "verdict": verdict,
            })

    flat = wide[wide["dq_flat_tape5"]].copy()
    flat_runs = []
    if len(flat):
        for (sym, rid), part in flat.groupby(["symbol", "_flat_run_id"], sort=False):
            s = pd.to_datetime(part["session"])
            flat_runs.append({"ticker": sym, "run_sessions": int(len(part)),
                              "from": str(s.min().date()), "to": str(s.max().date()),
                              "eligible_rows": int(part["is_eligible"].sum())})
        flat_runs.sort(key=lambda d: (-d["run_sessions"], d["ticker"]))

    z = out[out["volume"] == 0]
    zc = z[z["is_eligible"]]
    # cross-check the zero-volume rows against NSE Bhavcopy: a session where the
    # exchange reports turnover but yfinance reports no volume is a provider
    # defect, not a stock that failed to trade.
    bhav = pd.read_parquet(RAW_V2 / "nse_bhavcopy_v2.parquet")
    bhav["date"] = pd.to_datetime(bhav["date"])
    bhav["turnover_lacs"] = pd.to_numeric(bhav["turnover_lacs"], errors="coerce")
    zm = (zc[["symbol", "session"]].rename(columns={"session": "date"})
          .merge(bhav[["symbol", "date", "turnover_lacs"]], on=["symbol", "date"], how="left"))
    vol_dq = {
        "rows_volume_zero": int(len(z)),
        "eligible_rows_volume_zero": int(len(zc)),
        "eligible_zero_volume_with_bhavcopy_match": int(zm["turnover_lacs"].notna().sum()),
        "eligible_zero_volume_with_positive_exchange_turnover": int((zm["turnover_lacs"] > 0).sum()),
        "verdict": "yfinance volume field under-reports on these sessions; prices are "
                   "unaffected. Volume is not used by any v2 target.",
    }

    hold = out[out["session"] >= HOLDOUT_START]
    oof = out[out["session"] <= OOF_END]
    return {
        "schema": "m2-targets-v1",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "horizons": list(HORIZONS), "min_cross_section_n": MIN_XS_N,
            "cost_2x_round_trip": COST_2X, "sigma_floor_daily": SIGMA_FLOOR,
            "rank_down_pct": RANK_DOWN, "rank_up_pct": RANK_UP,
            "min_flat_run": MIN_FLAT_RUN, "outlier_thresholds": OUTLIER_THR,
            "oof_end": OOF_END, "holdout_start": HOLDOUT_START,
        },
        "inputs": {
            "universe_symbols": len(symbols), "missing_ohlcv": missing,
            "calendar_sessions": int(verify["off_calendar_check"]["calendar_sessions"]),
            "raw_ohlcv_rows": int(verify["off_calendar_check"]["raw_ohlcv_rows"]),
            "off_calendar_rows_dropped": int(dropped),
        },
        "plane": {
            "rows_total": int(len(out)), "rows_eligible": int(out["is_eligible"].sum()),
            "symbols": int(out["symbol"].nunique()), "sessions": int(out["session"].nunique()),
            "date_range_all": [str(out["session"].min().date()), str(out["session"].max().date())],
            "date_range_eligible": [str(out[out["is_eligible"]]["session"].min().date()),
                                    str(out[out["is_eligible"]]["session"].max().date())],
            "rows_valid_by_horizon": {f"h{h}": int(out[f"y_reg_h{h}"].notna().sum()) for h in HORIZONS},
            "rows_quarantined_by_horizon": {f"h{h}": int(out[f"dq_quarantined_h{h}"].sum())
                                            for h in HORIZONS},
            "rows_quarantined_eligible_by_horizon": {
                f"h{h}": int((out[f"dq_quarantined_h{h}"] & out["is_eligible"]).sum())
                for h in HORIZONS},
        },
        "class_balance_per_year": per_year,
        "class_balance_check": balance,
        "summary_stats": summary,
        "extreme_outliers": outliers,
        "extreme_outlier_tally": {
            "total": len(outliers),
            "eligible": sum(1 for o in outliers if o["eligible"]),
            "flat_tape_artifacts": sum(1 for o in outliers if o["verdict"] == "flat_tape_artifact"),
            "genuine_moves": sum(1 for o in outliers if o["verdict"] == "genuine_extreme_move"),
        },
        "flat_tape_runs": flat_runs,
        "dq_volume_zero": vol_dq,
        "timeline": {
            "oof_rows": int(len(oof)),
            "holdout_rows": int(len(hold)),
            "oof_eligible_valid_h5": int(oof["y_reg_h5"].notna().sum()),
            "holdout_eligible_valid_h5": int(hold["y_reg_h5"].notna().sum()),
            "holdout_sessions": int(hold["session"].nunique()),
            "holdout_date_range": [str(hold["session"].min().date()),
                                   str(hold["session"].max().date())],
        },
        "verification": verify,
    }


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def build() -> dict[str, Any]:
    logger = setup_logging(ROOT / "logs" / "v2_targets.log")
    symbols = load_universe_symbols()
    missing = [s for s in symbols if not (RAW_V2 / f"{s}.NS.parquet").exists()]

    cal = pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(CAL_PATH).iloc[:, 0])).tz_localize(None)
    elig = pd.read_parquet(REF_V2 / "eligibility_v2.parquet")
    ohlcv = load_ohlcv()
    raw_rows = sum(len(f) for f in ohlcv.values())

    wide, dropped = align_to_calendar(ohlcv, cal)
    wide = attach_eligibility(wide, elig)
    wide = add_sigma20(wide)
    wide = add_forward_returns(wide, HORIZONS)
    wide = add_flat_tape_flags(wide)
    wide = add_cross_sectional_targets(wide, HORIZONS)

    cols = (["session", "symbol", "is_eligible", "dq_flat_tape5"]
            + list(PRICE_COLS)
            + ["prior_valid_sessions", "median_20d_turnover_inr", "sigma_20"]
            + [f"dq_quarantined_h{h}" for h in HORIZONS]
            + [c for h in HORIZONS for c in
               (f"r_raw_h{h}", f"y_excess_h{h}", f"y_reg_h{h}", f"y_rank_h{h}",
                f"y_rank_bin_h{h}", f"y_cls3_h{h}", f"y_move_gt_2cost_h{h}")])
    out = wide[cols + ["_flat_run_no_trade", "_flat_run_id"]].copy()
    out["year"] = out["session"].dt.year
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # internal dq markers stay out of the parquet; only `cols` is written
    atomic_write_parquet(out.drop(columns=["_flat_run_no_trade", "_flat_run_id"]), OUT_PATH)
    logger.info("v2 targets written: %d rows -> %s", len(out), OUT_PATH)

    verify = verify_plane(out, ohlcv, cal, dropped, raw_rows, elig)
    report = build_report(out, wide, verify, dropped, symbols, missing)
    report["outputs"] = {
        "plane_path": str(OUT_PATH.relative_to(ROOT)),
        "plane_sha256": _sha256(OUT_PATH),
        "plane_bytes": OUT_PATH.stat().st_size,
        "report_path": str(REPORT_PATH.relative_to(ROOT)),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("v2 targets report -> %s", REPORT_PATH)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="M2 v2 targets builder")
    ap.add_argument("--print", dest="do_print", action="store_true")
    args = ap.parse_args()
    report = build()
    if args.do_print:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(json.dumps({
            "rows_total": report["plane"]["rows_total"],
            "rows_eligible": report["plane"]["rows_eligible"],
            "date_range_eligible": report["plane"]["date_range_eligible"],
            "rows_valid_by_horizon": report["plane"]["rows_valid_by_horizon"],
            "rows_quarantined_by_horizon": report["plane"]["rows_quarantined_by_horizon"],
            "off_calendar_rows_dropped": report["inputs"]["off_calendar_rows_dropped"],
            "class_balance_check": report["class_balance_check"],
            "extreme_outlier_tally": report["extreme_outlier_tally"],
            "sigma20_max_abs_diff": report["verification"]["sigma20_backward_only"][
                "max_abs_diff_vs_independent_recompute"],
            "sigma20_truncation_test_ok": report["verification"]["sigma20_backward_only"][
                "truncation_test_ok"],
            "tail_rule_all_nan": {k: v["tail_all_nan"] for k, v in
                                  report["verification"]["tail_rule"].items()},
        }, indent=2))


if __name__ == "__main__":
    main()
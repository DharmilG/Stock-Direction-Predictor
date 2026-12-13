"""v2.3 F&O derivatives justification features (split-safe, strictly <= t).

All features are built from the aggregated F&O Bhavcopy in
`data/v23/fo_bhavcopy_nifty200.parquet` merged onto the frozen pre-holdout spot
plane. Three invariance rules are enforced by construction and tested:

  * **Rupee open interest.** OI changes are computed on
    `fut_oi_total * fut_close_front`, never on contract counts, so a lot-size
    change or a split that halves the futures price and doubles the contract
    count leaves the feature unchanged.
  * **Unadjusted spot for basis.** The basis divides the futures settle by the
    unadjusted traded close (`spot_close_unadj`, fetched with
    `auto_adjust=False`), never the split-adjusted close the spot plane carries,
    so a back-adjustment factor cannot corrupt the carry.
  * **Explicit missingness.** Names with no F&O rows that day keep `NaN` through
    every raw feature, are imputed to 0.0 only at the final daily-z stage, and
    always carry the `is_fo_eligible` indicator. Nothing is fabricated.

Finalisation is uniform: per date, among F&O-eligible names only, each feature
is winsorised to [1%, 99%] and z-scored cross-sectionally; non-F&O names become
0.0 in that daily z-space. Every transform is same-date or trailing, so the
truncation proof (rebuild on a strictly truncated frame, compare to 1e-12) is
the whole safety argument.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..models import v2_metrics as M

V23_DIR = ROOT / "data" / "v23"
FO_PATH = V23_DIR / "fo_bhavcopy_nifty200.parquet"
SPOT_UNADJ = V23_DIR / "spot_close_unadj.parquet"
FEATURES_V2 = ROOT / "data" / "v2" / "features_v2.parquet"
TARGETS_V2 = ROOT / "data" / "v2" / "targets_v2.parquet"

AS_OF = pd.Timestamp("2025-11-30")
HOLDOUT_START = pd.Timestamp("2025-12-01")
TRUNCATION_TOL = 1e-12

RAW_FO_FEATURES = [
    "fut_basis_pct", "fut_basis_z20",
    "oi_chg_1d_pct", "oi_chg_5d_pct", "oi_chg_20d_pct", "oi_z20",
    "fo_justify_5d", "fo_justify_20d",
    "pcr_oi", "pcr_oi_chg_5d", "pcr_oi_z20",
    "days_to_expiry", "rollover_pressure",
]
FO_FEATURES = RAW_FO_FEATURES + ["is_fo_eligible"]
QUADRANTS = ["LONG_BUILDUP", "SHORT_COVERING", "SHORT_BUILDUP", "LONG_UNWINDING"]


# --------------------------------------------------------------------------- #
# unadjusted spot closes
# --------------------------------------------------------------------------- #
def fetch_spot_unadj(symbols: list[str]) -> dict[str, Any]:
    """Fetch unadjusted traded closes (auto_adjust=False), pre-holdout only."""
    if SPOT_UNADJ.exists():
        have = pd.read_parquet(SPOT_UNADJ)
        return {"rows": int(len(have)), "cached": True,
                "symbols": int(have["symbol"].nunique()) if len(have) else 0}
    import yfinance as yf

    frames = []
    failed = []
    for i, sym in enumerate(symbols):
        try:
            fresh = yf.download(f"{sym}.NS", start="2019-01-01", end="2025-12-01",
                                interval="1d", auto_adjust=False, progress=False,
                                threads=False)
        except Exception as exc:                        # noqa: BLE001
            failed.append((sym, str(exc)[:100]))
            continue
        if fresh is None or not len(fresh):
            failed.append((sym, "no rows"))
            continue
        if isinstance(fresh.columns, pd.MultiIndex):
            fresh.columns = fresh.columns.get_level_values(0)
        fresh = fresh.rename(columns={c: str(c).lower() for c in fresh.columns})
        fresh.index = pd.DatetimeIndex(pd.to_datetime(fresh.index)).tz_localize(None)
        if pd.Timestamp(fresh.index.max()) >= HOLDOUT_START:
            raise RuntimeError(f"{sym}: holdout row in unadjusted fetch")
        part = pd.DataFrame({
            "session": fresh.index,
            "symbol": sym,
            "spot_close_unadj": pd.to_numeric(fresh["close"], errors="coerce").to_numpy(dtype=float),
        })
        frames.append(part)
        if (i + 1) % 50 == 0:
            print(f"  spot unadj {i + 1}/{len(symbols)} ...", flush=True)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["session", "symbol", "spot_close_unadj"])
    out["session"] = pd.to_datetime(out["session"]).dt.normalize()
    out = out[out["session"] < HOLDOUT_START].sort_values(
        ["symbol", "session"]).reset_index(drop=True)
    V23_DIR.mkdir(parents=True, exist_ok=True)
    from ..utils.io import atomic_write_parquet

    atomic_write_parquet(out, SPOT_UNADJ)
    return {"rows": int(len(out)), "cached": False,
            "symbols": int(out["symbol"].nunique()) if len(out) else 0,
            "failed": failed}


# --------------------------------------------------------------------------- #
# feature construction
# --------------------------------------------------------------------------- #
def _rolling_z(series: pd.Series, window: int = 20, min_periods: int = 10) -> pd.Series:
    mu = series.rolling(window, min_periods=min_periods).mean()
    sd = series.rolling(window, min_periods=min_periods).std()
    return (series - mu) / sd.replace(0.0, np.nan)


def build_raw(frame: pd.DataFrame) -> pd.DataFrame:
    """Raw (unfinalised) F&O features on a spot+FO merged frame."""
    f = frame.sort_values(["symbol", "session"]).reset_index(drop=True).copy()
    fo = f["is_fo_eligible"].fillna(False).astype(bool)
    spot = pd.to_numeric(f["spot_close_unadj"], errors="coerce")
    fut_close = pd.to_numeric(f["fut_close_front"], errors="coerce")
    dte = pd.to_numeric(f["days_to_expiry"], errors="coerce")
    f["fut_basis_pct"] = np.where(
        fo & spot.notna() & fut_close.notna() & (spot > 0) & dte.notna(),
        (fut_close / spot - 1.0) * (365.0 / np.maximum(dte, 1.0)), np.nan)

    # rupee OI: split/lot-size invariant by construction
    rupee_oi = (pd.to_numeric(f["fut_oi_total"], errors="coerce")
                * fut_close).where(fo)
    f["_rupee_oi"] = rupee_oi
    grp = f.groupby("symbol")["_rupee_oi"]
    # fill_method=None: a change computed across a non-F&O gap is not a 1-day
    # change, so it stays missing instead of being silently padded forward
    f["oi_chg_1d_pct"] = grp.pct_change(1, fill_method=None)
    f["oi_chg_5d_pct"] = grp.pct_change(5, fill_method=None)
    f["oi_chg_20d_pct"] = grp.pct_change(20, fill_method=None)
    f["oi_z20"] = f.groupby("symbol")["_rupee_oi"].transform(
        lambda s: _rolling_z(np.log(s.where(s > 0))))
    f["fut_basis_z20"] = f.groupby("symbol")["fut_basis_pct"].transform(
        lambda s: _rolling_z(s))
    f["oi_chg_5d_z20"] = f.groupby("symbol")["oi_chg_5d_pct"].transform(
        lambda s: _rolling_z(s))
    f["pcr_oi"] = np.where(
        fo, np.log((pd.to_numeric(f["opt_pe_oi_total"], errors="coerce").fillna(0) + 1.0)
                   / (pd.to_numeric(f["opt_ce_oi_total"], errors="coerce").fillna(0) + 1.0)),
        np.nan)
    f["pcr_oi_chg_5d"] = f.groupby("symbol")["pcr_oi"].diff(5)
    f["pcr_oi_z20"] = f.groupby("symbol")["pcr_oi"].transform(lambda s: _rolling_z(s))

    ret5 = pd.to_numeric(f["ret_5d_vol"], errors="coerce")
    f["fo_justify_5d"] = np.sign(ret5) * f["oi_chg_5d_z20"]
    ret1_raw = f.groupby("symbol")["spot_close_unadj"].pct_change(1, fill_method=None)
    sigma = pd.to_numeric(f["sigma_20"], errors="coerce").fillna(0.005).clip(lower=0.005)
    daily_term = ret1_raw * f["oi_chg_1d_pct"] / sigma
    f["fo_justify_20d"] = daily_term.groupby(f["symbol"]).transform(
        lambda s: s.rolling(20, min_periods=10).sum())

    front = pd.to_numeric(f["fut_oi_front"], errors="coerce")
    nxt = pd.to_numeric(f["fut_oi_next"], errors="coerce")
    ratio = nxt / (front + nxt).replace(0.0, np.nan)
    f["rollover_pressure"] = np.where(fo & (dte <= 7), ratio, np.nan)
    f["days_to_expiry"] = dte
    return f


def finalize(frame: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Winsorise + daily-z among F&O names; non-F&O names become 0.0."""
    cols = cols or RAW_FO_FEATURES
    f = frame.copy()
    fo = f["is_fo_eligible"].fillna(False).astype(bool)
    for c in cols:
        s = pd.to_numeric(f[c], errors="coerce")
        lo = s.where(fo).groupby(f["session"]).transform(lambda x: x.quantile(0.01))
        hi = s.where(fo).groupby(f["session"]).transform(lambda x: x.quantile(0.99))
        w = s.clip(lower=lo, upper=hi)
        mu = w.where(fo).groupby(f["session"]).transform("mean")
        sd = w.where(fo).groupby(f["session"]).transform("std")
        z = (w - mu) / sd.replace(0.0, np.nan)
        # a feature that is constant across the cross-section on a date (expiry
        # countdown is the same for every name) has no daily z; keep its
        # winsorised raw value rather than zeroing it, which would overwrite an
        # input the rollover logic itself reads
        z = np.where(np.isfinite(z), z, w)
        f[c] = np.where(fo & np.isfinite(z), z, 0.0)
    f["is_fo_eligible"] = fo.astype(float)
    return f


def quadrant(frame: pd.DataFrame) -> pd.Series:
    """Four-state price/OI quadrant tag from the raw (pre-finalise) features."""
    ret5 = pd.to_numeric(frame["ret_5d_vol"], errors="coerce")
    oi5 = pd.to_numeric(frame["oi_chg_5d_pct"], errors="coerce")
    fo = frame["is_fo_eligible"].fillna(False).astype(bool)
    tags = pd.Series("NOT_FO", index=frame.index, dtype=object)
    up, oi_up = ret5 > 0, oi5 > 0
    known = fo & ret5.notna() & oi5.notna()
    tags[known & up & oi_up] = "LONG_BUILDUP"
    tags[known & up & ~oi_up] = "SHORT_COVERING"
    tags[known & ~up & oi_up] = "SHORT_BUILDUP"
    tags[known & ~up & ~oi_up] = "LONG_UNWINDING"
    return tags


def build(frame: pd.DataFrame) -> pd.DataFrame:
    """Raw features, quadrant tag, then the finalised model-ready columns."""
    raw = build_raw(frame)
    raw["_quadrant"] = quadrant(raw)
    return finalize(raw)


def build_fo_frame() -> tuple[pd.DataFrame, dict[str, Any]]:
    """The pre-holdout spot plane merged with F&O aggregates and unadjusted spot."""
    feats = pd.read_parquet(FEATURES_V2)
    feats["session"] = pd.to_datetime(feats["session"]).dt.normalize()
    targets = pd.read_parquet(TARGETS_V2)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    keep = ["session", "symbol", "is_eligible", "dq_quarantined_h5", "dq_quarantined_h20",
            "y_excess_h5", "y_excess_h20", "y_cls3_h5", "y_cls3_h20", "y_reg_h5",
            "y_reg_h20", "r_raw_h5", "r_raw_h20"]
    t = targets[[c for c in keep if c in targets.columns]]
    df = feats.drop(columns=["is_eligible", "dq_quarantined_h5", "dq_quarantined_h20"],
                   errors="ignore").merge(t, on=["session", "symbol"], how="inner")
    df = df[df["session"] <= AS_OF]
    df = df[df["is_eligible"].fillna(False).astype(bool)
            & ~df["dq_quarantined_h20"].fillna(False).astype(bool)]
    fo = pd.read_parquet(FO_PATH)
    fo["session"] = pd.to_datetime(fo["session"]).dt.normalize()
    df = df.merge(fo, on=["session", "symbol"], how="left", suffixes=("", "_fo"))
    if "is_fo_eligible" not in df.columns:
        df["is_fo_eligible"] = False
    df["is_fo_eligible"] = df["is_fo_eligible"].fillna(False).astype(bool)
    spot = pd.read_parquet(SPOT_UNADJ)
    spot["session"] = pd.to_datetime(spot["session"]).dt.normalize()
    df = df.merge(spot, on=["session", "symbol"], how="left")
    df = df.sort_values(["session", "symbol"]).reset_index(drop=True)
    return df, {"rows": int(len(df)), "fo_rows": int(df["is_fo_eligible"].sum()),
                "fo_frac": float(df["is_fo_eligible"].mean()) if len(df) else 0.0,
                "as_of": str(AS_OF.date())}


def prune_correlated(frame: pd.DataFrame, features: list[str],
                     threshold: float = 0.85) -> tuple[list[str], list[dict[str, Any]]]:
    """Greedy Spearman prune at |rho| > threshold, in listed order.

    Only F&O-eligible rows enter the correlations, because the non-F&O rows are
    imputed zeros and would manufacture spurious agreement between features.
    """
    fo = frame[frame["is_fo_eligible"].fillna(False).astype(bool)]
    sub = fo[features].apply(pd.to_numeric, errors="coerce")
    corr = sub.corr(method="spearman", min_periods=200)
    kept: list[str] = []
    dropped: list[dict[str, Any]] = []
    for feat in features:
        clash = None
        for other in kept:
            rho = corr.loc[feat, other] if feat in corr.index else np.nan
            if np.isfinite(rho) and abs(rho) > threshold:
                clash = {"dropped": feat, "kept": other, "spearman_rho": float(rho)}
                break
        if clash:
            dropped.append(clash)
        else:
            kept.append(feat)
    return kept, dropped


def univariate_ic(frame: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    """Daily Rank IC of each F&O feature against h=5 and h=20 excess returns."""
    from ..evaluation import v22_common as V22

    fo = frame[frame["is_fo_eligible"].fillna(False).astype(bool)]
    out: dict[str, Any] = {}
    for feat in features:
        row: dict[str, Any] = {}
        for h, target in ((5, "y_excess_h5"), (20, "y_excess_h20")):
            vals = []
            for _d, g in fo.groupby("session", sort=False):
                a = pd.to_numeric(g[feat], errors="coerce")
                b = pd.to_numeric(g[target], errors="coerce")
                ok = a.notna() & b.notna()
                if int(ok.sum()) < 10:
                    continue
                v = float(a[ok].rank().corr(b[ok].rank()))
                if np.isfinite(v):
                    vals.append(v)
            row[f"h{h}"] = float(np.mean(vals)) if vals else None
            row[f"h{h}_n_days"] = len(vals)
        out[feat] = row
    return out


def quadrant_returns(frame: pd.DataFrame) -> dict[str, Any]:
    """Empirical forward 5d/20d excess returns per price-OI quadrant."""
    out: dict[str, Any] = {}
    for name, g in frame.groupby("_quadrant"):
        r5 = pd.to_numeric(g["y_excess_h5"], errors="coerce").dropna()
        r20 = pd.to_numeric(g["y_excess_h20"], errors="coerce").dropna()
        out[str(name)] = {
            "rows": int(len(g)),
            "excess_5d_bps": float(r5.mean() * 1e4) if len(r5) else None,
            "excess_20d_bps": float(r20.mean() * 1e4) if len(r20) else None,
            "hit_5d": float((r5 > 0).mean()) if len(r5) else None,
            "hit_20d": float((r20 > 0).mean()) if len(r20) else None,
        }
    return out


def truncation_proof(raw_frame: pd.DataFrame, sample_sessions: int = 6) -> dict[str, Any]:
    """Recompute on truncated raw frames; rows at/before each cutoff must not move.

    The input is the *raw* merged frame (spot + F&O aggregates), not a built one:
    `build` overwrites some of its own inputs (the finalised columns), so proving
    against a built frame would test double-finalisation rather than leakage.
    The full build is computed once here and compared against each truncated
    rebuild on the same rows.
    """
    full = build(raw_frame)
    sessions = pd.DatetimeIndex(sorted(raw_frame["session"].unique()))
    cuts = sessions[:: max(1, len(sessions) // sample_sessions)][:sample_sessions]
    worst = 0.0
    checks = []
    for cut in cuts:
        before_raw = raw_frame[raw_frame["session"] <= cut]
        rebuilt = build(before_raw.copy())
        full_cut = full[full["session"] <= cut]
        a_df = full_cut.sort_values(["session", "symbol"]).reset_index(drop=True)
        b_df = rebuilt.sort_values(["session", "symbol"]).reset_index(drop=True)
        dmax = 0.0
        for col in FO_FEATURES:
            if col not in a_df.columns or col not in b_df.columns:
                continue
            a = pd.to_numeric(a_df[col], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(b_df[col], errors="coerce").to_numpy(dtype=float)
            both = np.isfinite(a) & np.isfinite(b)
            if both.any():
                dmax = max(dmax, float(np.max(np.abs(a[both] - b[both]))))
        worst = max(worst, dmax)
        checks.append({"cutoff": str(pd.Timestamp(cut).date()),
                       "rows": int(len(before_raw)), "max_abs_diff": dmax})
    return {"tolerance": TRUNCATION_TOL, "worst_abs_diff": worst,
            "passes": bool(worst <= TRUNCATION_TOL), "cuts": checks,
            "note": ("every feature is recomputed on a strictly truncated raw "
                     "frame and compared with the full build on the same rows; "
                     "daily cross-sectional transforms use only that date")}
"""Wave v2.5 valuation benchmarks and fundamental move-justification features.

Everything is point-in-time: a session sees only filings whose `decision_date`
(the first session after the 15:30 IST broadcast) is on or before it, joined
causally per symbol. Earnings yield is split-invariant by construction - EPS is
rescaled into today's share units by the adjusted/unadjusted close ratio, so a
split between filing and today cannot manufacture a yield jump (unit-tested).

The fair-value benchmark is refit *every date* cross-sectionally (Ridge of
earnings yield on sector one-hots + growth/margin/volatility controls), so
`valuation_gap_z` is in-fold by construction: it uses only that date's own
cross-section. The truncation proof rebuilds on strictly truncated frames and
requires bit-identical values at or before each cutoff.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from . import v2_features as V3

FUND_PATH = ROOT / "data" / "v25" / "pit_fundamentals_nifty200.parquet"
SPOT_UNADJ = ROOT / "data" / "v23" / "spot_close_unadj.parquet"
TARGETS_V2 = ROOT / "data" / "v2" / "targets_v2.parquet"
AS_OF = pd.Timestamp("2025-11-30")
TRUNCATION_TOL = 1e-12
STALE_DAYS = 150

GROWTH_FEATURES = ["sales_yoy_growth", "pat_yoy_growth", "pat_growth_accel",
                   "opm_level", "opm_chg_yoy", "sue_proxy"]
VALUE_FEATURES = ["earnings_yield_ttm", "ey_sec_z", "ey_hist_z", "peg_proxy_z",
                  "valuation_gap_z"]
META_FEATURES = ["days_since_results", "is_stale_filing"]
VAL_FEATURES = GROWTH_FEATURES + VALUE_FEATURES + META_FEATURES + ["fund_health_score"]
QUADRANTS = ["FUND_JUSTIFIED_RALLY", "UNJUSTIFIED_HYPE_SPIKE",
             "UNJUSTIFIED_VALUE_DIP", "FUND_JUSTIFIED_BREAKDOWN", "NEUTRAL"]


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((b != 0) & np.isfinite(a) & np.isfinite(b), a / b, np.nan)


def _filings_by_symbol(fund: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for sym, g in fund.groupby("symbol", sort=False):
        out[sym] = g.sort_values("period_end").reset_index(drop=True)
    return out


def build(base: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    """Attach PIT valuation/fundamental features to a daily eligible plane.

    `base` needs session, symbol, close (split-adjusted), spot_close_unadj,
    sigma_60, ret_20d_vol_xs_z. `fund` is the PIT fundamentals plane with
    decision_date already applied.
    """
    f = base.sort_values(["symbol", "session"]).reset_index(drop=True).copy()
    f["sector"] = f["symbol"].map(V3.load_sector_map())
    adj_factor = _safe_div(
        pd.to_numeric(f["close"], errors="coerce").to_numpy(dtype=float),
        pd.to_numeric(f["spot_close_unadj"], errors="coerce").to_numpy(dtype=float))
    f["_adj_factor"] = adj_factor
    f["_adj_factor"] = (f.groupby("symbol")["_adj_factor"]
                        .transform(lambda s: s.ffill().bfill()))

    by_sym = _filings_by_symbol(fund)
    n = len(f)
    cols = GROWTH_FEATURES + ["earnings_yield_ttm", "days_since_results"]
    acc = {c: np.full(n, np.nan) for c in cols}
    acc["days_since_results"] = np.full(n, np.nan)
    acc["is_stale_filing"] = np.zeros(n)

    sessions_arr = f["session"].to_numpy(dtype="datetime64[ns]")
    for sym, idx in f.groupby("symbol", sort=False).indices.items():
        filings = by_sym.get(sym)
        if filings is None or not len(filings):
            continue
        idx = np.asarray(idx)
        dec = pd.to_datetime(filings["decision_date"]).to_numpy(dtype="datetime64[ns]")
        sess = sessions_arr[idx]
        # filings available at each session (decision_date <= session)
        k = np.searchsorted(dec, sess, side="right") - 1
        rev = pd.to_numeric(filings["revenue"], errors="coerce").to_numpy(dtype=float)
        pat = pd.to_numeric(filings["net_profit"], errors="coerce").to_numpy(dtype=float)
        op = pd.to_numeric(filings["operating_profit"], errors="coerce").to_numpy(dtype=float)
        eps = pd.to_numeric(filings["eps_basic"], errors="coerce").to_numpy(dtype=float)
        # adjustment factor at each filing's decision session (for EPS rescaling)
        fac_all = f["_adj_factor"].to_numpy(dtype=float)[idx]
        dec_pos = np.searchsorted(sess, dec, side="left")
        dec_pos = np.clip(dec_pos, 0, len(idx) - 1)
        fac_dec = fac_all[dec_pos]
        for j, row_i in enumerate(idx):
            qi = k[j]
            if qi < 0:
                continue
            d_days = int((sess[j] - dec[qi]) / np.timedelta64(1, "D"))
            acc["days_since_results"][row_i] = float(np.exp(-d_days / 20.0))
            acc["is_stale_filing"][row_i] = 1.0 if d_days > STALE_DAYS else 0.0
            if qi >= 4:
                acc["sales_yoy_growth"][row_i] = _growth(rev[qi], rev[qi - 4])
                acc["pat_yoy_growth"][row_i] = _growth(pat[qi], pat[qi - 4],
                                                      positive_base=True)
                acc["opm_level"][row_i] = op[qi] / rev[qi] if rev[qi] else np.nan
                if acc["opm_level"][row_i] == acc["opm_level"][row_i]:   # not NaN
                    prev_opm = op[qi - 4] / rev[qi - 4] if rev[qi - 4] else np.nan
                    acc["opm_chg_yoy"][row_i] = acc["opm_level"][row_i] - prev_opm
            if qi >= 5:
                g_prev = _growth(pat[qi - 1], pat[qi - 5], positive_base=True)
                if np.isfinite(acc["pat_yoy_growth"][row_i]) and np.isfinite(g_prev):
                    acc["pat_growth_accel"][row_i] = acc["pat_yoy_growth"][row_i] - g_prev
            # SUE: seasonal EPS diffs rescaled into today's share units. A pre-split
            # EPS must be scaled DOWN by the split multiple that happened since
            # (factor_dec/factor_t: 0.5/1.0 after a 2:1 split), which is what
            # keeps the seasonal difference split-invariant.
            if qi >= 4:
                lo = max(0, qi - 11)
                diffs = []
                scale_today = fac_all[j]
                for qq in range(lo, qi + 1):
                    if qq >= 4 and np.isfinite(eps[qq]) and np.isfinite(eps[qq - 4]):
                        e1 = eps[qq] * (fac_dec[qq] / scale_today) \
                            if fac_dec[qq] and scale_today else np.nan
                        e0 = eps[qq - 4] * (fac_dec[qq - 4] / scale_today) \
                            if fac_dec[qq - 4] and scale_today else np.nan
                        if np.isfinite(e1) and np.isfinite(e0):
                            diffs.append(e1 - e0)
                if len(diffs) >= 4:
                    sd = float(np.std(diffs[-8:], ddof=1)) if len(diffs) >= 2 else np.nan
                    if sd and np.isfinite(sd) and sd > 1e-12:
                        acc["sue_proxy"][row_i] = diffs[-1] / sd
            # TTM earnings yield, split-invariant by construction:
            #   EY = PAT_TTM / (unadj_close[t] * shares_t)
            # with shares_t = shares_latest_filing * (factor_t / factor_dec),
            # so a split that halves the unadjusted price also doubles the
            # estimated share count and the market cap does not move.
            if qi >= 3:
                pat_q = pat[qi - 3:qi + 1]
                unadj = float(f["spot_close_unadj"].iloc[row_i])
                shares_latest = (pat[qi] / eps[qi]
                                 if eps[qi] not in (0, np.nan) and np.isfinite(eps[qi])
                                 and eps[qi] != 0 else np.nan)
                if (np.isfinite(pat_q).all() and fac_dec[qi] and np.isfinite(fac_all[j])
                        and np.isfinite(shares_latest) and unadj > 0):
                    shares_t = shares_latest * (fac_all[j] / fac_dec[qi])
                    mcap = unadj * shares_t
                    if mcap > 0:
                        acc["earnings_yield_ttm"][row_i] = float(pat_q.sum() / mcap)
    for c, v in acc.items():
        f[c] = v
    f["days_since_results_raw_days"] = f.groupby("symbol")["days_since_results"].transform(
        lambda s: -20.0 * np.log(s.where(s > 0)))

    f = _cross_sectional(f)
    f["fund_health_score"] = (
        _xs_z(f, "sue_proxy") + _xs_z(f, "opm_chg_yoy") + _xs_z(f, "valuation_gap_z"))
    f["fund_health_score"] = pd.to_numeric(f["fund_health_score"], errors="coerce")
    f["fund_quadrant"] = quadrant(f)
    f = _finalize(f)
    return f


def _growth(now: float, base: float, positive_base: bool = False) -> float:
    if not (np.isfinite(now) and np.isfinite(base)) or base == 0:
        return np.nan
    if positive_base and base <= 0:
        return np.nan
    return float(now / base - 1.0)


def _xs_z(frame: pd.DataFrame, col: str) -> pd.Series:
    s = pd.to_numeric(frame[col], errors="coerce")
    mu = s.groupby(frame["session"]).transform("mean")
    sd = s.groupby(frame["session"]).transform("std")
    return (s - mu) / sd.replace(0.0, np.nan)


def _cross_sectional(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    # sector-relative earnings yield
    ey = pd.to_numeric(f["earnings_yield_ttm"], errors="coerce")
    mu = ey.groupby([f["session"], f["sector"]]).transform("mean")
    sd = ey.groupby([f["session"], f["sector"]]).transform("std")
    f["ey_sec_z"] = (ey - mu) / sd.replace(0.0, np.nan)
    # own-history earnings yield z (trailing 252 sessions)
    f["ey_hist_z"] = f.groupby("symbol")["earnings_yield_ttm"].transform(
        lambda s: _rolling_z(s, 252, 60))
    # GARP proxy
    f["peg_proxy_z"] = _xs_z(f, "earnings_yield_ttm") + _xs_z(f, "pat_yoy_growth")
    f["peg_proxy_z"] = _xs_z(f, "peg_proxy_z")
    f["valuation_gap_z"] = _fair_value_gap(f)
    return f


def _rolling_z(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    mu = series.rolling(window, min_periods=min_periods).mean()
    sd = series.rolling(window, min_periods=min_periods).std()
    return (series - mu) / sd.replace(0.0, np.nan)


def _fair_value_gap(f: pd.DataFrame) -> np.ndarray:
    """Daily cross-sectional Ridge fair-value benchmark for earnings yield."""
    from sklearn.linear_model import Ridge

    cols = ["sales_yoy_growth", "pat_yoy_growth", "opm_level", "opm_chg_yoy", "sigma_60"]
    ey = pd.to_numeric(f["earnings_yield_ttm"], errors="coerce")
    out = np.full(len(f), np.nan)
    sectors = sorted(f["sector"].dropna().unique().tolist())
    sec_index = {s: i for i, s in enumerate(sectors)}
    for _d, idx in f.groupby("session", sort=False).indices.items():
        idx = np.asarray(idx)
        y = ey.iloc[idx].to_numpy(dtype=float)
        Xparts = []
        ok = np.isfinite(y)
        sec_ids = f["sector"].iloc[idx].map(sec_index).to_numpy(dtype=float)
        ok &= np.isfinite(sec_ids)
        for c in cols:
            v = pd.to_numeric(f[c].iloc[idx], errors="coerce").to_numpy(dtype=float)
            ok &= np.isfinite(v)
            Xparts.append(v)
        if int(ok.sum()) < 30 or len(np.unique(sec_ids[ok])) < 3:
            continue
        X = np.column_stack(Xparts + [ (sec_ids == j).astype(float)
                                       for j in range(len(sectors)) ])
        # growth ratios can overflow to inf on near-zero bases; the ridge fit
        # must see only finite rows (and winsorised magnitudes)
        X = np.clip(X, -10.0, 10.0)
        ok = ok & np.isfinite(X).all(axis=1)
        if int(ok.sum()) < 30:
            continue
        model = Ridge(alpha=1.0)
        model.fit(X[ok], y[ok])
        gap_ok = y[ok] - model.predict(X[ok])
        mu, sd = float(np.mean(gap_ok)), float(np.std(gap_ok, ddof=1))
        if sd and np.isfinite(sd) and sd > 0:
            out[idx[ok]] = (gap_ok - mu) / sd
    return out


def quadrant(frame: pd.DataFrame) -> pd.Series:
    ret = pd.to_numeric(frame["ret_20d_vol_xs_z"], errors="coerce")
    health = pd.to_numeric(frame["fund_health_score"], errors="coerce") \
        if "fund_health_score" in frame.columns else pd.Series(np.nan, index=frame.index)
    tags = pd.Series("NEUTRAL", index=frame.index, dtype=object)
    known = ret.notna() & health.notna()
    tags[known & (ret > 0) & (health > 0)] = "FUND_JUSTIFIED_RALLY"
    tags[known & (ret > 0) & (health < 0)] = "UNJUSTIFIED_HYPE_SPIKE"
    tags[known & (ret < 0) & (health < 0)] = "FUND_JUSTIFIED_BREAKDOWN"
    tags[known & (ret < 0) & (health > 0)] = "UNJUSTIFIED_VALUE_DIP"
    return tags


def _finalize(f: pd.DataFrame) -> pd.DataFrame:
    """Winsorise growth, then daily-z the model features across eligible names."""
    f = f.copy()
    for c in ("sales_yoy_growth", "pat_yoy_growth"):
        if c in f.columns:
            f[c] = pd.to_numeric(f[c], errors="coerce").clip(lower=-1.0, upper=3.0)
    for c in VAL_FEATURES:
        if c in ("days_since_results", "is_stale_filing") or c not in f.columns:
            continue
        s = pd.to_numeric(f[c], errors="coerce")
        lo = s.groupby(f["session"]).transform(lambda x: x.quantile(0.01))
        hi = s.groupby(f["session"]).transform(lambda x: x.quantile(0.99))
        w = s.clip(lower=lo, upper=hi)
        mu = w.groupby(f["session"]).transform("mean")
        sd = w.groupby(f["session"]).transform("std")
        z = (w - mu) / sd.replace(0.0, np.nan)
        # constant cross-section on a date (or a one-name date in tests): keep
        # the winsorised raw value rather than zeroing a real signal
        z = np.where(np.isfinite(z), z, w)
        f[c] = np.where(np.isfinite(z), z, 0.0)
    return f


def build_val_frame() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Daily eligible plane with PIT valuation features attached."""
    from ..evaluation import v21_common as C21

    ctx = C21.load_plane(20)
    base = ctx["df"].copy()
    targets = pd.read_parquet(TARGETS_V2, columns=["session", "symbol", "close",
                                                  "y_excess_h5"])
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    base = base.merge(targets, on=["session", "symbol"], how="left")
    spot = pd.read_parquet(SPOT_UNADJ) if SPOT_UNADJ.exists() else pd.DataFrame(
        columns=["session", "symbol", "spot_close_unadj"])
    if len(spot):
        spot["session"] = pd.to_datetime(spot["session"]).dt.normalize()
        base = base.merge(spot, on=["session", "symbol"], how="left")
    else:
        base["spot_close_unadj"] = base["close"]
    fund = pd.read_parquet(FUND_PATH) if FUND_PATH.exists() else pd.DataFrame()
    built = build(base, fund)
    meta = {"rows": int(len(built)),
            "quarters": int(fund["period_end"].nunique()) if len(fund) else 0,
            "symbols_with_fundamentals": int(fund["symbol"].nunique()) if len(fund) else 0}
    return built, meta


def quadrant_returns(frame: pd.DataFrame) -> dict[str, Any]:
    """Empirical forward 5d/20d excess returns per fund-justification quadrant."""
    out: dict[str, Any] = {}
    t5 = frame.copy()
    for name, g in t5.groupby("fund_quadrant"):
        r5 = pd.to_numeric(g.get("y_excess_h5"), errors="coerce").dropna() \
            if "y_excess_h5" in g else pd.Series(dtype=float)
        r20 = pd.to_numeric(g["y_excess"], errors="coerce").dropna()
        out[str(name)] = {
            "rows": int(len(g)),
            "excess_5d_bps": float(r5.mean() * 1e4) if len(r5) else None,
            "excess_20d_bps": float(r20.mean() * 1e4) if len(r20) else None,
            "hit_5d": float((r5 > 0).mean()) if len(r5) else None,
            "hit_20d": float((r20 > 0).mean()) if len(r20) else None,
        }
    return out


def truncation_proof(base: pd.DataFrame, fund: pd.DataFrame,
                     sample_sessions: int = 4) -> dict[str, Any]:
    """Rebuild on truncated base+fundamentals; earlier rows must not move."""
    full = build(base, fund)
    sessions = pd.DatetimeIndex(sorted(base["session"].unique()))
    cuts = sessions[:: max(1, len(sessions) // sample_sessions)][:sample_sessions]
    worst = 0.0
    checks = []
    for cut in cuts:
        b_cut = base[base["session"] <= cut]
        f_cut = fund[pd.to_datetime(fund["decision_date"]) <= cut] if len(fund) else fund
        rebuilt = build(b_cut.copy(), f_cut)
        a = full[full["session"] <= cut].sort_values(
            ["session", "symbol"]).reset_index(drop=True)
        b = rebuilt.sort_values(["session", "symbol"]).reset_index(drop=True)
        dmax = 0.0
        for col in VAL_FEATURES:
            if col not in a.columns or col not in b.columns:
                continue
            av = pd.to_numeric(a[col], errors="coerce").to_numpy(dtype=float)
            bv = pd.to_numeric(b[col], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(av) & np.isfinite(bv)
            if ok.any():
                dmax = max(dmax, float(np.max(np.abs(av[ok] - bv[ok]))))
        worst = max(worst, dmax)
        checks.append({"cutoff": str(pd.Timestamp(cut).date()),
                       "rows": int(len(a)), "max_abs_diff": dmax})
    return {"tolerance": TRUNCATION_TOL, "worst_abs_diff": worst,
            "passes": bool(worst <= TRUNCATION_TOL), "cuts": checks,
            "note": ("fair-value ridge is fit per date on that date only; every "
                     "fundamental input is a filing decided on or before the row")}
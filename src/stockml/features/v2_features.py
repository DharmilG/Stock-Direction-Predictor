"""M3: Feature Factory v2 - tabular only, stationarity first.

Everything in this module is a pure function of the data available at the close
of session t, on the M1/M2 eligible plane, restricted to the 200 NIFTY 200
names. There is no news, no NLP and no yfinance volume anywhere: M2 proved the
yfinance volume field under-reports (225 eligible rows with zero volume while
NSE Bhavcopy reported turnover), so ALL flow and liquidity features come from
Bhavcopy rupee turnover (TOTTRDVAL) and DELIV_PER - split-invariant, because
DELIV_PER is a ratio and TOTTRDVAL is rupees, not share counts.

Buckets:
  1. multi-horizon vol-adjusted returns, trend structure, overnight gap, CLV
  2. Bhavcopy institutional flow and liquidity (delivery, turnover, amihud)
  3. volatility term structure, downside/tail risk, drawdown
  4. cross-sectional and sector-relative z-scores (eligible names only, daily
     winsorisation at [1%, 99%] before z-scoring)
  5. market regime context from ^NSEI and ^INDIAVIX plus universe breadth

Quarantine propagation (M2 contract): every price-derived return, volatility,
range and SMA statistic uses a STRICT window (all observations required), so a
window that straddles a quarantined close is NaN rather than a shorter sample.
That is the concrete meaning of "never compute rolling price returns/vol over a
quarantined close". Rolling maxima skip a NaN (they can only understate a peak,
never invent one), and Bhavcopy-flow windows stay relaxed because a missing
Bhavcopy row is a coverage gap, not a defective price. Quarantined rows never
enter an eligible cross-section, breadth or dispersion statistic.

Collinearity and signal diagnostics are computed strictly on sessions
<= 2025-11-30. The 12-month holdout from 2025-12-01 is never inspected.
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

from ..config import ROOT
from ..utils.io import atomic_write_parquet
from ..utils.logging import setup_logging

TARGETS = ROOT / "data" / "v2" / "targets_v2.parquet"
BHAVCOPY = ROOT / "data" / "raw_v2" / "nse_bhavcopy_v2.parquet"
CAL_PATH = ROOT / "data" / "reference" / "trading_calendar.parquet"
SECTOR_MAP = ROOT / "data" / "reference" / "sector_map_v2.json"
NIFTY_PATH = ROOT / "data" / "raw_v2" / "IDX_NSEI_DAILY.parquet"
VIX_PATH = ROOT / "data" / "raw_v2" / "IDX_INDIAVIX_DAILY.parquet"
OUT_PATH = ROOT / "data" / "v2" / "features_v2.parquet"
SELECTED_PATH = ROOT / "config" / "features_v2_selected.yaml"
REPORT_PATH = ROOT / "results" / "v2_m3_feature_diagnostics.json"

OOF_END = pd.Timestamp("2025-11-30")
HOLDOUT_START = pd.Timestamp("2025-12-01")

SIGMA_FLOOR = 0.005
EPS = 1e-9
CORR_PRUNE = 0.85
MIN_SECTOR_N = 4
WINSOR = (0.01, 0.99)
VIX_FFILL_LIMIT = 2
TRUNCATION_DATES = [pd.Timestamp("2021-03-15"), pd.Timestamp("2023-06-30"),
                    pd.Timestamp("2025-06-30")]
TRUNCATION_TOL = 1e-12

PRICE_FEATURES = [
    "ret_1d_vol", "ret_3d_vol", "ret_5d_vol", "ret_20d_vol", "ret_60d_vol",
    "ret_120d_vol", "ret_252_20_vol",
    "dist_from_52w_high", "dist_from_sma_50", "dist_from_sma_200",
    "overnight_gap_z20", "intraday_clv", "mean_clv_5d",
]
FLOW_FEATURES = [
    "deliv_per_z20", "deliv_per_level_20d", "log_turnover_z20",
    "deliv_value_ratio_20d", "signed_deliv_shock_1d", "signed_deliv_shock_5d",
    "amihud_20d", "amihud_z60",
]
RISK_FEATURES = [
    "sigma_5", "sigma_20", "sigma_60", "vol_ratio_5_60", "vol_ratio_20_60",
    "downside_vol_20", "parkinson_vol_20", "atr_pct_14", "max_dd_60d",
]
# drivers that receive a market-relative z-score
XS_Z_DRIVERS = ["ret_5d_vol", "ret_20d_vol", "ret_60d_vol", "ret_252_20_vol",
                "deliv_per_z20", "log_turnover_z20", "sigma_20", "amihud_20d"]
# drivers that receive a sector-relative z-score
SEC_Z_DRIVERS = ["ret_5d_vol", "ret_20d_vol", "ret_60d_vol", "deliv_per_z20",
                 "sigma_20"]
MARKET_FEATURES = [
    "nifty_ret_20d", "nifty_ret_60d", "nifty_vol_20d",
    "india_vix_level", "india_vix_chg_5d", "india_vix_z60",
    "mkt_breadth_50dma", "xs_return_dispersion_5d",
]
XS_Z_FEATURES = [f"{d}_xs_z" for d in XS_Z_DRIVERS]
SEC_Z_FEATURES = [f"{d}_sec_z" for d in SEC_Z_DRIVERS]
ENGINEERED = PRICE_FEATURES + FLOW_FEATURES + RISK_FEATURES + XS_Z_FEATURES + SEC_Z_FEATURES + MARKET_FEATURES
TARGET_COLS = ["y_reg_h5", "y_reg_h10", "y_reg_h20"]
KEY_COLS = ["session", "symbol", "is_eligible", "dq_flat_tape5", "dq_quarantined_h20"]


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _mp(window: int) -> int:
    """Minimum observations for a window: half the window, never below 3."""
    return max(3, window // 2)


def _rmean(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window, min_periods=_mp(window)).mean()


def _rstd(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window, min_periods=_mp(window)).std(ddof=1)


def _rmean_full(s: pd.Series, window: int) -> pd.Series:
    """Rolling mean that demands ALL `window` observations.

    Used for every price-derived return / volatility / range statistic: a window
    that reaches across a quarantined (NaN) close would otherwise report a vol
    computed from a shorter or differently-shaped sample, which is exactly the
    silent read of a defective close that M2's quarantine exists to prevent.
    Such a window stays NaN instead.
    """
    return s.rolling(window, min_periods=window).mean()


def _rstd_full(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window, min_periods=window).std(ddof=1)


def _rmax(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window, min_periods=_mp(window)).max()


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    out = a / b
    return out.where(b.abs() > EPS, np.nan)


def _zscore(s: pd.Series, window: int) -> pd.Series:
    m = _rmean(s, window)
    sd = _rstd(s, window)
    return _safe_div(s - m, sd)


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def load_calendar() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(CAL_PATH).iloc[:, 0])).tz_localize(None)


def load_sector_map() -> dict[str, str]:
    """The 18-sector NSE map. Values are plain sector names, not nested dicts."""
    import yaml

    raw = yaml.safe_load(SECTOR_MAP.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for sym, spec in (raw or {}).items():
        if str(sym).startswith("_"):
            continue
        if isinstance(spec, dict):                       # nested form, if it ever returns
            sector = str(spec.get("sector", "Unknown"))
        else:
            sector = str(spec).strip() or "Unknown"
        out[str(sym)] = sector
    return out


def align_series(frame: pd.DataFrame, cal: pd.DatetimeIndex, col: str,
                 ffill_limit: int = 0) -> tuple[pd.Series, dict[str, Any]]:
    """Align one daily series onto the canonical calendar.

    Missing sessions are only ever forward-filled, and never more than
    `ffill_limit` at a run: a longer gap stays NaN rather than being invented,
    and backward fill is never used. Returns the aligned series plus counts.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(frame.index)).tz_localize(None)
    s = pd.Series(pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float),
                  index=idx)
    s = s.reindex(cal)
    missing = int(s.isna().sum())
    filled = s.ffill(limit=ffill_limit) if ffill_limit else s
    n_filled = int(missing - filled.isna().sum())
    stats = {
        "missing_on_calendar": missing,
        "forward_filled_sessions": n_filled,
        "left_nan_after_ffill": int(filled.isna().sum()),
        "backward_filled_sessions": 0,
    }
    return filled, stats


def load_market(cal: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict[str, Any]]:
    """^NSEI and ^INDIAVIX aligned to the canonical calendar."""
    stats: dict[str, Any] = {"calendar_sessions": int(len(cal))}
    nifty_raw = pd.read_parquet(NIFTY_PATH)
    nifty, nifty_stats = align_series(nifty_raw, cal, "close", ffill_limit=0)
    stats["nifty"] = nifty_stats

    vix_raw = pd.read_parquet(VIX_PATH)
    vix, vix_stats = align_series(vix_raw, cal, "close", ffill_limit=VIX_FFILL_LIMIT)
    vix_stats = dict(vix_stats)
    vix_stats["ffill_limit"] = VIX_FFILL_LIMIT
    stats["india_vix"] = vix_stats

    market = pd.DataFrame({"nifty_close": nifty, "vix_close": vix})
    return market, stats


def load_bhavcopy() -> pd.DataFrame:
    b = pd.read_parquet(BHAVCOPY)
    b["session"] = pd.to_datetime(b["date"]).dt.normalize()
    b["tot_trd_val_inr"] = pd.to_numeric(b["turnover_lacs"], errors="coerce") * 1e5
    b["deliv_per"] = pd.to_numeric(b["deliv_per"], errors="coerce")
    return b[["session", "symbol", "tot_trd_val_inr", "deliv_per"]].sort_values(
        ["symbol", "session"])


# --------------------------------------------------------------------------- #
# per-symbol point-in-time features (buckets 1-3)
# --------------------------------------------------------------------------- #
def symbol_features(g: pd.DataFrame) -> pd.DataFrame:
    """All backward-looking features for one symbol. Index preserved."""
    quar = g["dq_quarantined_h20"].fillna(False).astype(bool)
    close = pd.to_numeric(g["close"], errors="coerce").where(~quar)
    high = pd.to_numeric(g["high"], errors="coerce").where(~quar)
    low = pd.to_numeric(g["low"], errors="coerce").where(~quar)
    open_ = pd.to_numeric(g["open"], errors="coerce").where(~quar)
    tv = pd.to_numeric(g["tot_trd_val_inr"], errors="coerce")
    deliv = pd.to_numeric(g["deliv_per"], errors="coerce")

    # fill_method=None is deliberate: the default 'pad' would forward-fill a
    # quarantined close into the next session's return and defeat the M2 mask.
    ret1 = close.pct_change(fill_method=None)
    # price-derived return / volatility / range statistics use STRICT windows:
    # a window that straddles a quarantined close is NaN, not a shorter sample.
    sigma_5 = _rstd_full(ret1, 5).clip(lower=SIGMA_FLOOR)
    sigma_20 = _rstd_full(ret1, 20).clip(lower=SIGMA_FLOOR)
    sigma_60 = _rstd_full(ret1, 60).clip(lower=SIGMA_FLOOR)

    def vol_adj(k: int) -> pd.Series:
        # close[t]/close[t-k] - 1 over sigma_20 * sqrt(k)
        raw = close / close.shift(k) - 1.0
        return _safe_div(raw, sigma_20 * math.sqrt(k))

    clv = _safe_div(close - low, high - low + EPS)

    log_tv = np.log1p(tv)
    deliv_z = _zscore(deliv, 20)
    deliv_value = tv * deliv / 100.0
    illiq = _safe_div(ret1.abs(), tv / 1e7)
    amihud = np.log1p(_rmean(illiq, 20))
    signed_shock_1d = np.sign(ret1) * deliv_z
    signed_shock_5d = _safe_div(
        (ret1 * deliv_z).rolling(5, min_periods=5).sum(), sigma_20)

    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    atr_14 = _rmean_full(tr, 14)

    feats = pd.DataFrame(index=g.index)
    feats["ret_1d_vol"] = _safe_div(ret1, sigma_20)
    feats["ret_3d_vol"] = vol_adj(3)
    feats["ret_5d_vol"] = vol_adj(5)
    feats["ret_20d_vol"] = vol_adj(20)
    feats["ret_60d_vol"] = vol_adj(60)
    feats["ret_120d_vol"] = vol_adj(120)
    feats["ret_252_20_vol"] = _safe_div(
        close.shift(20) / close.shift(252) - 1.0, sigma_20 * math.sqrt(232))
    # rolling maxima skip a NaN rather than invent a peak, so a quarantined high
    # can only understate the 52-week high, never fabricate one
    feats["dist_from_52w_high"] = _safe_div(close, _rmax(high, 252)) - 1.0
    feats["dist_from_sma_50"] = _safe_div(close, _rmean_full(close, 50)) - 1.0
    feats["dist_from_sma_200"] = _safe_div(close, _rmean_full(close, 200)) - 1.0
    feats["overnight_gap_z20"] = _safe_div(open_ / prev_close - 1.0, sigma_20)
    feats["intraday_clv"] = clv
    feats["mean_clv_5d"] = _rmean_full(clv, 5)

    feats["deliv_per_z20"] = deliv_z
    feats["deliv_per_level_20d"] = _rmean(deliv, 20)
    feats["log_turnover_z20"] = _zscore(log_tv, 20)
    feats["deliv_value_ratio_20d"] = _safe_div(deliv_value, _rmean(deliv_value, 20))
    feats["signed_deliv_shock_1d"] = signed_shock_1d
    feats["signed_deliv_shock_5d"] = signed_shock_5d
    feats["amihud_20d"] = amihud
    feats["amihud_z60"] = _zscore(amihud, 60)

    feats["sigma_5"] = sigma_5
    feats["sigma_20"] = sigma_20
    feats["sigma_60"] = sigma_60
    feats["vol_ratio_5_60"] = _safe_div(sigma_5, sigma_60)
    feats["vol_ratio_20_60"] = _safe_div(sigma_20, sigma_60)
    feats["downside_vol_20"] = np.sqrt(_rmean_full(np.minimum(ret1, 0.0) ** 2, 20))
    feats["parkinson_vol_20"] = np.sqrt(
        _rmean_full(np.log(high / low) ** 2, 20) / (4.0 * math.log(2.0)))
    feats["atr_pct_14"] = _safe_div(atr_14, close)
    feats["max_dd_60d"] = _safe_div(close, _rmax(close, 60)) - 1.0
    # same strict SMA_50 as dist_from_sma_50, so breadth and the feature agree
    feats["sma_50_level"] = _rmean_full(close, 50)
    return feats


def compute_symbol_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Run symbol_features for every symbol and stitch the result back on."""
    parts = []
    for sym, g in panel.sort_values(["symbol", "session"]).groupby("symbol", sort=False):
        part = symbol_features(g)
        part["session"] = g["session"].to_numpy()
        part["symbol"] = sym
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out = out.merge(panel[["session", "symbol", "is_eligible", "dq_flat_tape5",
                           "dq_quarantined_h20", "close"]],
                    on=["session", "symbol"], how="left")
    # `sma_50_level` and `close` are internal to breadth; the final frame drops them.
    return out


# --------------------------------------------------------------------------- #
# cross-sectional transforms (bucket 4)
# --------------------------------------------------------------------------- #
def _winsor_z(frame: pd.DataFrame, group_col: Any, col: str) -> pd.Series:
    """Daily winsorise at [1%, 99%] then z-score. No look-ahead: same date only."""
    cols = [group_col] if isinstance(group_col, str) else list(group_col)
    q01 = frame.groupby(cols)[col].quantile(WINSOR[0])
    q99 = frame.groupby(cols)[col].quantile(WINSOR[1])
    key = pd.Series(list(zip(*[frame[c] for c in cols])), index=frame.index) if len(cols) > 1 \
        else frame[cols[0]]
    lo = key.map(q01).astype(float)
    hi = key.map(q99).astype(float)
    x = frame[col].clip(lo, hi)
    grp = pd.Series(list(zip(*[frame[c] for c in cols])), index=frame.index) if len(cols) > 1 \
        else frame[cols[0]]
    m = x.groupby(grp).transform("mean")
    sd = x.groupby(grp).transform("std")
    return _safe_div(x - m, sd)


def add_cross_sectional(panel: pd.DataFrame, sector_map: dict[str, str]) -> dict[str, Any]:
    """Market- and sector-relative z-scores, eligible non-quarantined names only."""
    sub = panel[panel["is_eligible"] & ~panel["dq_quarantined_h20"].fillna(False).astype(bool)].copy()
    sub["sector"] = sub["symbol"].map(lambda s: sector_map.get(s, "Unknown"))
    drivers = PRICE_FEATURES + FLOW_FEATURES + RISK_FEATURES
    present = [c for c in XS_Z_DRIVERS if c in sub.columns]

    stats: dict[str, Any] = {"cross_section_rows": int(len(sub)),
                             "sessions_in_cross_section": int(sub["session"].nunique()),
                             "sectors": sorted(sub["sector"].unique().tolist())}

    # market-relative: winsorise across the whole eligible universe for the day
    for d in present:
        sub[f"{d}_xs_z"] = _winsor_z(sub, "session", d)

    # sector-relative, with the n < 4 guardrail (counts non-NaN driver values)
    fallback_groups = 0
    fallback_rows = 0
    thin_any = pd.Series(False, index=sub.index)
    for d in SEC_Z_DRIVERS:
        if d not in sub.columns:
            continue
        counts = sub.groupby(["session", "sector"])[d].transform(lambda s: int(s.notna().sum()))
        thin = counts < MIN_SECTOR_N
        thin_any |= thin
        fallback_rows += int(thin.sum())
        z = _winsor_z(sub, ["session", "sector"], d)
        z = z.where(~thin, 0.0)
        sub[f"{d}_sec_z"] = z
    fallback_groups = int(sub.loc[thin_any, ["session", "sector"]].drop_duplicates().shape[0])

    stats.update({
        "sector_fallback_min_n": MIN_SECTOR_N,
        "sector_fallback_group_triggers": int(fallback_groups),
        "sector_fallback_rows": int(fallback_rows),
        "sector_counts": sub["sector"].value_counts().to_dict(),
        "sector_fallback_rows_by_sector": (
            sub.loc[thin_any, "sector"].value_counts().to_dict() if thin_any.any() else {}),
        "sector_fallback_note": "a (date, sector) cell is skipped for a driver when "
                                "fewer than MIN_SECTOR_N names there have a non-NaN "
                                "value for that driver, so a tiny-sample std is never "
                                "divided by",
    })
    out = panel.merge(
        sub[["session", "symbol"] + XS_Z_FEATURES + SEC_Z_FEATURES],
        on=["session", "symbol"], how="left")
    return out, stats


# --------------------------------------------------------------------------- #
# market regime and universe breadth (bucket 5)
# --------------------------------------------------------------------------- #
def add_market_features(panel: pd.DataFrame, market: pd.DataFrame,
                        market_stats: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach the market-regime block, or NaN columns when no market input exists."""
    if market is None or len(market) == 0 or "nifty_close" not in getattr(market, "columns", []):
        out = panel.copy()
        for c in MARKET_FEATURES:
            out[c] = np.nan
        return out, {"market_features": "no market input supplied"}
    n_close = market["nifty_close"]
    v_close = market["vix_close"]
    n_ret = n_close.pct_change(fill_method=None)
    m = pd.DataFrame(index=market.index)
    m["nifty_ret_20d"] = n_close / n_close.shift(20) - 1.0
    m["nifty_ret_60d"] = n_close / n_close.shift(60) - 1.0
    m["nifty_vol_20d"] = _rstd(n_ret, 20)
    m["india_vix_level"] = v_close
    m["india_vix_chg_5d"] = v_close / v_close.shift(5) - 1.0
    m["india_vix_z60"] = _zscore(v_close, 60)
    m = m.where(np.isfinite(m), np.nan)

    # breadth and dispersion are per-date quantities over eligible names, so a
    # truncated panel reproduces them exactly (proved in the truncation test).
    sub = panel[panel["is_eligible"] & ~panel["dq_quarantined_h20"].fillna(False).astype(bool)]
    sma = pd.to_numeric(sub["sma_50_level"], errors="coerce")
    above = (pd.to_numeric(sub["close"], errors="coerce") > sma).astype(float).where(sma.notna())
    breadth = above.groupby(sub["session"]).mean()
    disp = pd.to_numeric(sub["ret_5d_vol"], errors="coerce").groupby(sub["session"]).std()
    m["mkt_breadth_50dma"] = m.index.map(breadth)
    m["xs_return_dispersion_5d"] = m.index.map(disp)
    m["mkt_breadth_50dma"] = m["mkt_breadth_50dma"].astype(float)
    m["xs_return_dispersion_5d"] = m["xs_return_dispersion_5d"].astype(float)

    out = panel.merge(m.reset_index().rename(columns={"index": "session"}), on="session", how="left")
    stats = dict(market_stats)
    stats.update({
        "breadth_sessions_with_value": int(m["mkt_breadth_50dma"].notna().sum()),
        "breadth_min": float(m["mkt_breadth_50dma"].min()),
        "breadth_max": float(m["mkt_breadth_50dma"].max()),
        "dispersion_sessions_with_value": int(m["xs_return_dispersion_5d"].notna().sum()),
    })
    return out, stats


# --------------------------------------------------------------------------- #
# full build (used for both the real run and the truncation proof)
# --------------------------------------------------------------------------- #
def build_features(panel: pd.DataFrame, bhav: pd.DataFrame, sector_map: dict[str, str],
                   market: pd.DataFrame, cutoff: pd.Timestamp | None = None
                   ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Full feature build. With a cutoff, inputs are sliced first.

    Because every feature is a function of data <= its own session, slicing the
    inputs at cutoff leaves every value on or before cutoff unchanged - which is
    exactly what the truncation proof asserts.
    """
    if cutoff is not None:
        panel = panel[panel["session"] <= cutoff]
        market = market[market.index <= cutoff]

    # drop any pre-existing flow columns first so a repeated merge cannot suffix
    # them into `_x`/`_y` duplicates
    panel = panel.drop(columns=[c for c in ("tot_trd_val_inr", "deliv_per")
                                if c in panel.columns])
    panel = panel.merge(bhav, on=["session", "symbol"], how="left")
    stats: dict[str, Any] = {}
    panel = compute_symbol_panel(panel)
    panel, xs_stats = add_cross_sectional(panel, sector_map)
    stats.update({"cross_sectional": xs_stats})
    panel, mkt_stats = add_market_features(panel, market, {})
    stats.update({"market": mkt_stats})

    ordered = KEY_COLS + list(ENGINEERED)
    panel = panel.sort_values(["symbol", "session"]).reset_index(drop=True)
    return panel[ordered], stats


# --------------------------------------------------------------------------- #
# diagnostics: IC, ICIR, redundancy pruning (pre-holdout only)
# --------------------------------------------------------------------------- #
def daily_rank_ic(frame: pd.DataFrame, feature: str, target: str) -> pd.Series:
    """Per-session Spearman correlation between feature and target.

    Reference implementation used by the unit tests; `_ic_matrix` computes the
    same quantity for every feature at once with a matrix identity.
    """
    f = pd.to_numeric(frame[feature], errors="coerce")
    y = pd.to_numeric(frame[target], errors="coerce")
    ok = f.notna() & y.notna()
    d = frame.loc[ok, ["session"]].copy()
    d["f"] = f[ok].to_numpy()
    d["y"] = y[ok].to_numpy()
    if d.empty:
        return pd.Series(dtype=float)
    d["fr"] = d.groupby("session")["f"].rank(pct=True)
    d["yr"] = d.groupby("session")["y"].rank(pct=True)
    d["fm"] = d["fr"] - d.groupby("session")["fr"].transform("mean")
    d["ym"] = d["yr"] - d.groupby("session")["yr"].transform("mean")
    num = (d["fm"] * d["ym"]).groupby(d["session"]).sum()
    den = np.sqrt((d["fm"] ** 2).groupby(d["session"]).sum()
                  * (d["ym"] ** 2).groupby(d["session"]).sum())
    return num / den


def _ic_matrix(analysis: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(dates x features) daily Rank IC mean and ICIR for every feature/target.

    Ranks are computed within each session, then the daily Pearson correlation
    of the two rank vectors is the matrix identity
        IC = sum(fm*ym) / sqrt(sum(fm^2) * sum(ym^2))
    which is what daily_rank_ic does one column at a time.
    """
    sess = analysis["session"]
    fr = analysis.groupby("session")[ENGINEERED].rank(pct=True)
    yr = analysis.groupby("session")[TARGET_COLS].rank(pct=True)
    fm = fr - fr.groupby(sess).transform("mean")
    ym = yr - yr.groupby(sess).transform("mean")
    fx = (fm ** 2).groupby(sess).sum()          # dates x features
    means: dict[str, pd.Series] = {}
    icirs: dict[str, pd.Series] = {}
    daily: dict[str, pd.DataFrame] = {}
    for tgt in TARGET_COLS:
        num = fm.mul(ym[tgt], axis=0).groupby(sess).sum()
        fy = (ym[tgt] ** 2).groupby(sess).sum()
        ic = num.div(np.sqrt(fx.mul(fy, axis=0)))
        daily[tgt] = ic
        means[tgt] = ic.mean()
        sd = ic.std(ddof=1)
        icirs[tgt] = ic.mean() / sd.where(sd > 0, np.nan)
    mean_df = pd.DataFrame(means)
    icir_df = pd.DataFrame(icirs)
    mean_df.index.name = "feature"
    icir_df.index.name = "feature"
    return mean_df, icir_df


def spearman_matrix(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = frame[cols].copy()
    for c in cols:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    return x.corr(method="spearman")


def prune_redundancy(corr: pd.DataFrame, ic: pd.Series) -> tuple[list[str], list[dict]]:
    """Greedy redundancy removal on |rho| > 0.85, best mean |IC| kept.

    "Simpler" is not a property we can rank here, so the tie-break is the mean
    absolute pre-holdout Daily Rank IC across the three horizons: the more
    informative member survives and the reason is recorded for every dropped pair.
    """
    order = ic.abs().sort_values(ascending=False)
    kept: list[str] = []
    dropped: list[dict] = []
    for feat in order.index:
        if feat not in corr.columns:
            continue
        redundant = None
        for k in kept:
            rho = corr.loc[feat, k]
            if pd.notna(rho) and abs(rho) > CORR_PRUNE:
                redundant = (k, rho)
                break
        if redundant is None:
            kept.append(feat)
        else:
            dropped.append({
                "dropped": feat,
                "kept_instead": redundant[0],
                "abs_spearman_rho": round(float(abs(redundant[1])), 6),
                "spearman_rho": round(float(redundant[1]), 6),
                "reason": (f"|rho|={abs(redundant[1]):.3f} > {CORR_PRUNE} with {redundant[0]}; "
                           f"kept {redundant[0]} because mean |Daily Rank IC| "
                           f"{abs(ic.get(redundant[0], float('nan'))):.5f} >= "
                           f"{abs(ic.get(feat, float('nan'))):.5f} for {feat}"),
                "mean_abs_ic_kept": float(abs(ic.get(redundant[0], float("nan")))),
                "mean_abs_ic_dropped": float(abs(ic.get(feat, float("nan")))),
            })
    return kept, dropped


def run_diagnostics(panel: pd.DataFrame, targets: pd.DataFrame) -> dict[str, Any]:
    """Pre-holdout IC/ICIR and redundancy pruning. Holdout is never touched."""
    analysis = panel.merge(targets[["session", "symbol"] + TARGET_COLS],
                           on=["session", "symbol"], how="inner")
    analysis = analysis[(analysis["session"] <= OOF_END)
                        & analysis["is_eligible"]
                        & ~analysis["dq_quarantined_h20"].fillna(False).astype(bool)]
    analysis = analysis.dropna(subset=list(ENGINEERED) + TARGET_COLS)
    if analysis.empty:
        raise RuntimeError("pre-holdout analysis subset is empty")
    complete_case = len(analysis)
    eligible_pre = int(((panel["session"] <= OOF_END) & panel["is_eligible"]).sum())

    ic_mean_df, icir_df = _ic_matrix(analysis)
    ic_days = int(analysis["session"].nunique())
    # A market-broadcast feature is constant across the cross-section on a given
    # date, so its daily cross-sectional Rank IC is 0/0 by construction: there is
    # no within-day dispersion to rank. That is not a defect; those features can
    # still inform a model through time-series interactions, and they are ranked
    # last rather than given a fabricated number.
    constant_per_date = [c for c in ENGINEERED
                         if analysis.groupby("session")[c].nunique().max() == 1]
    ic_table = pd.DataFrame({"feature": ic_mean_df.index})
    for tgt in TARGET_COLS:
        ic_table[f"ic_mean_{tgt}"] = ic_mean_df[tgt].to_numpy()
        ic_table[f"icir_{tgt}"] = icir_df[tgt].to_numpy()
        ic_table[f"ic_days_{tgt}"] = ic_days
    vals = np.abs(ic_mean_df[TARGET_COLS].to_numpy(dtype=float))
    with np.errstate(invalid="ignore"):
        mean_abs = np.where(np.isfinite(vals).any(axis=1), np.nanmean(vals, axis=1), np.nan)
    ic_table["mean_abs_ic"] = mean_abs
    ic_table = ic_table.set_index("feature")

    # spearman over the same complete-case pre-holdout rows
    corr = spearman_matrix(analysis, list(ENGINEERED))

    ic_mean = ic_table["mean_abs_ic"]
    kept, dropped = prune_redundancy(corr, ic_mean)

    pairs = []
    for i, a in enumerate(ENGINEERED):
        for b in ENGINEERED[i + 1:]:
            rho = corr.loc[a, b]
            if pd.notna(rho) and abs(rho) > CORR_PRUNE:
                pairs.append({"a": a, "b": b, "spearman_rho": round(float(rho), 6),
                              "abs_rho": round(float(abs(rho)), 6)})

    return {
        "analysis_rows": int(len(analysis)),
        "analysis_sessions": int(analysis["session"].nunique()),
        "analysis_date_range": [str(analysis["session"].min().date()),
                                str(analysis["session"].max().date())],
        "eligible_pre_holdout_rows": eligible_pre,
        "complete_case_rows": complete_case,
        "rows_dropped_incomplete_case": int(eligible_pre - complete_case),
        "features_with_nan_in_pre_holdout": {
            c: int(pd.to_numeric(panel.loc[(panel["session"] <= OOF_END)
                                           & panel["is_eligible"], c],
                                 errors="coerce").isna().sum())
            for c in ENGINEERED},
        "market_ic_note": "market-broadcast features are constant across the "
                          "cross-section on a date, so their daily Rank IC is 0/0; "
                          "they are reported as null and ranked last",
        "constant_per_date_features": constant_per_date,
        "engineered_features": list(ENGINEERED),
        "engineered_count": len(ENGINEERED),
        "surviving_features": kept,
        "surviving_count": len(kept),
        "dropped_pairs": pairs,
        "dropped_count": len(dropped),
        "dropped_detail": dropped,
        "ic_table": ic_table.reset_index().to_dict(orient="records"),
        "corr_threshold": CORR_PRUNE,
    }


# --------------------------------------------------------------------------- #
# leakage / alignment verification
# --------------------------------------------------------------------------- #
def truncation_proof(panel: pd.DataFrame, bhav: pd.DataFrame, sector_map: dict[str, str],
                     market: pd.DataFrame, full: pd.DataFrame) -> dict[str, Any]:
    """Truncate every raw input at t0 and require identical features for t <= t0."""
    results = []
    worst = 0.0
    for t0 in TRUNCATION_DATES:
        cut, _ = build_features(panel, bhav, sector_map, market, cutoff=t0)
        ref = full[full["session"] <= t0]
        if len(cut) != len(ref):
            results.append({"t0": str(t0.date()), "ok": False,
                            "error": f"row count {len(cut)} != {len(ref)}"})
            continue
        merged = ref[["session", "symbol"]].copy()
        for c in ENGINEERED:
            a = pd.to_numeric(cut[c], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(ref[c], errors="coerce").to_numpy(dtype=float)
            d = np.abs(np.nan_to_num(a, nan=0.0) - np.nan_to_num(b, nan=0.0))
            d = np.where(np.isnan(a) != np.isnan(b), np.inf, d)
            worst = max(worst, float(np.nanmax(d)) if d.size else 0.0)
            if not np.allclose(d, 0.0, atol=TRUNCATION_TOL, equal_nan=False):
                bad = int((d > TRUNCATION_TOL).sum())
                results.append({"t0": str(t0.date()), "ok": False,
                                "error": f"{c}: {bad} rows differ, max {float(np.nanmax(d)):.3e}"})
                break
        else:
            results.append({"t0": str(t0.date()), "ok": True,
                            "rows_compared": int(len(ref)),
                            "features_compared": len(ENGINEERED)})
    ok = all(r["ok"] for r in results)
    return {
        "truncation_dates": [str(d.date()) for d in TRUNCATION_DATES],
        "tolerance": TRUNCATION_TOL,
        "all_ok": bool(ok),
        "worst_abs_difference": float(worst),
        "detail": results,
    }


def alignment_and_nan(features: pd.DataFrame, targets: pd.DataFrame,
                      survivors: list[str]) -> dict[str, Any]:
    """Exact (symbol, date) row match against the M2 plane, plus NaN/inf rates."""
    left = set(map(tuple, features[["symbol", "session"]].to_numpy()))
    right = set(map(tuple, targets[["symbol", "session"]].to_numpy()))
    elig = features["is_eligible"]
    per_feature = {}
    for c in survivors:
        s = pd.to_numeric(features[c], errors="coerce")
        per_feature[c] = {
            "nan_rate_eligible": float(s[elig].isna().mean()),
            "inf_count_eligible": int(np.isinf(s[elig].to_numpy(dtype=float)).sum()),
            "nan_rate_all_rows": float(s.isna().mean()),
            "min": float(s[elig].min()), "max": float(s[elig].max()),
            "mean": float(s[elig].mean()), "std": float(s[elig].std()),
        }
    raw_price_like = [c for c in survivors if c in ("open", "high", "low", "close", "volume",
                                                     "tot_trd_val_inr", "deliv_per")]
    return {
        "rows_features": int(len(features)),
        "rows_targets": int(len(targets)),
        "rows_match_exactly": bool(len(features) == len(targets) and left == right),
        "rows_only_in_features": int(len(left - right)),
        "rows_only_in_targets": int(len(right - left)),
        "eligible_rows": int(elig.sum()),
        "survivor_count": len(survivors),
        "per_feature": per_feature,
        "any_inf": int(sum(v["inf_count_eligible"] for v in per_feature.values())),
        "raw_non_stationary_price_columns": raw_price_like,
    }


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def build() -> dict[str, Any]:
    logger = setup_logging(ROOT / "logs" / "v2_features.log")
    cal = load_calendar()
    sector_map = load_sector_map()
    market, market_stats = load_market(cal)
    bhav = load_bhavcopy()
    targets = pd.read_parquet(TARGETS)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()

    features, build_stats = build_features(targets, bhav, sector_map, market)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(features, OUT_PATH)
    logger.info("v2 features written: %d rows, %d features -> %s",
                len(features), len(ENGINEERED), OUT_PATH)

    diag = run_diagnostics(features, targets)
    survivors = diag["surviving_features"]
    trunc = truncation_proof(targets, bhav, sector_map, market, features)
    align = alignment_and_nan(features, targets, survivors)

    report = {
        "schema": "m3-features-v1",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "holdout_seal": {
            "oof_end": str(OOF_END.date()),
            "holdout_start": str(HOLDOUT_START.date()),
            "note": "all correlation pruning, distribution diagnostics and Rank IC "
                    "were computed on sessions <= 2025-11-30 only",
        },
        "inputs": {
            "universe_symbols": int(features["symbol"].nunique()),
            "calendar_sessions": int(len(cal)),
            "bhavcopy_rows": int(len(bhav)),
            "sectors_used": sorted(set(sector_map.values())),
            "market": market_stats,
        },
        "build": build_stats,
        "engineered_features": list(ENGINEERED),
        "engineered_count": len(ENGINEERED),
        "surviving_features": survivors,
        "surviving_count": len(survivors),
        "dropped_pairs": diag["dropped_pairs"],
        "dropped_count": diag["dropped_count"],
        "dropped_detail": diag["dropped_detail"],
        "diagnostics": {
            "analysis_rows": diag["analysis_rows"],
            "analysis_sessions": diag["analysis_sessions"],
            "analysis_date_range": diag["analysis_date_range"],
            "eligible_pre_holdout_rows": diag["eligible_pre_holdout_rows"],
            "complete_case_rows": diag["complete_case_rows"],
            "rows_dropped_incomplete_case": diag["rows_dropped_incomplete_case"],
            "features_with_nan_in_pre_holdout": diag["features_with_nan_in_pre_holdout"],
            "market_ic_note": diag["market_ic_note"],
            "constant_per_date_features": diag["constant_per_date_features"],
            "corr_threshold": diag["corr_threshold"],
            "ic_table": diag["ic_table"],
        },
        "alignment": align,
        "truncation_proof": trunc,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    import yaml

    SEL_TEXT = [
        "# Alpha Engine v2 selected feature set (M3 output).",
        "# Chosen by pre-holdout redundancy pruning at |Spearman rho| > 0.85;",
        "# every number behind this list lives in results/v2_m3_feature_diagnostics.json.",
        f"# Engineered: {len(ENGINEERED)}   Surviving: {len(survivors)}   Dropped: {diag['dropped_count']}",
        f"# IC computed on sessions <= {OOF_END.date()} only.",
        "features_v2:",
    ]
    for f in survivors:
        SEL_TEXT.append(f"  - {f}")
    SEL_TEXT += [
        "",
        "horizon_targets:",
        *[f"  - {t}" for t in TARGET_COLS],
        "",
    ]
    SELECTED_PATH.write_text("\n".join(SEL_TEXT), encoding="utf-8")
    logger.info("selected features -> %s", SELECTED_PATH)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="M3 v2 feature factory")
    ap.add_argument("--print", dest="do_print", action="store_true")
    args = ap.parse_args()
    report = build()
    if args.do_print:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(json.dumps({
            "engineered_features": report["engineered_count"],
            "surviving_features": report["surviving_count"],
            "dropped_count": report["dropped_count"],
            "rows_match_exactly": report["alignment"]["rows_match_exactly"],
            "eligible_rows": report["alignment"]["eligible_rows"],
            "any_inf": report["alignment"]["any_inf"],
            "truncation_proof_ok": report["truncation_proof"]["all_ok"],
            "worst_abs_difference": report["truncation_proof"]["worst_abs_difference"],
            "sector_fallback_rows": report["build"]["cross_sectional"]["sector_fallback_rows"],
            "analysis_rows": report["diagnostics"]["analysis_rows"],
        }, indent=2))


if __name__ == "__main__":
    main()
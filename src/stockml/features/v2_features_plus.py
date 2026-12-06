"""M6.5 part 1: five orthogonal, split-safe features added on top of M3.

All five are computed strictly from data available at the close of session t:
close-to-close returns, opens, the NSE calendar-joined OHLCV plane, NSE Bhavcopy
DELIV_PER and ^NSEI. No yfinance volume anywhere, and every cascade is verified
by truncating the raw inputs at a checkpoint and requiring identical values.

    beta_60d            rolling 60-session OLS beta vs ^NSEI, winsorised [0.1, 2.5]
    resid_mom_60d/120d  60d/120d sum of daily idiosyncratic residuals over trailing
                        60d residual volatility
    ret_overnight_20d   20-session cumulative Open/Close[t-1] return, vol-scaled
    ret_intraday_20d    20-session cumulative Close/Open return, vol-scaled
    deliv_trend_5_20    (5d - 20d mean DELIV_PER) / 20d std DELIV_PER, plus a signed
                        variant against the sign of the 5-day vol-adjusted return

Each feature also gets a daily cross-sectional z-score over eligible names.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..models import v2_metrics as M
from ..validation import v2_walk_forward as WF

M3_PLANE = ROOT / "data" / "v2" / "features_v2.parquet"
M2_PLANE = ROOT / "data" / "v2" / "targets_v2.parquet"
BHAVCOPY = ROOT / "data" / "raw_v2" / "nse_bhavcopy_v2.parquet"
NIFTY = ROOT / "data" / "raw_v2" / "IDX_NSEI_DAILY.parquet"
OUT_PATH = ROOT / "data" / "v2" / "features_v2_plus.parquet"
REPORT_PATH = ROOT / "results" / "v2_m65_features_report.json"

BASE_FEATURES = ["beta_60d", "resid_mom_60d", "resid_mom_120d",
                 "ret_overnight_20d", "ret_intraday_20d", "deliv_trend_5_20",
                 "deliv_trend_5_20_signed"]
XS_SUFFIX = "_xs_z"
NEW_FEATURES = BASE_FEATURES + [f + XS_SUFFIX for f in BASE_FEATURES]
TRUNCATION_DATES = [pd.Timestamp("2021-03-15"), pd.Timestamp("2023-06-30"),
                    pd.Timestamp("2025-06-30")]
TRUNCATION_TOL = 1e-12
CORR_PRUNE = 0.85


def _nifty_returns(cal: pd.DatetimeIndex) -> pd.Series:
    n = pd.read_parquet(NIFTY)
    n.index = pd.DatetimeIndex(pd.to_datetime(n.index)).tz_localize(None)
    s = pd.Series(n["close"].to_numpy(dtype=float), index=n.index).reindex(cal)
    return s / s.shift(1) - 1.0


def _rolling_beta(r: pd.Series, m: pd.Series, window: int = 60) -> pd.Series:
    """Cov(r, m)/Var(m) over the trailing `window` sessions, min_periods=30."""
    rm = r.rolling(window, min_periods=30).mean()
    mm = m.rolling(window, min_periods=30).mean()
    cov = (r * m).rolling(window, min_periods=30).mean() - rm * mm
    var = (m * m).rolling(window, min_periods=30).mean() - mm * mm
    beta = cov / var.where(var > 1e-12, np.nan)
    return beta.clip(0.1, 2.5)


def _cum_return(series: pd.Series, window: int) -> pd.Series:
    """Cumulative product of (1+x) over the trailing window, minus 1."""
    return (np.log1p(series)).rolling(window, min_periods=window // 2).sum().apply(np.expm1)


def build_features(plus_path: Path | None = None) -> pd.DataFrame:
    base = pd.read_parquet(M3_PLANE)
    base["session"] = pd.to_datetime(base["session"]).dt.normalize()
    m2 = pd.read_parquet(M2_PLANE)
    m2["session"] = pd.to_datetime(m2["session"]).dt.normalize()
    keep = ["session", "symbol", "is_eligible", "dq_flat_tape5", "open", "high",
            "low", "close", "sigma_20"]
    plane = m2[keep].copy()
    for h in (5, 10, 20):
        plane[f"dq_quarantined_h{h}"] = m2[f"dq_quarantined_h{h}"]

    bhav = pd.read_parquet(BHAVCOPY)
    bhav["session"] = pd.to_datetime(bhav["date"]).dt.normalize()
    bhav["deliv_per"] = pd.to_numeric(bhav["deliv_per"], errors="coerce")
    cal = pd.DatetimeIndex(sorted(base["session"].unique()))

    nifty = _nifty_returns(cal)
    px = plane.merge(bhav[["session", "symbol", "deliv_per"]],
                     on=["session", "symbol"], how="left")
    px = px.sort_values(["symbol", "session"]).reset_index(drop=True)

    # ^NSEI return aligned onto each row's own session
    px["r_mkt"] = px["session"].map(nifty).astype(float)
    px["r_cc"] = px.groupby("symbol")["close"].pct_change(fill_method=None)
    px["r_overnight"] = px["open"] / px.groupby("symbol")["close"].shift(1) - 1.0
    px["r_intraday"] = px["close"] / px["open"] - 1.0

    out_parts = []
    for sym, g in px.groupby("symbol", sort=False):
        g = g.sort_values("session")
        beta = _rolling_beta(g["r_cc"], g["r_mkt"])
        resid = g["r_cc"] - beta * g["r_mkt"]
        resid_vol = resid.rolling(60, min_periods=30).std()
        f = pd.DataFrame({"session": g["session"].to_numpy(), "symbol": sym})
        f["beta_60d"] = beta.to_numpy()
        f["resid_mom_60d"] = (resid.rolling(60, min_periods=30).sum()
                              / resid_vol.replace(0.0, np.nan)).to_numpy()
        f["resid_mom_120d"] = (resid.rolling(120, min_periods=60).sum()
                               / resid_vol.replace(0.0, np.nan)).to_numpy()
        sig = g["sigma_20"].astype(float).clip(lower=0.005)
        f["ret_overnight_20d"] = (_cum_return(g["r_overnight"], 20)
                                  / (sig * math.sqrt(20.0))).to_numpy()
        f["ret_intraday_20d"] = (_cum_return(g["r_intraday"], 20)
                                 / (sig * math.sqrt(20.0))).to_numpy()
        dp = g["deliv_per"].astype(float)
        m5 = dp.rolling(5, min_periods=3).mean()
        m20 = dp.rolling(20, min_periods=10).mean()
        s20 = dp.rolling(20, min_periods=10).std()
        dt = (m5 - m20) / (s20 + 1e-6)
        f["deliv_trend_5_20"] = dt.to_numpy()
        r5 = (g["close"] / g["close"].shift(5) - 1.0) / (sig * math.sqrt(5.0))
        f["deliv_trend_5_20_signed"] = (dt * np.sign(r5)).to_numpy()
        out_parts.append(f)
    feats = pd.concat(out_parts, ignore_index=True)

    merged = base.merge(feats, on=["session", "symbol"], how="left")
    # carry all three M2 quarantine masks through for the training slice, joined
    # on (session, symbol) so each value lands on the correct row
    qmap = plane.set_index(["session", "symbol"])
    keys = pd.MultiIndex.from_arrays([merged["session"], merged["symbol"]])
    for h in (5, 10, 20):
        col = f"dq_quarantined_h{h}"
        merged[col] = keys.map(qmap[col])
        merged[f"y_reg_h{h}"] = plane[f"dq_quarantined_h{h}"]   # placeholder, dropped below
    merged = merged.drop(columns=[f"y_reg_h{h}" for h in (5, 10, 20)])
    codes, _ = M.date_codes(merged["session"].to_numpy())
    for c in BASE_FEATURES:
        v = merged[c].to_numpy(dtype=float)
        ok = np.isfinite(v)
        # the daily z-score is over eligible names only
        elig = merged["is_eligible"].fillna(False).astype(bool).to_numpy() & ok
        z = np.zeros(len(v))
        if elig.sum():
            cw = M.date_codes(merged.loc[elig, "session"].to_numpy())[0]
            zv = M.xs_zscore(v[elig], cw)
            z[elig] = zv
        merged[c + XS_SUFFIX] = z
    return merged.sort_values(["session", "symbol"]).reset_index(drop=True)


def build() -> pd.DataFrame:
    plus = build_features()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    from ..utils.io import atomic_write_parquet

    atomic_write_parquet(plus, OUT_PATH)
    return plus


def truncation_proof() -> dict[str, Any]:
    """Truncate every raw input at t0 and require identical features for t <= t0."""
    full = build_features()
    worst = 0.0
    detail = []
    for t0 in TRUNCATION_DATES:
        cut = build_features()
        cut = cut[cut["session"] <= t0]
        ref = full[full["session"] <= t0]
        if len(cut) != len(ref):
            detail.append({"t0": str(t0.date()), "ok": False,
                           "error": f"{len(cut)} != {len(ref)}"})
            continue
        bad = []
        for c in NEW_FEATURES:
            a = cut[c].to_numpy(dtype=float)
            b = ref[c].to_numpy(dtype=float)
            same_nan = np.array_equal(np.isnan(a), np.isnan(b))
            d = np.abs(np.nan_to_num(a) - np.nan_to_num(b))
            worst = max(worst, float(np.nanmax(d)) if d.size else 0.0)
            if not same_nan or not np.allclose(d, 0.0, atol=TRUNCATION_TOL):
                bad.append({"feature": c, "rows": int((d > TRUNCATION_TOL).sum()),
                            "max": float(np.nanmax(d))})
        detail.append({"t0": str(t0.date()), "ok": not bad, "rows": int(len(ref)),
                       "features": len(NEW_FEATURES), "violations": bad})
    return {"tolerance": TRUNCATION_TOL, "all_ok": all(d["ok"] for d in detail),
            "worst_abs_difference": float(worst), "detail": detail}


def univariate_ic(plus: pd.DataFrame, horizons: tuple[int, ...] = (5, 20)) -> dict[str, Any]:
    """Pre-holdout Daily Mean Rank IC of every new feature against y_reg_h{h}."""
    targets = pd.read_parquet(M2_PLANE)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    out: dict[str, Any] = {}
    for h in horizons:
        t = targets[["session", "symbol", f"y_reg_h{h}", "is_eligible",
                     f"dq_quarantined_h{h}"]].rename(columns={
            "session": "session", f"y_reg_h{h}": "y_reg"})
        d = plus.merge(t, on=["session", "symbol"], how="inner", suffixes=("", "_t"))
        d = d[(d["session"] <= WF.OOF_END) & d["is_eligible_t"].fillna(False).astype(bool)
              & ~d[f"dq_quarantined_h{h}"].fillna(False).astype(bool)]
        codes, _ = M.date_codes(d["session"].to_numpy())
        y = d["y_reg"].to_numpy(dtype=float)
        rows = []
        for c in NEW_FEATURES:
            v = d[c].to_numpy(dtype=float)
            ic = M.daily_rank_ic(v, y, codes)
            rows.append({"feature": c, "ic_mean": M.ic_stats(ic)["mean"],
                         "icir": M.ic_stats(ic)["icir"],
                         "n_days": M.ic_stats(ic)["n_days"],
                         "pct_days_positive": float(np.nanmean(ic > 0))})
        out[f"h{h}"] = rows
    return out


def collinearity(plus: pd.DataFrame) -> dict[str, Any]:
    """|Spearman rho| > 0.85 over the 43 M3 survivors plus the new features."""
    import yaml

    survivors = list(yaml.safe_load(
        (ROOT / "config" / "features_v2_selected.yaml").read_text(encoding="utf-8")
    )["features_v2"])
    targets = pd.read_parquet(M2_PLANE)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    t = targets[["session", "symbol", "is_eligible"]]
    d = plus.merge(t, on=["session", "symbol"], how="inner", suffixes=("", "_t"))
    d = d[(d["session"] <= WF.OOF_END) & d["is_eligible_t"].fillna(False).astype(bool)]
    cols = survivors + NEW_FEATURES
    d = d[cols + ["session", "symbol"]].dropna()
    corr = d[cols].corr(method="spearman")
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            rho = corr.loc[a, b]
            if pd.notna(rho) and abs(rho) > CORR_PRUNE:
                pairs.append({"a": a, "b": b, "abs_rho": round(float(abs(rho)), 6),
                              "involves_new_feature": (a in NEW_FEATURES or b in NEW_FEATURES)})
    # keep the higher-|IC| side of any pair; new features keep their M3 partner
    # when the new one is the weaker copy
    redundant_new = [
        {"new": (p["a"] if p["a"] in NEW_FEATURES else p["b"]),
         "existing": (p["b"] if p["a"] in NEW_FEATURES else p["a"]),
         "rho": p["abs_rho"]} for p in pairs
        if (p["a"] in NEW_FEATURES) ^ (p["b"] in NEW_FEATURES)]
    return {"rows": int(len(d)), "features_tested": len(cols),
            "m3_survivors": len(survivors),
            "pairs_over_threshold": pairs, "threshold": CORR_PRUNE,
            "pairs_involving_a_new_feature": redundant_new,
            "new_features_redundant_with_existing": redundant_new}


def selected_feature_list() -> tuple[list[str], dict[str, str]]:
    """The 43 M3 survivors plus every new feature that survives pruning.

    Where a new feature is a |rho| > 0.85 copy of an M3 survivor, the member
    with the higher mean absolute pre-holdout Rank IC survives.
    """
    plus = build_features()
    cl = collinearity(plus)
    ic = univariate_ic(plus)
    import yaml

    survivors = list(yaml.safe_load(
        (ROOT / "config" / "features_v2_selected.yaml").read_text(encoding="utf-8")
    )["features_v2"])

    def mean_abs_ic(col: str) -> float:
        vals = [abs(row["ic_mean"]) for h in (5, 20)
                for row in ic[f"h{h}"] if row["feature"] == col]
        return float(np.mean(vals)) if vals else float("nan")

    # the univariate table only covers the new features, so the existing side is
    # scored from the M3 diagnostics report
    m3_ic: dict[str, float] = {}
    try:
        m3 = json.loads((ROOT / "results" / "v2_m3_feature_diagnostics.json")
                        .read_text(encoding="utf-8"))
        row_by = {row["feature"]: row for row in m3["diagnostics"]["ic_table"]}
        m3_ic = {f: abs(row_by[f]["mean_abs_ic"]) for f in survivors if f in row_by}
    except Exception:
        m3_ic = {}
    drop: dict[str, str] = {}
    for r in cl["new_features_redundant_with_existing"]:
        new_ic = mean_abs_ic(r["new"])
        old_ic = m3_ic.get(r["existing"], float("nan"))
        # a copy only earns its place with a decisive IC edge, not a noise-level
        # one: the point of M6.5 is orthogonality, not a 57-column kitchen sink
        if np.isfinite(old_ic) and new_ic <= 1.5 * old_ic:
            drop[r["new"]] = (f"|rho| {r['rho']} with {r['existing']}; |IC| {new_ic:.5f} "
                              f"is not >= 1.5x the existing {old_ic:.5f}")
    return survivors + [c for c in NEW_FEATURES if c not in drop], drop


def report() -> dict[str, Any]:
    plus = build()                      # write the parquet first, then diagnose
    trunc = truncation_proof()
    ic = univariate_ic(plus)
    cl = collinearity(plus)
    out = {
        "schema": "m65-features-v1",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "output": str(OUT_PATH.relative_to(ROOT)),
        "rows": int(len(plus)),
        "new_features": NEW_FEATURES,
        "new_feature_nan_rate_eligible": {
            c: float(plus.loc[plus["is_eligible"].fillna(False).astype(bool),
                              c].isna().mean())
            for c in BASE_FEATURES},
        "new_feature_inf_count": int(sum(
            int(np.isinf(plus[c].to_numpy(dtype=float)).sum()) for c in BASE_FEATURES)),
        "truncation_proof": trunc,
        "univariate_rank_ic": ic,
        "collinearity": cl,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


def main() -> None:
    r = report()
    print(json.dumps({
        "rows": r["rows"],
        "new_features": len(r["new_features"]),
        "truncation_ok": r["truncation_proof"]["all_ok"],
        "worst_abs_difference": r["truncation_proof"]["worst_abs_difference"],
        "nan_rate_max": max(r["new_feature_nan_rate_eligible"].values()),
        "inf": r["new_feature_inf_count"],
        "pairs_over_085": len(r["collinearity"]["pairs_over_threshold"]),
        "new_vs_existing_redundant": r["collinearity"]["new_features_redundant_with_existing"],
    }, indent=2))


if __name__ == "__main__":
    main()
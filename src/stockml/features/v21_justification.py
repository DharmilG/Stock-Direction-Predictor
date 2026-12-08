"""v2.1 flow-justification features and the diagnostic quadrant tags.

Six features built on top of the 43 frozen M3 survivors, each one split-safe: a
row's value depends only on data at or before its own session. They separate a
move that institutional flow is actually behind from a spike or an overreaction
that volume never confirmed, which is the distinction the raw return features
cannot make.

The tags are diagnostic, not a trading signal. Every pre-holdout row is tagged
and its forward 5-day and 20-day excess returns are reported, so the question
"does justification actually pay?" is answered on data rather than assumed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..models import v2_metrics as M
from . import v2_features_plus as FP

FEATURES_V2 = ROOT / "data" / "v2" / "features_v2.parquet"
TARGETS = ROOT / "data" / "v2" / "targets_v2.parquet"
SELECTED = ROOT / "config" / "features_v2_selected.yaml"

FLOW_FEATURES = [
    "flow_justify_5d",
    "flow_justify_20d",
    "volume_price_divergence_5d",
    "sector_confirm_5d",
    "rebound_quality_60d",
    "move_overextension_20d",
]

TAGS = ["JUSTIFIED_UP", "UNJUSTIFIED_SPIKE", "UNJUSTIFIED_DIP", "JUSTIFIED_DOWN",
        "NEUTRAL"]

AS_OF = pd.Timestamp("2025-11-30")
TRUNCATION_TOL = 1e-12


def selected_features() -> list[str]:
    import yaml

    return list(yaml.safe_load(SELECTED.read_text(encoding="utf-8"))["features_v2"])


def build(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the six justification features to a feature plane in place.

    `frame` must carry the M3 engineered columns the formulas read. Everything is
    computed per (session, symbol) row from columns that already exist at that
    session, so the truncation proof below is the whole safety argument.
    """
    need = ["ret_5d_vol", "ret_20d_vol", "deliv_per_z20", "log_turnover_z20",
            "dist_from_52w_high", "sigma_20", "ret_1d_vol"]
    missing = [c for c in need if c not in frame.columns]
    if missing:
        raise RuntimeError(f"the justification layer is missing inputs: {missing}")
    f = frame
    codes, _ = M.date_codes(f["session"].to_numpy())

    # a positive flow_justify means the move came with a delivery surge
    f["flow_justify_5d"] = (pd.to_numeric(f["ret_5d_vol"], errors="coerce")
                            * pd.to_numeric(f["deliv_per_z20"], errors="coerce"))

    # sustained accumulation: the correlation of daily sign(ret) with the
    # delivery deviation, over the trailing 20 sessions, per symbol
    f["flow_justify_20d"] = _sustained_flow(f)

    # a price surge on turnover that never confirmed it
    f["volume_price_divergence_5d"] = (
        M.xs_zscore(pd.to_numeric(f["ret_5d_vol"], errors="coerce").to_numpy(dtype=float), codes)
        - M.xs_zscore(pd.to_numeric(f["log_turnover_z20"], errors="coerce").to_numpy(dtype=float), codes))

    # the stock's own 5d move against its sector's median move, vol-scaled
    f["sector_confirm_5d"] = _sector_confirm(f)

    # how far below the 52-week high a name sits, weighted by accumulation
    f["rebound_quality_60d"] = (-pd.to_numeric(f["dist_from_52w_high"], errors="coerce")
                                * pd.to_numeric(f["deliv_per_z20"], errors="coerce"))

    # a stretch score with the accumulation term removed
    f["move_overextension_20d"] = _overextension(f)
    return f


def _sustained_flow(f: pd.DataFrame, window: int = 20, min_periods: int = 15
                    ) -> np.ndarray:
    """Trailing-20-session correlation of sign(ret_1d) with the delivery z-score.

    Rolling per symbol, so the value at session t uses only sessions
    [t-19, t]. A name whose up days coincide with high delivery deviation is
    accumulating; one whose up days coincide with weak delivery is not.

    The correlation is evaluated from rolling sums rather than with
    `Series.rolling().corr`, for two reasons: that helper returns an infinite
    value when one side has zero variance in the window, which would silently
    poison every downstream mean, and the per-row Python loop it would otherwise
    need is far too slow for 200 symbols x 1,463 sessions. A degenerate window is
    NaN.
    """
    out = np.full(len(f), np.nan)
    ret = pd.to_numeric(f["ret_1d_vol"], errors="coerce").to_numpy(dtype=float)
    deliv = pd.to_numeric(f["deliv_per_z20"], errors="coerce").to_numpy(dtype=float)
    sign = np.sign(ret)
    ok = np.isfinite(sign) & np.isfinite(deliv)
    a = np.where(ok, sign, 0.0)
    b = np.where(ok, deliv, 0.0)
    n_ok = pd.Series(ok.astype(float)).rolling(window, min_periods=min_periods).sum()

    def roll(x: np.ndarray) -> pd.Series:
        return pd.Series(x, dtype=float).rolling(window, min_periods=min_periods).sum()

    for _sym, idx in f.groupby("symbol", sort=False).indices.items():
        idx = np.asarray(idx)
        if len(idx) < window:
            continue
        aa, bb, cc = a[idx], b[idx], a[idx] * b[idx]
        sa, sb, sab = roll(aa), roll(bb), roll(cc)
        saa, sbb = roll(aa * aa), roll(bb * bb)
        k = n_ok.iloc[idx].to_numpy(dtype=float)
        num = k * sab - sa * sb
        den = np.sqrt(np.maximum(k * saa - sa * sa, 0.0) * np.maximum(k * sbb - sb * sb, 0.0))
        good = (k >= min_periods) & (den > 1e-12)
        value = np.where(good, num / np.where(den > 0, den, 1.0), np.nan)
        out[idx] = np.where(np.isfinite(value), np.clip(value, -1.0, 1.0), np.nan)
    return out


def _safe_sigma(sigma: pd.Series) -> pd.Series:
    """`sigma_20` floored at the engine's own minimum, as the engine floors it."""
    return pd.to_numeric(sigma, errors="coerce").fillna(0.005).clip(lower=0.005)


def _sector_confirm(f: pd.DataFrame) -> np.ndarray:
    """`(stock 5d return - sector median 5d return) / sigma_20`.

    The sector median is cross-sectional on the same date, so it is a same-session
    quantity and carries no future information. The volatility floor is the
    engine's own 0.5%, which is what stops a near-dead name from producing an
    arbitrarily large ratio.
    """
    r = pd.to_numeric(f["ret_5d_vol"], errors="coerce")
    sigma = _safe_sigma(f["sigma_20"])
    if "sector" not in f.columns:
        return np.full(len(f), np.nan)
    median = r.groupby([f["session"], f["sector"]]).transform("median")
    value = (r - median) / sigma
    return np.where(np.isfinite(value), np.clip(value, -20.0, 20.0), np.nan)


def _overextension(f: pd.DataFrame) -> np.ndarray:
    """`(Close / SMA20 - 1) / (sigma_20 * sqrt(20)) - deliv_per_z20`.

    The first term is a plain stretch score; subtracting the delivery deviation
    leaves the part of the stretch that flow does not explain.
    """
    close = pd.to_numeric(f["close"], errors="coerce")
    deliv = pd.to_numeric(f["deliv_per_z20"], errors="coerce")
    sigma = _safe_sigma(f["sigma_20"])
    sma20 = close.groupby(f["symbol"]).transform(
        lambda s: s.rolling(20, min_periods=15).mean())
    stretch = (close / sma20 - 1.0) / (sigma * np.sqrt(20.0))
    value = stretch - deliv
    return np.where(np.isfinite(value), np.clip(value, -20.0, 20.0), np.nan)


# --------------------------------------------------------------------------- #
# diagnostic tags
# --------------------------------------------------------------------------- #
def tag(frame: pd.DataFrame) -> pd.Series:
    """Classify each row into one of the five flow-justification tags.

    The rule reads two things: whether the 5-day move is up or down, and whether
    flow justifies it. Everything is thresholded at the cross-sectional quintiles
    of the two driver columns, so the tags always split the cross-section rather
    than drifting with the market's level.

      * up move, delivery confirms it -> JUSTIFIED_UP
      * up move, delivery does not (or turnover never confirmed the price)
        -> UNJUSTIFIED_SPIKE
      * down move, delivery confirms the selling -> JUSTIFIED_DOWN
      * down move, on weak delivery -> UNJUSTIFIED_DIP, a dip rather than a
        distribution

    Where a row could satisfy two conditions the spike test wins, because a
    price move that turnover never confirmed is the case the layer exists to
    catch.
    """
    justify = frame["flow_justify_5d"]
    divergence = frame["volume_price_divergence_5d"]
    ret = frame["ret_5d_vol"]

    def by_session(series: pd.Series, fn) -> pd.Series:
        return series.groupby(frame["session"]).transform(fn)

    up = ret > 0
    hot = by_session(justify, lambda s: s.quantile(0.80))
    hot = justify >= hot
    low = by_session(justify, lambda s: s.quantile(0.20))
    cold = justify <= low
    thin = divergence >= by_session(divergence, lambda s: s.quantile(0.80))

    tags = pd.Series("NEUTRAL", index=frame.index, dtype=object)
    tags[up & cold] = "UNJUSTIFIED_SPIKE"
    tags[up & thin] = "UNJUSTIFIED_SPIKE"
    tags[up & hot] = "JUSTIFIED_UP"
    tags[~up & hot] = "JUSTIFIED_DOWN"
    tags[~up & cold] = "UNJUSTIFIED_DIP"
    return tags


def build_and_tag() -> tuple[pd.DataFrame, dict[str, Any]]:
    """The pre-holdout plane with the six features and the five tags."""
    f = pd.read_parquet(FEATURES_V2)
    f["session"] = pd.to_datetime(f["session"]).dt.normalize()
    f = f[f["session"] <= AS_OF].copy()
    targets = pd.read_parquet(TARGETS)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    # features_v2.parquet carries the M1/M2 gates but not the raw close, so the
    # forward returns and the close come from the target plane
    t = targets[["session", "symbol", "close", "y_excess_h5", "y_excess_h20",
                 "y_cls3_h5", "y_cls3_h20", "r_raw_h5", "r_raw_h20"]]
    df = f.merge(t, on=["session", "symbol"], how="left")
    df = df[df["is_eligible"] & ~df["dq_quarantined_h20"].fillna(False).astype(bool)]
    df = df.sort_values(["session", "symbol"]).reset_index(drop=True)
    from ..features import v2_features as V3

    df["sector"] = df["symbol"].map(V3.load_sector_map())
    df = build(df)
    df["flow_tag"] = tag(df)
    return df, {"features": FLOW_FEATURES, "tags": TAGS,
                "rows": int(len(df)),
                "as_of": str(AS_OF.date())}


def tag_forward_returns(frame: pd.DataFrame) -> dict[str, Any]:
    """Empirical forward 5-day and 20-day excess returns per tag."""
    out = {}
    for name, g in frame.groupby("flow_tag"):
        r5 = pd.to_numeric(g["y_excess_h5"], errors="coerce").dropna()
        r20 = pd.to_numeric(g["y_excess_h20"], errors="coerce").dropna()
        c5 = pd.to_numeric(g["y_cls3_h5"], errors="coerce").dropna()
        out[name] = {
            "rows": int(len(g)),
            "excess_5d_bps": float(r5.mean() * 1e4) if len(r5) else None,
            "excess_20d_bps": float(r20.mean() * 1e4) if len(r20) else None,
            "hit_5d": float((r5 > 0).mean()) if len(r5) else None,
            "hit_20d": float((r20 > 0).mean()) if len(r20) else None,
            "cls3_up_share_5d": float((c5 == 2).mean()) if len(c5) else None,
            "cls3_down_share_5d": float((c5 == 0).mean()) if len(c5) else None,
        }
    return out


def truncation_proof(frame: pd.DataFrame, sample_sessions: int = 8) -> dict[str, Any]:
    """Prove each feature is a function of data at or before its own session.

    Recomputing the feature cascade with the frame truncated to a strict cutoff
    must leave every row at or before that cutoff unchanged. The tolerance is
    1e-12 because the only legitimate difference is float associativity.
    """
    sessions = pd.DatetimeIndex(sorted(frame["session"].unique()))
    cuts = sessions[:: max(1, len(sessions) // sample_sessions)][:sample_sessions]
    worst = 0.0
    checks = []
    for cut in cuts:
        before = frame[frame["session"] <= cut]
        after = frame[frame["session"] <= cut].copy()
        rebuilt = build(after)
        for col in FLOW_FEATURES:
            a = pd.to_numeric(before[col], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(rebuilt[col], errors="coerce").to_numpy(dtype=float)
            both = np.isfinite(a) & np.isfinite(b)
            if both.any():
                worst = max(worst, float(np.max(np.abs(a[both] - b[both]))))
        checks.append({"cutoff": str(pd.Timestamp(cut).date()),
                       "rows": int(len(before)),
                       "max_abs_diff": float(np.max(np.abs(
                           pd.to_numeric(before["flow_justify_5d"], errors="coerce")
                           .to_numpy(dtype=float)
                           - pd.to_numeric(rebuilt["flow_justify_5d"], errors="coerce")
                           .to_numpy(dtype=float)))) if len(before) else 0.0})
    return {"tolerance": TRUNCATION_TOL, "worst_abs_diff": worst,
            "passes": bool(worst <= TRUNCATION_TOL), "cuts": checks,
            "note": ("every feature is recomputed on a strictly truncated frame; "
                     "rows at or before the cutoff must be bit-identical, so any "
                     "nonzero difference is a leak")}


def main() -> dict[str, Any]:
    frame, meta = build_and_tag()
    tags = tag_forward_returns(frame)
    proof = truncation_proof(frame)
    return {"features": meta["features"], "tags": tags, "rows": meta["rows"],
            "as_of": meta["as_of"], "truncation": proof,
            "tag_counts": {k: v["rows"] for k, v in tags.items()}}


if __name__ == "__main__":
    import json

    print(json.dumps(main(), indent=2, default=str))
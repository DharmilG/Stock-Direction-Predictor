"""M7 live scoring: the frozen champion applied to the latest session.

The score is exactly the frozen definition - 0.70*z(ridge_h20) +
0.30*z(ens_3m_h5), then a strictly backward 5-day EMA per symbol - and the two
legs are built the same way the sealed M6.7 run built them, so a live score and
a holdout score are the same quantity. The EMA is seeded from the most recent
scores strictly before the decision date, so the first live day is a
continuation rather than a cold start.

Attribution is exact rather than decorative. The Ridge legs contribute
coefficient x standardised feature; the tree legs contribute native SHAP values
(LightGBM `pred_contrib`, XGBoost `pred_contribs`), which are each model's own
decomposition of its own prediction. Because the blend is affine in each leg,
the per-feature contribution to the champion score is the blend weight times the
leg's contribution divided by that leg's cross-sectional spread. The shared
intercept and cross-sectional mean carry no feature attribution, so they are
dropped and never move the ranking.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..backtest import v2_backtest as B
from ..features import v2_features as V3
from ..models import v2_metrics as M
from . import data_feed as F
from . import features_live as FL
from . import portfolio_live as PL
from .train_live_artifact import W_H20, W_H5, features_list, load_latest_models

EMA_SPAN = 5
EMA_SEED_SESSIONS = 20
TOP_K_DEFAULT = 15
MAX_STOCK_WEIGHT = 0.10
MAX_SECTOR_WEIGHT = 0.25
H5_TREES = ("lgbm_huber", "catboost_huber")
H5_RIDGE = "ridge"
TOP_DRIVERS = 3


# --------------------------------------------------------------------------- #
# the live feature cross-section
# --------------------------------------------------------------------------- #
def live_feature_frame(cutoff: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    """Run the M1 gate + M2 defect scan + M3 cascade on the staged live window."""
    ohlcv = pd.read_parquet(F.LIVE_DIR / "ohlcv.parquet")
    ohlcv["session"] = pd.to_datetime(ohlcv["session"]).dt.normalize()
    bhav = pd.read_parquet(F.LIVE_DIR / "bhavcopy.parquet")
    bhav["session"] = pd.to_datetime(bhav["session"]).dt.normalize()
    market = pd.read_parquet(F.LIVE_DIR / "index.parquet")
    market["session"] = pd.to_datetime(market["session"]).dt.normalize()
    # add_market_features indexes the market frame by session
    market = market.set_index("session").sort_index()
    panel = FL.live_panel(ohlcv, bhav)
    return FL.build_live_features(panel, bhav, market, V3.load_sector_map(), cutoff=cutoff)


def scoreable_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """M1-eligible, unquarantined rows with at least one present feature."""
    used = frame[frame["is_eligible"].fillna(False).astype(bool)].copy()
    used = used[~used["dq_quarantined_h20"].fillna(False).astype(bool)]
    keep = [c for c in features_list() if c in used.columns]
    used = used.dropna(subset=keep, how="all")
    return used.sort_values(["session", "symbol"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# the two champion legs
# --------------------------------------------------------------------------- #
def _ridge_matrix(frame: pd.DataFrame, bundle: dict[str, Any], horizon: int) -> np.ndarray:
    """Ridge input, rebuilt from the persisted prep statistics."""
    prep = bundle["manifest"]["ridge_prep"][f"h{horizon}_ridge"]
    used = prep["used"]
    med_by_date = bundle["med_by_date"][f"h{horizon}_ridge_med_by_date"]
    med_lookup = {c: med_by_date.set_index("session")[c] for c in used}
    out = np.empty((len(frame), len(used)), dtype=float)
    for j, c in enumerate(used):
        s = pd.to_numeric(frame[c], errors="coerce")
        s = s.fillna(frame["session"].map(med_lookup[c])).fillna(prep["fallback"][c])
        out[:, j] = s.to_numpy(dtype=float)
    out = (out - np.array([prep["mean"][c] for c in used])) / np.array(
        [prep["sd"][c] for c in used])
    return np.clip(np.nan_to_num(out, nan=0.0), -4.0, 4.0)


def _ridge_leg(frame: pd.DataFrame, bundle: dict[str, Any], horizon: int
               ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Prediction and the exact linear decomposition of that prediction."""
    X = _ridge_matrix(frame, bundle, horizon)
    prep = bundle["manifest"]["ridge_prep"][f"h{horizon}_ridge"]
    used = prep["used"]
    model = bundle["models"][f"h{horizon}_ridge"]
    coef = np.asarray(model.coef_, dtype=float)
    pred = X @ coef + float(model.intercept_)
    return pred, {c: coef[j] * X[:, j] for j, c in enumerate(used)}


def _tree_leg(frame: pd.DataFrame, bundle: dict[str, Any], horizon: int, model: str,
              contrib: bool) -> Any:
    """Prediction and (optionally) native SHAP values from one tree model."""
    spec = bundle["manifest"]["models"][f"h{horizon}_{model}"]
    booster = bundle["models"][f"h{horizon}_{model}"]
    X = frame[spec["features"]].to_numpy(dtype=float)
    best = spec["best_iteration"]
    if spec["kind"] == "lgbm":
        if contrib:
            vals = booster.predict(X, num_iteration=best, pred_contrib=True)
            return vals[:, -1], vals[:, :-1]
        return booster.predict(X, num_iteration=best)
    import xgboost as xgb

    dmat = xgb.DMatrix(X)
    if contrib:
        vals = booster.predict(dmat, iteration_range=(0, best), pred_contribs=True)
        return vals[:, -1], vals[:, :-1]
    return booster.predict(dmat, iteration_range=(0, best))


def score_window(frame: pd.DataFrame, bundle: dict[str, Any]) -> dict[str, Any]:
    """Score every (session, symbol) row of the live window with the champion."""
    scored = scoreable_rows(frame)
    if scored.empty:
        raise RuntimeError("no eligible, unquarantined rows in the live window")
    codes, _ = M.date_codes(scored["session"].to_numpy())

    p20, c20 = _ridge_leg(scored, bundle, 20)
    legs: dict[str, np.ndarray] = {"h20_ridge": np.asarray(p20, dtype=float)}
    contribs: dict[str, dict[str, np.ndarray]] = {}

    p5_ridge, c5_ridge = _ridge_leg(scored, bundle, 5)
    legs["h5_ridge"] = np.asarray(p5_ridge, dtype=float)
    for model in H5_TREES:
        legs[f"h5_{model}"] = np.asarray(
            _tree_leg(scored, bundle, 5, model, contrib=False), dtype=float)

    # the h5 ensemble: z-score each model cross-sectionally, average the
    # z-scores, exactly as M4 and the sealed M6.7 run built ens_3m
    ens_raw = np.nanmean([M.xs_zscore(legs[k], codes) for k in
                          ("h5_lgbm_huber", "h5_catboost_huber", "h5_ridge")], axis=0)
    ens = M.xs_zscore(ens_raw, codes)

    scored["score_ridge_h20"] = legs["h20_ridge"]
    scored["score_ens_3m_h5"] = ens
    scored["score_champion_raw"] = W_H20 * M.xs_zscore(legs["h20_ridge"], codes) + W_H5 * ens
    contribs = {"h20_ridge": c20, "h5_ridge": c5_ridge}
    return {"scored": scored, "legs": legs, "contribs": contribs,
            "ens_raw": ens_raw, "codes": codes}


# --------------------------------------------------------------------------- #
# causal smoothing
# --------------------------------------------------------------------------- #
def ema_score(history: pd.DataFrame, as_of: pd.Timestamp, span: int = EMA_SPAN,
              seed_sessions: int = EMA_SEED_SESSIONS) -> pd.DataFrame:
    """Strictly backward EMA of the raw champion score, seeded from the tail.

    The seed is the last `seed_sessions` scored sessions strictly before
    `as_of`, so the decision date's EMA is a continuation of the recent past and
    never sees its own value.
    """
    hist = history[history["session"] < as_of]
    seeds = pd.DatetimeIndex(sorted(hist["session"].unique()))[-seed_sessions:]
    seed = hist[hist["session"].isin(seeds)]
    today = history[history["session"] == as_of]
    both = pd.concat([seed[["session", "symbol", "score_champion_raw"]],
                      today[["session", "symbol", "score_champion_raw"]]],
                     ignore_index=True)
    both = both.sort_values(["symbol", "session"]).reset_index(drop=True)
    both["score_champion"] = both.groupby("symbol")["score_champion_raw"].transform(
        lambda s: s.ewm(span=span, adjust=False).mean())
    return both[both["session"] == as_of].copy()


# --------------------------------------------------------------------------- #
# attribution
# --------------------------------------------------------------------------- #
def attribute(rows: pd.DataFrame, parts: dict[str, Any]) -> pd.DataFrame:
    """Top-3 signed contributors to each symbol's champion score.

    Because the blend is affine in each leg, a feature's contribution to the
    champion score is `w * (leg contribution / leg cross-sectional spread)`,
    per date. The intercept and the cross-sectional mean carry no feature
    attribution, so they are dropped.
    """
    full, legs, contribs = parts["scored"], parts["legs"], parts["contribs"]
    key = pd.MultiIndex.from_arrays([full["session"], full["symbol"]])
    pos = key.get_indexer(pd.MultiIndex.from_arrays([rows["session"], rows["symbol"]]))
    if (pos < 0).any():
        raise RuntimeError("attribution rows are not a subset of the scored window")
    session = full["session"].to_numpy()[pos]
    sd20 = pd.Series(legs["h20_ridge"]).groupby(full["session"].to_numpy()).transform(
        "std").to_numpy()[pos]
    sd_e = pd.Series(parts["ens_raw"]).groupby(full["session"].to_numpy()).transform(
        "std").to_numpy()[pos]
    per_leg: dict[str, np.ndarray] = {}
    for model in ("h5_lgbm_huber", "h5_catboost_huber", "h5_ridge"):
        sd_m = pd.Series(legs[model]).groupby(full["session"].to_numpy()).transform(
            "std").to_numpy()[pos]
        per_leg[model] = W_H5 / np.maximum(sd_m * sd_e, 1e-12)
    w20 = (W_H20 / np.maximum(sd20, 1e-12))

    merged: dict[str, np.ndarray] = {}
    for feature, values in contribs["h20_ridge"].items():
        merged[feature] = w20 * values[pos]
    for model, contrib in contribs.items():
        if model == "h20_ridge":
            continue
        k = per_leg[model] / 3.0                      # the ensemble averages three legs
        for feature, values in contrib.items():
            merged[feature] = merged.get(feature, 0.0) + k * values[pos]
    for model in H5_TREES:
        _, shap = _tree_leg(full, parts["bundle"], 5, model, contrib=True)
        spec = parts["bundle"]["manifest"]["models"][f"h5_{model}"]
        k = per_leg[f"h5_{model}"] / 3.0
        for j, feature in enumerate(spec["features"]):
            merged[feature] = merged.get(feature, 0.0) + k * shap[pos, j]

    return _top_drivers(rows["symbol"].tolist(), merged)


def attribute_5d(rows: pd.DataFrame, parts: dict[str, Any]) -> pd.DataFrame:
    """Top-3 signed contributors to the 5-day leg alone (`ens_3m_h5`).

    Same affine construction as the blended attribution, but with the h20 leg
    removed and the blend weight set to 1, so a driver explains the 5-day call
    rather than the 20-day book.
    """
    full, legs, contribs = parts["scored"], parts["legs"], parts["contribs"]
    key = pd.MultiIndex.from_arrays([full["session"], full["symbol"]])
    pos = key.get_indexer(pd.MultiIndex.from_arrays([rows["session"], rows["symbol"]]))
    if (pos < 0).any():
        raise RuntimeError("attribution rows are not a subset of the scored window")
    sd_e = pd.Series(parts["ens_raw"]).groupby(full["session"].to_numpy()).transform(
        "std").to_numpy()[pos]
    merged: dict[str, np.ndarray] = {}
    for model in ("h5_lgbm_huber", "h5_catboost_huber", "h5_ridge"):
        sd_m = pd.Series(legs[model]).groupby(full["session"].to_numpy()).transform(
            "std").to_numpy()[pos]
        k = 1.0 / (3.0 * np.maximum(sd_m * sd_e, 1e-12))
        if model == "h5_ridge":
            for feature, values in contribs["h5_ridge"].items():
                merged[feature] = merged.get(feature, 0.0) + k * values[pos]
            continue
        _, shap = _tree_leg(full, parts["bundle"], 5, model[len("h5_"):], contrib=True)
        spec = parts["bundle"]["manifest"]["models"][model]
        for j, feature in enumerate(spec["features"]):
            merged[feature] = merged.get(feature, 0.0) + k * shap[pos, j]
    return _top_drivers(rows["symbol"].tolist(), merged)


def _top_drivers(symbols: list[str], merged: dict[str, np.ndarray]
                 ) -> pd.DataFrame:
    """Rank each symbol's feature contributions and keep the three largest."""
    feats = sorted(merged, key=lambda f: -np.nanmax(np.abs(merged[f])))
    M_ = np.vstack([merged[f] for f in feats])
    top = np.argsort(-np.abs(M_), axis=0)[:TOP_DRIVERS]
    out = []
    for idx in range(len(symbols)):
        value = lambda d: float(M_[top[d, idx], idx])
        out.append({"symbol": symbols[idx],
                    "drivers": [{"feature": feats[top[d, idx]], "contribution": value(d),
                                 "direction": "bullish" if value(d) > 0 else "bearish"}
                                for d in range(TOP_DRIVERS)]})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# the decision-date payload
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# the 5-day leg's own ranking, and its alignment with the 20-day book
# --------------------------------------------------------------------------- #
SIGNAL_5D = ("RISE", "NEUTRAL", "FALL")


def _alignment(p5: float, p20: float) -> str:
    """How the 5-day call and the 20-day book agree, in one label.

    ALIGNED_* requires both horizons to sit in the same tail; 5D_ONLY_* means
    the short horizon is in a tail the long one is not (including the genuinely
    conflicting case where the 5-day says up and the 20-day says down, which the
    5-day call wins on name because it is the shorter, faster signal); MIXED is
    everything else.
    """
    top5, bot5 = p5 >= 0.90, p5 <= 0.10
    top20, bot20 = p20 >= 0.90, p20 <= 0.10
    if top5 and top20:
        return "ALIGNED_UP"
    if bot5 and bot20:
        return "ALIGNED_DOWN"
    if top5:
        return "5D_ONLY_UP"
    if bot5:
        return "5D_ONLY_DOWN"
    return "MIXED"


def add_5d_frame(g: pd.DataFrame) -> pd.DataFrame:
    """Rank, percentile, signal and alignment for the 5-day leg."""
    g = g.copy()
    g["score_5d"] = g["score_ens_3m_h5"]
    g["rank_5d"] = g["score_5d"].rank(ascending=False, method="first").astype(int)
    g["percentile_5d"] = 1.0 - (g["rank_5d"] - 1) / max(len(g) - 1, 1)
    g["signal_5d"] = np.where(g["percentile_5d"] >= 0.90, "RISE",
                              np.where(g["percentile_5d"] <= 0.10, "FALL", "NEUTRAL"))
    g["alignment"] = [_alignment(p5, p20) for p5, p20 in
                      zip(g["percentile_5d"].to_numpy(dtype=float),
                          g["percentile"].to_numpy(dtype=float))]
    return g


def portfolio(scored: pd.DataFrame, top_k: int = TOP_K_DEFAULT) -> dict[str, Any]:
    """The netted_K15 target book: inverse-vol, 10% stock cap, 25% sector cap.

    The seed is the frozen `inverse_vol_weights`; the caps are enforced by
    `portfolio_live`, because the frozen sizer's sector cap is not applied (see
    that module). Both books are returned so the difference is on disk.

    Basket selection (M8.1): pure Top-K on feasible days (byte-identical);
    when sector crowding makes the capacity < 1.0 - e.g. 2026-12-24's
    6 Healthcare + 4 + 4 + 1 book (capacity 0.85) - the lowest-ranked crowded
    names are swapped for the next eligible under-capped names until feasible,
    and the swap is recorded in the book (surfaced in live_health.json).
    """
    ranked = scored.sort_values("score_champion", ascending=False).reset_index(drop=True)
    top, swap_record = PL.feasible_basket(ranked, top_k,
                                          MAX_STOCK_WEIGHT, MAX_SECTOR_WEIGHT)
    top = top.copy()
    sigmas = pd.to_numeric(top["sigma_20"], errors="coerce").fillna(0.005).clip(
        lower=0.005).tolist()
    book = PL.portfolio(top["symbol"].tolist(), sigmas, top["sector"].tolist(),
                        max_stock=MAX_STOCK_WEIGHT, max_sector=MAX_SECTOR_WEIGHT)
    book["members"] = top["symbol"].tolist()
    book["basket_feasibility"] = swap_record
    return book


def latest_predictions(as_of: pd.Timestamp | None = None) -> dict[str, Any]:
    """Score the latest staged session and shape the full shadow payload."""
    staged = pd.read_parquet(F.LIVE_DIR / "ohlcv.parquet")
    latest = pd.Timestamp(pd.to_datetime(staged["session"]).max())
    as_of = pd.Timestamp(as_of) if as_of is not None else latest

    frame, fstats = live_feature_frame(cutoff=as_of)
    eligible = frame[frame["session"] <= as_of].copy()
    bundle = load_latest_models()
    parts = score_window(eligible, bundle)
    parts["bundle"] = bundle
    scored = parts["scored"]

    smooth = ema_score(scored, as_of)
    scored = scored.merge(smooth[["session", "symbol", "score_champion"]],
                          on=["session", "symbol"], how="inner")
    scored["sector"] = scored["symbol"].map(V3.load_sector_map())
    scored = scored[scored["session"] == as_of].copy().reset_index(drop=True)

    g = scored[scored["score_champion"].notna()].copy()
    g["rank"] = g["score_champion"].rank(ascending=False, method="first").astype(int)
    g["percentile"] = 1.0 - (g["rank"] - 1) / max(len(g) - 1, 1)
    g["signal"] = np.where(g["percentile"] >= 0.90, "UP",
                           np.where(g["percentile"] <= 0.10, "DOWN", "FLAT"))
    g = add_5d_frame(g)
    book = portfolio(g)
    g["target_portfolio_weight"] = g["symbol"].map(book["weights"]).fillna(0.0)
    g = g.merge(attribute(g, parts), on="symbol", how="left")
    g = g.merge(attribute_5d(g, parts).rename(columns={"drivers": "h5_top_drivers"}),
                on="symbol", how="left")

    payload = g[["session", "symbol", "sector", "score_champion_raw", "score_ridge_h20",
                 "score_ens_3m_h5", "score_champion", "rank", "percentile", "signal",
                 "target_portfolio_weight", "sigma_20", "amihud_20d", "sigma_60",
                 "median_20d_turnover_inr", "close",
                 "score_5d", "rank_5d", "percentile_5d", "signal_5d", "alignment",
                 "drivers", "h5_top_drivers"]].copy()
    payload = payload.rename(columns={"session": "date", "score_champion": "champion_score"})
    payload = payload.sort_values("rank").reset_index(drop=True)

    # the summary the 5-day view is built from, computed once here so the
    # endpoint and the page cannot disagree about what the counts are
    counts = {
        "eligible": int(len(payload)),
        "RISE": int((payload["signal_5d"] == "RISE").sum()),
        "FALL": int((payload["signal_5d"] == "FALL").sum()),
        "NEUTRAL": int((payload["signal_5d"] == "NEUTRAL").sum()),
        "ALIGNED_UP": int((payload["alignment"] == "ALIGNED_UP").sum()),
        "ALIGNED_DOWN": int((payload["alignment"] == "ALIGNED_DOWN").sum()),
    }
    return {"decision_date": str(pd.Timestamp(as_of).date()), "payload": payload,
            "portfolio": book, "feature_stats": fstats, "eligible": int(len(payload)),
            "feature_frame": parts["scored"], "summary_counts": counts,
            "champion": bundle["manifest"]["champion"],
            "champion_sha256": bundle["manifest"]["champion_sha256"],
            "trained_through": bundle["manifest"]["trained_through"]}
"""M6.5 part 3: netted-turnover execution, weekly hysteresis, honest G5.

Two changes to the execution model, both aimed at the same fact the M6 audit
exposed: a 5-day tranche strategy trades 100% of the book a year in phantom
wash trades.

Netted tranches
    One aggregate portfolio weight vector (the average of the h active tranche
    targets) is held, and cost is charged only on the net daily delta between
    that target and the previous weights after mark-to-market drift. A name that
    stays in the Top-K no longer forces a sell-and-rebuy.

Weekly hysteresis
    Membership decisions are taken every 5 sessions on a 5-day EMA-smoothed
    cross-sectional rank, with a 10-session minimum hold, so ordinary rank noise
    cannot generate a trade.

Both engines report the same one-way turnover, 0.5 * sum(|w_target -
w_prev_drifted|), and charge one-way cost (15.75 bps delivery + ADV slippage) on
each side traded, so cost per 100% of turnover is identically 2 x the one-way
rate in both modes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..evaluation import v2_eval as E
from ..models import v2_metrics as M
from ..validation import v2_walk_forward as WF
from . import v2_backtest as B

TARGETS = ROOT / "data" / "v2" / "targets_v2.parquet"
FEATURES = ROOT / "data" / "v2" / "features_v2.parquet"
OUT_H5 = ROOT / "data" / "v2" / "oof_m65_h5.parquet"
OUT_H20 = ROOT / "data" / "v2" / "oof_m65_h20.parquet"
M4_OOF = ROOT / "data" / "v2" / "oof_predictions_h5.parquet"
REPORT = ROOT / "results" / "v2_m65_eval_report.json"
MD = ROOT / "results" / "v2_m65_eval_report.md"

SIGNALS = {
    "score_h20_ens": (20, "h20"),
    "score_ridge_h20": (20, "h20"),
    "score_mh_70_30": (20, "h20"),
    "score_mh_ridge_h5": (20, "h20"),
    "score_mh_ridge_h5_ema5": (20, "h20"),
}
H5_SIGNALS = {"score_h5_ens3m": (5, "h5")}
ALL_SIGNALS = {**H5_SIGNALS, **SIGNALS}
TURNOVER_TRIALS = ["score_h20_ens", "score_ridge_h20", "score_mh_70_30",
                   "score_mh_ridge_h5"]
MODES = ["netted_K15", "weekly_hysteresis", "long_short_decile"]
COST_STRESS = (1.0, 1.5, 2.0)


def _sector_map() -> dict[str, str]:
    import yaml

    raw = yaml.safe_load((ROOT / "data" / "reference" / "sector_map_v2.json")
                         .read_text(encoding="utf-8")) or {}
    return {str(k): str(v) for k, v in raw.items() if not str(k).startswith("_")}


def load_inputs(scores: dict[str, int]) -> pd.DataFrame:
    """One row per (date, symbol) with every candidate score.

    The two horizons' OOF frames are MERGED, never concatenated: a duplicated
    (date, symbol) row would corrupt the shift-based open-to-open returns that
    the whole engine marks to market with.
    """
    oof5 = pd.read_parquet(OUT_H5)
    oof5["date"] = pd.to_datetime(oof5["date"]).dt.normalize()
    oof20 = pd.read_parquet(OUT_H20)
    oof20["date"] = pd.to_datetime(oof20["date"]).dt.normalize()
    h5_scores = ["score_lgbm_huber", "score_catboost_huber", "score_ridge",
                 "score_ens"]
    h20_scores = ["score_ridge_h20", "score_ridge_neut", "score_lgbm_shallow",
                  "score_ens", "score_h20_ens", "score_mh_70_30",
                  "score_mh_ridge_h5", "score_mh_ridge_h5_ema5",
                  "score_mh_50_50"]
    oof = oof20[["date", "symbol"] + h20_scores].merge(
        oof5[["date", "symbol"] + h5_scores].rename(
            columns={"score_ens": "score_h5_ens3m",
                     "score_ridge": "score_h5_ensemble_tmp"}),
        on=["date", "symbol"], how="inner")
    oof = oof.drop(columns=["score_h5_ensemble_tmp"])
    dup = oof.duplicated(subset=["date", "symbol"]).sum()
    if dup:
        raise RuntimeError(f"{dup} duplicated (date, symbol) rows in the OOF merge")
    targets = pd.read_parquet(TARGETS)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    t = targets[["session", "symbol", "is_eligible", "open", "y_excess_h5",
                 "y_excess_h20", "y_excess_h10", "median_20d_turnover_inr"]]
    t = t.rename(columns={"session": "date"})
    feats = pd.read_parquet(FEATURES)[["session", "symbol", "sigma_20"]]
    feats = feats.rename(columns={"session": "date"})
    frame = oof.merge(t, on=["date", "symbol"], how="inner")
    frame = frame.merge(feats, on=["date", "symbol"], how="left")
    frame["sigma"] = pd.to_numeric(frame["sigma_20"], errors="coerce").fillna(0.005) \
        .clip(lower=0.005)
    frame["adv"] = pd.to_numeric(frame["median_20d_turnover_inr"], errors="coerce")
    frame["sector"] = frame["symbol"].map(_sector_map())
    frame = frame[frame["is_eligible"] & frame["y_excess_h20"].notna()]
    frame = frame.sort_values(["date", "symbol"]).reset_index(drop=True)
    with_r = B.attach_returns(frame)
    return with_r


# --------------------------------------------------------------------------- #
# target schedules
# --------------------------------------------------------------------------- #
def baskets(frame: pd.DataFrame, score: str, top_k: int,
            mode: str) -> dict[pd.Timestamp, dict[str, float]]:
    out: dict[pd.Timestamp, dict[str, float]] = {}
    for d, g in frame.groupby("date"):
        g = g[g[score].notna()]
        if len(g) < 2:
            continue
        g = g.sort_values(score, ascending=False)
        if mode == "long_short":
            q = max(1, int(round(len(g) * 0.10)))
            lo, sh = g.head(q), g.tail(q)
            wl = B.inverse_vol_weights(lo["symbol"].tolist(), lo["sigma"].tolist(),
                                       lo["sector"].tolist())
            ws = B.inverse_vol_weights(sh["symbol"].tolist(), sh["sigma"].tolist(),
                                       sh["sector"].tolist())
            basket = dict(wl)
            for s, v in ws.items():
                basket[s] = basket.get(s, 0.0) - v
            out[d] = {s: v for s, v in basket.items() if abs(v) > 1e-9}
        else:
            pick = g.head(top_k)
            out[d] = B.inverse_vol_weights(pick["symbol"].tolist(),
                                          pick["sigma"].tolist(),
                                          pick["sector"].tolist())
    return out


def netted_tranche_targets(b: dict[pd.Timestamp, dict[str, float]],
                           dates: pd.DatetimeIndex, h: int,
                           gross: float = 1.0
                           ) -> dict[pd.Timestamp, dict[str, float]]:
    """Aggregate target per return date: the mean of the h active tranches.

    A tranche from the score date s is live on the return dates s+2..s+1+h, so a
    return date d averages the baskets of the score dates d-1-h..d-2. The result
    is rescaled so its gross exposure is exactly `gross` (1.0 for a long-only
    book, 2.0 for a dollar-neutral long-short); normalising by the signed sum
    would collapse a dollar-neutral book to zero weights.
    """
    pos = {d: i for i, d in enumerate(dates)}
    out: dict[pd.Timestamp, dict[str, float]] = {}
    for d in dates:
        live = [b[s] for s in b
                if s in pos and pos[d] - 2 - h <= pos[s] <= pos[d] - 2]
        if not live:
            continue
        agg: dict[str, float] = {}
        for w in live:
            for s, v in w.items():
                agg[s] = agg.get(s, 0.0) + v / len(live)
        g = sum(abs(v) for v in agg.values())
        if g > 0:
            agg = {s: v * gross / g for s, v in agg.items()}
        out[d] = agg
    return out


def hysteresis_targets(frame: pd.DataFrame, score: str, dates: pd.DatetimeIndex,
                        top_k: int, buffer_rank: int, rebal_every: int,
                        min_hold_days: int, ema_span: int
                        ) -> dict[pd.Timestamp, dict[str, float]]:
    """Membership decided every `rebal_every` sessions on an EMA-smoothed rank."""
    by_date = {d: g[g[score].notna()] for d, g in frame.groupby("date")}
    # backward-looking rolling mean of the cross-sectional rank (EMA-smoothed)
    rank_ema: dict[pd.Timestamp, pd.Series] = {}
    history: list[pd.Series] = []
    for d in dates:
        g = by_date.get(d)
        if g is None or len(g) < 2:
            continue
        r = g.set_index("symbol")[score].rank(pct=True)
        history.append(r)
        tail = history[-ema_span:]
        ema = pd.concat(tail, axis=1).T.ewm(span=ema_span, adjust=False).mean().iloc[-1]
        rank_ema[d] = ema
    held: set[str] = set()
    held_since: dict[str, int] = {}
    target: dict[str, float] = {}
    refresh_at = -1
    out: dict[pd.Timestamp, dict[str, float]] = {}
    for i, d in enumerate(dates):
        if i == 0:
            continue
        signal_date = dates[i - 1]              # score at the previous close
        ema = rank_ema.get(signal_date)
        if ema is None:
            continue
        # a rebalance only happens every `rebal_every` sessions
        if i >= refresh_at:
            ranked = ema.sort_values(ascending=False)
            order = {s: r for r, s in enumerate(ranked.index)}
            top = set(ranked.index[:top_k])
            buffer = set(ranked.index[:buffer_rank])
            want = top | (held & buffer)
            if len(want) > top_k:
                want = set(sorted(want, key=lambda s: order.get(s, 10 ** 9))[:top_k])
            exits = [s for s in held if s not in want]
            # minimum hold: a name cannot be sold inside min_hold_days
            exits = [s for s in exits if held_since.get(s, 10 ** 9) + min_hold_days <= i]
            entries = [s for s in want if s not in held]
            held = (held - set(exits)) | set(entries)
            for s in entries:
                held_since[s] = i
            refresh_at = i + rebal_every
            g = by_date.get(signal_date, pd.DataFrame(columns=[score, "sigma",
                                                              "sector"]))
            sub = g[g["symbol"].isin(held)]
            target = B.inverse_vol_weights(sub["symbol"].tolist(),
                                          sub["sigma"].tolist(),
                                          sub["sector"].tolist())
        out[d] = dict(target)
    return out


# --------------------------------------------------------------------------- #
# engine: cost on the net daily delta only
# --------------------------------------------------------------------------- #
def netted_engine(targets: dict[pd.Timestamp, dict[str, float]],
                  engine: dict[str, Any], cost: B.CostCfg) -> pd.DataFrame:
    """Execute the aggregate target, charging cost on the net daily delta only.

    Timing: W[d] is the weight vector held during the period that ends at the
    open of session d, so it earns R[d] and it is put in place by a trade at the
    open of session d-1. The book it replaces, W[d-1], is marked to market with
    R[d-1] at that same open, and only the difference is traded - which is what
    removes the phantom wash trades when a name stays in the Top-K.

    The gross exposure is preserved by rescaling the target to the drifted
    book's gross (sum of absolute values), never to its net, so a dollar-neutral
    long-short target is not collapsed by a near-zero net weight.
    """
    dates = engine["dates"]
    rets = engine["rets"]
    frame = engine["frame"]
    nav = cost.portfolio_inr
    adv = {(r.date, r.symbol): r.adv for r in frame.itertuples()}
    rows = {d: {"gross": np.nan, "cost": np.nan, "one_way": np.nan,
                "n_names": 0} for d in dates}
    prev_w: dict[str, float] | None = None
    fee = B.COST_RT_BPS / 2.0 / 1e4 * cost.multiplier
    for i, d in enumerate(dates):
        w_t = targets.get(d)
        if not w_t:
            continue
        # the period this target is held over
        r_d = {s: (rets.get((d, s)) or 0.0) for s in w_t}
        gross = sum(w_t[s] * r_d[s] for s in w_t if np.isfinite(r_d[s]))
        names = set(w_t)
        gross_tgt = sum(abs(v) for v in w_t.values())
        if prev_w is None:
            rows[d]["gross"] = gross
            rows[d]["cost"] = 0.0
            rows[d]["one_way"] = 0.5 * gross_tgt
            rows[d]["n_names"] = len([s for s, v in w_t.items() if abs(v) > 1e-9])
            prev_w = dict(w_t)
            continue
        d_prev = dates[i - 1]
        r_prev = {s: (rets.get((d_prev, s)) or 0.0) for s in prev_w}
        marked = {s: prev_w[s] * (1.0 + r_prev[s]) for s in prev_w}
        # rescale the target back to the drifted book's gross exposure. The
        # scale must be gross_ref / gross(w_t), NOT gross_ref: a dollar-neutral
        # target already carries a gross of 2, and multiplying by the marked
        # gross again doubles the book and trades all of it every session.
        gross_ref = sum(abs(v) for v in marked.values())
        gross_tgt = sum(abs(v) for v in w_t.values())
        if gross_ref <= 0 or gross_tgt <= 0:
            scale = 1.0
        else:
            scale = gross_ref / gross_tgt
        target_val = {s: w_t[s] * scale for s in w_t}
        names |= set(marked)
        cost_inr = 0.0
        net_delta = 0.0
        for s in names:
            # delta is a fraction of the portfolio NAV, so the traded notional is
            # delta * nav and the ADV slippage is measured on that notional
            delta = target_val.get(s, 0.0) - marked.get(s, 0.0)
            if abs(delta) <= 1e-12:
                continue
            net_delta += abs(delta)
            notional = abs(delta) * nav
            slip = B.slippage_bps(notional, adv.get((d, s))) / 1e4 * cost.multiplier
            cost_inr += notional * (fee + slip)
        rows[d]["gross"] = gross
        rows[d]["cost"] = cost_inr / nav
        rows[d]["one_way"] = 0.5 * net_delta
        rows[d]["n_names"] = len([s for s, v in target_val.items() if abs(v) > 1e-9])
        prev_w = dict(w_t)
    out = pd.DataFrame([{"date": d, **v} for d, v in sorted(rows.items())])
    out["net"] = out["gross"].fillna(0.0) - out["cost"].fillna(0.0)
    return out


def summarise(daily: pd.DataFrame, label: str, bench: dict[str, pd.Series],
              h: int) -> dict[str, Any]:
    # the netted book is live from the first date it holds names; the h-tranche
    # warm-up rule from M6 (n_names >= h) does not apply to a single aggregate
    # book and would drop an entire short-horizon run.
    daily = daily[daily["n_names"].fillna(0) > 0].copy()
    net = daily.set_index("date")["net"]
    cost = daily.set_index("date")["cost"]
    one_way = daily.set_index("date")["one_way"].fillna(0.0)
    m = B.perf_metrics(net)
    ew = bench["ew_nifty200"].reindex(net.index)
    n50 = bench["nifty50"].reindex(net.index)
    ir_ew = B.with_bench(net, ew)
    ir_n = B.with_bench(net, n50)
    turn_pct = float(np.nanmean(one_way) * B.TRADING_DAYS * 100.0)
    cost_bps = float(np.nanmean(cost) * B.TRADING_DAYS * 1e4)
    return {
        "label": label, "h": h,
        "net_cagr": m["cagr"], "gross_cagr": B.perf_metrics(
            daily.set_index("date")["gross"])["cagr"],
        "sharpe_net": m["sharpe"], "sortino_net": m["sortino"],
        "max_drawdown": m["max_drawdown"], "calmar": m["calmar"],
        "profit_factor": m["profit_factor"], "n_days": m["n"],
        "cost_drag_bps_per_year": cost_bps,
        "annualised_one_way_turnover_pct": turn_pct,
        "cost_bps_per_100pct_turnover": (cost_bps / turn_pct * 100.0
                                         if turn_pct > 0 else float("nan")),
        "information_ratio_vs_ew_nifty200": ir_ew["information_ratio"],
        "excess_cagr_vs_ew_nifty200": ir_ew["excess_cagr"],
        "information_ratio_vs_nifty50": ir_n["information_ratio"],
        "excess_cagr_vs_nifty50": ir_n["excess_cagr"],
        "benchmark_ew_nifty200_cagr": B.perf_metrics(ew)["cagr"],
        "benchmark_nifty50_cagr": B.perf_metrics(n50)["cagr"],
        "year_by_year_net": B.year_returns(net),
        "avg_unique_names": float(daily["n_names"].replace(0, np.nan).mean()),
        "equity_blow_up": m.get("equity_blow_up"),
    }


# --------------------------------------------------------------------------- #
# evaluation frames and blocks for the new signals
# --------------------------------------------------------------------------- #
def eval_frame(score: str, h: int, p_meta: pd.Series | None = None) -> pd.DataFrame:
    oof = pd.read_parquet(OUT_H5 if h == 5 else OUT_H20)
    oof["date"] = pd.to_datetime(oof["date"]).dt.normalize()
    targets = pd.read_parquet(TARGETS)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    t = targets[["session", "symbol", "is_eligible", f"dq_quarantined_h{h}",
                 f"y_excess_h{h}", f"r_raw_h{h}", f"y_cls3_h{h}"]].rename(
        columns={"session": "date", f"dq_quarantined_h{h}": "quarantined",
                 f"y_excess_h{h}": "y_excess", f"r_raw_h{h}": "r_raw",
                 f"y_cls3_h{h}": "y_cls3"})
    frame = oof[["date", "symbol", score]].merge(t, on=["date", "symbol"], how="inner")
    frame = frame[frame["is_eligible"] & frame["y_excess"].notna()]
    frame = frame[~frame["quarantined"].fillna(False).astype(bool)]
    feats = pd.read_parquet(FEATURES)[["session", "symbol", "amihud_20d", "sigma_60",
                                       "india_vix_level", "xs_return_dispersion_5d"]]
    feats = feats.rename(columns={"session": "date"})
    frame = frame.merge(feats, on=["date", "symbol"], how="left")
    frame = frame.sort_values(["date", "symbol"]).reset_index(drop=True)
    if p_meta is not None:
        frame = frame.merge(p_meta, on=["date", "symbol"], how="left")
    return frame


def signal_block(frame: pd.DataFrame, score: str, h: int) -> dict[str, Any]:
    return E.signal_block(frame.assign(score_ens_3m=frame[score].to_numpy(dtype=float))
                           .rename(columns={"score_ens_3m": score}), h, score)


# --------------------------------------------------------------------------- #
# isotonic recalibration of the frozen p_meta_trade
# --------------------------------------------------------------------------- #
def isotonic_meta(h: int = 5, top_bottom: float = 0.10) -> dict[str, Any]:
    """Expanding-past-OOF isotonic calibration of the M4 meta probability.

    For OOF fold k the calibrator is fitted only on folds < k, so fold k's
    calibration never sees itself. The target is the plain directional win
    int(sign(score) * y_excess > 0) on the Policy-B active rows, which is exactly
    what the classifier is evaluated against.
    """
    from sklearn.isotonic import IsotonicRegression

    oof = pd.read_parquet(M4_OOF)
    oof["date"] = pd.to_datetime(oof["date"]).dt.normalize()
    targets = pd.read_parquet(TARGETS)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    t = targets[["session", "symbol", f"y_excess_h{h}"]].rename(
        columns={"session": "date", f"y_excess_h{h}": "y_excess"})
    d = oof[["date", "symbol", "fold_id", "p_meta_trade", "score_ens_eq"]].merge(
        t, on=["date", "symbol"], how="inner")
    d["rank"] = d.groupby("date")["score_ens_eq"].rank(pct=True)
    active = (d["rank"] >= 1 - top_bottom) | (d["rank"] <= top_bottom)
    d = d[active]
    d["y_win"] = ((np.sign(d["score_ens_eq"].to_numpy(dtype=float))
                   * d["y_excess"].to_numpy(dtype=float)) > 0).astype(int)
    d["p_cal"] = np.nan
    folds = sorted(d["fold_id"].unique())
    for k in folds:
        past = d[d["fold_id"] < k]
        cur = d[d["fold_id"] == k]
        if len(past) < 200 or not cur["y_win"].nunique() > 1:
            continue
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(past["p_meta_trade"].to_numpy(dtype=float), past["y_win"].to_numpy(float))
        d.loc[cur.index, "p_cal"] = iso.predict(
            cur["p_meta_trade"].to_numpy(dtype=float))
    ok = d["p_cal"].notna()
    raw_brier = float(np.mean((d["p_meta_trade"][ok] - d["y_win"][ok]) ** 2))
    cal_brier = float(np.mean((d["p_cal"][ok] - d["y_win"][ok]) ** 2))
    raw_ece = float(_ece(d["p_meta_trade"][ok].to_numpy(dtype=float),
                         d["y_win"][ok].to_numpy(dtype=float)))
    cal_ece = float(_ece(d["p_cal"][ok].to_numpy(dtype=float),
                         d["y_win"][ok].to_numpy(dtype=float)))
    # the recalibrated probability wherever a past fold supplied one, the raw
    # probability otherwise, for merging into the evaluation frames
    p_out = d.loc[ok, ["date", "symbol"]].copy()
    p_out["p_meta_trade"] = d.loc[ok, "p_cal"]
    return {
        "h": h, "active_rows": int(len(d)), "calibrated_rows": int(ok.sum()),
        "folds_calibrated": sorted(int(f) for f in folds if ok[d["fold_id"] == f].any()),
        "raw_brier": raw_brier, "calibrated_brier": cal_brier,
        "raw_ece": raw_ece, "calibrated_ece": cal_ece,
        "ece_below_0p05": bool(cal_ece < 0.05),
        "target": "int(sign(score_ens_eq) * y_excess_h5 > 0) on Policy-B active rows",
        "method": "IsotonicRegression fitted strictly on folds < k, applied to fold k",
        "calibrated_frame": p_out,
    }


def _ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    if len(p) == 0:
        return float("nan")
    idx = np.clip(np.digitize(p, np.linspace(0, 1, n_bins + 1)) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return ece


# --------------------------------------------------------------------------- #
# honest overfitting statistics on realized daily net returns
# --------------------------------------------------------------------------- #
def honest_overfitting(daily_returns: dict[str, pd.Series]) -> dict[str, Any]:
    """DSR and PBO across strategies using their realized daily net returns.

    Series are first aligned on their common trading dates so every trial sees
    exactly the same calendar. Only series of at least 900 daily observations are
    eligible, and the Sharpe is NOT annualised by horizon: every trial is already
    a daily return series on one clock, so sqrt(252) is the only scaling.
    """
    clean = {k: v.dropna() for k, v in daily_returns.items() if len(v.dropna()) >= 900}
    skipped = {k: int(len(v.dropna())) for k, v in daily_returns.items()
               if k not in clean}
    if not clean:
        return {"n_trials": 0, "eligible_trials": 0, "skipped": skipped,
                "pbo": float("nan"), "deflated_sharpe_ratio": {"p_value": float("nan")}}
    common = None
    for v in clean.values():
        common = v.index if common is None else common.intersection(v.index)
    common = pd.DatetimeIndex(sorted(common))
    mat = np.vstack([v.reindex(common).to_numpy(dtype=float) for v in clean.values()]).T
    mat = np.where(np.isfinite(mat), mat, 0.0)
    sharpes = [float(mat[:, j].mean() / mat[:, j].std(ddof=1) * math.sqrt(252.0))
               for j in range(mat.shape[1])]
    best = int(np.argmax(sharpes))
    dsr = E.deflated_sharpe_ratio(sharpes, best, mat.shape[0])
    pbo = E.pbo_cpcv(mat, n_blocks=8)
    return {
        "n_trials": len(clean),
        "eligible_trials": len(clean),
        "skipped_trials": skipped,
        "trial_names": list(clean),
        "trial_days": int(mat.shape[0]),
        "annualised_sharpes": dict(zip(clean, sharpes)),
        "pbo": pbo,
        "deflated_sharpe_ratio": dsr,
        "definition": "realized daily net backtest returns aligned on common dates, "
                     "n_days >= 900, Sharpe = mean/std of the daily series x "
                     "sqrt(252); no horizon scaling",
    }


# --------------------------------------------------------------------------- #
# gates
# --------------------------------------------------------------------------- #
def gates_for(block: dict[str, Any], bt_row: dict[str, Any], over: dict[str, Any]
              ) -> list[dict[str, Any]]:
    rc = block["rank_ic"]
    q = block.get("quintiles", {})
    cls = block.get("classification", {}).get("policy_b_top_bottom_10pct", {})
    per_year = block.get("per_year", {})
    pos_years = sum(1 for v in per_year.values() if (v.get("ic_mean") or 0) > 0)
    cost_bps = 2 * B.COST_RT_BPS               # 2 x 31.5 bps delivery each way
    g2_bar = 2 * B.COST_RT_BPS               # 63.0 bps
    return [
        {"name": "G1", "rule": "Daily Mean Rank IC >= 0.025 (NW t > 2.5) AND "
                               "annualised non-overlapping ICIR >= 0.45",
         "daily_rank_ic": rc.get("mean"), "newey_west_t": rc.get("newey_west_t"),
         "annualised_non_overlapping_icir": rc.get("annualised_non_overlapping_icir"),
         "pass": bool((rc.get("mean") or 0) >= 0.025 and (rc.get("newey_west_t") or 0) > 2.5
                      and (rc.get("annualised_non_overlapping_icir") or 0) >= 0.45)},
        {"name": "G2",
         "rule": "Monotonic Q5>..>Q1 AND Q5-Q1 > 2 x round-trip delivery "
                 f"(2 x 31.5 bps = {g2_bar:.1f} bps per holding period)",
         "staircase_monotone": q.get("staircase_monotone"),
         "q5_minus_q1_bps_per_period": q.get("q5_minus_q1_bps_per_period"),
         "required_bps_delivery_only": g2_bar,
         "delivery_plus_slippage_bps": g2_bar + 2 * (B.SLIP_FLOOR_BPS + B.SLIP_SLOPE_BPS),
         "ratio_vs_delivery_plus_slippage": (
             (q.get("q5_minus_q1_bps_per_period") or 0)
             / (g2_bar + 2 * (B.SLIP_FLOOR_BPS + B.SLIP_SLOPE_BPS))),
         "pass": bool(q.get("staircase_monotone")
                      and (q.get("q5_minus_q1_bps_per_period") or 0) > g2_bar)},
        {"name": "G3", "rule": "Active directional precision >= 54% (top/bottom 10%), "
                               "active MCC >= 0.08, positive IC in >= 75% of years",
         "active_directional_precision": cls.get("active_directional_precision"),
         "active_binary_mcc": cls.get("active_binary_mcc"),
         "positive_ic_years": pos_years, "oof_years": len(per_year),
         "v1_reference_mcc": E.V1_MCC,
         "pass": bool((cls.get("active_directional_precision") or 0) >= 0.54
                      and (cls.get("active_binary_mcc") or 0) >= 0.08
                      and pos_years >= 0.75 * max(1, len(per_year)))},
        {"name": "G4", "rule": "Net Sharpe >= 1.0 (or long-only IR vs equal-weight "
                               "universe >= 0.50) surviving 1.5x costs",
         "net_sharpe_1p5x": bt_row.get("sharpe_net"),
         "ir_vs_ew_1p5x": bt_row.get("information_ratio_vs_ew_nifty200"),
         "pass": bool((bt_row.get("sharpe_net") or 0) >= 1.0
                      or (bt_row.get("information_ratio_vs_ew_nifty200") or 0) >= 0.50)},
        {"name": "G5", "rule": "PBO < 0.30 and DSR p < 0.05, computed on realized "
                               "daily net backtest returns (n_days >= 900)",
         "pbo": over["pbo"].get("pbo"), "dsr_p_value": (
             over["deflated_sharpe_ratio"].get("p_value")),
         "n_trials": over.get("n_trials"),
         "pass": bool((over["pbo"].get("pbo") or 1.0) < 0.30
                      and (over["deflated_sharpe_ratio"].get("p_value") or 1.0) < 0.05)},
    ]


def run() -> dict[str, Any]:
    frame = load_inputs(ALL_SIGNALS)
    engine = B.engine_inputs(frame)
    bench = B.benchmarks(frame)
    results: dict[str, Any] = {}
    daily_returns: dict[str, np.ndarray] = {}
    for score, (h, _) in ALL_SIGNALS.items():
        key = f"h{h}::{score}"
        b15 = baskets(engine["frame"], score, 15, "long")
        b10 = baskets(engine["frame"], score, 10, "long")
        bls = baskets(engine["frame"], score, 0, "long_short")
        tgt_tr = netted_tranche_targets(b15, engine["dates"], h)
        tgt_tr10 = netted_tranche_targets(b10, engine["dates"], h)
        tgt_hyst = hysteresis_targets(engine["frame"], score,
                                      engine["dates"], 15, 45, 5, 10, 5)
        tgt_ls = netted_tranche_targets(bls, engine["dates"], h, gross=2.0)
        rows = []
        for label, tgt, mult in (("netted_tranche_K15_1.0x", tgt_tr, 1.0),
                                 ("netted_tranche_K15_1.5x", tgt_tr, 1.5),
                                 ("netted_tranche_K15_2.0x", tgt_tr, 2.0),
                                 ("netted_tranche_K10_1.0x", tgt_tr10, 1.0),
                                 ("netted_tranche_K10_1.5x", tgt_tr10, 1.5),
                                 ("long_short_decile_1.0x", tgt_ls, 1.0)):
            cost = B.CostCfg(mult, B.REF_PORTFOLIO_INR)
            daily = netted_engine(tgt, engine, cost)
            rows.append(summarise(daily, label, bench, h))
            if label in ("netted_tranche_K15_1.0x",):
                daily_returns[f"{key}::{label}"] = daily.set_index("date")["net"]
        for label, tgt in (("weekly_hysteresis_K15_1.0x", tgt_hyst),):
            cost = B.CostCfg(1.0, B.REF_PORTFOLIO_INR)
            daily = netted_engine(tgt, engine, cost)
            rows.append(summarise(daily, label, bench, h))
            daily_returns[f"{key}::{label}"] = daily.set_index("date")["net"]
        # 1-day delay variant on the headline configuration
        shifted = {d + pd.Timedelta(days=0): v for d, v in tgt_tr.items()}
        delayed = {engine["dates"][min(i + 1, len(engine["dates"]) - 1)]: v
                   for i, (_, v) in enumerate(sorted(tgt_tr.items()))}
        daily = netted_engine(delayed, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
        rows.append(summarise(daily, "netted_tranche_K15_delay1", bench, h))
        # Rs 1 crore stress
        cost = B.CostCfg(1.5, B.STRESS_PORTFOLIO_INR)
        daily = netted_engine(tgt_tr, engine, cost)
        rows.append(summarise(daily, "netted_tranche_K15_1cr_1.5x", bench, h))
        cost = B.CostCfg(2.0, B.STRESS_PORTFOLIO_INR)
        daily = netted_engine(tgt_tr, engine, cost)
        rows.append(summarise(daily, "netted_tranche_K15_1cr_2.0x", bench, h))
        results[key] = rows
    return {"results": results, "engine": engine, "bench": bench,
            "frame": frame, "daily_returns": daily_returns}


def m6_daily_returns() -> dict[str, np.ndarray]:
    """Realized daily net returns of the M6 strategies, re-run for the DSR/PBO set.

    The M6 report stored only summary metrics, so the M6 trials are re-executed
    here from the frozen M4 OOF predictions with the same engine, and their daily
    net series are pooled with the M6.5 ones. Nothing is retrained.
    """
    out: dict[str, np.ndarray] = {}
    for score in E.CANDIDATES:
        for h in (5, 10, 20):
            try:
                frame = B.load_engine_inputs(h, score)
            except Exception:
                continue
            eng = B.engine_inputs(frame)
            b15 = B.baskets(eng["frame"], 15, "long")
            daily = B.tranche_engine(eng, b15, h, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
            daily = B.warmup(daily, h)
            out[f"m6::h{h}::{score}::tranche_top15"] = daily.set_index("date")["net"]
    return out


def main() -> None:
    import yaml

    run_out = run()
    engine, bench, frame = run_out["engine"], run_out["bench"], run_out["frame"]
    results = run_out["results"]

    # --- blocks 2-4: the isotonic-recalibrated meta, merged into the eval frames
    iso = isotonic_meta(5)
    p_meta = iso.pop("calibrated_frame")

    eval_blocks: dict[str, Any] = {}
    for score, (h, _) in ALL_SIGNALS.items():
        fr = eval_frame(score, h)
        fr = fr.merge(p_meta, on=["date", "symbol"], how="left")
        fr["p_meta_trade"] = fr["p_meta_trade"].fillna(0.5)
        fr = fr.assign(**{score: fr[score].to_numpy(dtype=float)})
        blk = E.signal_block(fr, h, score)
        blk["classification"] = E.policies_block(fr, h, score)
        blk["factor_tilt"] = E.tilt_and_neutral(fr, score)
        eval_blocks[f"h{h}::{score}"] = blk

    # --- block 6: honest G5 over the pooled daily net returns
    pooled = dict(run_out["daily_returns"])
    m6_series = m6_daily_returns()
    pooled.update(m6_series)
    over = honest_overfitting(pooled)

    # --- block 7: gates
    gates = []
    for score, (h, _) in ALL_SIGNALS.items():
        key = f"h{h}::{score}"
        rows = results[key]
        stress = next(r for r in rows if r["label"] == "netted_tranche_K15_1.5x")
        g = gates_for(eval_blocks[key], stress, over)
        gates.append({"score": score, "horizon": h,
                      "all_pass": all(x["pass"] for x in g), "gates": g})

    # --- block 5: turnover and cost-drag comparison
    compare = []
    for key, rows in results.items():
        for r in rows:
            compare.append({"config": key, "label": r["label"],
                            "annualised_one_way_turnover_pct": r["annualised_one_way_turnover_pct"],
                            "cost_drag_bps_per_year": r["cost_drag_bps_per_year"],
                            "cost_bps_per_100pct_turnover": r["cost_bps_per_100pct_turnover"],
                            "net_cagr": r["net_cagr"], "sharpe_net": r["sharpe_net"],
                            "avg_unique_names": r["avg_unique_names"]})

    try:
        feat_report = json.loads(
            (ROOT / "results" / "v2_m65_features_report.json").read_text(encoding="utf-8"))
        feat_ic = feat_report["univariate_rank_ic"]
        feat_drop = feat_report["collinearity"]["new_features_redundant_with_existing"]
        feat_trunc = feat_report["truncation_proof"]
    except Exception:
        feat_ic, feat_drop, feat_trunc = {}, [], {}

    report = {
        "schema": "m65-eval-v1",
        "built_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "oof_span": ["2022-01-06", "2025-11-28"],
        "holdout_touches_lines": sum(
            1 for _ in (ROOT / "results" / "holdout_touches.jsonl").open(
                "r", encoding="utf-8")),
        "signals": list(ALL_SIGNALS),
        "new_features": list(feat_ic.get("h5", [{"feature": x} for x in
                                                ["beta_60d"]])) if feat_ic else [],
        "cost_model": {
            "round_trip_delivery_bps": B.COST_RT_BPS,
            "one_way_delivery_bps": B.COST_RT_BPS / 2,
            "slippage_bps": "5 + 10*sqrt(notional/adv_20d), capped at 25",
            "reference_portfolio_inr": B.REF_PORTFOLIO_INR,
            "stress_portfolio_inr": B.STRESS_PORTFOLIO_INR,
            "max_stock_weight": B.MAX_STOCK_W, "max_sector_weight": B.MAX_SECTOR_W,
            "one_way_turnover_definition": "0.5 * sum(|w_target - w_prev_drifted|)",
        },
        "block1_new_features": feat_ic,
        "block1_dropped_redundant": feat_drop,
        "block1_truncation_proof": feat_trunc,
        "block2_eval": eval_blocks,
        "block3_quintiles": {k: v["quintiles"] for k, v in eval_blocks.items()},
        "block4_classification": {k: v["classification"]
                                   for k, v in eval_blocks.items()},
        "block4_isotonic_meta": iso,
        "block5_turnover_cost": compare,
        "block6_overfitting": over,
        "block6_m6_trials_added": len(m6_series),
        "block7_gates": gates,
        "backtest": results,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    MD.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({
        "signals": len(report["signals"]),
        "backtest_rows": sum(len(v) for v in results.values()),
        "pbo_trials": over.get("n_trials"), "m6_trials_added": len(m6_series),
        "isotonic_ece": iso["calibrated_ece"], "raw_ece": iso["raw_ece"],
        "holdout_touches_lines": report["holdout_touches_lines"],
        "gates": {f"h{g['horizon']}::{g['score']}": [x["name"] + "=" + ("PASS" if x["pass"]
                                                                       else "FAIL")
                                                     for x in g["gates"]] for g in gates},
    }, indent=2))


def _markdown(report: dict[str, Any]) -> str:
    ev = report["block2_eval"]
    lines = ["# Alpha Engine v2 - M6.5 audit fixes, orthogonal features and gates",
             "", f"OOF span {report['oof_span'][0]} .. {report['oof_span'][1]}; "
                 f"holdout_touches {report['holdout_touches_lines']} lines", "",
             "## 1. New feature univariate Rank IC (pre-holdout eligible)", "",
             "| feature | h5 IC | h20 IC |", "|---|---|---|"]
    rows5 = {r["feature"]: r for r in report["block1_new_features"].get("h5", [])}
    rows20 = {r["feature"]: r for r in report["block1_new_features"].get("h20", [])}
    for f in sorted(set(rows5) | set(rows20)):
        lines.append("| %s | %+.5f | %+.5f |" % (
            f, rows5.get(f, {}).get("ic_mean", float("nan")),
            rows20.get(f, {}).get("ic_mean", float("nan"))))
    lines += ["", "## 2. Rank IC, NW t, non-overlapping and factor-neutralised IC", "",
              "| signal | h | IC | NW t | non-overlap IC | neutral IC (NW t) |", "|---|---|---|---|---|---|"]
    for key, blk in ev.items():
        rc = blk["rank_ic"]
        ft = blk["factor_tilt"]["neutralised"]
        lines.append("| %s | %s | %+.5f | %.2f | %+.5f | %+.5f (%.2f) |" % (
            key.split("::")[1], key.split("::")[0][1:], rc["mean"],
            rc["newey_west_t"], rc["non_overlapping"]["mean"], ft["ic_mean"],
            ft["newey_west_t"]))
    lines += ["", "## 5. Netted tranches vs weekly hysteresis: turnover and cost drag", "",
              "| config | label | turnover %/yr | cost bps/yr | bps per 100% turnover | net CAGR |", "|---|---|---|---|---|---|"]
    for row in report["block5_turnover_cost"]:
        if row["label"] not in ("netted_tranche_K15_1.0x",
                                "weekly_hysteresis_K15_1.0x",
                                "long_short_decile_1.0x"):
            continue
        lines.append("| %s | %s | %.0f | %.0f | %.2f | %+.2f%% |" % (
            row["config"], row["label"], row["annualised_one_way_turnover_pct"],
            row["cost_drag_bps_per_year"], row["cost_bps_per_100pct_turnover"],
            row["net_cagr"] * 100))
    lines += ["", "## 6. Honest G5", "",
              f"Trials {report['block6_overfitting'].get('n_trials')} "
              f"(M6 trials added: {report['block6_m6_trials_added']}), "
              f"PBO {report['block6_overfitting']['pbo'].get('pbo')}, "
              f"DSR p {report['block6_overfitting']['deflated_sharpe_ratio'].get('p_value')}",
              "", "## 7. Gates", ""]
    for g in report["block7_gates"]:
        for gate in g["gates"]:
            lines.append("- **%s** %s (h%s %s): %s" % (
                "PASS" if gate["pass"] else "FAIL", gate["name"], g["horizon"],
                g["score"], gate["rule"]))
    return "\n".join(lines)


if __name__ == "__main__":
    main()
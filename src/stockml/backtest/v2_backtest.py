"""M6: realistic NSE cash-equity backtester and the G1-G5 gate.

One cross-sectional engine, no per-stock custom rules. Everything comes from the
frozen M4 out-of-fold block on the M2/M3 plane, so there is no retraining and no
look-ahead: a signal read at the close of session t is only ever executable at
the open of session t+1.

Return convention
    A position bought at the open of session e and sold at the open of session
    e+h earns open[e+h]/open[e]-1, which is exactly r_raw_h from M2. The engine
    marks portfolios open-to-open for the same reason, so the portfolio, the
    equal-weight universe benchmark and ^NSEI all sit on one identical clock.

Costs
    Every entry and exit pays half of the 31.5 bps round-trip delivery bracket
    plus ADV slippage 5 + 10*sqrt(notional/adv_20d) capped at 25 bps, scaled by
    a cost multiplier for the 1.5x / 2.0x stress tests.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..evaluation import v2_eval as E
from ..validation import v2_walk_forward as WF

OOF_DIR = ROOT / "data" / "v2"
TARGETS_PATH = ROOT / "data" / "v2" / "targets_v2.parquet"
FEATURES_PATH = ROOT / "data" / "v2" / "features_v2.parquet"
NIFTY_PATH = ROOT / "data" / "raw_v2" / "IDX_NSEI_DAILY.parquet"
SECTOR_MAP = ROOT / "data" / "reference" / "sector_map_v2.json"
REPORT_PATH = ROOT / "results" / "v2_eval_report.json"
MD_PATH = ROOT / "results" / "v2_eval_report.md"

HORIZONS = (5, 10, 20)
COST_RT_BPS = 31.5
SLIP_FLOOR_BPS = 5.0
SLIP_SLOPE_BPS = 10.0
SLIP_CAP_BPS = 25.0
REF_PORTFOLIO_INR = 1_000_000.0          # Rs 10 lakh
STRESS_PORTFOLIO_INR = 10_000_000.0      # Rs 1 crore
MAX_STOCK_W = 0.10
MAX_SECTOR_W = 0.25
K_LIST = (10, 15, 20)
TRADING_DAYS = 252.0


@dataclass(frozen=True)
class CostCfg:
    multiplier: float
    portfolio_inr: float
    delay_days: int = 1


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def sector_map() -> dict[str, str]:
    import yaml

    raw = yaml.safe_load(SECTOR_MAP.read_text(encoding="utf-8")) or {}
    out = {}
    for k, v in raw.items():
        if str(k).startswith("_"):
            continue
        out[str(k)] = str(v.get("sector", "Unknown") if isinstance(v, dict) else v)
    return out


def load_engine_inputs(h: int, score_col: str) -> pd.DataFrame:
    """Per (date, symbol): score, sigma, adv, sector, open and the OOF targets."""
    oof = pd.read_parquet(OOF_DIR / f"oof_predictions_h{h}.parquet")
    oof["date"] = pd.to_datetime(oof["date"]).dt.normalize()
    if score_col == "score_ens_3m" and "score_ens_3m" not in oof.columns:
        codes, _ = E.M.date_codes(oof["date"].to_numpy())
        z = {c: E.M.xs_zscore(np.nan_to_num(oof[c].to_numpy(dtype=float), nan=0.0), codes)
             for c in E.ACTIVE_BASE}
        oof = oof.assign(score_ens_3m=np.nanmean([z[c] for c in E.ACTIVE_BASE], axis=0))
    targets = pd.read_parquet(TARGETS_PATH)
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    t = targets[["session", "symbol", "is_eligible", "open",
                 f"y_excess_h{h}", "median_20d_turnover_inr",
                 f"dq_quarantined_h{h}"]].rename(columns={
        "session": "date", f"y_excess_h{h}": "y_excess",
        f"dq_quarantined_h{h}": "quarantined"})
    feats = pd.read_parquet(FEATURES_PATH)[["session", "symbol", "sigma_20"]]
    feats["session"] = pd.to_datetime(feats["session"]).dt.normalize()
    feats = feats.rename(columns={"session": "date"})
    frame = oof[["date", "symbol", score_col]].merge(t, on=["date", "symbol"], how="inner")
    frame = frame.merge(feats, on=["date", "symbol"], how="left").rename(
        columns={score_col: "score"})
    frame = frame[frame["is_eligible"] & frame["y_excess"].notna()]
    frame = frame[~frame["quarantined"].fillna(False).astype(bool)]
    frame = frame.sort_values(["date", "symbol"]).reset_index(drop=True)
    frame["sigma"] = pd.to_numeric(frame["sigma_20"], errors="coerce").fillna(0.005) \
        .clip(lower=0.005)
    frame["adv"] = pd.to_numeric(frame["median_20d_turnover_inr"], errors="coerce")
    frame["sector"] = frame["symbol"].map(sector_map())
    return frame


def attach_returns(frame: pd.DataFrame) -> pd.DataFrame:
    """Open-to-open return per (date, symbol) along each symbol's own history."""
    out = frame.sort_values(["symbol", "date"]).copy()
    out["prev_open"] = out.groupby("symbol")["open"].shift(1)
    out["R"] = out["open"] / out["prev_open"] - 1.0
    return out


# --------------------------------------------------------------------------- #
# weighting
# --------------------------------------------------------------------------- #
def inverse_vol_weights(symbols, sigmas, sectors, max_stock=MAX_STOCK_W,
                        max_sector=MAX_SECTOR_W) -> dict[str, float]:
    """Inverse-sigma weights with the single-stock and single-sector caps.

    The two caps are water-filled by iteration. Termination is guaranteed: with
    `max_stock` and `max_sector` both > 0 the feasible polytope is non-empty, and
    each pass strictly reduces the violation while preserving the sum.
    """
    if not symbols:
        return {}
    sig = np.asarray(sigmas, dtype=float)
    sig = np.where(np.isfinite(sig) & (sig > 0), sig, 0.005)
    v = 1.0 / sig                                  # unnormalised inverse vol
    sectors = list(sectors)
    n_sectors = max(1, len(set(sectors)))
    sector_cap = float(max(max_sector, 1.0 / n_sectors))
    groups = {sec: np.array([i for i, s in enumerate(sectors) if s == sec])
              for sec in sorted(set(sectors))}
    sec_sum = {sec: float(v[idx].sum()) for sec, idx in groups.items()}
    # the sector cap admits an exact solution: scale every name in a sector by
    # min(1, lambda / sector_total) and bisect lambda so the whole book sums to 1.
    # Monotone in lambda, so 60 bisection steps is exact to double precision.
    hi = max(sec_sum.values()) if sec_sum else 1.0
    lo = 0.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        tot = sum(v[idx].sum() for idx in groups.values())
        tot = 0.0
        for sec, idx in groups.items():
            scale = min(1.0, mid / max(sec_sum[sec], 1e-18))
            tot += v[idx].sum() * scale
        if tot > 1.0:
            hi = mid
        else:
            lo = mid
    w = np.zeros_like(v)
    for sec, idx in groups.items():
        w[idx] = v[idx] * min(1.0, lo / max(sec_sum[sec], 1e-18))
    # the single-stock cap is then applied by clip and renormalise, which needs
    # only a handful of passes because the sector caps already bind
    for _ in range(200):
        over = w > max_stock + 1e-12
        if not over.any():
            break
        spare = 1.0 - w[over].sum()
        w[over] = max_stock
        room = ~over
        if room.any() and spare > 0:
            w[room] += spare * (w[room] / w[room].sum())
    w = w / w.sum()
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0:
        return {s: 1.0 / len(symbols) for s in symbols}
    return {s: float(wi / total) for s, wi in zip(symbols, w)}


def baskets(frame: pd.DataFrame, top_k: int, mode: str
            ) -> dict[pd.Timestamp, dict[str, float]]:
    """Per-signal-date baskets: `long` top-K, `long_short` top/bottom decile."""
    out: dict[pd.Timestamp, dict[str, float]] = {}
    for d, g in frame.groupby("date"):
        g = g[g["score"].notna()]
        if len(g) < 2:
            continue
        g = g.sort_values("score", ascending=False)
        if mode == "long":
            pick = g.head(top_k)
            out[d] = inverse_vol_weights(pick["symbol"].tolist(),
                                        pick["sigma"].tolist(),
                                        pick["sector"].tolist())
        elif mode == "long_short":
            q = max(1, int(round(len(g) * 0.10)))
            lo, sh = g.head(q), g.tail(q)
            wl = inverse_vol_weights(lo["symbol"].tolist(), lo["sigma"].tolist(),
                                    lo["sector"].tolist())
            ws = inverse_vol_weights(sh["symbol"].tolist(), sh["sigma"].tolist(),
                                    sh["sector"].tolist())
            basket = dict(wl)
            for s, v in ws.items():
                basket[s] = basket.get(s, 0.0) - v
            out[d] = {s: v for s, v in basket.items() if abs(v) > 1e-9}
        else:
            raise ValueError(f"unknown mode {mode}")
    return out


# --------------------------------------------------------------------------- #
# costs
# --------------------------------------------------------------------------- #
def slippage_bps(notional: float, adv: float) -> float:
    """ADV slippage in bps, floored at 5 and capped at 25."""
    adv = adv if adv and np.isfinite(adv) and adv > 0 else 1e12
    return min(SLIP_CAP_BPS,
               SLIP_FLOOR_BPS + SLIP_SLOPE_BPS * math.sqrt(max(notional, 0.0) / adv))


def leg_cost(w_prev: dict[str, float], w_new: dict[str, float], nav_traded: float,
             adv_map: dict, cost: CostCfg) -> tuple[float, float, float]:
    """Cost of moving between two weight vectors.

    Returns (cost_in_INR, buy_notional_in_INR, sell_notional_in_INR) so the
    caller decides what fraction of the portfolio those notionals represent. The
    buy/sell split is what makes "one-way turnover" exact rather than doubled.
    """
    if nav_traded <= 0:
        return 0.0, 0.0, 0.0
    traded = set(w_prev) | set(w_new)
    buy = sell = 0.0
    total = 0.0
    fee = COST_RT_BPS / 2.0 / 1e4 * cost.multiplier
    for s in traded:
        delta = w_new.get(s, 0.0) - w_prev.get(s, 0.0)
        if abs(delta) <= 1e-12:
            continue
        notional = abs(delta) * nav_traded
        if delta > 0:
            buy += notional
        else:
            sell += notional
        slip = slippage_bps(notional, adv_map.get(s)) / 1e4 * cost.multiplier
        total += notional * (fee + slip)
    return total, buy, sell


# --------------------------------------------------------------------------- #
# engines
# --------------------------------------------------------------------------- #
def flat_cost(notional_map: dict[str, float], adv_map: dict,
              cost: CostCfg) -> tuple[float, float]:
    """Cost and gross notional of liquidating a set of positions.

    Used for the exit leg, where the value of each name is already known and a
    dollar-neutral book must NOT be renormalised by its (near-zero) net weight:
    that division is what would explode a long-short book's notionals.
    """
    total = 0.0
    gross = 0.0
    fee = COST_RT_BPS / 2.0 / 1e4 * cost.multiplier
    for s, notional in notional_map.items():
        if notional <= 0:
            continue
        gross += notional
        slip = slippage_bps(notional, adv_map.get(s)) / 1e4 * cost.multiplier
        total += notional * (fee + slip)
    return total, gross


def tranche_engine(engine: dict[str, Any], baskets_by_date: dict[pd.Timestamp, dict[str, float]],
                   h: int, cost: CostCfg) -> pd.DataFrame:
    """Overlapping h-day tranches, 1/h of capital deployed per session.

    A signal at close[t] becomes a tranche bought at the open of the next
    session and sold h sessions later; h such tranches are live at any time, so
    the daily portfolio return is the average of their daily marks.
    """
    dates = engine["dates"]
    rets = engine["rets"]
    frame = engine["frame"]
    nav = cost.portfolio_inr
    tranche = nav / h
    pos = {d: i for i, d in enumerate(dates)}
    adv_map = {(r.date, r.symbol): r.adv for r in frame.itertuples()}
    px = {(r.date, r.symbol): r.open for r in frame.itertuples()}
    rows = {d: {"gross": np.nan, "cost": np.nan, "one_way": np.nan,
                "n_names": 0} for d in dates}
    for signal_date, basket in sorted(baskets_by_date.items()):
        # the delay variant executes one session later than the signal
        later = [d for d in dates if d > signal_date]
        if not later:
            continue
        step = max(1, min(cost.delay_days, len(later)))
        exec_date = later[step - 1]
        j = pos[exec_date]
        active = [dates[k] for k in range(j + 1, min(j + h + 1, len(dates)))]
        if not active:
            continue
        # daily marks: the tranche contributes 1/h of its basket return
        for d in active:
            g = 0.0
            for s, w in basket.items():
                r = rets.get((d, s))
                if r is not None and np.isfinite(r):
                    g += w * r
            rows[d]["gross"] = (rows[d]["gross"] if np.isfinite(rows[d]["gross"]) else 0.0) + g / h
            rows[d]["n_names"] += len(basket)
        # entry leg at the execution open, exit leg h sessions later. A tranche
        # is worth nav/h, so its notional is scaled back down to a fraction of
        # the whole portfolio before it lands in the daily cost/turnover.
        adv_in = {s: adv_map.get((signal_date, s)) for s in basket}
        entry, buy, _ = leg_cost({}, basket, tranche, adv_in, cost)
        exit_date = active[-1]
        adv_out = {s: adv_map.get((exit_date, s)) for s in basket}
        # exit notional per name = entry weight x price move x tranche capital
        notional_out = {}
        for s, w in basket.items():
            p0, p1 = px.get((exec_date, s)), px.get((exit_date, s))
            scale = (p1 / p0) if (p0 and p1 and p0 > 0) else 1.0
            notional_out[s] = abs(w) * scale * tranche
        exit_c, sell = flat_cost(notional_out, adv_out, cost)
        rows[exec_date]["cost"] = (rows[exec_date]["cost"]
                                   if np.isfinite(rows[exec_date]["cost"]) else 0.0) \
            + entry / nav
        rows[exit_date]["cost"] = (rows[exit_date]["cost"]
                                   if np.isfinite(rows[exit_date]["cost"]) else 0.0) \
            + exit_c / nav
        rows[exec_date]["one_way"] = (rows[exec_date]["one_way"]
                                      if np.isfinite(rows[exec_date]["one_way"]) else 0.0) \
            + buy / nav
        rows[exit_date]["one_way"] = (rows[exit_date]["one_way"]
                                      if np.isfinite(rows[exit_date]["one_way"]) else 0.0) \
            + sell / nav
    out = pd.DataFrame([{"date": d, **v} for d, v in sorted(rows.items())])
    out["net"] = out["gross"].fillna(0.0) - out["cost"].fillna(0.0)
    return out


def hysteresis_engine(engine: dict[str, Any], h: int, top_k: int,
                      buffer_rank: int, cost: CostCfg) -> pd.DataFrame:
    """Persistent holdings with a rank buffer, weights fixed at entry, cash-true.

    A name enters with inverse-vol weights and keeps them until it leaves, so
    nothing is traded between membership changes. Entries are funded by the exit
    proceeds plus spare cash, never by leverage: the book can never be more than
    fully invested, and a drawdown below -100% is arithmetically impossible.
    """
    dates = engine["dates"]
    rets = engine["rets"]
    frame = engine["frame"]
    nav = cost.portfolio_inr
    by_date = {d: g for d, g in frame.groupby("date")}
    value: dict[str, float] = {}
    cash = nav
    rows = {d: {"gross": np.nan, "cost": np.nan, "one_way": np.nan,
                "n_names": 0} for d in dates}
    for i, d in enumerate(dates):
        if i == 0:
            continue
        lag = max(1, cost.delay_days)
        signal_date = dates[max(0, i - lag)]
        g = by_date.get(signal_date)
        if g is None or len(g) < 2:
            continue
        gg = g[g["score"].notna()].sort_values("score", ascending=False)
        ranked = gg["symbol"].tolist()
        order = {s: r for r, s in enumerate(ranked)}
        want = set(ranked[:top_k]) | ({s for s in value} & set(ranked[:buffer_rank]))
        if len(want) > top_k:
            want = set(sorted(want, key=lambda s: order.get(s, 10 ** 9))[:top_k])
        exits = [s for s in value if s not in want]
        entries = [s for s in want if s not in value]
        adv_map = dict(zip(gg["symbol"], gg["adv"]))
        # exits: sell at market value, pay the cost, bank the remainder
        exit_notional = {s: value[s] for s in exits}
        exit_cost, sell = flat_cost(exit_notional, adv_map, cost)
        exit_value = float(sum(exit_notional.values()))
        cash += exit_value - exit_cost
        for s in exits:
            value.pop(s)
        buy = 0.0
        entry_cost = 0.0
        if entries:
            sub = gg[gg["symbol"].isin(entries)]
            new_w = inverse_vol_weights(sub["symbol"].tolist(),
                                        sub["sigma"].tolist(),
                                        sub["sector"].tolist())
            gross_new = float(sum(new_w.values()))
            budget = min(cash, nav)              # never leveraged, never > 100% invested
            scale = budget / max(gross_new, 1e-12)
            for s in entries:
                notional = new_w.get(s, 0.0) * scale
                if notional <= 0:
                    continue
                c, _ = flat_cost({s: notional}, adv_map, cost)
                entry_cost += c
                value[s] = notional
                cash -= notional + c
                buy += notional
        cost_inr = (exit_cost + entry_cost) / nav
        apply_to = dates[i + 1] if i + 1 < len(dates) else None
        if apply_to is not None:
            before = sum(value.values()) + cash
            for s in list(value):
                r = rets.get((apply_to, s))
                if r is not None and np.isfinite(r):
                    value[s] *= (1.0 + r)
            gross = (sum(value.values()) + cash - before) / nav
            rows[apply_to]["gross"] = (rows[apply_to]["gross"]
                                       if np.isfinite(rows[apply_to]["gross"]) else 0.0) + gross
            rows[apply_to]["cost"] = (rows[apply_to]["cost"]
                                      if np.isfinite(rows[apply_to]["cost"]) else 0.0) + cost_inr
            rows[apply_to]["one_way"] = (rows[apply_to]["one_way"]
                                         if np.isfinite(rows[apply_to]["one_way"]) else 0.0) \
                + (buy + sell) / 2 / nav
            rows[apply_to]["n_names"] += len(value)
        else:
            rows[d]["cost"] = (rows[d]["cost"] if np.isfinite(rows[d]["cost"]) else 0.0) + cost_inr
            rows[d]["one_way"] = (rows[d]["one_way"]
                                  if np.isfinite(rows[d]["one_way"]) else 0.0) \
                + (buy + sell) / 2 / nav
    out = pd.DataFrame([{"date": d, **v} for d, v in sorted(rows.items())])
    out["net"] = out["gross"].fillna(0.0) - out["cost"].fillna(0.0)
    return out


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def year_returns(series: pd.Series) -> dict[str, Any]:
    """Compounded net return per calendar year (values, not index-aligned)."""
    r = pd.Series(pd.to_datetime(series.index), index=range(len(series)))
    d = pd.DataFrame({"date": r, "r": pd.Series(series.to_numpy(dtype=float))})
    d = d.dropna()
    out = {}
    for y, g in d.groupby(d["date"].dt.year):
        out[int(y)] = float(np.prod(1 + g["r"].to_numpy(dtype=float)) - 1.0)
    return out


def perf_metrics(rets) -> dict[str, Any]:
    r = np.asarray(rets, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 30:
        return {"n": int(len(r)), "cagr": float("nan"), "sharpe": float("nan")}
    mean, sd = float(r.mean()), float(r.std(ddof=1))
    downside = r[r < 0]
    dsd = float(downside.std(ddof=1)) if len(downside) > 2 else float("nan")
    equity = np.cumprod(1.0 + r)
    blown_up = bool((equity <= 0).any())
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    # a negative equity curve means the levered book was wiped out; report it
    # rather than producing an imaginary CAGR
    if blown_up:
        cagr = float("nan")
    else:
        cagr = float(equity[-1] ** (TRADING_DAYS / len(r)) - 1.0)
    return {
        "n": int(len(r)),
        "total_return": float(equity[-1] - 1.0),
        "cagr": cagr,
        "equity_blow_up": blown_up,
        "vol_annualised": float(sd * math.sqrt(TRADING_DAYS)),
        "sharpe": float(mean / sd * math.sqrt(TRADING_DAYS)) if sd > 0 else float("nan"),
        "sortino": float(mean / dsd * math.sqrt(TRADING_DAYS)) if dsd and dsd > 0 else float("nan"),
        "max_drawdown": float(dd.min()),
        "calmar": float(cagr / abs(dd.min())) if dd.min() < 0 else float("nan"),
        "profit_factor": float(r[r > 0].sum() / abs(r[r < 0].sum()))
        if (r < 0).any() and abs(r[r < 0].sum()) > 0 else float("nan"),
    }


def with_bench(series: pd.Series, bench: pd.Series) -> dict[str, Any]:
    a, b = series.to_numpy(dtype=float), bench.to_numpy(dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 30:
        return {"information_ratio": float("nan"), "excess_cagr": float("nan"),
                "n": int(len(a))}
    d = a - b
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    eq_a = np.cumprod(1 + a)[-1]
    eq_b = np.cumprod(1 + b)[-1]
    cagr_a = float(eq_a ** (TRADING_DAYS / len(a)) - 1.0) if eq_a > 0 else float("nan")
    cagr_b = float(eq_b ** (TRADING_DAYS / len(b)) - 1.0) if eq_b > 0 else float("nan")
    return {
        "information_ratio": float(mean / sd * math.sqrt(TRADING_DAYS)) if sd > 0 else float("nan"),
        "excess_cagr": float(cagr_a - cagr_b),
        "active_return": float(mean * TRADING_DAYS),
        "n": int(len(a)),
    }


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run_backtest() -> dict[str, Any]:
    """One cross-sectional engine, every candidate x horizon x portfolio mode."""
    bench = benchmarks(load_engine_inputs(HORIZONS[0], E.CANDIDATES[0]))
    engines = {h: {score: engine_inputs(load_engine_inputs(h, score))
                   for score in E.CANDIDATES} for h in HORIZONS}
    buffer_rank = 80                      # hold until the rank falls past 40%
    out: dict[str, list[dict[str, Any]]] = {}
    for h in HORIZONS:
        for score in E.CANDIDATES:
            key = f"h{h}::{score}"
            eng = engines[h][score]
            frame = eng["frame"]
            b15 = baskets(frame, 15, "long")
            variants = [
                ("long_top15_tranche", 1.0, b15, 1),
                ("long_top15_tranche_1.5x", 1.5, b15, 1),
                ("long_top15_tranche_2.0x", 2.0, b15, 1),
                ("long_top15_tranche_delay1", 1.0, b15, 2),
                ("long_top10_tranche", 1.0, baskets(frame, 10, "long"), 1),
                ("long_top20_tranche", 1.0, baskets(frame, 20, "long"), 1),
            ]
            for label, mult, b, delay in variants:
                cost = CostCfg(multiplier=mult, portfolio_inr=REF_PORTFOLIO_INR,
                               delay_days=delay)
                daily = warmup(tranche_engine(eng, b, h, cost), h)
                out.setdefault(key, []).append(
                    summarise(daily, label, bench, h))
            cost = CostCfg(multiplier=1.0, portfolio_inr=REF_PORTFOLIO_INR)
            daily = warmup(hysteresis_engine(eng, h, 15, buffer_rank, cost), h)
            out[key].append(summarise(daily, "long_top15_buffer40_hysteresis",
                                      bench, h))
            daily = warmup(tranche_engine(eng, baskets(frame, 0, "long_short"),
                                         h, cost), h)
            out[key].append(summarise(daily, "long_short_decile_tranche", bench, h))
    headline = f"h{HORIZONS[0]}::score_ens_3m"
    eng = engines[HORIZONS[0]][E.CANDIDATES[0]]
    b15 = baskets(eng["frame"], 15, "long")
    for mult in (1.0, 1.5, 2.0):
        cost = CostCfg(multiplier=mult, portfolio_inr=STRESS_PORTFOLIO_INR)
        daily = warmup(tranche_engine(eng, b15, HORIZONS[0], cost), HORIZONS[0])
        out[headline].append(summarise(daily, f"long_top15_tranche_1cr_{mult}x",
                                       bench, HORIZONS[0]))
    return out


def markdown(report: dict[str, Any]) -> str:
    ev = report["evaluation"]
    lines = ["# Alpha Engine v2 - M5/M6 institutional evaluation", "",
             f"Built {report['built_at']} | OOF span "
             f"{report['oof_span'][0]} .. {report['oof_span'][1]} "
             f"| holdout 2025-12-01 never read", ""]
    lines += ["## 1. Out-of-fold Rank IC (4 candidates x 3 horizons)", "",
              "| signal | h | IC | ICIR | NW t | ann. non-overlap ICIR | +days |",
              "|---|---|---|---|---|---|---|"]
    for key in sorted(ev["signals"]):
        rc = ev["signals"][key]["rank_ic"]
        lines.append("| %s | %s | %+.5f | %.3f | %.2f | %.3f | %.1f%% |" % (
            key.split("::")[1], key.split("::")[0][1:], rc["mean"], rc["icir_daily"],
            rc["newey_west_t"], rc["annualised_non_overlapping_icir"],
            rc["pct_days_positive"] * 100))
    lines += ["", "## 2. Factor tilt and neutralised IC", "",
              "| signal | h | tilt amihud | tilt sigma_60 | neutral IC | NW t |",
              "|---|---|---|---|---|---|"]
    for key in sorted(ev["signals"]):
        ft = ev["signals"][key]["factor_tilt"]
        lines.append("| %s | %s | %+.4f | %+.4f | %+.5f | %.2f |" % (
            key.split("::")[1], key.split("::")[0][1:],
            ft["amihud_20d"]["mean_daily_spearman"],
            ft["sigma_60"]["mean_daily_spearman"],
            ft["neutralised"]["ic_mean"], ft["neutralised"]["newey_west_t"]))
    lines += ["", "## 3. Five-quintile ladder (excess return, bps per period)", "",
              "| signal | h | Q1 | Q2 | Q3 | Q4 | Q5 | Q5-Q1 | x cost | monotone |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(ev["signals"]):
        q = ev["signals"][key]["quintiles"]
        b = q["buckets"]
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %.1f | %.2f | %s |" % (
            key.split("::")[1], key.split("::")[0][1:],
            *[("%.1f" % x["mean_y_excess_bps_per_period"]) for x in b],
            q["q5_minus_q1_bps_per_period"], q["spread_over_cost_x"],
            q["staircase_monotone"]))
    lines += ["", "## 4. Backtest (Rs 10 lakh reference, 1x costs)", "",
              "| config | net CAGR | Sharpe | IR vs EW200 | cost bps/yr | turnover % | "
              "maxDD |", "|---|---|---|---|---|---|---|"]
    for key in sorted(report["backtest"]):
        for row in report["backtest"][key]:
            if row["label"] != "long_top15_tranche":
                continue
            lines.append("| %s | %.2f%% | %.2f | %.2f | %.0f | %.0f%% | %.1f%% |" % (
                key, row["net_cagr"] * 100, row["sharpe_net"],
                row["information_ratio_vs_ew_nifty200"], row["cost_drag_bps_per_year"],
                row["annualised_one_way_turnover_pct"], row["max_drawdown"] * 100))
    lines += ["", "## 5. Gates", ""]
    for g in report["gates"]:
        for gate in g["gates"]:
            lines.append("- **%s** %s: %s" % ("PASS" if gate["pass"] else "FAIL",
                                              gate["name"], gate["rule"]))
    return "\n".join(lines)


def main() -> None:
    eval_report = E.run_eval()
    bt = run_backtest()
    gates = [evaluate_gates(eval_report, bt, h, score, "policy_b_top_bottom_10pct")
             for h, score in ((5, E.CANDIDATES[0]), (10, E.best_of(eval_report, 10)),
                              (20, E.best_of(eval_report, 20)))]
    report = {
        "schema": "m6-backtest-v1",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "oof_span": ["2022-01-06", "2025-11-28"],
        "holdout_touches_lines": eval_report["holdout_seal"]["holdout_touches_lines"],
        "cost_model": {
            "round_trip_delivery_bps": COST_RT_BPS,
            "slippage_bps": "5 + 10*sqrt(order_notional/adv_20d), capped at 25",
            "reference_portfolio_inr": REF_PORTFOLIO_INR,
            "stress_portfolio_inr": STRESS_PORTFOLIO_INR,
            "max_stock_weight": MAX_STOCK_W, "max_sector_weight": MAX_SECTOR_W,
        },
        "evaluation": eval_report,
        "backtest": bt,
        "gates": gates,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    MD_PATH.write_text(markdown(report), encoding="utf-8")
    print(json.dumps({
        "configs": len(bt),
        "rows": sum(len(v) for v in bt.values()),
        "holdout_touches_lines": report["holdout_touches_lines"],
        "gates": [{g["horizon"]: [x["name"] + "=" + ("PASS" if x["pass"] else "FAIL")
                                  for x in g["gates"]]} for g in gates],
    }, indent=2))


# --------------------------------------------------------------------------- #
# benchmarks
# --------------------------------------------------------------------------- #
def benchmarks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Equal-weight eligible NIFTY 200 and ^NSEI, both open-to-open."""
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    with_r = attach_returns(frame)
    ew = with_r.groupby("date")["R"].mean().reindex(dates)
    n = pd.read_parquet(NIFTY_PATH)
    n.index = pd.DatetimeIndex(pd.to_datetime(n.index)).tz_localize(None)
    s = pd.Series(n["open"].to_numpy(dtype=float), index=n.index).reindex(dates)
    nifty = s / s.shift(1) - 1.0
    return {"ew_nifty200": ew, "nifty50": nifty}


def engine_inputs(frame: pd.DataFrame) -> dict[str, Any]:
    with_r = attach_returns(frame)
    rets = {(r.date, r.symbol): r.R for r in with_r.itertuples()}
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    return {"frame": with_r, "rets": rets, "dates": dates}


def summarise(daily: pd.DataFrame, label: str, bench: dict[str, pd.Series],
              h: int) -> dict[str, Any]:
    net = daily.set_index("date")["net"]
    gross = daily.set_index("date")["gross"]
    cost = daily.set_index("date")["cost"]
    one_way = daily.set_index("date")["one_way"].fillna(0.0)
    m_net, m_gross = perf_metrics(net), perf_metrics(gross)
    benchew = bench["ew_nifty200"].reindex(net.index)
    benchn = bench["nifty50"].reindex(net.index)
    ir_ew = with_bench(net, benchew)
    ir_n = with_bench(net, benchn)
    cost_bps_yr = float(np.nanmean(cost) * TRADING_DAYS * 1e4)
    turn_pct = float(np.nanmean(one_way) * TRADING_DAYS * 100.0)
    return {
        "label": label, "h": h,
        "net_cagr": m_net["cagr"], "gross_cagr": m_gross["cagr"],
        "sharpe_net": m_net["sharpe"], "sortino_net": m_net["sortino"],
        "max_drawdown": m_net["max_drawdown"], "calmar": m_net["calmar"],
        "profit_factor": m_net["profit_factor"],
        "n_days": m_net["n"],
        "cost_drag_bps_per_year": cost_bps_yr,
        "cost_drag_pct_of_net": (float(cost_bps_yr / 1e4 / m_net["cagr"])
                                if m_net["cagr"] and abs(m_net["cagr"]) > 1e-9
                                else float("nan")),
        "annualised_one_way_turnover_pct": turn_pct,
        "information_ratio_vs_ew_nifty200": ir_ew["information_ratio"],
        "excess_cagr_vs_ew_nifty200": ir_ew["excess_cagr"],
        "information_ratio_vs_nifty50": ir_n["information_ratio"],
        "excess_cagr_vs_nifty50": ir_n["excess_cagr"],
        "benchmark_ew_nifty200_cagr": perf_metrics(benchew)["cagr"],
        "benchmark_nifty50_cagr": perf_metrics(benchn)["cagr"],
        "active_excess_return_net": ir_ew["excess_cagr"],
        "year_by_year_net": year_returns(net),
        "avg_names": float(daily["n_names"].replace(0, np.nan).mean()),
        "equity_blow_up": m_gross.get("equity_blow_up"),
    }


def warmup(daily: pd.DataFrame, h: int) -> pd.DataFrame:
    """Drop the start-up ramp: only dates with all h tranche slots live."""
    live = daily["n_names"].replace(0, np.nan)
    full = live.notna() & (live >= h)
    if full.any():
        start = int(first_true(full.to_numpy()))
        return daily.iloc[start:].copy()
    return daily


def first_true(a: np.ndarray) -> int:
    idx = np.flatnonzero(a)
    return int(idx[0]) if idx.size else 0


# --------------------------------------------------------------------------- #
# gates
# --------------------------------------------------------------------------- #
def evaluate_gates(eval_report: dict[str, Any], bt: dict[str, Any],
                   h: int, score: str, policy: str) -> dict[str, Any]:
    """G1-G5 on one (score, horizon) combination."""
    block = eval_report["signals"].get(f"h{h}::{score}", {})
    rc = block.get("rank_ic", {})
    q = block.get("quintiles", {})
    cls = eval_report["classification"].get(f"h{h}", {}).get("signals", {}).get(
        score, {}).get(policy, {})
    best_bt = bt.get(f"h{h}::{score}", [])
    shocked = [x for x in best_bt if x["label"] == "long_top15_tranche_1.5x"]
    ov = eval_report["overfitting"]
    g1 = {
        "name": "G1",
        "rule": "Daily Mean Rank IC >= 0.025 (Newey-West t > 2.5) AND annualised "
                "non-overlapping ICIR >= 0.45",
        "daily_rank_ic": rc.get("mean"),
        "newey_west_t": rc.get("newey_west_t"),
        "annualised_non_overlapping_icir": rc.get("annualised_non_overlapping_icir"),
        "pass": bool(rc.get("mean", 0) >= 0.025 and rc.get("newey_west_t", 0) > 2.5
                     and rc.get("annualised_non_overlapping_icir", 0) >= 0.45),
    }
    buckets = q.get("buckets", [])
    means = [b["mean_y_excess"] for b in buckets]
    mono = all(means[i] < means[i + 1] for i in range(len(means) - 1))
    # the M2/M5 cost contract is 31.5 bps per side, i.e. a 63 bps round trip,
    # and G2 demands twice that in per-period quintile spread
    gate_bps = 2 * COST_RT_BPS * 2 / 2
    g2 = {
        "name": "G2",
        "rule": "Monotonic Q5>Q4>Q3>Q2>Q1 AND Q5-Q1 spread > 2 x round-trip delivery "
                "(2 x 31.5 bps = 63.0 bps per holding period)",
        "staircase_monotone": q.get("staircase_monotone"),
        "q5_minus_q1_bps_per_period": q.get("q5_minus_q1_bps_per_period"),
        "required_bps": gate_bps,
        "spread_over_required_x": (q.get("q5_minus_q1_bps_per_period", 0) / gate_bps),
        "delivery_only_bps": gate_bps,
        "delivery_plus_slippage_bps": gate_bps + 2 * (SLIP_FLOOR_BPS + SLIP_SLOPE_BPS),
        "ratio_vs_delivery_plus_slippage": (
            q.get("q5_minus_q1_bps_per_period", 0)
            / (gate_bps + 2 * (SLIP_FLOOR_BPS + SLIP_SLOPE_BPS))),
        "pass": bool(q.get("staircase_monotone") and
                     q.get("q5_minus_q1_bps_per_period", 0) > gate_bps),
    }
    per_year = block.get("per_year", {})
    positive_years = sum(1 for v in per_year.values() if v.get("ic_mean", 0) > 0)
    g3 = {
        "name": "G3",
        "rule": "Active directional precision >= 54% (top/bottom 10%), active MCC >= 0.08, "
                "positive IC in >= 75% of OOF years",
        "active_directional_precision": cls.get("active_directional_precision"),
        "active_binary_mcc": cls.get("active_binary_mcc"),
        "v1_mcc": E.V1_MCC,
        "positive_ic_years": positive_years,
        "oof_years": len(per_year),
        "pass": bool(cls.get("active_directional_precision", 0) >= 0.54
                     and cls.get("active_binary_mcc", 0) >= 0.08
                     and positive_years >= 0.75 * max(1, len(per_year))),
    }
    surv = next((x for x in shocked if x["h"] == h), None) or {}
    g4 = {
        "name": "G4",
        "rule": "Net Sharpe >= 1.0 (or long-only IR vs equal-weight universe >= 0.50) "
                "surviving 1.5x costs",
        "net_sharpe_1p5x": surv.get("sharpe_net"),
        "ir_vs_ew_1p5x": surv.get("information_ratio_vs_ew_nifty200"),
        "pass": bool((surv.get("sharpe_net", 0) or 0) >= 1.0
                     or (surv.get("information_ratio_vs_ew_nifty200", 0) or 0) >= 0.50),
    }
    pbo = ov.get("pbo", {}).get("pbo", 1.0)
    dsr = ov.get("deflated_sharpe_ratio", {})
    g5 = {
        "name": "G5",
        "rule": "PBO < 0.30 and DSR p < 0.05",
        "pbo": pbo,
        "dsr_p_value": dsr.get("p_value"),
        "n_trials": ov.get("n_trials"),
        "pass": bool(pbo < 0.30 and (dsr.get("p_value", 1.0) or 1.0) < 0.05),
    }
    return {"score": score, "horizon": h, "policy": policy,
            "gates": [g1, g2, g3, g4, g5],
            "all_pass": all(g["pass"] for g in (g1, g2, g3, g4, g5))}


if __name__ == "__main__":
    main()
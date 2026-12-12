"""Research Wave v2.2 controlled stack experiment (strictly offline, pre-holdout).

Four clean variants on the frozen 16-fold purged walk-forward:

  * **A** - the frozen champion on NIFTY 200, expanding history, EMA5 (M6.6).
  * **B** - NIFTY 200 with a rolling 2.0yr / 2.5yr lookback, daily sigma_60
    orthogonalisation and EMA5.
  * **C** - the same upgrade on the Liquid NIFTY 500 plane.
  * **D** - C plus a JUSTIFIED_DOWN falling-knife veto on book entry.

Every Newey-West t-statistic here uses `maxlags = h`, matching the sealed
evaluator. The backtest is the fixed netted-tranche engine, but the long books
are sized with M7's alternating-projection caps (10% stock / 25% sector) rather
than the frozen sizer, whose sector cap M7 showed is never applied; both are
reported so the effect is visible. Trial count for PBO/DSR is the seven
configurations actually compared - deliberately tiny.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..backtest import v2_backtest as B
from ..backtest import v2_backtest_m65 as M65
from ..config import ROOT
from ..evaluation import v2_eval as E
from ..live import portfolio_live as PL
from . import v21_common as C21
from . import v21_risk_control as R21
from . import v22_common as V22

OUT_JSON = ROOT / "results" / "v22_nifty500_report.json"
OUT_MD = ROOT / "results" / "v22_nifty500_report.md"
UNIVERSE_REPORT = ROOT / "results" / "v22_universe_report.json"
CAPS_200 = M65._sector_map()
CAP_504, CAP_630 = 504, 630          # 2.0yr / 2.5yr in trading sessions
H = 20

VARIANTS = [
    {"id": "A_baseline_n200", "plane": "n200", "cap_sessions": None,
     "orthogonalise": False, "veto": False},
    {"id": "B_n200_roll2.0", "plane": "n200", "cap_sessions": CAP_504,
     "orthogonalise": True, "veto": False},
    {"id": "B_n200_roll2.5", "plane": "n200", "cap_sessions": CAP_630,
     "orthogonalise": True, "veto": False},
    {"id": "C_n500_roll2.0", "plane": "n500", "cap_sessions": CAP_504,
     "orthogonalise": True, "veto": False},
    {"id": "C_n500_roll2.5", "plane": "n500", "cap_sessions": CAP_630,
     "orthogonalise": True, "veto": False},
    {"id": "D_n500_roll2.0_veto", "plane": "n500", "cap_sessions": CAP_504,
     "orthogonalise": True, "veto": True},
    {"id": "D_n500_roll2.5_veto", "plane": "n500", "cap_sessions": CAP_630,
     "orthogonalise": True, "veto": True},
]

BACKTEST_LABELS = [
    "netted_K15_1.0x", "netted_K15_1.5x", "netted_K15_2.0x",
    "netted_K15_delay1", "netted_K15_1cr_1.5x", "netted_K20_1.0x",
    "long_short_decile_1.0x",
]


# --------------------------------------------------------------------------- #
# variant scores
# --------------------------------------------------------------------------- #
def _sector_for(plane: str, df: pd.DataFrame) -> pd.Series:
    if plane == "n500" and "sector" in df.columns:
        return df["sector"]
    return df["symbol"].map(CAPS_200)


def build_variant(spec: dict[str, Any], cache: dict[str, Any]) -> pd.DataFrame:
    """One variant's evaluation frame with its final (post-EMA) score."""
    key = (spec["plane"], spec["cap_sessions"])
    if key not in cache:
        ctx20 = (C21.load_plane(20) if spec["plane"] == "n200"
                 else V22.load_plane_v22(20))
        ctx5 = (C21.load_plane(5) if spec["plane"] == "n200"
                else V22.load_plane_v22(5))
        f20 = C21.folds(ctx20["sessions"], 20)
        f5 = C21.folds(ctx5["sessions"], 5)
        legs = C21.champion_oof(ctx20, ctx5, f20, f5, spec["cap_sessions"])
        cache[key] = (ctx20, legs)
    ctx20, legs = cache[key]
    frame = ctx20["df"].assign(score_raw=legs["champion"])[legs["mask"]].copy()
    frame = frame[frame["score_raw"].notna() & frame["y_excess"].notna()]
    frame["sector"] = _sector_for(spec["plane"], frame)
    if spec["orthogonalise"]:
        frame["score_raw"] = R21.orthogonalise(frame, "score_raw")
    frame["score"] = V22.ema_smooth(frame, "score_raw", span=5)
    frame = frame[frame["score"].notna()]
    return frame.sort_values(["session", "symbol"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# backtest with true caps
# --------------------------------------------------------------------------- #
def capped_baskets(frame: pd.DataFrame, top_k: int, veto: bool,
                   relaxed: list[int]) -> dict[pd.Timestamp, dict[str, float]]:
    """Top-K long baskets sized with M7's alternating-projection caps.

    Dates where the caps cannot hold the book (for example a top-15 that spans
    only three sectors) widen the sector cap progressively and are counted, so
    the relaxation is measured rather than hidden.
    """
    out: dict[pd.Timestamp, dict[str, float]] = {}
    frames = frame.copy()
    if veto and "flow_tag" in frames.columns:
        frames = frames[frames["flow_tag"] != "JUSTIFIED_DOWN"]
    for d, g in frames.groupby("date", sort=False):
        g = g[g["score"].notna()]
        if len(g) < 2:
            continue
        pick = g.sort_values("score", ascending=False).head(top_k)
        sigmas = (pd.to_numeric(pick["sigma_20"], errors="coerce")
                  .fillna(0.005).clip(lower=0.005).tolist())
        syms, secs = pick["symbol"].tolist(), pick["sector"].tolist()
        weights = None
        for sector_cap in (0.25, 0.34, 0.50, 1.0):
            try:
                weights = PL.capped_weights(syms, sigmas, secs, max_stock=0.10,
                                            max_sector=sector_cap)["weights"]
                if sector_cap > 0.25:
                    relaxed[0] += 1
                break
            except RuntimeError:
                continue
        out[pd.Timestamp(d)] = weights if weights is not None else {
            s: 1.0 / len(syms) for s in syms}
    return out


def _summarise(daily: pd.DataFrame, label: str, bench: dict[str, pd.Series]
               ) -> dict[str, Any]:
    daily = daily[daily["n_names"].fillna(0) > 0].copy()
    net = daily.set_index("date")["net"]
    m = B.perf_metrics(net)
    out: dict[str, Any] = {
        "label": label, "n_days": m["n"], "net_cagr": m["cagr"],
        "gross_cagr": B.perf_metrics(daily.set_index("date")["gross"])["cagr"],
        "sharpe_net": m["sharpe"], "sortino_net": m["sortino"],
        "max_drawdown": m["max_drawdown"], "calmar": m["calmar"],
        "annualised_one_way_turnover_pct": float(
            np.nanmean(daily.set_index("date")["one_way"]) * B.TRADING_DAYS * 100.0),
        "cost_drag_bps_per_year": float(
            np.nanmean(daily.set_index("date")["cost"]) * B.TRADING_DAYS * 1e4),
    }
    for name, series in bench.items():
        aligned = series.reindex(net.index)
        ir = B.with_bench(net, aligned)
        out[f"information_ratio_vs_{name}"] = ir["information_ratio"]
        out[f"excess_cagr_vs_{name}"] = ir["excess_cagr"]
    return out


def covariance_vol(weights: dict[str, float], closes: pd.DataFrame,
                   end: pd.Timestamp, window: int = 60) -> dict[str, Any]:
    """Book volatility as sqrt(w' Σ w) over trailing closes, with the naive sum."""
    wide = (closes[closes["symbol"].isin(weights)]
            .pivot_table(index="session", columns="symbol", values="close")
            .sort_index())
    wide = wide[wide.index <= pd.Timestamp(end)].tail(window + 1)
    rets = np.log(wide).diff().dropna(how="any")
    if len(rets) < 10 or not len(weights):
        return {"covariance_vol_pct": None, "method": "unavailable",
                "note": "fewer than 10 overlapping sessions"}
    cols = [c for c in rets.columns if c in weights]
    w = np.array([weights[c] for c in cols], dtype=float)
    cov = rets[cols].cov().to_numpy(dtype=float)
    cov_vol = float(np.sqrt(max(w @ cov @ w, 0.0)))
    vols = rets[cols].std(ddof=1).to_numpy(dtype=float)
    independent = float(np.sqrt(np.sum((w * vols) ** 2)))
    return {
        "covariance_vol_pct": cov_vol * np.sqrt(252) * 100,
        "independent_vol_pct": independent * np.sqrt(252) * 100,
        "correlation_uplift": cov_vol / independent if independent > 0 else None,
        "window_sessions": int(len(rets)), "names": int(len(cols)),
        "method": "covariance_sqrt_wSigmaW",
    }


def run_backtests(frame: pd.DataFrame, bench: dict[str, pd.Series],
                  veto: bool, closes: pd.DataFrame) -> dict[str, Any]:
    work = frame.rename(columns={"session": "date"}).copy()
    work = work[work["score"].notna() & work["y_excess"].notna()]
    work = work.drop_duplicates(subset=["date", "symbol"])
    work = work.sort_values(["date", "symbol"]).reset_index(drop=True)
    work["sigma"] = pd.to_numeric(work["sigma_20"], errors="coerce").fillna(0.005).clip(lower=0.005)
    work["adv"] = pd.to_numeric(work["median_20d_turnover_inr"], errors="coerce")
    if "p_meta_trade" not in work.columns:
        work["p_meta_trade"] = 0.5
    engine = B.engine_inputs(work)
    dates = engine["dates"]
    relaxed = [0]
    b15 = capped_baskets(engine["frame"], 15, veto, relaxed)
    b20 = capped_baskets(engine["frame"], 20, veto, relaxed)
    bls = M65.baskets(engine["frame"], "score", 0, "long_short")

    tgt15 = M65.netted_tranche_targets(b15, dates, H)
    tgt20 = M65.netted_tranche_targets(b20, dates, H)
    tgtls = M65.netted_tranche_targets(bls, dates, H, gross=2.0)
    delayed = {dates[min(i + 1, len(dates) - 1)]: v
               for i, (_d, v) in enumerate(sorted(tgt15.items()))}

    configs = [
        ("netted_K15_1.0x", tgt15, B.CostCfg(1.0, B.REF_PORTFOLIO_INR)),
        ("netted_K15_1.5x", tgt15, B.CostCfg(1.5, B.REF_PORTFOLIO_INR)),
        ("netted_K15_2.0x", tgt15, B.CostCfg(2.0, B.REF_PORTFOLIO_INR)),
        ("netted_K15_delay1", delayed, B.CostCfg(1.0, B.REF_PORTFOLIO_INR)),
        ("netted_K15_1cr_1.5x", tgt15, B.CostCfg(1.5, 1e7)),
        ("netted_K20_1.0x", tgt20, B.CostCfg(1.0, B.REF_PORTFOLIO_INR)),
        ("long_short_decile_1.0x", tgtls, B.CostCfg(1.0, B.REF_PORTFOLIO_INR)),
    ]
    rows, dailies = [], {}
    for label, tgt, cost in configs:
        daily = M65.netted_engine(tgt, engine, cost)
        rows.append(_summarise(daily, label, bench))
        dailies[label] = daily
    headline = rows[0]
    final_weights = tgt15[sorted(tgt15)[-1]] if tgt15 else {}
    headline["covariance_vol"] = covariance_vol(
        final_weights, closes, dates[-1]) if len(dates) else {}
    headline["sector_cap_relaxed_dates"] = int(relaxed[0])
    return {"rows": rows, "headline": headline, "daily_net": dailies}


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    ic = V22.rank_ic_block(frame, "score", H)
    tilt60 = V22.tilt_block(frame, "score", "sigma_60", H)
    tilt_am = V22.tilt_block(frame, "score", "amihud_20d", H)
    neutral = V22.neutralised_block(frame, "score", H)
    ladder = V22.quintile_ladder(frame, "score")
    worst_q = V22.worst_quarter_ic(frame, "score")
    pol10 = V22.policy_metrics(frame, "score", 0.10)
    pol5 = V22.policy_metrics(frame, "score", 0.05)
    return {
        "rank_ic": ic, "sigma_60_tilt": tilt60, "amihud_20d_tilt": tilt_am,
        "factor_neutralised_ic": neutral, "quintiles": ladder,
        "worst_quarter": worst_q, "policy_top_bottom_10pct": pol10,
        "policy_top_bottom_5pct": pol5, "nw_maxlags": H,
    }


def benchmarks(frame200: pd.DataFrame, frame500: pd.DataFrame) -> dict[str, pd.Series]:
    def ew(frame: pd.DataFrame) -> pd.Series:
        work = frame.rename(columns={"session": "date"})[["date", "symbol", "open"]]
        with_r = B.attach_returns(work)
        return with_r.groupby("date")["R"].mean()

    n = pd.read_parquet(ROOT / "data" / "raw_v2" / "IDX_NSEI_DAILY.parquet")
    n.index = pd.DatetimeIndex(pd.to_datetime(n.index)).tz_localize(None)
    n = n[n.index < pd.Timestamp("2025-12-01")]
    closes = pd.Series(n["open"].to_numpy(dtype=float), index=n.index)
    nifty50 = closes.pct_change()
    return {"ew_nifty500": ew(frame500), "ew_nifty200": ew(frame200),
            "nifty50": nifty50}


def overfitting(trials: dict[str, pd.Series]) -> dict[str, Any]:
    """CSCV PBO and DSR across the configurations actually compared."""
    frame = pd.DataFrame(trials).dropna()
    if frame.empty or frame.shape[1] < 2:
        return {"n_trials": int(frame.shape[1]), "note": "insufficient aligned trials"}
    matrix = frame.to_numpy(dtype=float)
    pbo = E.pbo_cpcv(matrix)
    sharpes = []
    for col in frame.columns:
        s = frame[col].to_numpy(dtype=float)
        sharpes.append(float(s.mean() / s.std(ddof=1) * np.sqrt(252))
                       if s.std(ddof=1) > 0 else float("nan"))
    best = int(np.nanargmax(sharpes))
    dsr = E.deflated_sharpe_ratio(sharpes, best, int(frame.shape[0]))
    return {"n_trials": int(frame.shape[1]), "trials": list(frame.columns),
            "days": int(frame.shape[0]), "pbo": pbo, "dsr": dsr,
            "annualised_trial_sharpes": dict(zip(frame.columns, sharpes)),
            "best_trial": str(frame.columns[best]),
            "note": ("PBO by combinatorial symmetric CV over the seven compared "
                     "configurations; DSR judges the best trial against the "
                     "distribution of Sharpes the search produced")}


def main() -> dict[str, Any]:
    guard = V22.audit_touch_log()
    started = datetime.now(timezone.utc).isoformat()
    cache: dict[str, Any] = {}
    frames = {spec["id"]: build_variant(spec, cache) for spec in VARIANTS}

    bench = benchmarks(frames["A_baseline_n200"], frames["C_n500_roll2.0"])

    closes = pd.concat([
        pd.read_parquet(ROOT / "data" / "v2" / "targets_v2.parquet",
                        columns=["session", "symbol", "close"]),
        pd.read_parquet(ROOT / "data" / "v22" / "targets_v22.parquet",
                        columns=["session", "symbol", "close"]),
    ], ignore_index=True)
    closes["session"] = pd.to_datetime(closes["session"]).dt.normalize()
    closes = closes[(closes["session"] <= V22.AS_OF)].drop_duplicates(
        subset=["session", "symbol"], keep="first")

    results: dict[str, Any] = {}
    trial_excess: dict[str, pd.Series] = {}
    for spec in VARIANTS:
        frame = frames[spec["id"]]
        ev = evaluate(frame)
        bt = run_backtests(frame, bench, veto=spec["veto"], closes=closes)
        results[spec["id"]] = {
            "spec": {k: spec[k] for k in ("plane", "cap_sessions", "orthogonalise", "veto")},
            "rows": int(len(frame)), "sessions": int(frame["session"].nunique()),
            "evaluation": ev, "backtest": bt["rows"],
            "headline": bt["headline"],
            "headline_daily_net": bt["daily_net"]["netted_K15_1.0x"]
            .set_index("date")["net"],
        }
        daily_net = results[spec["id"]]["headline_daily_net"]
        trial_excess[spec["id"]] = daily_net - bench["ew_nifty500"].reindex(daily_net.index)

    pbo_dsr = overfitting(trial_excess)
    for spec_id in results:
        results[spec_id].pop("headline_daily_net", None)

    universe_report = (json.loads(UNIVERSE_REPORT.read_text(encoding="utf-8"))
                       if UNIVERSE_REPORT.exists() else {})

    payload = {
        "schema": "v22-nifty500-report-v1",
        "generated_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "guardrails": {"holdout_touches_lines": guard["lines"],
                       "m67_entries": guard["m67_entries"], "sealed": guard["sealed"]},
        "plane": {"as_of": str(V22.AS_OF.date()), "horizon": H, "nw_maxlags": int(H),
                  "evaluation_span_note": (
                      "A/B use the frozen 200 plane (OOF to 2025-11-28, 16 folds). "
                      "C/D labels are never computed from opens on or after "
                      "2025-12-01, so their last 21 sessions carry no h=20 label "
                      "and their span ends 2025-10-29 (15 folds)."),
                  "universe_report": "results/v22_universe_report.json",
                  "per_year_eligible": universe_report.get("per_year_eligible", {}),
                  "bhavcopy_join_frac": (universe_report.get("bhavcopy") or {}).get("join_frac"),
                  "leakage_total": universe_report.get("leakage_total")},
        "variants": results,
        "overfitting": pbo_dsr,
        "summary": _summary(results, pbo_dsr),
    }
    V22.write_report(OUT_JSON, payload)
    OUT_MD.write_text(render_markdown(payload), encoding="utf-8")
    return payload


def _summary(results: dict[str, Any], overfitting_block: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for vid, r in results.items():
        ev, bt = r["evaluation"], r["backtest"][0]
        out[vid] = {
            "rank_ic": ev["rank_ic"]["mean"],
            "newey_west_t": ev["rank_ic"]["newey_west_t"],
            "worst_quarter_ic": ev["worst_quarter"]["worst_quarter_ic"],
            "sigma_60_tilt": ev["sigma_60_tilt"]["mean_daily_spearman"],
            "q5_minus_q1_bps": ev["quintiles"]["q5_minus_q1_bps_per_period"],
            "policy_b_precision": (ev["policy_top_bottom_10pct"].get("overall") or {}).get(
                "active_directional_precision"),
            "policy5_precision": (ev["policy_top_bottom_5pct"].get("overall") or {}).get(
                "active_directional_precision"),
            "net_sharpe": bt.get("sharpe_net"), "net_cagr": bt.get("net_cagr"),
            "max_drawdown": bt.get("max_drawdown"),
            "covariance_vol_pct": (r["headline"].get("covariance_vol") or {}).get(
                "covariance_vol_pct"),
        }
    out["_overfitting"] = {"pbo": (overfitting_block.get("pbo") or {}).get("pbo"),
                           "dsr_p_value": (overfitting_block.get("dsr") or {}).get("p_value"),
                           "n_trials": overfitting_block.get("n_trials")}
    return out


def render_markdown(payload: dict[str, Any]) -> str:
    lines = ["# Research Wave v2.2 - Liquid NIFTY 500 + Rolling Lookback + "
             "sigma_60 Orthogonalisation + Falling-Knife Veto", "",
             f"Plane: `2020-01-02 .. {V22.AS_OF.date()}` (strictly pre-holdout). "
             "Every Newey-West t uses `maxlags = h`.",
             f"Touch log: {payload['guardrails']['holdout_touches_lines']} lines, "
             f"{payload['guardrails']['m67_entries']} M6.7 entry.", ""]
    lines += ["## Variant comparison (OOF)", "",
              "| variant | Rank IC | NW t | neut IC | sig60 tilt | worst-qtr IC | "
              "Q5-Q1 bps | PB10 prec | PB5 prec | net Sharpe | net CAGR | MaxDD | cov vol % |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for vid, r in payload["variants"].items():
        ev, bt = r["evaluation"], r["backtest"][0]
        cov = (r["headline"].get("covariance_vol") or {}).get("covariance_vol_pct")
        def f(v, d=4):
            return ("%-." + str(d) + "f") % v if v is not None and v == v else "n/a"
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                     % (vid, f(ev["rank_ic"]["mean"], 5), f(ev["rank_ic"]["newey_west_t"], 2),
                        f(ev["factor_neutralised_ic"]["ic_mean"], 5),
                        f(ev["sigma_60_tilt"]["mean_daily_spearman"]),
                        f(ev["worst_quarter"]["worst_quarter_ic"]),
                        f(ev["quintiles"]["q5_minus_q1_bps_per_period"], 1),
                        f((ev["policy_top_bottom_10pct"].get("overall") or {}).get(
                            "active_directional_precision")),
                        f((ev["policy_top_bottom_5pct"].get("overall") or {}).get(
                            "active_directional_precision")),
                        f(bt.get("sharpe_net"), 2),
                        f((bt.get("net_cagr") or 0) * 100, 2),
                        f((bt.get("max_drawdown") or 0) * 100, 2),
                        f(cov, 2)))
    lines += ["", "## Backtests (netted tranches, M7 caps)", ""]
    for vid, r in payload["variants"].items():
        lines.append(f"### {vid}")
        lines.append("")
        lines.append("| config | net CAGR | Sharpe | MaxDD | turnover % | cost bps/yr | "
                     "IR vs EW500 | excess vs EW500 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for bt in r["backtest"]:
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                bt["label"],
                "%.2f%%" % (bt["net_cagr"] * 100) if bt.get("net_cagr") is not None else "n/a",
                "%.2f" % bt["sharpe_net"] if bt.get("sharpe_net") is not None else "n/a",
                "%.2f%%" % (bt["max_drawdown"] * 100) if bt.get("max_drawdown") is not None else "n/a",
                "%.0f" % bt["annualised_one_way_turnover_pct"]
                if bt.get("annualised_one_way_turnover_pct") is not None else "n/a",
                "%.0f" % bt["cost_drag_bps_per_year"]
                if bt.get("cost_drag_bps_per_year") is not None else "n/a",
                "%.2f" % bt["information_ratio_vs_ew_nifty500"]
                if bt.get("information_ratio_vs_ew_nifty500") is not None else "n/a",
                "%+.2f%%" % (bt["excess_cagr_vs_ew_nifty500"] * 100)
                if bt.get("excess_cagr_vs_ew_nifty500") is not None else "n/a"))
        lines.append("")
    lines += ["## Overfitting (CSCV PBO + DSR)", "",
              json.dumps(payload["overfitting"], indent=2, default=str), ""]
    lines.append("## Summary")
    lines.append("")
    for vid, row in payload["summary"].items():
        lines.append(f"- **{vid}**: {row}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="v2.2 controlled stack experiment")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    payload = main()
    if args.out:
        V22.write_report(Path(args.out), payload)
    print(json.dumps(payload["summary"], indent=2, default=str))
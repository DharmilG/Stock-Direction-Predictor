"""M6.6: 43-feature champion check, active-alpha PBO, and the two bug fixes."""
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "src")

import numpy as np
import pandas as pd

from stockml.backtest import v2_backtest as B
from stockml.backtest import v2_backtest_m65 as M
from stockml.evaluation import v2_eval as E
from stockml.models import v2_metrics as MM

ROOT = Path(E.ROOT)
OUT = ROOT / "results" / "v2_m66_champion_check.json"
MD = ROOT / "results" / "v2_m66_champion_check.md"

# --------------------------------------------------------------------------- #
# part 3: build the M4 43-feature composite signals from the frozen OOF parquets
# --------------------------------------------------------------------------- #
def build_m4_signals() -> pd.DataFrame:
    oof5 = pd.read_parquet(ROOT / "data" / "v2" / "oof_predictions_h5.parquet")
    oof20 = pd.read_parquet(ROOT / "data" / "v2" / "oof_predictions_h20.parquet")
    oof5["date"] = pd.to_datetime(oof5["date"]).dt.normalize()
    oof20["date"] = pd.to_datetime(oof20["date"]).dt.normalize()
    codes5, _ = MM.date_codes(oof5["date"].to_numpy())
    codes20, _ = MM.date_codes(oof20["date"].to_numpy())

    # M4's h5 three-model ensemble (lgbm_huber, catboost, ridge) -- identical to
    # the M5 definition, no refitting: just re-derived from the frozen scores
    z_h5 = MM.xs_zscore(np.nanmean(
        [MM.xs_zscore(oof5[c].to_numpy(dtype=float), codes5)
         for c in E.ACTIVE_BASE], axis=0), codes5)
    z_h20 = MM.xs_zscore(oof20["score_ridge"].to_numpy(dtype=float), codes20)
    m4_h5 = pd.DataFrame({"date": oof5["date"], "symbol": oof5["symbol"],
                          "score_ens_3m_h5": z_h5})
    m4_h20 = pd.DataFrame({"date": oof20["date"], "symbol": oof20["symbol"],
                           "score_ridge_h20": z_h20})
    merged = m4_h5.merge(m4_h20, on=["date", "symbol"], how="inner")
    codes, _ = MM.date_codes(merged["date"].to_numpy())
    zh5 = MM.xs_zscore(merged["score_ens_3m_h5"].to_numpy(dtype=float), codes)
    zh20 = MM.xs_zscore(merged["score_ridge_h20"].to_numpy(dtype=float), codes)
    out = pd.DataFrame({"date": merged["date"], "symbol": merged["symbol"],
                        "score_mh_ridge_h5": 0.70 * zh20 + 0.30 * zh5})
    out = out.sort_values(["symbol", "date"]).reset_index(drop=True)
    out["score_mh_ridge_h5_ema5"] = out.groupby("symbol")["score_mh_ridge_h5"].transform(
        lambda s: s.ewm(span=5, adjust=False).mean())
    return out


def _m65_eval_block(frame: pd.DataFrame, score: str, h: int, p_meta=None) -> dict:
    fr = M.eval_frame(score, h)
    if p_meta is not None:
        fr = fr.merge(p_meta, on=["date", "symbol"], how="left")
        fr["p_meta_trade"] = fr["p_meta_trade"].fillna(0.5)
    fr = fr.assign(**{score: fr[score].to_numpy(dtype=float)})
    blk = E.signal_block(fr, h, score)
    blk["classification"] = E.policies_block(fr, h, score)
    blk["factor_tilt"] = E.tilt_and_neutral(fr, score)
    return blk


def run_candidate(score: str, tag: str) -> dict:
    """Full M5 eval + fixed netted-tranche backtest for one candidate."""
    h, src = (20, "h20") if "ema5" not in score else (20, "h20")
    fr = M.eval_frame(score, h)
    blk = _m65_eval_block(None, score, h)
    engine = B.engine_inputs(fr)
    bench = B.benchmarks(fr)
    rows = []
    daily_returns = {}
    for k, mult, extra in ((15, 1.0, ""), (15, 1.5, ""), (15, 2.0, ""),
                           (10, 1.0, ""), (10, 1.5, "")):
        b = M.baskets(engine["frame"], score, k, "long")
        tgt = M.netted_tranche_targets(b, engine["dates"], h)
        daily = M.netted_engine(tgt, engine, B.CostCfg(mult, B.REF_PORTFOLIO_INR))
        rows.append(M.summarise(daily, f"netted_K{k}_{mult}x", bench, h))
        if k == 15 and mult == 1.0:
            daily_returns[f"{tag}::netted_K15_1.0x"] = daily.set_index("date")["net"]
    # delay variant
    b = M.baskets(engine["frame"], score, 15, "long")
    tgt = M.netted_tranche_targets(b, engine["dates"], h)
    dates = engine["dates"]
    delayed = {dates[min(i + 1, len(dates) - 1)]: v
               for i, (_, v) in enumerate(sorted(tgt.items()))}
    daily = M.netted_engine(delayed, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    rows.append(M.summarise(daily, "netted_K15_delay1", bench, h))
    # Rs 1 crore stress
    for mult in (1.5, 2.0):
        b = M.baskets(engine["frame"], score, 15, "long")
        tgt = M.netted_tranche_targets(b, engine["dates"], h)
        daily = M.netted_engine(tgt, engine, B.CostCfg(mult, B.STRESS_PORTFOLIO_INR))
        rows.append(M.summarise(daily, f"netted_K15_1cr_{mult}x", bench, h))
    # fixed long-short decile
    bls = M.baskets(engine["frame"], score, 0, "long_short")
    tgt_ls = M.netted_tranche_targets(bls, engine["dates"], h, gross=2.0)
    daily = M.netted_engine(tgt_ls, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    rows.append(M.summarise(daily, "long_short_decile_1.0x", bench, h))
    daily_returns[f"{tag}::long_short_decile_1.0x"] = daily.set_index("date")["net"]
    return {"eval": blk, "backtest": rows, "daily_returns": daily_returns}


def active_excess(daily: pd.Series, bench_ew: pd.Series) -> pd.Series:
    """Daily active excess return of a strategy against the equal-weight universe."""
    a = daily.reindex(bench_ew.index)
    return (a - bench_ew).dropna()


def main() -> None:
    # the two M4 43-feature composites, derived only from the frozen M4 parquets
    m4 = build_m4_signals()
    # the full engine frame the M6.5 signals already run on
    base = M.load_inputs(M.ALL_SIGNALS)

    candidates = [
        ("score_mh_ridge_h5_m4", "43", m4, "score_mh_ridge_h5"),
        ("score_mh_ridge_h5_m4_ema5", "43", m4, "score_mh_ridge_h5_ema5"),
        ("score_mh_ridge_h5_ema5", "55", base, "score_mh_ridge_h5_ema5"),
    ]
    results = {}
    dailies = {}
    for name, _feats, frame, col in candidates:
        # the score is merged onto the full engine frame so open/sigma/adv/sector
        # are all present; only the candidate's own score column is kept
        full = base.drop(columns=[c for c in base.columns if c.startswith("score_")],
                         errors="ignore").merge(
            frame[["date", "symbol", col]].rename(columns={col: "score"}),
            on=["date", "symbol"], how="inner")
        res = _run_one(full, name, base)
        results[name] = res
        dailies.update(res["daily_returns"])

    iso = M.isotonic_meta(5)
    # ---- part 4: honest active-alpha PBO/DSR on excess returns ----
    bench_ew = B.benchmarks(M.load_inputs(M.ALL_SIGNALS))["ew_nifty200"]
    active = {k: active_excess(v, bench_ew) for k, v in dailies.items()
              if k.endswith("netted_K15_1.0x") or k.endswith("long_short_decile_1.0x")}
    active_clean = {k: v for k, v in active.items()
                    if "long_short" not in k and len(v.dropna()) >= 900}
    active_over = M.honest_overfitting(active_clean)
    raw_over = M.honest_overfitting(dailies)
    report = {
        "schema": "m66-champion-check-v1",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "oof_span": ["2022-01-06", "2025-11-28"],
        "holdout_touches_lines": sum(
            1 for _ in (ROOT / "results" / "holdout_touches.jsonl").open("r", encoding="utf-8")),
        "candidates": {k: {"eval": v["eval"], "backtest": v["backtest"]}
                       for k, v in results.items()},
        "part4_active_alpha": {
            "definition": "daily active excess return r_strategy - r_ew_nifty200 "
                          "over the clean netted h20 candidates (the long-short is "
                          "excluded because it is not a beta-hedged active book)",
            "excess_pbo_dsr": active_over,
            "raw_return_pbo_dsr": raw_over,
        },
        "part2_isotonic": iso,
    }
    OUT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    MD.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({"candidates": list(results),
                      "active_pbo": active_over.get("pbo", {}).get("pbo"),
                      "raw_pbo": raw_over.get("pbo", {}).get("pbo"),
                      "holdout_touches": report["holdout_touches_lines"]}, indent=2))


def _run_one(full: pd.DataFrame, name: str, base_frame: pd.DataFrame) -> dict:
    """Evaluate + backtest one candidate. `full` carries its score as 'score'."""
    h = 20
    # the evaluation frame comes from the M6.5 h20 OOF plane (same calendar and
    # eligibility), and the candidate's own score is merged onto it
    fr = M.eval_frame("score_mh_ridge_h5_ema5", h)
    fr = fr.merge(full[["date", "symbol", "score"]], on=["date", "symbol"], how="left")
    fr["p_meta_trade"] = 0.5        # no meta probability exists for these composites
    fr = fr.assign(**{name: fr["score"].to_numpy(dtype=float)})
    blk = E.signal_block(fr, h, name)
    blk["classification"] = E.policies_block(fr, h, name)
    blk["factor_tilt"] = E.tilt_and_neutral(fr, name)

    engine = B.engine_inputs(full)
    bench = B.benchmarks(full)
    rows = []
    dailies = {}
    for k, mult in ((15, 1.0), (15, 1.5), (15, 2.0), (10, 1.0), (10, 1.5)):
        b = M.baskets(engine["frame"], "score", k, "long")
        tgt = M.netted_tranche_targets(b, engine["dates"], h)
        daily = M.netted_engine(tgt, engine, B.CostCfg(mult, B.REF_PORTFOLIO_INR))
        rows.append(M.summarise(daily, f"netted_K{k}_{mult}x", bench, h))
        if k == 15 and mult == 1.0:
            dailies[f"{name}::netted_K15_1.0x"] = daily.set_index("date")["net"]
    b = M.baskets(engine["frame"], "score", 15, "long")
    tgt = M.netted_tranche_targets(b, engine["dates"], h)
    dates = engine["dates"]
    delayed = {dates[min(i + 1, len(dates) - 1)]: v
               for i, (_, v) in enumerate(sorted(tgt.items()))}
    daily = M.netted_engine(delayed, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    rows.append(M.summarise(daily, "netted_K15_delay1", bench, h))
    for mult in (1.5, 2.0):
        daily = M.netted_engine(tgt, engine, B.CostCfg(mult, B.STRESS_PORTFOLIO_INR))
        rows.append(M.summarise(daily, f"netted_K15_1cr_{mult}x", bench, h))
    bls = M.baskets(engine["frame"], "score", 0, "long_short")
    tgt_ls = M.netted_tranche_targets(bls, engine["dates"], h, gross=2.0)
    daily = M.netted_engine(tgt_ls, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    rows.append(M.summarise(daily, "long_short_decile_1.0x", bench, h))
    dailies[f"{name}::long_short_decile_1.0x"] = daily.set_index("date")["net"]
    return {"eval": blk, "backtest": rows, "daily_returns": dailies}


def _markdown(report: dict[str, Any]) -> str:
    lines = ["# Alpha Engine v2 - M6.6 champion check (43 vs 55 features)", "",
             f"OOF span {report['oof_span'][0]} .. {report['oof_span'][1]}; holdout_touches "
             f"{report['holdout_touches_lines']}", "",
             "## Side-by-side champion comparison", "",
             "| candidate | feats | IC | NW t | neutral IC | Q5-Q1 bps | netted K15 CAGR | "
             "Sharpe | turnover %/yr |", "|---|---|---|---|---|---|---|---|---|"]
    meta = {"score_mh_ridge_h5_m4": "43", "score_mh_ridge_h5_m4_ema5": "43",
            "score_mh_ridge_h5_ema5": "55"}
    for name, blk in report["candidates"].items():
        rc = blk["eval"]["rank_ic"]
        q = blk["eval"]["quintiles"]
        ft = blk["eval"]["factor_tilt"]["neutralised"]
        bt = next(r for r in blk["backtest"] if r["label"] == "netted_K15_1.0x")
        lines.append("| %s | %s | %+.5f | %.2f | %+.5f | %.1f | %+.2f%% | %.2f | %.0f |" % (
            name, meta.get(name, "?"), rc["mean"], rc["newey_west_t"], ft["ic_mean"],
            q["q5_minus_q1_bps_per_period"], bt["net_cagr"] * 100, bt["sharpe_net"],
            bt["annualised_one_way_turnover_pct"]))
    lines += ["", "## Part 4 - honest active-alpha PBO (excess vs equal-weight universe)",
              "",
              "Active PBO %.4f | DSR p %.3e | raw PBO %.4f | DSR p %.3e" % (
                  report["part4_active_alpha"]["excess_pbo_dsr"]["pbo"]["pbo"],
                  report["part4_active_alpha"]["excess_pbo_dsr"][
                      "deflated_sharpe_ratio"]["p_value"],
                  report["part4_active_alpha"]["raw_return_pbo_dsr"]["pbo"]["pbo"],
                  report["part4_active_alpha"]["raw_return_pbo_dsr"][
                      "deflated_sharpe_ratio"]["p_value"])]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
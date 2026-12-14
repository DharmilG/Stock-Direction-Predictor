"""Wave v2.5 ablation: standalone valuation sleeve, top-level blend, veto.

Order of grading matters and is enforced here: the valuation sleeve is first
judged on its own (univariate ICs, standalone Ridge sleeve, correlation with
Variant B), and only then blended at the top level on rows where a fresh
filing actually exists. Non-active rows keep the pure Variant B score exactly -
the zero-dilution property Gate G6 is judged on.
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
from ..features import v25_val_features as VF
from . import v21_common as C21
from . import v21_risk_control as R21
from . import v22_common as V22
from . import v22_stack as ST
from . import v24_ablation as A24

OUT_JSON = ROOT / "results" / "v25_valuation_ablation_report.json"
OUT_MD = ROOT / "results" / "v25_valuation_ablation_report.md"
CAP_504 = 504
BLEND_WEIGHTS = (0.10, 0.20, 0.30)
BOOTSTRAP_REPS = 2000
SEED = 42


def _augment(ctx: dict[str, Any], val: pd.DataFrame) -> dict[str, Any]:
    df = ctx["df"].merge(
        val[["session", "symbol"] + VF.VAL_FEATURES], on=["session", "symbol"],
        how="left")
    for c in VF.VAL_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    out = dict(ctx)
    out["df"] = df
    out["features"] = list(VF.VAL_FEATURES)
    return out


def _sleeve_scores(ctx20, ctx5, f20, f5) -> tuple[pd.Series, pd.Series]:
    """Standalone rolling-2yr Ridge valuation sleeve, sigma_60-orthogonalised."""
    p20 = C21.oof_model(ctx20, "ridge", f20, CAP_504)
    p5 = C21.oof_model(ctx5, "ridge", f5, CAP_504)
    s20 = pd.Series(p20, index=ctx20["df"].index)
    s5 = pd.Series(p5, index=ctx5["df"].index)
    f20d = ctx20["df"].assign(_s=s20)
    f5d = ctx5["df"].assign(_s=s5)
    o20 = R21.orthogonalise(f20d, "_s")
    o5 = R21.orthogonalise(f5d, "_s")
    return o20, o5


def _corr_with_b(frame: pd.DataFrame, sleeve_col: str) -> dict[str, Any]:
    rows = []
    for _d, sub in frame.groupby("session", sort=False):
        a = pd.to_numeric(sub["score"], errors="coerce")
        b = pd.to_numeric(sub[sleeve_col], errors="coerce")
        ok = a.notna() & b.notna()
        if int(ok.sum()) >= 10:
            v = float(a[ok].rank().corr(b[ok].rank()))
            if np.isfinite(v):
                rows.append(v)
    arr = np.asarray(rows, dtype=float)
    return {"mean_daily_spearman": float(arr.mean()) if len(arr) else None,
            "n_days": int(len(arr))}


def _metrics(frame: pd.DataFrame, score: str, h: int) -> dict[str, Any]:
    work = frame.copy()
    work["score_eval"] = work[score]
    return {
        "rank_ic": V22.rank_ic_block(work, "score_eval", h),
        "factor_neutralised_ic": V22.neutralised_block(work, "score_eval", h),
        "worst_quarter": V22.worst_quarter_ic(work, "score_eval"),
        "quintiles": V22.quintile_ladder(work, "score_eval"),
        "policy_top_bottom_10pct": V22.policy_metrics(work, "score_eval", 0.10),
        "policy_top_bottom_5pct": V22.policy_metrics(work, "score_eval", 0.05),
        "rows": int(len(work)), "sessions": int(work["session"].nunique()),
    }


def _book(frame: pd.DataFrame, bench, veto_breakdown: bool = False) -> dict[str, Any]:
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
    pool = engine["frame"]
    if veto_breakdown and "fund_quadrant" in pool.columns:
        pool = pool[pool["fund_quadrant"] != "FUND_JUSTIFIED_BREAKDOWN"]
    baskets = ST.capped_baskets(pool, 15, False, relaxed)
    tgt = M65.netted_tranche_targets(baskets, dates, 20)
    delayed = {dates[min(i + 1, len(dates) - 1)]: v
               for i, (_d, v) in enumerate(sorted(tgt.items()))}
    bls = M65.baskets(engine["frame"], "score", 0, "long_short")
    tgtls = M65.netted_tranche_targets(bls, dates, 20, gross=2.0)
    rows = []
    for label, targets, cost in (
            ("netted_K15_1.0x", tgt, B.CostCfg(1.0, B.REF_PORTFOLIO_INR)),
            ("netted_K15_1.5x", tgt, B.CostCfg(1.5, B.REF_PORTFOLIO_INR)),
            ("netted_K15_delay1", delayed, B.CostCfg(1.0, B.REF_PORTFOLIO_INR)),
            ("long_short_decile_1.0x", tgtls, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))):
        daily = M65.netted_engine(targets, engine, cost)
        rows.append(ST._summarise(daily, label, bench))
    return {"rows": rows, "sector_cap_relaxed_dates": int(relaxed[0])}


def _paired_bootstrap(ic_a: np.ndarray, ic_b: np.ndarray) -> dict[str, Any]:
    n = min(len(ic_a), len(ic_b))
    if n < 30:
        return {"delta_ic": None, "p_value": None, "n_dates": int(n)}
    a = np.asarray(ic_a[:n], dtype=float)
    b = np.asarray(ic_b[:n], dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(a), size=(BOOTSTRAP_REPS, len(a)))
    deltas = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    return {"delta_ic": float(b.mean() - a.mean()),
            "p_value": float((1 + int((deltas <= 0).sum())) / (BOOTSTRAP_REPS + 1)),
            "ci_2.5": float(np.quantile(deltas, 0.025)),
            "ci_97.5": float(np.quantile(deltas, 0.975)),
            "n_dates": int(len(a))}


def main() -> dict[str, Any]:
    guard = V22.audit_touch_log()
    started = datetime.now(timezone.utc).isoformat()

    val_frame, val_meta = VF.build_val_frame()
    quadrants = VF.quadrant_returns(val_frame)
    from ..features import v25_val_features as _VF

    fund = pd.read_parquet(VF.FUND_PATH)
    base_for_proof, _ = _val_base()
    proof = _VF.truncation_proof(base_for_proof, fund, sample_sessions=4)

    ctx20 = C21.load_plane(20)
    ctx5 = C21.load_plane(5)
    f20 = C21.folds(ctx20["sessions"], 20)
    f5 = C21.folds(ctx5["sessions"], 5)
    ctx20v = _augment(ctx20, val_frame)
    ctx5v = _augment(ctx5, val_frame)

    base = A24._variant_b(ctx20, ctx5, f20, f5)
    sleeve20, sleeve5 = _sleeve_scores(ctx20v, ctx5v, f20, f5)
    frame = base.copy()
    # align sleeve scores by (session, symbol) explicitly - indices differ
    look20 = pd.Series(sleeve20.to_numpy(dtype=float),
                       index=pd.MultiIndex.from_arrays(
                           [ctx20v["df"]["session"], ctx20v["df"]["symbol"]]))
    look5 = pd.Series(sleeve5.to_numpy(dtype=float),
                      index=pd.MultiIndex.from_arrays(
                          [ctx5v["df"]["session"], ctx5v["df"]["symbol"]]))
    key = pd.MultiIndex.from_arrays([frame["session"], frame["symbol"]])
    frame["score_val_h20"] = key.map(look20)
    frame["score_val_h5"] = key.map(look5)
    val_cols = val_frame.set_index(["session", "symbol"])[VF.VAL_FEATURES + ["fund_quadrant"]]
    for c in VF.VAL_FEATURES + ["fund_quadrant"]:
        frame[c] = key.map(val_cols[c])
    frame["fund_quadrant"] = frame["fund_quadrant"].fillna("NEUTRAL")
    active_val = (pd.to_numeric(frame["is_stale_filing"], errors="coerce").fillna(1.0) == 0.0) \
        & frame["score_val_h20"].notna()
    frame["has_val_event"] = active_val

    t5 = ctx5["df"][["session", "symbol", "y_excess", "y_cls3"]].rename(
        columns={"y_excess": "y_excess_h5", "y_cls3": "y_cls3_h5"})
    frame = frame.merge(t5, on=["session", "symbol"], how="left")

    bench = ST.benchmarks(frame, V22.load_plane_v22(20)["df"])

    # standalone diagnostic
    diag = {
        "h20": _metrics(frame, "score_val_h20", 20),
        "h5": _metrics(frame.drop(columns=["y_excess", "y_cls3"]).rename(
            columns={"y_excess_h5": "y_excess", "y_cls3_h5": "y_cls3"}),
            "score_val_h5", 5),
        "corr_with_B_h20": _corr_with_b(frame, "score_val_h20"),
        "corr_with_B_h5": _corr_with_b(frame, "score_val_h5"),
        "quadrants": quadrants,
    }

    eval_b = _metrics(frame, "score", 20)
    blends: dict[str, Any] = {}
    for w in BLEND_WEIGHTS:
        blended = A24.blend(frame, "score", "score_val_h20", w,
                            active_col="has_val_event")
        blends[f"w{w:.2f}"] = {
            "h20": _metrics(frame.assign(score_eval=blended), "score_eval", 20),
            "score": blended,
        }
    # h=5 blend: ens leg base vs h5 targets
    frame_h5 = frame.drop(columns=["y_excess", "y_cls3"]).rename(
        columns={"y_excess_h5": "y_excess", "y_cls3_h5": "y_cls3"})
    eval_ens5 = _metrics(frame_h5.assign(score_eval=frame_h5["ens_h5_raw"]),
                         "score_eval", 5)
    for w in BLEND_WEIGHTS:
        blended5 = A24.blend(frame_h5, "ens_h5_raw", "score_val_h5", w,
                             active_col="has_val_event")
        blends[f"w{w:.2f}"]["h5"] = _metrics(
            frame_h5.assign(score_eval=blended5), "score_eval", 5)

    triple = None
    if (diag["h20"]["rank_ic"]["mean"] or -1) > 0:
        from ..features import v24_kev_sleeve as SL

        sleeve_kev = SL.build_from_ledger(ctx20["sessions"])
        fr = _attach_kev(frame, sleeve_kev)
        step1 = A24.blend(fr, "score", "score_val_h20", 0.20,
                          active_col="has_val_event")
        fr2 = fr.assign(score_tmp=step1)
        triple_score = A24.blend(fr2, "score_tmp", "score_kev_event_h20", 0.20,
                                 active_col="has_active_event")
        triple = {"h20": _metrics(fr.assign(score_eval=triple_score), "score_eval", 20)}

    book_b = _book(frame, bench, veto_breakdown=False)
    book_blend = _book(frame.assign(score=blends["w0.20"]["score"]), bench,
                       veto_breakdown=False)
    book_veto = _book(frame, bench, veto_breakdown=True)

    ic_b, _ = V22.daily_ic_series(frame.assign(score_eval=frame["score"]), "score_eval")
    ic_bl, _ = V22.daily_ic_series(
        frame.assign(score_eval=blends["w0.20"]["score"]), "score_eval")
    boot = _paired_bootstrap(ic_b, ic_bl)

    def prec(m, key):
        return ((m.get(key) or {}).get("overall") or {}).get("active_directional_precision")

    lift10 = _diff(prec(blends["w0.20"]["h20"], "policy_top_bottom_10pct"),
                   prec(eval_b, "policy_top_bottom_10pct"))
    lift5 = _diff(prec(blends["w0.20"]["h20"], "policy_top_bottom_5pct"),
                  prec(eval_b, "policy_top_bottom_5pct"))

    def head(book):
        return book["rows"][0] if book["rows"] else {}

    sharpe_ok = (head(book_blend).get("sharpe_net") is not None
                 and head(book_b).get("sharpe_net") is not None
                 and head(book_blend)["sharpe_net"] >= head(book_b)["sharpe_net"])
    delta_ok = (boot.get("delta_ic") is not None and boot["delta_ic"] >= 0.004
                and boot.get("p_value") is not None and boot["p_value"] < 0.05)
    prec_ok = (max([v for v in (lift10, lift5) if v is not None], default=-1) >= 0.01
               and sharpe_ok)
    veto_dd = _diff(head(book_veto).get("max_drawdown"), head(book_b).get("max_drawdown"))
    gate = {
        "delta_ic_pass": bool(delta_ok),
        "precision_pass": bool(prec_ok),
        "sharpe_non_degraded": bool(sharpe_ok),
        "G6_PASS": bool(delta_ok or prec_ok),
        "veto_maxdd_gain": veto_dd,
        "rule": ("paired-bootstrap delta IC >= +0.004 with p < 0.05, OR PB10/PB5 "
                 "precision lift >= +1.0 pp with non-degraded post-cost Sharpe"),
    }

    for wkey in blends:
        blends[wkey].pop("score", None)

    payload = {
        "schema": "v25-valuation-ablation-v1",
        "generated_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "guardrails": {"holdout_touches_lines": guard["lines"],
                       "m67_entries": guard["m67_entries"]},
        "val_meta": val_meta,
        "truncation": proof,
        "standalone_diagnostic": diag,
        "baseline_B": eval_b,
        "baseline_ens_h5": eval_ens5,
        "blends": blends,
        "triple_blend": triple,
        "backtests": {"B": book_b, "B_plus_valfund_w020": book_blend,
                      "B_plus_veto": book_veto},
        "paired_bootstrap": boot,
        "precision_lifts_w020": {"PB10": lift10, "PB5": lift5},
        "gate_G6": gate,
        "summary": _summary(diag, eval_b, blends, book_b, book_blend, gate),
    }
    V22.write_report(OUT_JSON, payload)
    OUT_MD.write_text(render_markdown(payload), encoding="utf-8")
    return payload


def _val_base() -> tuple[pd.DataFrame, dict[str, Any]]:
    from ..evaluation import v21_common as _C
    from . import v21_common as C21

    ctx = _C.load_plane(20)
    base = ctx["df"].copy()
    targets = pd.read_parquet(VF.TARGETS_V2, columns=["session", "symbol", "close"])
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    base = base.merge(targets, on=["session", "symbol"], how="left")
    spot = pd.read_parquet(VF.SPOT_UNADJ) if VF.SPOT_UNADJ.exists() else pd.DataFrame(
        columns=["session", "symbol", "spot_close_unadj"])
    if len(spot):
        spot["session"] = pd.to_datetime(spot["session"]).dt.normalize()
        base = base.merge(spot, on=["session", "symbol"], how="left")
    else:
        base["spot_close_unadj"] = base["close"]
    return base, {}


def _attach_kev(frame: pd.DataFrame, sleeve: pd.DataFrame) -> pd.DataFrame:
    out = frame.merge(sleeve, on=["session", "symbol"], how="left")
    out["has_active_event"] = out["has_active_event"].fillna(False).astype(bool)
    out["shock_risk_flag"] = out["shock_risk_flag"].fillna(False).astype(bool)
    for c in ("score_kev_event_h5", "score_kev_event_h20"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    return out


def _diff(a, b):
    return None if a is None or b is None else a - b


def _summary(diag, eval_b, blends, book_b, book_blend, gate) -> dict[str, Any]:
    def head(book):
        return book["rows"][0] if book["rows"] else {}

    return {
        "sleeve_h20_ic": diag["h20"]["rank_ic"]["mean"],
        "sleeve_h5_ic": diag["h5"]["rank_ic"]["mean"],
        "corr_sleeve_B": diag["corr_with_B_h20"]["mean_daily_spearman"],
        "baseline_B_ic": eval_b["rank_ic"]["mean"],
        "blend_w020_ic": blends["w0.20"]["h20"]["rank_ic"]["mean"],
        "B_K15_sharpe": head(book_b).get("sharpe_net"),
        "blend_K15_sharpe": head(book_blend).get("sharpe_net"),
        "G6_PASS": gate["G6_PASS"],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = ["# Wave v2.5 - Valuation/Fundamental Sleeve Ablation", "",
             f"Plane: `2020-01-02 .. {V22.AS_OF.date()}` (strictly pre-holdout). "
             "Newey-West pinned at `maxlags = h`. Rolling 2.0yr, "
             "sigma_60-orthogonalised throughout.", ""]
    d = payload["standalone_diagnostic"]
    lines += ["## Standalone valuation sleeve diagnostic", ""]
    for h in ("h20", "h5"):
        blk = d[h]
        ic = blk["rank_ic"]
        lines.append(f"- {h}: Rank IC {ic['mean']} (NW {ic.get('newey_west_t')}), "
                     f"Q5-Q1 {blk['quintiles'].get('q5_minus_q1_bps_per_period')} bps, "
                     f"monotone {blk['quintiles'].get('staircase_monotone')}, "
                     f"rows {blk['rows']}")
    lines.append(f"- correlation with Variant B (h20): "
                 f"{d['corr_with_B_h20'].get('mean_daily_spearman')}")
    lines += ["", "Quadrant forward returns (bps):", "",
              "| quadrant | rows | 5d excess | 20d excess | 5d hit |",
              "|---|---|---|---|---|"]
    for name, row in sorted(d["quadrants"].items()):
        lines.append("| %s | %d | %s | %s | %s |" % (
            name, row["rows"],
            ("%+.1f" % row["excess_5d_bps"]) if row["excess_5d_bps"] is not None else "n/a",
            ("%+.1f" % row["excess_20d_bps"]) if row["excess_20d_bps"] is not None else "n/a",
            ("%.4f" % row["hit_5d"]) if row["hit_5d"] is not None else "n/a"))
    lines += ["", "## Ablation vs Variant B", "",
              "| config | Rank IC | NW t | neut IC | worst-Q | Q5-Q1 bps | PB10 | PB5 |",
              "|---|---|---|---|---|---|---|---|"]
    def row(name, m):
        def f(v, dd=4):
            return ("%-." + str(dd) + "f") % v if v is not None and v == v else "n/a"
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            name, f(m["rank_ic"]["mean"], 5), f(m["rank_ic"]["newey_west_t"], 2),
            f(m["factor_neutralised_ic"]["ic_mean"], 5),
            f(m["worst_quarter"]["worst_quarter_ic"]),
            f(m["quintiles"]["q5_minus_q1_bps_per_period"], 1),
            f((m["policy_top_bottom_10pct"].get("overall") or {}).get(
                "active_directional_precision")),
            f((m["policy_top_bottom_5pct"].get("overall") or {}).get(
                "active_directional_precision"))))

    row("B baseline", payload["baseline_B"])
    row("ens_h5 baseline", payload["baseline_ens_h5"])
    for w, blk in payload["blends"].items():
        row(f"B+Val w={w} h20", blk["h20"])
        row(f"B+Val w={w} h5", blk["h5"])
    if payload.get("triple_blend"):
        row("B+Val+Kev w.2/.2 h20", payload["triple_blend"]["h20"])
    lines += ["", "## Backtests (netted K15)", ""]
    for name, book in payload["backtests"].items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append("| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |")
        lines.append("|---|---|---|---|---|---|")
        for bt in book["rows"]:
            lines.append("| %s | %s | %s | %s | %s | %s |" % (
                bt["label"],
                ("%.2f%%" % (bt["net_cagr"] * 100)) if bt.get("net_cagr") is not None else "n/a",
                ("%.2f" % bt["sharpe_net"]) if bt.get("sharpe_net") is not None else "n/a",
                ("%.2f%%" % (bt["max_drawdown"] * 100)) if bt.get("max_drawdown") is not None else "n/a",
                ("%.2f" % bt["information_ratio_vs_ew_nifty200"]) if bt.get("information_ratio_vs_ew_nifty200") is not None else "n/a",
                ("%+.2f%%" % (bt["excess_cagr_vs_ew_nifty200"] * 100)) if bt.get("excess_cagr_vs_ew_nifty200") is not None else "n/a"))
        lines.append("")
    lines += ["## Gate G6", "", "```json",
              json.dumps({"bootstrap": payload["paired_bootstrap"],
                          "precision_lifts": payload["precision_lifts_w020"],
                          "gate": payload["gate_G6"]}, indent=2, default=str),
              "```", ""]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="v2.5 valuation sleeve ablation")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    payload = main()
    if args.out:
        V22.write_report(Path(args.out), payload)
    print(json.dumps(payload["summary"], indent=2, default=str))
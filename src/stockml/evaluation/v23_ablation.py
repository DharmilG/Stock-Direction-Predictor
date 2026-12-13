"""Wave v2.3 controlled ablation: Variant B (spot only) vs B + F&O features.

Same frozen setup as v2.2 Variant B - NIFTY 200, rolling 2.0-year lookback,
sigma_60 orthogonalisation, EMA5, 16 purged folds - with the surviving F&O
features added to the 43 M3 features. Evaluated three ways: the h=5 ensemble
standalone (where positioning should hit hardest), the h=20 composite the book
actually trades, and both on the full universe and on the F&O-eligible subset
alone. Promotion is judged by the pre-registered G6 gate, not by eyeballing.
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
from ..features import v23_fo_features as F23
from ..live import portfolio_live as PL
from . import v21_common as C21
from . import v21_risk_control as R21
from . import v22_common as V22
from . import v22_stack as ST

OUT_JSON = ROOT / "results" / "v23_fo_ablation_report.json"
OUT_MD = ROOT / "results" / "v23_fo_ablation_report.md"
CAP_504 = 504
BOOTSTRAP_REPS = 2000
SEED = 42


def _augment(ctx: dict[str, Any], fo_features: pd.DataFrame,
             survivors: list[str]) -> dict[str, Any]:
    """A copy of a plane context with the F&O features merged and listed."""
    df = ctx["df"].merge(
        fo_features[["session", "symbol"] + survivors + ["is_fo_eligible"]],
        on=["session", "symbol"], how="left")
    for c in survivors + ["is_fo_eligible"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    out = dict(ctx)
    out["df"] = df
    out["features"] = list(ctx["features"]) + survivors
    return out


def _composite(ctx20, ctx5, f20, f5) -> pd.DataFrame:
    """Variant B composite score (ortho + EMA5) on the h=20 evaluation rows."""
    legs = C21.champion_oof(ctx20, ctx5, f20, f5, CAP_504)
    frame = ctx20["df"].assign(score_raw=legs["champion"])[legs["mask"]].copy()
    frame = frame[frame["score_raw"].notna() & frame["y_excess"].notna()]
    frame["score_raw"] = R21.orthogonalise(frame, "score_raw")
    frame["score"] = V22.ema_smooth(frame, "score_raw", span=5)
    frame = frame[frame["score"].notna()]
    frame["sector"] = frame["symbol"].map(M65._sector_map())
    return frame.sort_values(["session", "symbol"]).reset_index(drop=True)


def _ens5(ctx5, f5) -> pd.DataFrame:
    """The h=5 ensemble leg on its own evaluation rows (no EMA, no ortho)."""
    ens = C21.oof_ensemble(ctx5, C21.H5_MODELS, f5, CAP_504)
    frame = ctx5["df"].assign(score=ens)
    frame = frame[frame["score"].notna() & frame["y_excess"].notna()]
    frame["sector"] = frame["symbol"].map(M65._sector_map())
    return frame.sort_values(["session", "symbol"]).reset_index(drop=True)


def _metrics(frame: pd.DataFrame, h: int) -> dict[str, Any]:
    ic = V22.rank_ic_block(frame, "score", h)
    return {
        "rank_ic": ic,
        "factor_neutralised_ic": V22.neutralised_block(frame, "score", h),
        "sigma_60_tilt": V22.tilt_block(frame, "score", "sigma_60", h),
        "amihud_20d_tilt": V22.tilt_block(frame, "score", "amihud_20d", h),
        "worst_quarter": V22.worst_quarter_ic(frame, "score"),
        "quintiles": V22.quintile_ladder(frame, "score"),
        "policy_top_bottom_10pct": V22.policy_metrics(frame, "score", 0.10),
        "policy_top_bottom_5pct": V22.policy_metrics(frame, "score", 0.05),
        "rows": int(len(frame)), "sessions": int(frame["session"].nunique()),
    }


def _book(frame: pd.DataFrame, bench: dict[str, pd.Series],
          labels: tuple[str, ...]) -> dict[str, Any]:
    """Run the requested netted configurations for one frame."""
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
    baskets15 = ST.capped_baskets(engine["frame"], 15, False, relaxed)
    tgt15 = M65.netted_tranche_targets(baskets15, dates, 20)
    configs: list[tuple[str, dict, Any]] = []
    if "netted_K15_1.0x" in labels:
        configs.append(("netted_K15_1.0x", tgt15, B.CostCfg(1.0, B.REF_PORTFOLIO_INR)))
    if "netted_K15_1.5x" in labels:
        configs.append(("netted_K15_1.5x", tgt15, B.CostCfg(1.5, B.REF_PORTFOLIO_INR)))
    if "netted_K15_delay1" in labels:
        delayed = {dates[min(i + 1, len(dates) - 1)]: v
                   for i, (_d, v) in enumerate(sorted(tgt15.items()))}
        configs.append(("netted_K15_delay1", delayed, B.CostCfg(1.0, B.REF_PORTFOLIO_INR)))
    if "long_short_decile_1.0x" in labels:
        bls = M65.baskets(engine["frame"], "score", 0, "long_short")
        configs.append(("long_short_decile_1.0x",
                        M65.netted_tranche_targets(bls, dates, 20, gross=2.0),
                        B.CostCfg(1.0, B.REF_PORTFOLIO_INR)))
    rows = []
    for label, tgt, cost in configs:
        daily = M65.netted_engine(tgt, engine, cost)
        rows.append(ST._summarise(daily, label, bench))
    return {"rows": rows, "sector_cap_relaxed_dates": int(relaxed[0])}


def _paired_bootstrap(ic_a: np.ndarray, ic_b: np.ndarray, reps: int = BOOTSTRAP_REPS
                      ) -> dict[str, Any]:
    """Paired date-bootstrap of the Rank IC difference (B+FO minus B)."""
    n = min(len(ic_a), len(ic_b))
    if n < 30:
        return {"delta_ic": None, "p_value": None, "n_dates": int(n)}
    a, b = np.asarray(ic_a[:n], dtype=float), np.asarray(ic_b[:n], dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(a), size=(reps, len(a)))
    deltas = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    return {"delta_ic": float(b.mean() - a.mean()),
            "p_value": float((1 + int((deltas <= 0).sum())) / (reps + 1)),
            "ci_2.5": float(np.quantile(deltas, 0.025)),
            "ci_97.5": float(np.quantile(deltas, 0.975)),
            "n_dates": int(len(a)), "reps": int(reps)}


def _gate(boot: dict[str, Any], lift10: float | None, lift5: float | None,
          sharpe_base: float | None, sharpe_fo: float | None) -> dict[str, Any]:
    delta_ok = (boot.get("delta_ic") is not None and boot["delta_ic"] >= 0.004
                and boot.get("p_value") is not None and boot["p_value"] < 0.05)
    lift = max([v for v in (lift10, lift5) if v is not None], default=None)
    sharpe_ok = (sharpe_base is not None and sharpe_fo is not None
                 and sharpe_fo >= sharpe_base)
    precision_ok = lift is not None and lift >= 0.01 and sharpe_ok
    return {"delta_ic_at_least_0.004_and_p_lt_0.05": bool(delta_ok),
            "precision_lift_at_least_1pp_with_sharpe_held": bool(precision_ok),
            "precision_lift": lift, "sharpe_non_degraded": bool(sharpe_ok),
            "G6_PASS": bool(delta_ok or precision_ok),
            "rule": ("Rank IC delta >= +0.004 with paired-bootstrap p < 0.05, OR a "
                     "PB10/PB5 precision lift >= +1.0 pp with non-degraded "
                     "post-cost Sharpe")}


def main() -> dict[str, Any]:
    guard = V22.audit_touch_log()
    started = datetime.now(timezone.utc).isoformat()

    base_frame, _meta = F23.build_fo_frame()
    fo_features = F23.build(base_frame)
    survivors, dropped = F23.prune_correlated(fo_features, F23.RAW_FO_FEATURES)
    univ = F23.univariate_ic(fo_features, survivors)
    quadrants = F23.quadrant_returns(fo_features)
    proof = F23.truncation_proof(base_frame, sample_sessions=4)

    ctx20 = C21.load_plane(20)
    ctx5 = C21.load_plane(5)
    f20 = C21.folds(ctx20["sessions"], 20)
    f5 = C21.folds(ctx5["sessions"], 5)
    ctx20fo = _augment(ctx20, fo_features, survivors)
    ctx5fo = _augment(ctx5, fo_features, survivors)

    comp_b = _composite(ctx20, ctx5, f20, f5)
    comp_fo = _composite(ctx20fo, ctx5fo, f20, f5)
    # EW500 comes from the v2.2 plane's own opens, not from the 200 frame
    frame500 = V22.load_plane_v22(20)["df"]
    bench = ST.benchmarks(comp_b, frame500)
    ens_b = _ens5(ctx5, f5)
    ens_fo = _ens5(ctx5fo, f5)
    for fr in (comp_b, comp_fo, ens_b, ens_fo):
        if "is_fo_eligible" not in fr.columns:
            look = fo_features.set_index(["session", "symbol"])["is_fo_eligible"]
            key = pd.MultiIndex.from_arrays([fr["session"], fr["symbol"]])
            fr["is_fo_eligible"] = key.map(look).astype(float)

    def fo_only(fr: pd.DataFrame) -> pd.DataFrame:
        return fr[fr["is_fo_eligible"] == 1.0].copy()

    book_labels = ("netted_K15_1.0x", "netted_K15_1.5x", "netted_K15_delay1",
                   "long_short_decile_1.0x")
    blocks: dict[str, Any] = {}
    for name, frame, h in (("h20_composite_B", comp_b, 20),
                           ("h20_composite_BFO", comp_fo, 20),
                           ("h5_standalone_B", ens_b, 5),
                           ("h5_standalone_BFO", ens_fo, 5)):
        entry: dict[str, Any] = {"full": _metrics(frame, h),
                                 "fo_only": _metrics(fo_only(frame), h)}
        blocks[name] = entry

    bt_b = _book(comp_b, bench, book_labels)
    bt_fo = _book(comp_fo, bench, book_labels)
    bt_b_fo = _book(fo_only(comp_b), bench, ("netted_K15_1.0x",))
    bt_fo_fo = _book(fo_only(comp_fo), bench, ("netted_K15_1.0x",))

    ic_b, _ = V22.daily_ic_series(comp_b, "score")
    ic_fo, _ = V22.daily_ic_series(comp_fo, "score")
    boot = _paired_bootstrap(ic_b, ic_fo)

    def prec(block: dict[str, Any], key: str) -> float | None:
        return ((block.get(key) or {}).get("overall") or {}).get(
            "active_directional_precision")

    lift10 = _diff(prec(blocks["h20_composite_BFO"]["full"], "policy_top_bottom_10pct"),
                   prec(blocks["h20_composite_B"]["full"], "policy_top_bottom_10pct"))
    lift5 = _diff(prec(blocks["h20_composite_BFO"]["full"], "policy_top_bottom_5pct"),
                  prec(blocks["h20_composite_B"]["full"], "policy_top_bottom_5pct"))
    def sharpe(book: dict[str, Any]) -> float | None:
        for row in book["rows"]:
            if row["label"] == "netted_K15_1.0x":
                return row.get("sharpe_net")
        return None

    gate = _gate(boot, lift10, lift5, sharpe(bt_b), sharpe(bt_fo))

    payload = {
        "schema": "v23-fo-ablation-v1",
        "generated_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "guardrails": {"holdout_touches_lines": guard["lines"],
                       "m67_entries": guard["m67_entries"]},
        "fo_features": {
            "raw": F23.RAW_FO_FEATURES, "survivors": survivors,
            "pruned": dropped, "univariate_ic": univ,
            "quadrants": quadrants, "truncation": proof,
        },
        "evaluations": blocks,
        "backtests": {"B_full": bt_b, "BFO_full": bt_fo,
                      "B_fo_only": bt_b_fo, "BFO_fo_only": bt_fo_fo},
        "paired_bootstrap": boot,
        "gate_G6": gate,
        "precision_lifts": {"PB10": lift10, "PB5": lift5},
        "summary": _summary(blocks, bt_b, bt_fo, gate),
    }
    V22.write_report(OUT_JSON, payload)
    OUT_MD.write_text(render_markdown(payload), encoding="utf-8")
    return payload


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _summary(blocks, bt_b, bt_fo, gate) -> dict[str, Any]:
    def pick(block, *path):
        cur = block
        for p in path:
            cur = (cur or {}).get(p)
        return cur

    def sharpe(book):
        for row in book["rows"]:
            if row["label"] == "netted_K15_1.0x":
                return row.get("sharpe_net"), row.get("net_cagr")
        return None, None

    out = {}
    for name, block in blocks.items():
        full = block["full"]
        out[name] = {
            "rank_ic": full["rank_ic"]["mean"],
            "newey_west_t": full["rank_ic"]["newey_west_t"],
            "neutralised_ic": full["factor_neutralised_ic"]["ic_mean"],
            "worst_quarter_ic": full["worst_quarter"]["worst_quarter_ic"],
            "q5_minus_q1_bps": full["quintiles"]["q5_minus_q1_bps_per_period"],
            "pb10_precision": pick(full, "policy_top_bottom_10pct", "overall",
                                   "active_directional_precision"),
            "pb5_precision": pick(full, "policy_top_bottom_5pct", "overall",
                                  "active_directional_precision"),
            "fo_only_rank_ic": block["fo_only"]["rank_ic"]["mean"],
        }
    sb, cb = sharpe(bt_b)
    sf, cf = sharpe(bt_fo)
    out["_book"] = {"B_K15_sharpe": sb, "B_K15_cagr": cb,
                    "BFO_K15_sharpe": sf, "BFO_K15_cagr": cf}
    out["_gate_G6"] = gate["G6_PASS"]
    return out


def render_markdown(payload: dict[str, Any]) -> str:
    lines = ["# Wave v2.3 - NSE F&O Positioning Pillar: Ablation vs Variant B", "",
             f"Plane: `2020-01-02 .. {V22.AS_OF.date()}` (strictly pre-holdout). "
             "Newey-West pinned at `maxlags = h`. Rolling 2.0yr lookback, "
             "sigma_60-orthogonalised, EMA5 throughout.", ""]
    fj = payload["fo_features"]
    lines += ["## F&O features", "",
              f"Survivors after |rho| > 0.85 pruning: {', '.join(fj['survivors'])}",
              f"Pruned: {fj['pruned'] or 'none'}",
              f"Truncation proof: worst |diff| = {fj['truncation']['worst_abs_diff']} "
              f"(tol {fj['truncation']['tolerance']}) -> "
              f"{'PASS' if fj['truncation']['passes'] else 'FAIL'}", "",
              "Quadrant forward returns (bps):", "",
              "| quadrant | rows | 5d excess | 20d excess | 5d hit |",
              "|---|---|---|---|---|"]
    for name, row in sorted(fj["quadrants"].items()):
        lines.append("| %s | %d | %s | %s | %s |" % (
            name, row["rows"],
            ("%+.1f" % row["excess_5d_bps"]) if row["excess_5d_bps"] is not None else "n/a",
            ("%+.1f" % row["excess_20d_bps"]) if row["excess_20d_bps"] is not None else "n/a",
            ("%.4f" % row["hit_5d"]) if row["hit_5d"] is not None else "n/a"))
    lines += ["", "## Ablation (full NIFTY 200)", "",
              "| config | Rank IC | NW t | neut IC | worst-Q IC | Q5-Q1 bps | PB10 | PB5 |",
              "|---|---|---|---|---|---|---|---|"]
    for name, block in payload["evaluations"].items():
        m = block["full"]
        def f(v, d=4):
            return ("%-." + str(d) + "f") % v if v is not None and v == v else "n/a"
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            name, f(m["rank_ic"]["mean"], 5), f(m["rank_ic"]["newey_west_t"], 2),
            f(m["factor_neutralised_ic"]["ic_mean"], 5),
            f(m["worst_quarter"]["worst_quarter_ic"]),
            f(m["quintiles"]["q5_minus_q1_bps_per_period"], 1),
            f(((m["policy_top_bottom_10pct"].get("overall") or {}).get(
                "active_directional_precision"))),
            f(((m["policy_top_bottom_5pct"].get("overall") or {}).get(
                "active_directional_precision")))))
    lines += ["", "## F&O-only subset Rank IC", ""]
    for name, block in payload["evaluations"].items():
        lines.append("- %s: %s (NW %s)" % (
            name, block["fo_only"]["rank_ic"]["mean"],
            block["fo_only"]["rank_ic"].get("newey_west_t")))
    lines += ["", "## Backtests (netted K15)", ""]
    for name in ("B_full", "BFO_full", "B_fo_only", "BFO_fo_only"):
        lines.append(f"### {name}")
        lines.append("")
        lines.append("| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |")
        lines.append("|---|---|---|---|---|---|")
        for bt in payload["backtests"][name]["rows"]:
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
                          "precision_lifts": payload["precision_lifts"],
                          "gate": payload["gate_G6"]}, indent=2, default=str),
              "```", ""]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="v2.3 F&O ablation vs Variant B")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    payload = main()
    if args.out:
        V22.write_report(Path(args.out), payload)
    print(json.dumps(payload["summary"], indent=2, default=str))
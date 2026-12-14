"""Wave v2.4 ablation: standalone Kev sleeve, shock veto, top-level blend.

Graded in the order the architecture demands: the sleeve is first judged on its
own, on event-active stock-days only, where a sparse signal can actually be
seen. Only then is it blended - at the top sleeve level, on event-active rows
only, so non-event rows keep a pure Variant B score and cannot be diluted.

Gate G6 (promotion bar): paired date-bootstrap delta IC >= +0.004 with p < 0.05,
OR a PB10/PB5 precision lift >= +1.0 pp with non-degraded Sharpe, OR a meaningful
worst-quarter / MaxDD improvement from the shock veto with Sharpe held.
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
from ..features import v24_kev_sleeve as SL
from . import v21_common as C21
from . import v21_risk_control as R21
from . import v22_common as V22
from . import v22_stack as ST

OUT_JSON = ROOT / "results" / "v24_kev_ablation_report.json"
OUT_MD = ROOT / "results" / "v24_kev_ablation_report.md"
CAP_504 = 504
BLEND_WEIGHTS = (0.10, 0.20)
BOOTSTRAP_REPS = 2000
SEED = 42


# --------------------------------------------------------------------------- #
# frames
# --------------------------------------------------------------------------- #
def _variant_b(ctx20, ctx5, f20, f5) -> pd.DataFrame:
    legs = C21.champion_oof(ctx20, ctx5, f20, f5, CAP_504)
    frame = ctx20["df"].assign(score_raw=legs["champion"],
                               ens_h5_raw=legs["ens_3m_h5"])[legs["mask"]].copy()
    frame = frame[frame["score_raw"].notna() & frame["y_excess"].notna()]
    frame["score_raw"] = R21.orthogonalise(frame, "score_raw")
    frame["score"] = V22.ema_smooth(frame, "score_raw", span=5)
    frame = frame[frame["score"].notna()].copy()
    frame["sector"] = frame["symbol"].map(M65._sector_map())
    return frame.sort_values(["session", "symbol"]).reset_index(drop=True)


def _attach_sleeve(frame: pd.DataFrame, sleeve: pd.DataFrame) -> pd.DataFrame:
    out = frame.merge(sleeve, on=["session", "symbol"], how="left")
    out["has_active_event"] = out["has_active_event"].fillna(False).astype(bool)
    out["shock_risk_flag"] = out["shock_risk_flag"].fillna(False).astype(bool)
    for c in ("score_kev_event_h5", "score_kev_event_h20"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    return out


def blend(frame: pd.DataFrame, base_col: str, kev_col: str, w: float,
          active_col: str = "has_active_event") -> pd.Series:
    """Top-level blend on event-active rows only; pure base everywhere else.

    Both legs are z-scored cross-sectionally per date (the Kev leg within the
    event-active subset, since it is undefined elsewhere). A non-event row
    returns the base score *exactly*, which is the zero-dilution property the
    architecture rule exists to guarantee.
    """
    base = pd.to_numeric(frame[base_col], errors="coerce")
    kev = pd.to_numeric(frame[kev_col], errors="coerce")
    codes, _ = C21.M.date_codes(frame["session"].to_numpy())
    z_base = C21.M.xs_zscore(base.fillna(0.0).to_numpy(dtype=float), codes)
    series = pd.Series(z_base, index=frame.index)
    blended = base.copy()
    active = frame[active_col].fillna(False).astype(bool)
    if active.any():
        sub = frame[active]
        codes_sub, _ = C21.M.date_codes(sub["session"].to_numpy())
        z_kev = C21.M.xs_zscore(
            pd.to_numeric(sub[kev_col], errors="coerce").fillna(0.0).to_numpy(dtype=float),
            codes_sub)
        zb = series[active].to_numpy(dtype=float)
        blended.loc[active] = (1.0 - w) * zb + w * z_kev
    return blended


# --------------------------------------------------------------------------- #
# diagnostics + evaluation
# --------------------------------------------------------------------------- #
def sleeve_diagnostic(frame: pd.DataFrame, sleeve: pd.DataFrame) -> dict[str, Any]:
    """Standalone sleeve grading on event-active stock-days, plus shock flag."""
    out: dict[str, Any] = {}
    active = frame[frame["has_active_event"]].copy()
    for h, col in ((5, "score_kev_event_h5"), (20, "score_kev_event_h20")):
        sub = active.copy()
        sub["y_excess_h"] = sub[f"y_excess_h{h}"] if f"y_excess_h{h}" in sub else sub["y_excess"]
        # the frame's y_excess is already the h=20 target; rebuild per horizon
        out[f"h{h}"] = _sleeve_ic(active, col, h)
    flagged = frame[frame["shock_risk_flag"]]
    clean = frame[~frame["shock_risk_flag"]]
    out["shock_flag"] = {
        "flagged_rows": int(len(flagged)), "clean_rows": int(len(clean)),
        "flagged_excess_5d_bps": _mean_bps(flagged, "y_excess_h5"),
        "clean_excess_5d_bps": _mean_bps(clean, "y_excess_h5"),
        "flagged_excess_20d_bps": _mean_bps(flagged, "y_excess"),
        "clean_excess_20d_bps": _mean_bps(clean, "y_excess"),
        "flagged_hit_5d": _hit(flagged, "y_excess_h5"),
        "clean_hit_5d": _hit(clean, "y_excess_h5"),
        "flagged_hit_20d": _hit(flagged, "y_excess"),
        "clean_hit_20d": _hit(clean, "y_excess"),
    }
    return out


def _mean_bps(frame: pd.DataFrame, col: str) -> float | None:
    if col not in frame.columns or not len(frame):
        return None
    v = pd.to_numeric(frame[col], errors="coerce").dropna()
    return float(v.mean() * 1e4) if len(v) else None


def _hit(frame: pd.DataFrame, col: str) -> float | None:
    if col not in frame.columns or not len(frame):
        return None
    v = pd.to_numeric(frame[col], errors="coerce").dropna()
    return float((v > 0).mean()) if len(v) else None


def _sleeve_ic(active: pd.DataFrame, col: str, h: int) -> dict[str, Any]:
    """Rank IC of the sleeve score on event-active rows only, NW pinned at h."""
    target = f"y_excess_h{h}" if f"y_excess_h{h}" in active.columns else "y_excess"
    # select first, rename second: the frame already carries an h=20 y_excess, so
    # renaming y_excess_h5 onto it would create a duplicate column
    sub = active[["session", "symbol", col, target]].rename(
        columns={target: "y_excess_target"}).copy()
    ic = V22.rank_ic_block(sub, col, h, target="y_excess_target")
    ladder = V22.quintile_ladder(
        sub.rename(columns={"y_excess_target": "y_excess"}), col)
    return {"rank_ic": ic, "quintiles": ladder, "rows": int(len(active)),
            "sessions": int(active["session"].nunique())}


def _metrics(frame: pd.DataFrame, score: str, h: int) -> dict[str, Any]:
    work = frame.copy()
    work["score_eval"] = work[score]
    ic = V22.rank_ic_block(work, "score_eval", h)
    return {
        "rank_ic": ic,
        "factor_neutralised_ic": V22.neutralised_block(work, "score_eval", h),
        "worst_quarter": V22.worst_quarter_ic(work, "score_eval"),
        "quintiles": V22.quintile_ladder(work, "score_eval"),
        "policy_top_bottom_10pct": V22.policy_metrics(work, "score_eval", 0.10),
        "policy_top_bottom_5pct": V22.policy_metrics(work, "score_eval", 0.05),
        "rows": int(len(work)), "sessions": int(work["session"].nunique()),
    }


def _book(frame: pd.DataFrame, bench: dict[str, pd.Series], score: str,
          veto_flag: bool = False) -> dict[str, Any]:
    work = frame.rename(columns={"session": "date"}).copy()
    work["score"] = work[score]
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
    baskets = _baskets(engine["frame"], 15, veto_flag, relaxed)
    tgt = M65.netted_tranche_targets(baskets, dates, 20)
    rows = []
    for label, mult, size in (("netted_K15_1.0x", 1.0, B.REF_PORTFOLIO_INR),
                              ("netted_K15_1.5x", 1.5, B.REF_PORTFOLIO_INR)):
        daily = M65.netted_engine(tgt, engine, B.CostCfg(mult, size))
        rows.append(ST._summarise(daily, label, bench))
    delayed = {dates[min(i + 1, len(dates) - 1)]: v
               for i, (_d, v) in enumerate(sorted(tgt.items()))}
    daily = M65.netted_engine(delayed, engine, B.CostCfg(1.0, B.REF_PORTFOLIO_INR))
    rows.append(ST._summarise(daily, "netted_K15_delay1", bench))
    return {"rows": rows, "sector_cap_relaxed_dates": int(relaxed[0])}


def _baskets(frame: pd.DataFrame, top_k: int, veto_flag: bool,
             relaxed: list[int]) -> dict[pd.Timestamp, dict[str, float]]:
    from ..live import portfolio_live as PL

    work = frame.copy()
    if veto_flag and "shock_risk_flag" in work.columns:
        work = work[~work["shock_risk_flag"].fillna(False).astype(bool)]
    return ST.capped_baskets(work, top_k, False, relaxed)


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
    ctx20 = C21.load_plane(20)
    ctx5 = C21.load_plane(5)
    f20 = C21.folds(ctx20["sessions"], 20)
    f5 = C21.folds(ctx5["sessions"], 5)
    base = _variant_b(ctx20, ctx5, f20, f5)

    sleeve = SL.build_from_ledger(ctx20["sessions"])
    frame = _attach_sleeve(base, sleeve)
    # h=5 targets for the standalone leg diagnostic
    t5 = ctx5["df"][["session", "symbol", "y_excess", "y_cls3"]].rename(
        columns={"y_excess": "y_excess_h5", "y_cls3": "y_cls3_h5"})
    frame = frame.merge(t5, on=["session", "symbol"], how="left")

    bench = ST.benchmarks(frame, V22.load_plane_v22(20)["df"])
    diagnostic = sleeve_diagnostic(frame, sleeve)

    blends: dict[str, Any] = {}
    # the h=5 test blends the h=5 ensemble leg against h=5 targets, not the
    # composite against h=20 targets at a different lag count
    frame_h5 = frame.drop(columns=["y_excess", "y_cls3"]).rename(
        columns={"y_excess_h5": "y_excess", "y_cls3_h5": "y_cls3"})
    eval_ens5 = _metrics(frame_h5.assign(score_eval=frame_h5["ens_h5_raw"]),
                         "score_eval", 5)
    for w in BLEND_WEIGHTS:
        blended20 = blend(frame, "score", "score_kev_event_h20", w)
        blended5 = blend(frame_h5, "ens_h5_raw", "score_kev_event_h5", w)
        blends[f"w{w:.2f}"] = {
            "h20": _metrics(frame.assign(score_eval=blended20), "score_eval", 20),
            "h5": _metrics(frame_h5.assign(score_eval=blended5), "score_eval", 5),
            "score20": blended20, "score5": blended5,
        }

    eval_b = _metrics(frame.assign(score_eval=frame["score"]), "score_eval", 20)
    book_b = _book(frame.assign(score=frame["score"]), bench, "score", veto_flag=False)
    book_veto = _book(frame.assign(score=frame["score"]), bench, "score", veto_flag=True)
    book_blend = _book(frame.assign(score=blends["w0.20"]["score20"]), bench,
                       "score", veto_flag=False)

    ic_b, _ = V22.daily_ic_series(frame.assign(score_eval=frame["score"]),
                                  "score_eval")
    ic_blend, _ = V22.daily_ic_series(
        frame.assign(score_eval=blends["w0.20"]["score20"]), "score_eval")
    boot = _paired_bootstrap(ic_b, ic_blend)

    def prec(m: dict[str, Any], key: str) -> float | None:
        return ((m.get(key) or {}).get("overall") or {}).get(
            "active_directional_precision")

    lift10 = _diff(prec(blends["w0.20"]["h20"], "policy_top_bottom_10pct"),
                   prec(eval_b, "policy_top_bottom_10pct"))
    lift5 = _diff(prec(blends["w0.20"]["h20"], "policy_top_bottom_5pct"),
                  prec(eval_b, "policy_top_bottom_5pct"))

    def head(book: dict[str, Any]) -> dict[str, Any]:
        return book["rows"][0] if book["rows"] else {}

    veto_dd_gain = _diff(head(book_veto).get("max_drawdown"), head(book_b).get("max_drawdown"))
    veto_worstq_gain = _diff(
        blends["w0.20"]["h20"]["worst_quarter"]["worst_quarter_ic"],
        eval_b["worst_quarter"]["worst_quarter_ic"])
    sharpe_ok = (head(book_blend).get("sharpe_net") is not None
                 and head(book_b).get("sharpe_net") is not None
                 and head(book_blend)["sharpe_net"] >= head(book_b)["sharpe_net"])
    veto_ok = ((veto_dd_gain is not None and veto_dd_gain >= 0.01)
               or (veto_worstq_gain is not None and veto_worstq_gain >= 0.01))
    delta_ok = (boot.get("delta_ic") is not None and boot["delta_ic"] >= 0.004
                and boot.get("p_value") is not None and boot["p_value"] < 0.05)
    prec_ok = (max([v for v in (lift10, lift5) if v is not None], default=None) or -1) >= 0.01 \
        and sharpe_ok
    gate = {
        "delta_ic_pass": bool(delta_ok),
        "precision_pass": bool(prec_ok),
        "veto_pass": bool(veto_ok and sharpe_ok),
        "G6_PASS": bool(delta_ok or prec_ok or (veto_ok and sharpe_ok)),
        "veto_maxdd_gain": veto_dd_gain,
        "veto_worst_quarter_gain": veto_worstq_gain,
        "sharpe_non_degraded": bool(sharpe_ok),
        "rule": ("paired-bootstrap delta IC >= +0.004 with p < 0.05, OR PB10/PB5 "
                 "precision lift >= +1.0 pp with Sharpe held, OR a meaningful "
                 "worst-quarter/MaxDD improvement from the shock veto with "
                 "Sharpe held"),
    }

    for wkey in blends:
        blends[wkey].pop("score20", None)
        blends[wkey].pop("score5", None)

    payload = {
        "schema": "v24-kev-ablation-v1",
        "generated_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "guardrails": {"holdout_touches_lines": guard["lines"],
                       "m67_entries": guard["m67_entries"]},
        "sleeve_diagnostic": diagnostic,
        "baseline_B": eval_b,
        "baseline_ens_h5": eval_ens5,
        "blends": blends,
        "backtests": {"B": book_b, "B_plus_veto": book_veto, "B_plus_blend_w020": book_blend},
        "paired_bootstrap": boot,
        "precision_lifts_w020": {"PB10": lift10, "PB5": lift5},
        "gate_G6": gate,
        "summary": _summary(diagnostic, eval_b, blends, book_b, book_blend, gate),
    }
    V22.write_report(OUT_JSON, payload)
    OUT_MD.write_text(render_markdown(payload), encoding="utf-8")
    return payload


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _summary(diagnostic, eval_b, blends, book_b, book_blend, gate) -> dict[str, Any]:
    def head(book):
        return book["rows"][0] if book["rows"] else {}

    return {
        "sleeve_h5_ic": (((diagnostic.get("h5") or {}).get("rank_ic") or {}).get("mean")),
        "sleeve_h20_ic": (((diagnostic.get("h20") or {}).get("rank_ic") or {}).get("mean")),
        "baseline_B_ic": eval_b["rank_ic"]["mean"],
        "blend_w020_ic": blends["w0.20"]["h20"]["rank_ic"]["mean"],
        "B_K15_sharpe": head(book_b).get("sharpe_net"),
        "blend_K15_sharpe": head(book_blend).get("sharpe_net"),
        "G6_PASS": gate["G6_PASS"],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = ["# Wave v2.4 - Kev Event Sleeve Ablation", "",
             f"Plane: `2020-01-02 .. {V22.AS_OF.date()}` (strictly pre-holdout). "
             "Newey-West pinned at `maxlags = h`.", ""]
    d = payload["sleeve_diagnostic"]
    lines += ["## Standalone sleeve diagnostic (event-active rows only)", ""]
    for h in ("h5", "h20"):
        ic = (d.get(h) or {}).get("rank_ic") or {}
        q = ((d.get(h) or {}).get("quintiles") or {})
        lines.append(f"- {h}: Rank IC {ic.get('mean')} (NW {ic.get('newey_west_t')}), "
                     f"Q5-Q1 {q.get('q5_minus_q1_bps_per_period')} bps, "
                     f"rows {(d.get(h) or {}).get('rows')}")
    sf = d.get("shock_flag") or {}
    lines.append(f"- Shock flag: {sf.get('flagged_rows')} flagged rows; "
                 f"5d excess flagged {sf.get('flagged_excess_5d_bps')} vs clean "
                 f"{sf.get('clean_excess_5d_bps')} bps; 20d flagged "
                 f"{sf.get('flagged_excess_20d_bps')} vs clean {sf.get('clean_excess_20d_bps')} bps")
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

    row("B (baseline)", payload["baseline_B"])
    for w, blk in payload["blends"].items():
        row(f"B+Kev w={w} h20", blk["h20"])
        row(f"B+Kev w={w} h5", blk["h5"])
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
    ap = argparse.ArgumentParser(description="v2.4 Kev sleeve ablation")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    payload = main()
    if args.out:
        V22.write_report(Path(args.out), payload)
    print(json.dumps(payload["summary"], indent=2, default=str))
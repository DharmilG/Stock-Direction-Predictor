"""M8: Variant B post-holdout diagnostic (2025-12-01 .. 2026-11-03).

This is the one module authorised to read the post-2025-12-01 era for
Variant B, and it does so as a TRANSPARENT DIAGNOSTIC, not a virgin
confirmation: the era was already spent once by Variant A's sealed M6.7 run.
The output is labelled `POST_HOLDOUT_DIAGNOSTIC_NON_VIRGIN` everywhere it
appears, the touch is logged (23 -> 24 lines, purpose
`variant_b_post_holdout_diagnostic`), and nothing here may change a frozen
definition in `config/champion_v22b.yaml` - there is no tuning, no retry
shopping and no re-freezing based on these numbers.

Protocol: the exact M6.7 four-fold quarterly walk-forward (63-session
holdout folds, `h + 5` purge on BOTH boundaries, 0 boundary-overlap
violations required before any scoring), with Variant B's own definition on
each fold: rolling 2.0-year (504-session) training lookback, the frozen
43-feature set, 0.70*z(ridge_h20) + 0.30*z(ens_3m_h5), daily sigma_60
orthogonalisation, then a strictly backward 5-day EMA seeded from Variant
B's own final 20 pre-holdout OOF days (the M6.7 seeding construction,
mirrored). The book is sized with M7's alternating-projection caps
(10% stock / 25% sector) exactly as the v2.2 OOF comparison did; the sealed
Variant A numbers it is printed beside used the frozen M6.6 sizer, and that
difference is disclosed wherever the two books are compared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..backtest import v2_backtest as B
from ..evaluation import v21_common as C21
from ..evaluation import v21_risk_control as R21
from ..evaluation import v22_common as V22
from ..evaluation import v22_stack as STACK
from ..evaluation import v2_holdout as H67
from ..models import v2_train_m65 as T65

OUT_JSON = ROOT / "results" / "v22b_post_holdout_diag.json"
OUT_MD = ROOT / "results" / "v22b_post_holdout_diag.md"
TOUCHES = ROOT / "results" / "holdout_touches.jsonl"
VERDICT_A = ROOT / "results" / "v2_holdout_verdict.json"
CHAMPION_B_CFG = ROOT / "config" / "champion_v22b.yaml"
CHAMPION_A_CFG = ROOT / "config" / "champion_v2.yaml"
HOLDOUT_PRED_A = ROOT / "data" / "v2" / "holdout_predictions_champion.parquet"

STATUS = "POST_HOLDOUT_DIAGNOSTIC_NON_VIRGIN"
PURPOSE = "variant_b_post_holdout_diagnostic"
CAP_SESSIONS = 504                       # rolling 2.0 years, Variant B frozen
EMA_SPAN = 5
EMA_SEED_SESSIONS = 20
HOLDOUT_START = H67.HOLDOUT_START

# the same 3-month blocks the sealed M6.7 quarterly breakdown used
QUARTER_BINS = {
    "Q1 Dec25-Feb26": ("2025-12-01", "2026-02-28"),
    "Q2 Mar-May26": ("2026-03-01", "2026-05-31"),
    "Q3 Jun-Aug26": ("2026-06-01", "2026-08-31"),
    "Q4 Sep-Nov26": ("2026-09-01", "2026-11-30"),
}


# --------------------------------------------------------------------------- #
# touch discipline (23 -> 24, exactly once)
# --------------------------------------------------------------------------- #
def touch_lines() -> list[dict[str, Any]]:
    return [json.loads(x) for x in
            TOUCHES.read_text(encoding="utf-8").strip().split("\n") if x.strip()]


def ensure_touch(rows_touched: int, span: list[str]) -> dict[str, Any]:
    """Append the single diagnostic touch if it has not been logged yet.

    A rerun after a crash finds the entry already present and does not append
    a second one: the era is spent once, transparently, and the log proves it.
    """
    lines = touch_lines()
    if any(e.get("purpose") == PURPOSE for e in lines):
        return {"lines_before": len(lines), "lines_after": len(lines),
                "appended": False}
    if len(lines) != 23:
        raise RuntimeError(
            f"holdout_touches.jsonl has {len(lines)} lines and no "
            f"{PURPOSE} entry; expected exactly 23 before the diagnostic")
    entry = {
        "date": datetime.now(timezone.utc).isoformat(),
        "track": "HOLDOUT",
        "phase": "M8",
        "purpose": PURPOSE,
        "status": STATUS,
        "description": ("Variant B (champion_v22b: NIFTY 200, rolling 2.0yr, "
                        "sigma_60-orthogonalised, EMA5, 43 M3 features, M7 "
                        "10%/25% caps) post-holdout diagnostic over "
                        "2025-12-01..2026-11-03 under the M6.7 four-fold "
                        "quarterly walk-forward protocol. NON-VIRGIN: the era "
                        "was spent by Variant A's sealed M6.7 run; this "
                        "changes no frozen definition and authorises no tuning"),
        "champion_config_sha256": hashlib.sha256(CHAMPION_B_CFG.read_bytes()).hexdigest(),
        "champion_config": "config/champion_v22b.yaml",
        "variant_a_config_sha256": hashlib.sha256(CHAMPION_A_CFG.read_bytes()).hexdigest(),
        "rows_touched": int(rows_touched),
        "holdout_span": span,
        "artifact_ref": "results/v22b_post_holdout_diag.json",
    }
    with TOUCHES.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return {"lines_before": len(lines), "lines_after": len(lines) + 1,
            "appended": True}


# --------------------------------------------------------------------------- #
# capped fold training (Variant B's rolling lookback)
# --------------------------------------------------------------------------- #
def capped_train_bounds(fold: dict[str, Any], cap_sessions: int) -> tuple[int, int]:
    """Last `cap_sessions` of the fold's inner-train slice, as in v2.2."""
    lo, hi = fold["inner_train"]
    return max(int(lo), int(hi) - int(cap_sessions)), int(hi)


def fit_fold_capped(fold: dict[str, Any], ctx: dict[str, Any], model: str,
                    cap_sessions: int = CAP_SESSIONS) -> tuple[pd.DataFrame, dict]:
    """Train one model on the capped slice and score the holdout fold."""
    df = ctx["df"]
    lo, train_end = capped_train_bounds(fold, cap_sessions)
    span = lambda part: df[(df["sess_pos"] >= part[0]) & (df["sess_pos"] < part[1])]
    tr = df[(df["sess_pos"] >= lo) & (df["sess_pos"] < train_end)]
    va, te = span(fold["inner_val"]), span(fold["holdout_fold"])
    if tr.empty or va.empty or te.empty:
        raise RuntimeError(f"empty capped slice for h={ctx['horizon']} fold "
                           f"{fold['fold_id']}")
    capped_fold = dict(fold)
    capped_fold["inner_train"] = (lo, train_end)
    if model == "ridge":
        res = T65.fit_ridge(tr, va, ctx, ctx["features"], "ridge")
    elif model == "lgbm_huber":
        res = T65.fit_lgbm(tr, va, ctx, ctx["features"], T65.LGBM_H5, [],
                           capped_fold, "lgbm_huber")
    elif model == "catboost_huber":
        res = T65.fit_xgb(tr, va, ctx, ctx["features"], [], capped_fold,
                          "catboost_huber")
    else:
        raise ValueError(model)
    pred = np.asarray(res["predict"](te), dtype=float)
    part = pd.DataFrame({"session": te["session"].to_numpy(),
                         "symbol": te["symbol"].to_numpy(),
                         "fold_id": fold["fold_id"],
                         f"score_{model}": pred,
                         "y_reg": te["y_reg"].to_numpy(dtype=float),
                         "y_excess": te["y_excess"].to_numpy(dtype=float),
                         "y_rank_bin": te["y_rank_bin"].to_numpy(dtype=float)})
    diag = {"best_iteration": int(res["best_iteration"]), "rows": int(len(part)),
            "train_sessions_capped": int(train_end - lo)}
    return part, diag


def holdout_scores_capped(ctx: dict[str, Any], models: list[str],
                          cap_sessions: int = CAP_SESSIONS
                          ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """All holdout scores for one horizon under the M6.7 folds, capped."""
    folds = H67.holdout_folds(ctx)
    audit = H67.boundary_audit(folds)
    if not audit["ok"]:
        raise RuntimeError(f"holdout boundary overlap at h={ctx['horizon']}: {audit}")
    parts, diags = [], []
    for fold in folds:
        per_model: dict[str, pd.DataFrame] = {}
        diag_row = {"fold_id": fold["fold_id"],
                    "holdout_window": fold["holdout_window"],
                    "train_window_full": fold["train_window"],
                    "val_window": fold["val_window"],
                    "train_sessions_full": fold["train_sessions"],
                    "test_sessions": fold["test_sessions"], "models": {}}
        for model in models:
            part, diag = fit_fold_capped(fold, ctx, model, cap_sessions)
            per_model[model] = part
            diag_row["models"][model] = diag
        base = per_model[models[0]][["session", "symbol", "y_reg", "y_excess",
                                     "y_rank_bin"]].copy()
        for m, part in per_model.items():
            base = base.merge(part[["session", "symbol", f"score_{m}"]],
                              on=["session", "symbol"], how="left")
        parts.append(base)
        diags.append(diag_row)
    return pd.concat(parts, ignore_index=True), {"folds": diags, "audit": audit}


# --------------------------------------------------------------------------- #
# EMA seeding from Variant B's own pre-holdout OOF tail (M6.7 construction)
# --------------------------------------------------------------------------- #
def seed_from_variant_b_oof(holdout_orth: pd.DataFrame) -> pd.DataFrame:
    """Seed the EMA with B's last 20 pre-holdout OOF sessions, then run it.

    The seed is computed on the strictly pre-holdout plane (C21.load_plane
    caps at 2025-11-28), capped at 504 sessions and sigma_60-orthogonalised
    per date - Variant B's own definition - so the first diagnostic week is
    a continuation of the frozen B score, never a cold start.
    """
    ctx20 = C21.load_plane(20)
    ctx5 = C21.load_plane(5)
    folds20 = C21.folds(ctx20["sessions"], 20)
    folds5 = C21.folds(ctx5["sessions"], 5)
    legs = C21.champion_oof(ctx20, ctx5, folds20, folds5, CAP_SESSIONS)
    frame = ctx20["df"].assign(score_raw=legs["champion"].to_numpy())[legs["mask"]].copy()
    frame = frame[frame["score_raw"].notna()]
    frame["score_orth"] = R21.orthogonalise(frame, "score_raw").to_numpy()
    keep = pd.DatetimeIndex(sorted(frame["session"].unique()))[-EMA_SEED_SESSIONS:]
    seed = frame[frame["session"].isin(keep)][["session", "symbol", "score_orth"]]
    seed = seed.rename(columns={"score_orth": "score_champion_raw"})

    both = pd.concat([seed, holdout_orth[["session", "symbol",
                                          "score_champion_raw"]]],
                     ignore_index=True)
    both["session"] = pd.to_datetime(both["session"]).dt.normalize()
    both = both.sort_values(["symbol", "session"]).reset_index(drop=True)
    both["score_champion"] = both.groupby("symbol")["score_champion_raw"].transform(
        lambda s: s.ewm(span=EMA_SPAN, adjust=False).mean())
    out = both[both["session"] >= HOLDOUT_START].copy()
    return out.rename(columns={"score_champion": "score_champion_score"})


def build_variant_b_scores() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Holdout raw blend -> orthogonalise -> B-seeded EMA score frame."""
    ctx20 = H67.load_ctx(20)
    ctx5 = H67.load_ctx(5)
    sc20, meta20 = holdout_scores_capped(ctx20, ["ridge"])
    sc5, meta5 = holdout_scores_capped(ctx5, ["lgbm_huber", "catboost_huber",
                                              "ridge"])
    sc5 = sc5.assign(score_ens_3m=H67.ens3(
        sc5, ["score_lgbm_huber", "score_catboost_huber", "score_ridge"]))
    raw = H67.build_champion(sc20, sc5)
    sig60 = (ctx20["df"][["session", "symbol", "sigma_60"]]
             .drop_duplicates(["session", "symbol"]))
    raw = raw.merge(sig60, on=["session", "symbol"], how="left")
    raw["score_champion_raw"] = R21.orthogonalise(
        raw, "score_champion_raw").to_numpy()
    scored = seed_from_variant_b_oof(raw)
    audit_ok = bool(meta20["audit"]["ok"] and meta5["audit"]["ok"])
    diag = {"h20": meta20, "h5": meta5, "boundary_audit_ok": audit_ok,
            "boundary_violations": int(meta20["audit"]["violations"]
                                       + meta5["audit"]["violations"])}
    return scored, diag


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def quarter_bins(frame: pd.DataFrame, score: str = "score") -> dict[str, Any]:
    """IC and Q5-Q1 over the M6.7 3-month blocks (Q4 Sep-Nov 2026 included)."""
    out: dict[str, Any] = {}
    for label, (lo, hi) in QUARTER_BINS.items():
        sub = frame[(frame["session"] >= lo) & (frame["session"] <= hi)]
        if not len(sub):
            out[label] = {"n": 0, "n_days": 0, "ic_mean": None,
                          "q5_minus_q1_bps": None}
            continue
        ics, _dates = V22.daily_ic_series(sub, score)
        g = sub[sub[score].notna() & sub["y_excess"].notna()].copy()
        g["rank"] = g.groupby("session")[score].rank(pct=True)
        top = g[g["rank"] >= 0.90]["y_excess"].mean()
        bot = g[g["rank"] <= 0.10]["y_excess"].mean()
        out[label] = {"n": int(len(sub)), "n_days": int(len(ics)),
                      "ic_mean": float(ics.mean()) if len(ics) else None,
                      "q5_minus_q1_bps": float((top - bot) * 1e4)
                      if np.isfinite(top) and np.isfinite(bot) else None}
    return out


def evaluate_b(frame: pd.DataFrame) -> dict[str, Any]:
    """The v2.2 metric suite (NW pinned at maxlags=h) for the diagnostic."""
    ev = STACK.evaluate(frame)
    ev["per_quarter_blocks"] = quarter_bins(frame, "score")
    ev["valid_span"] = [str(frame["session"].min().date()),
                        str(frame["session"].max().date())]
    return ev


def benchmarks_diag(frame: pd.DataFrame) -> dict[str, pd.Series]:
    work = frame.rename(columns={"session": "date"})[["date", "symbol", "open"]]
    with_r = B.attach_returns(work)
    ew200 = with_r.groupby("date")["R"].mean()
    n = pd.read_parquet(ROOT / "data" / "raw_v2" / "IDX_NSEI_DAILY.parquet")
    n.index = pd.DatetimeIndex(pd.to_datetime(n.index)).tz_localize(None)
    nifty50 = pd.Series(n["open"].to_numpy(dtype=float), index=n.index).pct_change()
    return {"ew_nifty200": ew200, "nifty50": nifty50}


def variant_a_sealed() -> dict[str, Any]:
    """Variant A's sealed M6.7 numbers, read from the frozen verdict.

    PB5 is not part of the sealed verdict; it is derived here from the sealed
    holdout predictions artefact (no retraining) and labelled as such.
    """
    verdict = json.loads(VERDICT_A.read_text(encoding="utf-8"))
    ev = verdict["evaluation"]
    cls10 = (ev.get("classification") or {}).get("policy_b_top_bottom_10pct", {})
    rows = {r["label"]: r for r in verdict.get("backtest", [])}
    pred_a = pd.read_parquet(HOLDOUT_PRED_A)
    frame_a = H67.holdout_context(pred_a.rename(
        columns={"score_champion_score": "score_champion_score"}))
    frame_a_s = frame_a.rename(columns={"date": "session"})
    pol5 = V22.policy_metrics(frame_a_s, "score", 0.05).get("overall", {})
    k15 = rows.get("netted_K15_1.0x", {})
    ls = rows.get("long_short_decile_1.0x", {})
    return {
        "source": "results/v2_holdout_verdict.json (M6.7 sealed, one-shot)",
        "valid_span": ev.get("valid_eval_span"),
        "rank_ic": ev.get("rank_ic"),
        "neutralised_ic": (ev.get("factor_tilt") or {}).get("neutralised"),
        "quintiles": ev.get("quintiles"),
        "per_quarter_blocks": ev.get("per_quarter"),
        "policy_top_bottom_10pct": cls10,
        "policy_top_bottom_5pct_derived_from_sealed_scores": pol5,
        "active_mcc_10pct": cls10.get("active_binary_mcc"),
        "backtest": {
            "netted_K15_1.0x": k15,
            "long_short_decile_1.0x": ls,
        },
        "gates_M6.7": (verdict.get("gates") or {}).get("checks"),
        "sizing_note": ("sealed book used the frozen M6.6 sizer; the M7 "
                        "10%/25% caps were shown after M6.7 to be dead code "
                        "in that sizer, so Variant B's diagnostic book (M7 "
                        "caps) is not sized identically"),
    }


def _book_row(backtest_rows: list[dict], label: str) -> dict[str, Any]:
    row = next((r for r in backtest_rows if r.get("label") == label), {})
    return {"label": label,
            "net_cagr": row.get("net_cagr"),
            "sharpe_net": row.get("sharpe_net"),
            "max_drawdown": row.get("max_drawdown"),
            "ir_vs_ew200": row.get("information_ratio_vs_ew_nifty200"),
            "excess_cagr_vs_ew200": row.get("excess_cagr_vs_ew_nifty200")}


def comparison_table(b_eval: dict[str, Any], b_bt: list[dict],
                     a: dict[str, Any]) -> list[dict[str, Any]]:
    def a_ic():
        return (a.get("rank_ic") or {}).get("mean")

    def a_neut():
        return (a.get("neutralised_ic") or {}).get("ic_mean")

    def a_pol(frac_key: str):
        return ((a.get(frac_key) or {}).get("active_directional_precision"))

    a_k15 = a["backtest"]["netted_K15_1.0x"]
    a_ls = a["backtest"]["long_short_decile_1.0x"]
    b_k15 = _book_row(b_bt, "netted_K15_1.0x")
    b_ls = _book_row(b_bt, "long_short_decile_1.0x")
    b10 = (b_eval["policy_top_bottom_10pct"].get("overall") or {})
    b5 = (b_eval["policy_top_bottom_5pct"].get("overall") or {})
    bq = b_eval.get("per_quarter_blocks", {})
    aq = a.get("per_quarter_blocks", {})
    rows = [
        {"metric": "Rank IC (mean daily)", "variant_a_sealed": a_ic(),
         "variant_b_diagnostic": b_eval["rank_ic"].get("mean")},
        {"metric": "Rank IC Newey-West t (maxlags=20 for B)",
         "variant_a_sealed": (a.get("rank_ic") or {}).get("newey_west_t"),
         "variant_b_diagnostic": b_eval["rank_ic"].get("newey_west_t")},
        {"metric": "Factor-neutralised IC", "variant_a_sealed": a_neut(),
         "variant_b_diagnostic": b_eval["factor_neutralised_ic"].get("ic_mean")},
        {"metric": "PB10 active directional precision",
         "variant_a_sealed": a_pol("policy_top_bottom_10pct"),
         "variant_b_diagnostic": b10.get("active_directional_precision")},
        {"metric": "PB5 active directional precision",
         "variant_a_sealed": a_pol("policy_top_bottom_5pct_derived_from_sealed_scores"),
         "variant_b_diagnostic": b5.get("active_directional_precision")},
        {"metric": "Active binary MCC (PB10)",
         "variant_a_sealed": a.get("active_mcc_10pct"),
         "variant_b_diagnostic": b10.get("active_binary_mcc")},
        {"metric": "Netted K15 net CAGR",
         "variant_a_sealed": a_k15.get("net_cagr"),
         "variant_b_diagnostic": b_k15.get("net_cagr")},
        {"metric": "Netted K15 Sharpe (net)",
         "variant_a_sealed": a_k15.get("sharpe_net"),
         "variant_b_diagnostic": b_k15.get("sharpe_net")},
        {"metric": "Netted K15 IR vs EW NIFTY 200",
         "variant_a_sealed": a_k15.get("information_ratio_vs_ew_nifty200"),
         "variant_b_diagnostic": b_k15.get("ir_vs_ew200")},
        {"metric": "Netted K15 MaxDD",
         "variant_a_sealed": a_k15.get("max_drawdown"),
         "variant_b_diagnostic": b_k15.get("max_drawdown")},
        {"metric": "Long/short decile Sharpe (net)",
         "variant_a_sealed": a_ls.get("sharpe_net"),
         "variant_b_diagnostic": b_ls.get("sharpe_net")},
    ]
    for label in QUARTER_BINS:
        rows.append({"metric": f"Rank IC {label}",
                     "variant_a_sealed": (aq.get(label) or {}).get("ic_mean"),
                     "variant_b_diagnostic": (bq.get(label) or {}).get("ic_mean")})
    return rows


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> dict[str, Any]:
    started = datetime.now(timezone.utc).isoformat()
    sha_b = hashlib.sha256(CHAMPION_B_CFG.read_bytes()).hexdigest()
    sha_a = hashlib.sha256(CHAMPION_A_CFG.read_bytes()).hexdigest()

    scored, diag = build_variant_b_scores()
    if not diag["boundary_audit_ok"] or diag["boundary_violations"] != 0:
        raise RuntimeError(f"boundary audit failed, refusing to report: {diag}")

    frame = H67.holdout_context(scored)
    frame_s = frame.rename(columns={"date": "session"})
    frame_s = frame_s.sort_values(["session", "symbol"]).reset_index(drop=True)
    span = [str(frame_s["session"].min().date()), str(frame_s["session"].max().date())]
    touch = ensure_touch(rows_touched=int(len(frame_s)), span=span)

    b_eval = evaluate_b(frame_s)
    bench = benchmarks_diag(frame_s)
    closes = pd.read_parquet(H67.TARGETS, columns=["session", "symbol", "close"])
    closes["session"] = pd.to_datetime(closes["session"]).dt.normalize()
    closes = closes.drop_duplicates(subset=["session", "symbol"], keep="first")
    bt = STACK.run_backtests(frame_s, bench, veto=False, closes=closes)

    a_sealed = variant_a_sealed()
    table = comparison_table(b_eval, bt["rows"], a_sealed)

    payload = {
        "schema": "v22b-post-holdout-diag-v1",
        "status": STATUS,
        "generated_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "champion_b": {"config": "config/champion_v22b.yaml", "sha256": sha_b,
                       "name": "score_b_n200_roll2.0_ortho_ema5",
                       "feature_count": 43, "cap_sessions": CAP_SESSIONS,
                       "orthogonalise": "sigma_60 per date",
                       "smoothing": "5-day EMA seeded from B's last 20 pre-holdout OOF days"},
        "champion_a_sha256": sha_a,
        "protocol": {"era": ["2025-12-01", "2026-11-03"],
                     "folds": "M6.7 four-fold quarterly walk-forward",
                     "boundary_audit": diag,
                     "valid_span_b": b_eval["valid_span"]},
        "variant_b": {"evaluation": b_eval, "backtest": bt["rows"],
                      "headline": bt["headline"]},
        "variant_a_sealed": a_sealed,
        "comparison": table,
        "guardrails": {"holdout_touches_before": touch["lines_before"],
                       "holdout_touches_after": touch["lines_after"],
                       "touch_appended_this_run": touch["appended"],
                       "status": STATUS},
        "notes": [
            "NON-VIRGIN diagnostic: this era was spent by Variant A's sealed M6.7 run; nothing here retunes or re-freezes any definition.",
            "Variant B book uses M7 alternating-projection caps (10%/25%); Variant A's sealed book used the frozen M6.6 sizer whose sector cap is dead code - disclosed, not hidden.",
            "Variant A PB5 is derived from the sealed holdout scores artefact (no retraining); every other A figure is read from the frozen verdict.",
            "Newey-West t-statistics for B use maxlags=20 (h), matching the sealed evaluator convention.",
        ],
    }
    from ..utils.io import atomic_write_json
    atomic_write_json(OUT_JSON, payload)
    OUT_MD.write_text(render_markdown(payload), encoding="utf-8")
    return payload


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return ("%%.%df" % digits) % v


def render_markdown(payload: dict[str, Any]) -> str:
    b_eval = payload["variant_b"]["evaluation"]
    lines = ["# Variant B Post-Holdout Diagnostic (M8)", "",
             f"**Status: `{STATUS}`** - transparent diagnostic, not a virgin "
             "confirmation. The 2025-12-01..2026-11-03 era was spent once by "
             "Variant A's sealed M6.7 run; this changes no frozen definition.",
             "",
             f"Champion B config sha256 `{payload['champion_b']['sha256'][:16]}...`; "
             f"Variant A sha256 `{payload['champion_a_sha256'][:16]}...` "
             "(unchanged). Touch log: "
             f"{payload['guardrails']['holdout_touches_before']} -> "
             f"{payload['guardrails']['holdout_touches_after']} lines.",
             "",
             f"Boundary audit: {payload['protocol']['boundary_audit']['boundary_violations']} "
             "violations across both horizons. Valid B span: "
             f"{b_eval['valid_span'][0]} .. {b_eval['valid_span'][1]}.", "",
             "## Variant A (sealed) vs Variant B (2026 diagnostic)", "",
             "| metric | A sealed (M6.7) | B diagnostic (M8) |",
             "|---|---|---|"]
    for row in payload["comparison"]:
        va, vb = row["variant_a_sealed"], row["variant_b_diagnostic"]
        def cell(x):
            if isinstance(x, float) and abs(x) < 1 and "CAGR" not in row["metric"] \
                    and "precision" not in row["metric"].lower():
                return _fmt(x, 5)
            if isinstance(x, float) and abs(x) < 2 and "precision" in row["metric"].lower():
                return _fmt(x * 100, 2) + "%" if x <= 1 else _fmt(x, 4)
            return _fmt(x, 4)
        lines.append(f"| {row['metric']} | {cell(va)} | {cell(vb)} |")
    lines += ["", "## Quarterly Rank IC blocks (M6.7 bins)", "",
              "| block | A sealed | B diagnostic | B Q5-Q1 bps |",
              "|---|---|---|---|"]
    aq = payload["variant_a_sealed"].get("per_quarter_blocks", {})
    for label, blk in b_eval.get("per_quarter_blocks", {}).items():
        lines.append("| %s | %s | %s | %s |" % (
            label, _fmt((aq.get(label) or {}).get("ic_mean"), 5),
            _fmt(blk.get("ic_mean"), 5), _fmt(blk.get("q5_minus_q1_bps"), 1)))
    lines += ["", "## Variant B backtest (M7 caps)", "",
              "| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |",
              "|---|---|---|---|---|---|"]
    for bt in payload["variant_b"]["backtest"]:
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            bt["label"],
            _fmt((bt.get("net_cagr") or 0) * 100, 2) + "%" if bt.get("net_cagr") is not None else "n/a",
            _fmt(bt.get("sharpe_net"), 2), _fmt((bt.get("max_drawdown") or 0) * 100, 2) + "%"
            if bt.get("max_drawdown") is not None else "n/a",
            _fmt(bt.get("information_ratio_vs_ew_nifty200"), 2),
            _fmt((bt.get("excess_cagr_vs_ew_nifty200") or 0) * 100, 2) + "%"
            if bt.get("excess_cagr_vs_ew_nifty200") is not None else "n/a"))
    lines += ["", "## Notes", ""]
    for note in payload["notes"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main_payload = main()
    print(json.dumps({"status": main_payload["status"],
                      "valid_span_b": main_payload["protocol"]["valid_span_b"],
                      "guardrails": main_payload["guardrails"],
                      "comparison": main_payload["comparison"]},
                     indent=2, default=str))

"""v2.3 Part 1: non-intrusive shadow challenger for Variant B.

Variant B (from Research Wave v2.2) is the NIFTY 200 champion with a rolling
2.0-year lookback, daily sigma_60 orthogonalisation and the 5-day EMA. It
cleared every v2.2 gate, so it now runs as a *parallel shadow* beside Variant A
(the frozen M7.1 champion): same live cross-section, same caps, its own scores,
its own ledger.

Isolation is structural, not conventional:

  * every output path is distinct from the M7.1 ones (`live_*_v22b.*`), and the
    module asserts that before writing anything;
  * since M8 the daily runner invokes it by default as the primary engine
    (opt out with `--no-challenger-b`); Variant A's own pass runs first and
    its artefacts are unchanged by this module either way;
  * the bundle lives under `artifacts/v22_challenger_b/`, never `v2_live/`.

The challenger models are trained on the pre-holdout plane with the rolling
2.0-year window ending at that horizon's last resolved session, which is the
same construction the OOF experiment used for its final fold. As the live
plane accumulates resolved sessions the bundle is retrained by re-running this
module; the quarterly cadence M7.1 uses applies here too.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..evaluation import v21_common as C21
from ..evaluation import v21_risk_control as R21
from ..live import portfolio_live as PL
from ..live import score_live as S
from ..live import shadow_ledger as L
from ..models import v2_train_m65 as T65
from ..validation import v2_walk_forward as WF

ART_ROOT_B = ROOT / "artifacts" / "v22_challenger_b"
LEDGER_B = ROOT / "results" / "live_shadow_ledger_v22b.parquet"
BACKUP_B = ROOT / "results" / "live_shadow_ledger_v22b_backup.jsonl"
LATEST_B = ROOT / "results" / "live_latest_v22b.json"
CAP_SESSIONS = 504                       # rolling 2.0 years


def _assert_isolated() -> None:
    """Refuse to run if any challenger path collides with an M7.1 path."""
    for path, other in ((LEDGER_B, L.LEDGER), (BACKUP_B, L.BACKUP),
                        (LATEST_B, S.__dict__.get("PRED_JSON", None))):
        if other is not None and Path(path) == Path(other):
            raise RuntimeError(f"challenger path {path} collides with {other}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fit_window(ctx: dict[str, Any], cap_sessions: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit one horizon on its last `cap_sessions` resolved sessions.

    The window is [end-cap, end) with the last 126 sessions as inner validation
    and the frozen `h+5` purge between train and validation, exactly the slice
    the OOF experiment's final fold used. `end` is the last session whose target
    is resolved (h+5 sessions before the plane's end).
    """
    sessions = ctx["sessions"]
    horizon = ctx["horizon"]
    end = len(sessions) - WF.purge_gap(horizon)
    gap = WF.purge_gap(horizon)
    val_start = end - WF.INNER_VAL_SESSIONS
    train_end = val_start - gap
    # the cap is a lookback on the training slice only, as in the OOF experiment:
    # the last `cap_sessions` sessions before the purge
    train_start = max(0, train_end - int(cap_sessions))
    df = ctx["df"]
    tr = df[(df["sess_pos"] >= train_start) & (df["sess_pos"] < train_end)]
    va = df[(df["sess_pos"] >= val_start) & (df["sess_pos"] < end)]
    if tr.empty or va.empty:
        raise RuntimeError(f"challenger window is empty for h={horizon}")
    fold = {"inner_train": (int(train_start), int(train_end)),
            "inner_val": (int(val_start), int(end)),
            "oof_test": (int(end), int(end)), "gap_sessions": gap, "fold_id": 0}
    curves: list[dict] = []
    fitted: dict[str, Any] = {}
    models = ["lgbm_huber", "catboost_huber", "ridge"] if horizon == 5 else ["ridge"]
    for model in models:
        if model == "ridge":
            res = T65.fit_ridge(tr, va, ctx, ctx["features"], "ridge")
            from .train_live_artifact import ridge_prep_stats

            res["prep_stats"] = ridge_prep_stats(tr, ctx["features"])
        elif model == "lgbm_huber":
            res = T65.fit_lgbm(tr, va, ctx, ctx["features"], T65.LGBM_H5, curves,
                               fold, "lgbm_huber")
        else:
            res = T65.fit_xgb(tr, va, ctx, ctx["features"], curves, fold,
                              "catboost_huber")
        fitted[model] = res
    info = {"horizon": horizon,
            "models": {m: int(fitted[m]["best_iteration"]) for m in models},
            "train_window": [str(sessions[train_start].date()),
                             str(sessions[train_end - 1].date())],
            "val_window": [str(sessions[val_start].date()),
                           str(sessions[end - 1].date())],
            "train_sessions": int(train_end - train_start),
            "cap_sessions": int(cap_sessions)}
    return fitted, info


def train_challenger(cap_sessions: int = CAP_SESSIONS) -> dict[str, Any]:
    """Train Variant B on the rolling window and persist its bundle."""
    import joblib

    _assert_isolated()
    fit20, info20 = _fit_window(C21.load_plane(20), cap_sessions)
    fit5, info5 = _fit_window(C21.load_plane(5), cap_sessions)
    stamp = str(C21.AS_OF.date())

    bundle = ART_ROOT_B / stamp
    (bundle / "models").mkdir(parents=True, exist_ok=True)

    def kind_of(name: str) -> str:
        return {"ridge": "ridge", "lgbm_huber": "lgbm", "catboost_huber": "xgb"}[name]

    for horizon, fitted in ((20, fit20), (5, fit5)):
        for name, res in fitted.items():
            payload = (res["model"].get_booster() if kind_of(name) == "xgb"
                       else res["model"])
            joblib.dump(payload, bundle / "models" / f"h{horizon}_{name}.joblib")
            if res.get("prep_stats") is not None:
                res["prep_stats"]["med_by_date"].to_parquet(
                    bundle / "models" / f"h{horizon}_ridge_med_by_date.parquet",
                    index=False)

    manifest = {
        "schema": "v22b-challenger-artifact-v1",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "variant": "B_n200_roll2.0_ortho_ema5",
        "cap_sessions": int(cap_sessions),
        "trained_through": str(C21.AS_OF.date()),
        "features": C21.selected_features(),
        "feature_count": 43,
        "ridge_prep": {
            f"h{h}_ridge": {"used": fitted["ridge"]["prep_stats"]["used"],
                            "dropped": fitted["ridge"]["prep_stats"]["dropped"],
                            "fallback": fitted["ridge"]["prep_stats"]["fallback"],
                            "mean": fitted["ridge"]["prep_stats"]["mean"],
                            "sd": fitted["ridge"]["prep_stats"]["sd"]}
            for h, fitted in ((20, fit20), (5, fit5))},
        "models": {
            f"h{h}_{name}": {"kind": kind_of(name),
                             "best_iteration": int(res["best_iteration"]),
                             "features": C21.selected_features()}
            for h, fitted in ((20, fit20), (5, fit5))
            for name, res in fitted.items()},
        "h20": info20, "h5": info5,
        "execution": {"top_k": 15, "max_stock_weight": 0.10,
                      "max_sector_weight": 0.25},
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str),
                                          encoding="utf-8")
    pointer = {"bundle": str(bundle.relative_to(ROOT)),
               "manifest_sha256": _sha256(bundle / "manifest.json"),
               "variant": manifest["variant"], "cap_sessions": int(cap_sessions)}
    (ART_ROOT_B / "latest.json").write_text(json.dumps(pointer, indent=2),
                                            encoding="utf-8")
    return manifest


def latest_bundle_b() -> Path | None:
    pointer = ART_ROOT_B / "latest.json"
    if not pointer.exists():
        return None
    return ROOT / json.loads(pointer.read_text(encoding="utf-8"))["bundle"]


def load_challenger_bundle() -> dict[str, Any]:
    """Load Variant B's bundle in the shape `score_live.score_window` expects."""
    import joblib

    bundle = latest_bundle_b()
    if bundle is None:
        raise RuntimeError("no challenger bundle; run train_challenger() first")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    models = {p.stem: joblib.load(p)
              for p in sorted((bundle / "models").glob("*.joblib"))}
    med = {p.stem: pd.read_parquet(p)
           for p in sorted((bundle / "models").glob("*med_by_date.parquet"))}
    return {"models": models, "med_by_date": med, "manifest": manifest,
            "bundle": bundle}


# --------------------------------------------------------------------------- #
# scoring and ledger (separate files only)
# --------------------------------------------------------------------------- #
def _ema(df: pd.DataFrame, column: str, span: int = 5) -> pd.Series:
    work = df.sort_values(["symbol", "session"])
    out = work.groupby("symbol")[column].transform(
        lambda s: s.ewm(span=span, adjust=False).mean())
    return out.reindex(df.index)


def score_challenger(as_of: pd.Timestamp, bundle: dict[str, Any] | None = None
                     ) -> dict[str, Any]:
    """Score the decision date with Variant B: blend -> orthogonalise -> EMA."""
    if bundle is None:
        bundle = load_challenger_bundle()
    frame, _stats = S.live_feature_frame(cutoff=as_of)
    eligible = frame[frame["session"] <= as_of].copy()
    parts = S.score_window(eligible, bundle)
    parts["bundle"] = bundle
    scored = parts["scored"].copy()
    scored["score_orth"] = R21.orthogonalise(scored, "score_champion_raw")
    scored["score_b"] = _ema(scored, "score_orth", span=5)
    today = scored[(scored["session"] == as_of) & scored["score_b"].notna()].copy()
    today["sector"] = today["symbol"].map(S.V3.load_sector_map())
    today["rank_b"] = today["score_b"].rank(ascending=False, method="first").astype(int)
    today["percentile_b"] = 1.0 - (today["rank_b"] - 1) / max(len(today) - 1, 1)
    today["signal_b"] = np.where(today["percentile_b"] >= 0.90, "UP",
                                 np.where(today["percentile_b"] <= 0.10, "DOWN", "FLAT"))
    # the 5-day leg on its own (unsmoothed ens_3m_h5, as Variant A's summary
    # ranks it), so the risers/fallers views exist for Variant B too (M8)
    today["score_5d_b"] = today["score_ens_3m_h5"]
    today["rank_5d_b"] = today["score_5d_b"].rank(
        ascending=False, method="first").astype(int)
    today["percentile_5d_b"] = 1.0 - (today["rank_5d_b"] - 1) / max(len(today) - 1, 1)
    today["signal_5d_b"] = np.where(today["percentile_5d_b"] >= 0.90, "RISE",
                                    np.where(today["percentile_5d_b"] <= 0.10,
                                             "FALL", "NEUTRAL"))
    today["alignment_b"] = [S._alignment(p5, p20) for p5, p20 in
                            zip(today["percentile_5d_b"].to_numpy(dtype=float),
                                today["percentile_b"].to_numpy(dtype=float))]
    top, swap_record = PL.feasible_basket(
        today.sort_values("score_b", ascending=False).reset_index(drop=True), 15,
        PL.MAX_STOCK_WEIGHT, PL.MAX_SECTOR_WEIGHT)
    sigmas = (pd.to_numeric(top["sigma_20"], errors="coerce").fillna(0.005)
              .clip(lower=0.005).tolist())
    book = PL.portfolio(top["symbol"].tolist(), sigmas, top["sector"].tolist())
    book["basket_feasibility"] = swap_record
    today["target_weight_b"] = today["symbol"].map(book["weights"]).fillna(0.0)
    payload = today[["session", "symbol", "sector", "score_b", "rank_b",
                     "percentile_b", "signal_b", "target_weight_b",
                     "score_5d_b", "rank_5d_b", "percentile_5d_b",
                     "signal_5d_b", "alignment_b"]].copy()
    payload = payload.rename(columns={"session": "date"})
    payload = payload.sort_values("rank_b").reset_index(drop=True)
    return {"decision_date": str(pd.Timestamp(as_of).date()), "payload": payload,
            "portfolio": book, "eligible": int(len(payload)),
            "scored_frame": parts["scored"]}


def append_challenger(payload: pd.DataFrame, as_of: pd.Timestamp,
                      sessions: pd.DatetimeIndex) -> dict[str, Any]:
    """Append one decision date to the challenger ledger, idempotently."""
    _assert_isolated()
    have = pd.read_parquet(LEDGER_B) if LEDGER_B.exists() else pd.DataFrame()
    if len(have) and pd.to_datetime(have["decision_date"]).dt.normalize().eq(
            pd.Timestamp(as_of)).any():
        return {"appended": 0, "already_present": True, "ledger_b_rows": int(len(have))}
    rows = payload.copy()
    rows["decision_date"] = pd.Timestamp(as_of)
    entry, _p1 = L.forward_session(as_of, sessions, L.ENTRY_LAG)
    exit20, _p2 = L.forward_session(as_of, sessions, L.ENTRY_LAG + L.HORIZON)
    exit5, _p3 = L.forward_session(as_of, sessions, L.ENTRY_LAG + L.HORIZON_5D)
    rows["entry_open_date"] = entry
    rows["exit_open_date"] = exit20
    rows["exit_open_date_h5"] = exit5
    rows["resolved"] = False
    rows["resolved_h5"] = False
    rows["r_raw_h20"] = np.nan
    rows["y_excess_h20"] = np.nan
    rows["y_excess_h5"] = np.nan
    rows["r_raw_h5"] = np.nan
    out = pd.concat([have, rows], ignore_index=True) if len(have) else rows
    out = out.drop_duplicates(subset=["decision_date", "symbol"], keep="first")
    out = out.sort_values(["decision_date", "rank_b"]).reset_index(drop=True)
    LEDGER_B.parent.mkdir(parents=True, exist_ok=True)
    from ..utils.io import atomic_write_parquet

    atomic_write_parquet(out, LEDGER_B)
    backed = _mirror_backup(rows)
    return {"appended": int(len(rows)), "already_present": False,
            "decision_date": str(pd.Timestamp(as_of).date()),
            "entry_open_date": str(pd.Timestamp(entry).date()),
            "exit_open_date": str(pd.Timestamp(exit20).date()),
            "backup": backed, "ledger_b_rows": int(len(out))}


def _mirror_backup(rows: pd.DataFrame) -> dict[str, Any]:
    seen: set[tuple[str, str]] = set()
    if BACKUP_B.exists():
        for line in BACKUP_B.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen.add((str(rec.get("decision_date"))[:10], str(rec.get("symbol"))))
    fresh = []
    for record in json.loads(rows.to_json(orient="records", date_format="iso")):
        key = (str(record.get("decision_date"))[:10], str(record.get("symbol")))
        if key in seen:
            continue
        seen.add(key)
        fresh.append(record)
    if fresh:
        with open(BACKUP_B, "a", encoding="utf-8") as fh:
            for record in fresh:
                fh.write(json.dumps(record, default=str) + "\n")
    return {"backed_up": int(len(fresh)), "backup_lines": int(len(seen))}


METRICS_B = ROOT / "results" / "live_shadow_metrics_v22b.json"
HORIZONS_B = ((20, "exit_open_date", "resolved", "r_raw_h20", "y_excess_h20"),
              (5, "exit_open_date_h5", "resolved_h5", "r_raw_h5", "y_excess_h5"))


def _read_ledger_b() -> pd.DataFrame:
    return pd.read_parquet(LEDGER_B) if LEDGER_B.exists() else pd.DataFrame()


def resolve_challenger(open_prices: pd.DataFrame, as_of: pd.Timestamp) -> dict[str, Any]:
    """Fill Variant B outcomes for fully traded windows (T+6 and T+21).

    Mirrors `shadow_ledger.resolve` column-for-column on the challenger's own
    ledger: a row resolves only when its entry and exit opens both exist and
    are at least the horizon's sessions apart; excess is over that exit
    date's resolved cross-section. Predictions are never rewritten.
    """
    from ..utils.io import atomic_write_parquet

    led = _read_ledger_b()
    if not len(led):
        return {"resolved": 0, "pending": 0, "reason": "ledger_b is empty"}
    for _h, exit_col, resolved_col, r_col, _y in HORIZONS_B:
        if exit_col not in led.columns:
            led[exit_col] = pd.NaT
        if resolved_col not in led.columns:
            led[resolved_col] = False
        if r_col not in led.columns:
            led[r_col] = np.nan
    px = open_prices.copy()
    px["session"] = pd.to_datetime(px["session"]).dt.normalize()
    px["open"] = pd.to_numeric(px["open"], errors="coerce")
    lookup = px.dropna(subset=["open"]).set_index(["session", "symbol"])["open"]
    universe_sessions = pd.DatetimeIndex(sorted(px["session"].unique()))
    pos = {s: i for i, s in enumerate(universe_sessions)}
    cutoff = pd.Timestamp(as_of)
    filled: dict[str, int] = {}
    for horizon, exit_col, resolved_col, r_col, _y in HORIZONS_B:
        unresolved = led[~led[resolved_col].fillna(False).astype(bool)].copy()
        count = 0
        for idx, row in unresolved.iterrows():
            if pd.isna(row.get("entry_open_date")):
                continue
            entry = pd.Timestamp(row["entry_open_date"])
            if pd.isna(row.get(exit_col)):
                # rows appended before the h5 exit column existed: derive the
                # exit session from the entry (outcome columns only - the
                # prediction itself is never rewritten)
                epos = pos.get(entry)
                if epos is None or epos + horizon >= len(universe_sessions):
                    continue
                exit_ = universe_sessions[epos + horizon]
                led.loc[idx, exit_col] = exit_
            else:
                exit_ = pd.Timestamp(row[exit_col])
            if entry > cutoff or exit_ > cutoff:
                continue
            if (pos.get(exit_) or 0) - (pos.get(entry) or -1) < horizon:
                continue
            try:
                p_entry = lookup.loc[(entry, row["symbol"])]
                p_exit = lookup.loc[(exit_, row["symbol"])]
            except KeyError:
                continue
            if not (np.isfinite(p_entry) and np.isfinite(p_exit)) or p_entry <= 0:
                continue
            led.loc[idx, r_col] = float(np.log(p_exit / p_entry))
            count += 1
        filled[f"h{horizon}"] = count
    if any(filled.values()):
        for _h, exit_col, resolved_col, r_col, y_col in HORIZONS_B:
            if y_col not in led.columns:
                led[y_col] = np.nan
            fresh = led[led[r_col].notna()
                        & ~led[resolved_col].fillna(False).astype(bool)]
            led.loc[fresh.index, resolved_col] = True
            done = led[led[resolved_col].fillna(False).astype(bool)]
            for _exit_date, g in done.groupby(done[exit_col]):
                med = float(np.nanmedian(g[r_col].to_numpy(dtype=float)))
                led.loc[g.index, y_col] = led.loc[g.index, r_col] - med
        atomic_write_parquet(led, LEDGER_B)
    out = {"resolved_now": int(sum(filled.values())), "by_horizon": filled,
           "ledger_b_rows": int(len(led))}
    for horizon, _e, resolved_col, _r, _y in HORIZONS_B:
        out[f"resolved_total_h{horizon}"] = int(
            led[resolved_col].fillna(False).astype(bool).sum())
    out["pending_rows_h5"] = int(len(led)) - out["resolved_total_h5"]
    out["pending_rows"] = int(len(led)) - out["resolved_total_h20"]
    return out


def shadow_metrics_b(as_of: pd.Timestamp) -> dict[str, Any]:
    """Variant B forward shadow metrics, same shape discipline as Variant A."""
    led = _read_ledger_b()
    if not len(led):
        return {"status": "EMPTY", "rows": 0, "ledger_rows": 0,
                "resolved_rows": 0, "resolved_rows_h5": 0, "pending_rows": 0,
                "distinct_decision_dates": 0, "realised_h5": {}, "per_day_h5": []}
    for c in ("resolved", "resolved_h5"):
        if c not in led.columns:
            led[c] = False

    def block(done: pd.DataFrame, score: str, y: str, exit_col: str) -> tuple[dict, list]:
        per_day = []
        for d, g in done.groupby(done[exit_col]):
            if len(g) < L.MIN_CROSS_SECTION:
                continue
            per_day.append({"date": str(pd.Timestamp(d).date()), "n": int(len(g)),
                            "rank_ic": L._spearman(g[score], g[y])})
        days = pd.DataFrame(per_day)
        summary = {"n_dates": int(len(days)),
                   "rank_ic_mean": float(days["rank_ic"].mean()) if len(days) else None,
                   "rolling_20d_rank_ic": (float(days["rank_ic"].tail(20).mean())
                                           if len(days) else None)}
        return summary, per_day

    done20 = led[led["resolved"].fillna(False).astype(bool)].copy()
    done5 = led[led["resolved_h5"].fillna(False).astype(bool)].copy()
    block20, per20 = block(done20, "score_b", "y_excess_h20", "exit_open_date")
    block5, per5 = block(done5, "score_5d_b", "y_excess_h5", "exit_open_date_h5") \
        if "score_5d_b" in led.columns else ({}, [])
    hit = None
    counts = {"RISE": 0, "FALL": 0, "NEUTRAL": 0}
    if len(done5) and "signal_5d_b" in done5.columns:
        vc = done5["signal_5d_b"].value_counts().to_dict()
        counts = {k: int(vc.get(k, 0)) for k in counts}
        calls = done5[done5["signal_5d_b"].isin(["RISE", "FALL"])]
        if len(calls):
            hit = float((((calls["signal_5d_b"] == "RISE") & (calls["y_excess_h5"] > 0))
                         | ((calls["signal_5d_b"] == "FALL")
                            & (calls["y_excess_h5"] < 0))).mean())
    block5["directional_hit_rate"] = hit
    block5["rise_fall_counts"] = counts
    return {
        "status": "MEASURED" if (per20 or per5) else "PENDING",
        "as_of": str(pd.Timestamp(as_of).date()),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ledger_rows": int(len(led)),
        "resolved_rows": int(len(done20)),
        "resolved_rows_h5": int(len(done5)),
        "pending_rows": int(len(led) - len(done20)),
        "pending_rows_h5": int(len(led) - len(done5)),
        "distinct_decision_dates": int(
            pd.to_datetime(led["decision_date"]).nunique()),
        "realised": block20,
        "realised_h5": block5,
        "per_day": per20,
        "per_day_h5": per5,
        "note": ("Variant B grades six sessions after its decision date at "
                 "h=5 and twenty-one at h=20; unresolved rows are pending, "
                 "never dropped silently"
                 + ("" if "score_5d_b" in led.columns else
                    "; rows appended before M8 did not store the 5-day leg, "
                    "so their h5 returns resolve but no 5d Rank IC can be "
                    "graded for them - the first graded B 5d IC comes from "
                    "the first post-M8 decision date")),
    }


def write_metrics_b(as_of: pd.Timestamp) -> dict[str, Any]:
    from ..utils.io import atomic_write_json

    m = shadow_metrics_b(as_of)
    atomic_write_json(METRICS_B, m)
    return m


def run_challenger(as_of: pd.Timestamp | None = None,
                   sessions: pd.DatetimeIndex | None = None,
                   cap_sessions: int = CAP_SESSIONS,
                   with_kev_context: bool = True) -> dict[str, Any]:
    """Train (if needed), score, append, reconcile and contextualise Variant B.

    Writes only challenger files (`live_*_v22b.*`). Since M8 the daily runner
    calls this by default as the PRIMARY engine; Variant A's own run happens
    first and is untouched by anything here.
    """
    _assert_isolated()
    from ..utils.io import atomic_write_json

    if latest_bundle_b() is None:
        train_challenger(cap_sessions)
    bundle = load_challenger_bundle()
    if as_of is None:
        staged = pd.read_parquet(S.F.LIVE_DIR / "ohlcv.parquet")
        as_of = pd.Timestamp(pd.to_datetime(staged["session"]).max())
    as_of = pd.Timestamp(as_of)
    if sessions is None:
        from .daily_runner import calendar

        sessions = calendar()
    scored = score_challenger(as_of, bundle)
    payload = scored["payload"]
    ledger = append_challenger(payload, as_of, sessions)

    # reconcile matured rows (5-day T+6 and 20-day T+21) from staged opens
    reconciliation: dict[str, Any] = {"skipped": True}
    metrics: dict[str, Any] = {}
    try:
        open_prices = pd.read_parquet(S.F.LIVE_DIR / "ohlcv.parquet")[
            ["session", "symbol", "open"]]
        reconciliation = resolve_challenger(open_prices, as_of)
        metrics = write_metrics_b(as_of)
    except Exception as exc:                               # noqa: BLE001
        reconciliation = {"error": str(exc)[:300]}

    # read-only justification context (flow tags + optional Kev pills).
    # Computed last, written only into the latest-predictions artefact, and
    # never fed back into any score above.
    context: dict[str, Any] = {}
    try:
        from . import justification_context as JC

        context = JC.highlighted_context(scored.get("scored_frame", payload),
                                         payload, as_of, sessions,
                                         with_kev=with_kev_context)
    except Exception as exc:                               # noqa: BLE001
        context = {"error": str(exc)[:300], "by_symbol": {},
                   "top_risers": [], "top_fallers": [], "top15_portfolio": []}
    by_symbol = context.get("by_symbol", {})
    enriched = payload.copy()
    enriched["flow_tag"] = enriched["symbol"].map(
        lambda s: (by_symbol.get(s) or {}).get("flow_tag", "NEUTRAL"))
    enriched["catalyst_context"] = enriched["symbol"].map(
        lambda s: (by_symbol.get(s) or {}).get("catalyst_context"))

    summary5 = {}
    if "signal_5d_b" in payload.columns:
        summary5 = {
            "eligible": int(len(payload)),
            "RISE": int((payload["signal_5d_b"] == "RISE").sum()),
            "FALL": int((payload["signal_5d_b"] == "FALL").sum()),
            "NEUTRAL": int((payload["signal_5d_b"] == "NEUTRAL").sum()),
            "ALIGNED_UP": int((payload["alignment_b"] == "ALIGNED_UP").sum())
            if "alignment_b" in payload.columns else 0,
            "ALIGNED_DOWN": int((payload["alignment_b"] == "ALIGNED_DOWN").sum())
            if "alignment_b" in payload.columns else 0,
        }
    atomic_write_json(LATEST_B, {
        "schema": "v22b-challenger-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "variant": "B_n200_roll2.0_ortho_ema5",
        "decision_date": scored["decision_date"],
        "eligible": scored["eligible"],
        "signal_counts": {k: int(v) for k, v in
                          payload["signal_b"].value_counts().items()},
        "summary_counts": summary5,
        "portfolio": scored["portfolio"],
        "predictions": json.loads(enriched.to_json(orient="records")),
        "justification_context": context,
        "shadow_b": {"status": metrics.get("status"),
                     "resolved_rows_h5": metrics.get("resolved_rows_h5"),
                     "resolved_rows": metrics.get("resolved_rows"),
                     "pending_rows_h5": metrics.get("pending_rows_h5"),
                     "realised_h5": metrics.get("realised_h5"),
                     "realised": metrics.get("realised")},
        "reconciliation_b": reconciliation,
        "note": ("M8 primary live engine (promoted from shadow challenger); "
                 "Variant A artefacts are written by the runner's own first "
                 "pass and are never opened for writing here"),
    })
    return {"decision_date": scored["decision_date"], "eligible": scored["eligible"],
            "top15": payload.head(15)[["rank_b", "symbol", "sector", "score_b",
                                       "target_weight_b"]].to_dict(orient="records"),
            "ledger_b": ledger, "reconciliation_b": reconciliation,
            "shadow_b_status": metrics.get("status"),
            "context_symbols": len(context.get("by_symbol", {}))}
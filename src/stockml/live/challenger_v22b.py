"""v2.3 Part 1: non-intrusive shadow challenger for Variant B.

Variant B (from Research Wave v2.2) is the NIFTY 200 champion with a rolling
2.0-year lookback, daily sigma_60 orthogonalisation and the 5-day EMA. It
cleared every v2.2 gate, so it now runs as a *parallel shadow* beside Variant A
(the frozen M7.1 champion): same live cross-section, same caps, its own scores,
its own ledger.

Isolation is structural, not conventional:

  * every output path is distinct from the M7.1 ones (`live_*_v22b.*`), and the
    module asserts that before writing anything;
  * the daily runner only invokes it behind an explicit `--challenger-b` flag,
    so the default M7.1 run - including Tuesday's first live grading of the
    2026-12-07 ledger rows - is byte-for-byte the behaviour it had before;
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
    top = today.sort_values("score_b", ascending=False).head(15)
    sigmas = (pd.to_numeric(top["sigma_20"], errors="coerce").fillna(0.005)
              .clip(lower=0.005).tolist())
    book = PL.portfolio(top["symbol"].tolist(), sigmas, top["sector"].tolist())
    today["target_weight_b"] = today["symbol"].map(book["weights"]).fillna(0.0)
    payload = today[["session", "symbol", "sector", "score_b", "rank_b",
                     "percentile_b", "signal_b", "target_weight_b"]].copy()
    payload = payload.rename(columns={"session": "date"})
    payload = payload.sort_values("rank_b").reset_index(drop=True)
    return {"decision_date": str(pd.Timestamp(as_of).date()), "payload": payload,
            "portfolio": book, "eligible": int(len(payload))}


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
    rows["entry_open_date"] = entry
    rows["exit_open_date"] = exit20
    rows["resolved"] = False
    rows["r_raw_h20"] = np.nan
    rows["y_excess_h20"] = np.nan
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


def run_challenger(as_of: pd.Timestamp | None = None,
                   sessions: pd.DatetimeIndex | None = None,
                   cap_sessions: int = CAP_SESSIONS) -> dict[str, Any]:
    """Train (if needed), score, and append Variant B for one decision date.

    Writes only challenger files. The M7.1 ledger, predictions and health
    artefacts are never opened for writing here.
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
    atomic_write_json(LATEST_B, {
        "schema": "v22b-challenger-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "variant": "B_n200_roll2.0_ortho_ema5",
        "decision_date": scored["decision_date"],
        "eligible": scored["eligible"],
        "signal_counts": {k: int(v) for k, v in
                          payload["signal_b"].value_counts().items()},
        "portfolio": scored["portfolio"],
        "predictions": json.loads(payload.to_json(orient="records")),
        "note": "shadow challenger only; the M7.1 Variant A book is untouched",
    })
    return {"decision_date": scored["decision_date"], "eligible": scored["eligible"],
            "top15": payload.head(15)[["rank_b", "symbol", "sector", "score_b",
                                       "target_weight_b"]].to_dict(orient="records"),
            "ledger_b": ledger}
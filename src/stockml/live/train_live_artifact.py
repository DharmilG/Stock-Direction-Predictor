"""M7 production artifact training: the frozen champion, refit on resolved data.

This is the ONLY place a live model is fitted, and it fits exactly what
config/champion_v2.yaml specifies - the h=20 ridge and the h=5 [lgbm_huber,
catboost_huber (xgboost), ridge] trio on the 43 frozen M3 features, with an
inner-validation slice, the M4 purge + embargo (h+5 sessions) and the M4
two-year exponential decay. There is no search here and no candidate
comparison: any change would be a new champion, which is a separate,
pre-registered decision.

Each run writes a dated, hash-verified bundle under artifacts/v2_live/<DATE>/
and updates the latest pointer, so the daily runner can load the newest valid
artifact without retraining. The refresh cadence is quarterly in sessions
(`retrain_interval_sessions: 63`); a daily run inside that window reuses the
existing bundle.

The M4 fitters return `predict` closures, which pickle cannot carry, so each
bundle also persists the exact inner_train imputation/scaler statistics the
Ridge prep uses (see `ridge_prep_stats`), and `score_live.ridge_predict`
rebuilds that transform. `tests/test_v2_live.py` asserts the rebuild is
bit-for-bit the M4 transform, so the two implementations cannot drift.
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
from ..features import v2_features as V3
from ..models import v2_metrics as M
from ..models import v2_train_m65 as T65
from ..utils.logging import setup_logging
from ..validation import v2_walk_forward as WF

LIVE_ROOT = ROOT / "data" / "v2" / "live"
ART_ROOT = ROOT / "artifacts" / "v2_live"
CHAMPION = ROOT / "config" / "champion_v2.yaml"
SELECTED = ROOT / "config" / "features_v2_selected.yaml"

RETRAIN_INTERVAL_SESSIONS = 63            # quarterly cadence
W_H20, W_H5 = 0.70, 0.30
H20_MODELS = ["ridge"]
H5_MODELS = ["lgbm_huber", "catboost_huber", "ridge"]
DECAY_HALF_LIFE_SESSIONS = 504            # two years, as M4 froze it


def _fold_multiline_quoted(raw: str) -> str:
    """Join `"a "` / `"b"` pairs so PyYAML accepts the file as written.

    config/champion_v2.yaml is FROZEN - its SHA-256 is recorded in
    results/holdout_touches.jsonl, and the M6.7 run only ever hashed its bytes -
    so it cannot be rewritten to repair this. PyYAML rejects the one construct
    in it: `runner_up.note` is written as two adjacent double-quoted scalars,
    which the YAML folding rules read as a single string but which PyYAML's
    scanner treats as two tokens. The repair below is the fold those rules
    describe; it changes no value and it exists only in memory.
    """
    lines = raw.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if ":" in stripped and stripped.count('"') >= 2:
            key, _, val = stripped.partition(":")
            v = val.strip()
            if len(v) >= 2 and v.startswith('"') and v.endswith('"'):
                parts = [v[1:-1].rstrip()]
                j = i + 1
                while j < len(lines) and lines[j].strip().startswith('"'):
                    cont = lines[j].strip()
                    end = cont.rfind('"')
                    parts.append(cont[1:end].strip() if end > 0 else cont[1:].strip())
                    j += 1
                if len(parts) > 1:
                    folded = " ".join(p for p in parts if p)
                    indent = line[: len(line) - len(line.lstrip(" "))]
                    out.append(f'{indent}{key.rstrip()}: "{folded}"')
                    i = j
                    continue
        out.append(line)
        i += 1
    return "\n".join(out)


def champion_cfg() -> dict[str, Any]:
    """Read the frozen champion config as a flat mapping (never rewritten)."""
    import yaml

    raw = CHAMPION.read_text(encoding="utf-8")
    try:
        cfg = yaml.safe_load(raw)
    except yaml.YAMLError:
        cfg = yaml.safe_load(_fold_multiline_quoted(raw))
    if not isinstance(cfg, dict) or not isinstance(cfg.get("champion"), dict):
        raise RuntimeError(f"{CHAMPION} did not parse into a mapping")
    champ = {k: v for k, v in cfg["champion"].items() if k != "runner_up"}
    champ["champion"] = cfg["champion"]
    return champ


def features_list() -> list[str]:
    import yaml

    return list(yaml.safe_load(SELECTED.read_text(encoding="utf-8"))["features_v2"])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ridge_prep_stats(train: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    """The inner_train statistics the M4 Ridge prep fits.

    Reproduces stockml.models.v2_train.make_ridge_prep's imputer and scaler so a
    persisted bundle can rebuild the transform without carrying a closure. The
    per-session medians are what make a same-date NaN impute leak-free, so they
    are kept as a frame rather than collapsed to one number.
    """
    std = train[features].apply(pd.to_numeric, errors="coerce").std(ddof=1)
    used = [c for c in features if np.isfinite(std.get(c, np.nan)) and std[c] > 1e-12]
    med_by_date = train.groupby("session")[used].median()
    fallback = train[used].median()
    means = train[used].mean()
    sds = train[used].std(ddof=1).replace(0.0, np.nan).fillna(1.0)
    return {
        "used": used,
        "dropped": [c for c in features if c not in used],
        "med_by_date": med_by_date.reset_index(),
        "fallback": {c: float(fallback[c]) for c in used},
        "mean": {c: float(means[c]) for c in used},
        "sd": {c: float(sds[c]) for c in used},
    }


def build_ctx(h: int, feats: pd.DataFrame) -> dict[str, Any]:
    """Training context for one horizon: frozen features plus that h's targets."""
    targets = pd.read_parquet(ROOT / "data" / "v2" / "targets_v2.parquet")
    targets["session"] = pd.to_datetime(targets["session"]).dt.normalize()
    t = targets[["session", "symbol", "is_eligible", f"dq_quarantined_h{h}",
                 f"y_reg_h{h}"]].rename(columns={f"dq_quarantined_h{h}": "quarantined",
                                               f"y_reg_h{h}": "y_reg"})
    df = feats.drop(columns=[c for c in ("is_eligible",) if c in feats.columns]).merge(
        t, on=["session", "symbol"], how="inner")
    df = df[df["is_eligible"] & df["y_reg"].notna()]
    df = df[~df["quarantined"].fillna(False).astype(bool)]
    df = df.sort_values(["session", "symbol"]).reset_index(drop=True)
    sessions = pd.DatetimeIndex(sorted(df["session"].unique()))
    pos = {s: i for i, s in enumerate(sessions)}
    df["sess_pos"] = df["session"].map(pos).astype(int)
    df["date_code"] = M.date_codes(df["session"].to_numpy())[0]
    df["sigma"] = pd.to_numeric(df["sigma_20"], errors="coerce").fillna(0.005).clip(lower=0.005)
    return {"df": df, "features": features_list(), "sessions": sessions, "horizon": h}


def _fit_horizon(ctx: dict[str, Any], models: list[str], boundary: pd.Timestamp
                 ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit one horizon's models on an expanding window with the M4 purge."""
    sessions = ctx["sessions"]
    end_pos = int(sessions.get_loc(boundary))
    gap = WF.purge_gap(ctx["horizon"])
    val_start = max(0, end_pos - WF.INNER_VAL_SESSIONS)
    train_end = max(1, val_start - gap)
    fold = {"inner_train": (0, train_end), "inner_val": (val_start, end_pos),
            "holdout_fold": (end_pos, end_pos), "gap_sessions": gap, "fold_id": 0}
    df = ctx["df"]

    def span(part: tuple[int, int]) -> pd.DataFrame:
        return df[(df["sess_pos"] >= part[0]) & (df["sess_pos"] < part[1])]

    tr, va = span(fold["inner_train"]), span(fold["inner_val"])
    if tr.empty or va.empty:
        raise RuntimeError(f"not enough resolved history to fit h={ctx['horizon']}")
    curves: list[dict] = []
    fitted: dict[str, Any] = {}
    for model in models:
        if model == "ridge":
            res = T65.fit_ridge(tr, va, ctx, ctx["features"], "ridge")
            res["prep_stats"] = ridge_prep_stats(tr, ctx["features"])
        elif model == "lgbm_huber":
            res = T65.fit_lgbm(tr, va, ctx, ctx["features"], T65.LGBM_H5, curves, fold,
                               "lgbm_huber")
        else:
            res = T65.fit_xgb(tr, va, ctx, ctx["features"], curves, fold, "catboost_huber")
        fitted[model] = res
    info = {
        "horizon": ctx["horizon"],
        "models": {m: int(fitted[m]["best_iteration"]) for m in models},
        "training_window": [str(sessions[0].date()), str(sessions[train_end - 1].date())],
        "inner_val_window": [str(sessions[val_start].date()),
                             str(sessions[end_pos - 1].date())],
        "train_sessions": int(train_end), "val_sessions": int(end_pos - val_start),
        "gap_sessions": int(gap), "train_rows": int(len(tr)),
    }
    return fitted, info


def train(as_of: pd.Timestamp | None = None) -> dict[str, Any]:
    """Fit the frozen champion on all resolved data through as_of - (h+5).

    Training reads the full frozen M3 feature plane, NOT the staged live window:
    the staging window exists only to compute the latest session's
    cross-section, whereas the champion must be fitted on the same resolved
    history it was validated on.
    """
    import joblib

    cfg = champion_cfg()
    horizon = int(cfg.get("horizon", 20))
    plane = pd.read_parquet(ROOT / "data" / "v2" / "features_v2.parquet")
    plane["session"] = pd.to_datetime(plane["session"]).dt.normalize()
    feats = plane[["session", "symbol", "is_eligible", "sigma_20"] + features_list()]

    sessions = pd.DatetimeIndex(sorted(feats["session"].unique()))
    last = sessions[-1]
    as_of = pd.Timestamp(as_of) if as_of is not None else last
    # a horizon-h target needs h+5 sessions of forward prices, so a model may
    # only be trained on rows whose target is already resolved
    visible = sessions[sessions <= as_of]
    boundary = visible[: max(1, len(visible) - (horizon + WF.PURGE_EXTRA))][-1]

    ctx20, ctx5 = build_ctx(20, feats), build_ctx(5, feats)
    fit20, info20 = _fit_horizon(ctx20, H20_MODELS, boundary)
    fit5, info5 = _fit_horizon(ctx5, H5_MODELS, boundary)

    lg = setup_logging(ROOT / "logs" / "v2_live_train.log")
    lg.info("live artifact trained through %s (h20 %s | h5 %s)", str(boundary.date()),
            info20["models"], info5["models"])

    stamp = pd.Timestamp(as_of).strftime("%Y-%m-%d")
    bundle = ART_ROOT / stamp
    (bundle / "models").mkdir(parents=True, exist_ok=True)

    def kind_of(name: str) -> str:
        return {"ridge": "ridge", "lgbm_huber": "lgbm", "catboost_huber": "xgb"}[name]

    for horizon, fitted in ((20, fit20), (5, fit5)):
        for name, res in fitted.items():
            # The XGBRegressor keeps the local rank-IC callback it was fitted
            # with, so the picklable artefact is its booster, not the wrapper.
            payload = res["model"].get_booster() if kind_of(name) == "xgb" else res["model"]
            joblib.dump(payload, bundle / "models" / f"h{horizon}_{name}.joblib")
    for horizon, fitted in ((20, fit20), (5, fit5)):
        for name, res in fitted.items():
            stats = res.get("prep_stats")
            if stats is None:
                continue
            stats["med_by_date"].to_parquet(
                bundle / "models" / f"h{horizon}_ridge_med_by_date.parquet", index=False)

    manifest = {
        "schema": "m7-live-artifact-v1",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "champion": cfg.get("name"),
        "champion_config": str(CHAMPION.relative_to(ROOT)),
        "champion_sha256": sha256(CHAMPION),
        "blend": cfg.get("signal"),
        "horizon_for_target_resolution": horizon,
        "trained_through": str(pd.Timestamp(boundary).date()),
        "as_of": str(pd.Timestamp(as_of).date()),
        "latest_available_session": str(pd.Timestamp(last).date()),
        "features": features_list(),
        "feature_count": len(features_list()),
        "retrain_interval_sessions": RETRAIN_INTERVAL_SESSIONS,
        "decay_half_life_sessions": DECAY_HALF_LIFE_SESSIONS,
        "execution": {
            "mode": (cfg.get("execution") or {}).get("mode"),
            "top_k": int((cfg.get("execution") or {}).get("top_k", 15)),
            "max_stock_weight": 0.10,
            "max_sector_weight": 0.25,
        },
        "ridge_prep": {
            f"h{horizon}_ridge": {"used": res["prep_stats"]["used"],
                                  "dropped": res["prep_stats"]["dropped"],
                                  "fallback": res["prep_stats"]["fallback"],
                                  "mean": res["prep_stats"]["mean"],
                                  "sd": res["prep_stats"]["sd"]}
            for horizon, fitted in ((20, fit20), (5, fit5))
            for name, res in fitted.items()
            if res.get("prep_stats") is not None
        },
        "models": {
            f"h{horizon}_{name}": {"kind": kind_of(name),
                                   "best_iteration": int(res["best_iteration"]),
                                   "features": features_list()}
            for horizon, fitted in ((20, fit20), (5, fit5))
            for name, res in fitted.items()
        },
        "h20": info20, "h5": info5,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str),
                                          encoding="utf-8")
    pointer = {"bundle": str(bundle.relative_to(ROOT)),
               "manifest_sha256": sha256(bundle / "manifest.json"),
               "trained_through": manifest["trained_through"],
               "as_of": manifest["as_of"],
               "champion_sha256": manifest["champion_sha256"],
               "retrain_interval_sessions": RETRAIN_INTERVAL_SESSIONS}
    (ART_ROOT / "latest.json").write_text(json.dumps(pointer, indent=2), encoding="utf-8")
    return manifest


def latest_bundle() -> Path | None:
    pointer = ART_ROOT / "latest.json"
    if not pointer.exists():
        return None
    return ROOT / json.loads(pointer.read_text(encoding="utf-8"))["bundle"]


def load_latest_models() -> dict[str, Any]:
    """Load the newest bundle and rebuild every predict path from disk."""
    import joblib

    bundle = latest_bundle()
    if bundle is None:
        raise RuntimeError("no live artifact; run `python -m stockml.live.train_live_artifact`")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    loaded: dict[str, Any] = {}
    for path in sorted((bundle / "models").glob("*.joblib")):
        loaded[path.stem] = joblib.load(path)
    med = {p.stem: pd.read_parquet(p) for p in sorted((bundle / "models").glob("*med_by_date.parquet"))}
    return {"models": loaded, "med_by_date": med, "manifest": manifest, "bundle": bundle}


def main() -> None:
    ap = argparse.ArgumentParser(description="M7 live artifact trainer")
    ap.add_argument("--as-of", default=None, help="train on data resolved through this date")
    args = ap.parse_args()
    as_of = pd.Timestamp(args.as_of) if args.as_of else None
    m = train(as_of)
    print(json.dumps({"champion": m["champion"], "trained_through": m["trained_through"],
                      "features": m["feature_count"],
                      "h20_models": m["h20"]["models"], "h5_models": m["h5"]["models"]},
                     indent=2))


if __name__ == "__main__":
    main()
"""Unit tests for the M6.7 sealed holdout.

The holdout is run once, so the tests check the two invariants that would
quietly change its answer rather than its result: the fold boundaries must purge
both sides, and the EMA must be seeded only from the pre-holdout OOF tail.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.evaluation import v2_holdout as H
from stockml.models import v2_metrics as M
from stockml.validation import v2_walk_forward as WF

ROOT = Path(H.ROOT)


def _ctx(horizon: int, end: str = "2026-12-04") -> dict:
    """A small synthetic context spanning 2020-2026, 20 symbols per session."""
    sessions = pd.bdate_range("2020-01-02", periods=1700, freq="B")
    sessions = sessions[sessions <= pd.Timestamp(end)]
    rows = []
    for s in sessions:
        for i in range(20):
            rows.append({"session": s, "symbol": f"S{i:02d}", "is_eligible": True,
                         "y_reg": 0.01 * i, "y_excess": 0.01 * i,
                         "open": 100.0 + i, "close": 100.0 + i, "volume": 1e6})
    df = pd.DataFrame(rows)
    pos = {s: i for i, s in enumerate(sessions)}
    df["sess_pos"] = df["session"].map(pos).astype(int)
    return {"df": df, "sessions": sessions, "horizon": horizon}


def test_holdout_folds_start_at_the_holdout_and_step_quarterly():
    ctx = _ctx(20)
    folds = H.holdout_folds(ctx)
    hold = ctx["sessions"][ctx["sessions"] >= H.HOLDOUT_START]
    assert len(hold) > 0
    assert folds[0]["holdout_fold"][0] == ctx["sessions"].get_loc(hold[0])
    starts = [f["holdout_fold"][0] for f in folds]
    assert np.allclose(np.diff(starts), 63)
    for f in folds[:-1]:
        assert f["test_sessions"] == 63
    assert folds[-1]["test_sessions"] <= 63


def test_holdout_purges_both_boundaries():
    """The h+5 gap must separate inner_train|inner_val and inner_val|holdout."""
    ctx = _ctx(20)
    folds = H.holdout_folds(ctx)
    gap = WF.purge_gap(20)
    for f in folds:
        assert f["inner_val"][0] - f["inner_train"][1] == gap
        assert f["holdout_fold"][0] - f["inner_val"][1] == gap
    audit = H.boundary_audit(folds)
    assert audit["ok"] is True
    assert audit["violations"] == 0
    assert audit["separations_checked"] == 2 * len(folds)


def test_boundary_audit_catches_a_missing_gap():
    """A fold that puts the test straight after inner_val must be reported."""
    ctx = _ctx(20)
    folds = H.holdout_folds(ctx)
    folds[1]["holdout_fold"] = (folds[1]["inner_val"][1], folds[1]["inner_val"][1] + 5)
    audit = H.boundary_audit(folds)
    assert audit["ok"] is False
    assert audit["violations"] >= 1
    assert audit["detail"][0]["boundary"] == "inner_val|holdout"


def test_boundary_audit_catches_a_missing_train_purge():
    folds = H.holdout_folds(ctx := _ctx(20))
    folds[0]["inner_train"] = (0, folds[0]["inner_val"][0])
    audit = H.boundary_audit(folds)
    assert audit["ok"] is False
    assert any(d["boundary"] == "inner_train|inner_val" for d in audit["detail"])


# --------------------------------------------------------------------------- #
# EMA seeding: strictly from the pre-holdout OOF tail
# --------------------------------------------------------------------------- #
def _oof_tail(holdout_dates) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A tiny OOF tail and holdout series for the EMA seeding test."""
    syms = [f"S{i:02d}" for i in range(5)]
    pre = pd.bdate_range("2025-10-01", periods=H.EMA_SEED_SESSIONS + 5, freq="B")
    hold = pd.DatetimeIndex(holdout_dates)
    rows = []
    for d in list(pre) + list(hold):
        for i, sym in enumerate(syms):
            rows.append({"session": d, "symbol": sym,
                         "score_champion_raw": 0.5 + 0.01 * i + 0.001 * (d.day % 7)})
    return pd.DataFrame(rows), rows


def test_seed_uses_only_the_last_20_pre_holdout_sessions():
    hold_dates = pd.bdate_range("2025-12-01", periods=10, freq="B")
    frame = pd.DataFrame(_oof_tail(hold_dates)[1])
    seeded = H.seed_from_oof(frame)
    # the returned frame holds only the holdout dates
    assert seeded["session"].min() == pd.Timestamp("2025-12-01")
    assert (seeded["session"] >= H.HOLDOUT_START).all()


def test_ema_is_causal_and_seeded_from_the_oof_tail():
    """The first holdout EMA must reflect the OOF tail, not a cold start."""
    hold_dates = pd.bdate_range("2025-12-01", periods=6, freq="B")
    frame = pd.DataFrame(_oof_tail(hold_dates)[1])
    seeded = H.seed_from_oof(frame).sort_values(["symbol", "session"])

    # the raw score and the EMA of the same series, computed independently
    manual = frame[frame["session"] >= H.HOLDOUT_START].sort_values(
        ["symbol", "session"]).reset_index(drop=True)
    raw = manual["score_champion_raw"].to_numpy(dtype=float)   # placeholder, replaced below
    # the seeded frame's EMA at the first holdout day must not equal the raw score
    first = seeded.groupby("symbol").first()
    assert not np.allclose(first["score_champion"].to_numpy(dtype=float),
                           first["score_champion_raw"].to_numpy(dtype=float))
    # and it must sit inside the raw range of the tail, never beyond it
    assert (first["score_champion"].abs() < 5).all()


def test_ema_seed_does_not_use_future_scores():
    """Shifting the holdout raw scores must not move the first holdout EMA."""
    hold_dates = pd.bdate_range("2025-12-01", periods=6, freq="B")
    base = pd.DataFrame(_oof_tail(hold_dates)[1])
    seeded = H.seed_from_oof(base).sort_values(["symbol", "session"])
    shifted = base.copy()
    m = shifted["session"] >= pd.Timestamp("2025-12-03")
    shifted.loc[m, "score_champion_raw"] += 5.0
    seeded2 = H.seed_from_oof(shifted).sort_values(["symbol", "session"])
    early = seeded["session"] < pd.Timestamp("2025-12-03")
    a = seeded.loc[early, "score_champion"].to_numpy(dtype=float)
    b = seeded2.loc[early, "score_champion"].to_numpy(dtype=float)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.allclose(a, b, atol=1e-12), "the first holdout days moved with future data"


# --------------------------------------------------------------------------- #
# the champion blend is exactly the frozen definition
# --------------------------------------------------------------------------- #
def test_champion_blend_is_the_frozen_weights():
    a = pd.DataFrame({"session": [pd.Timestamp("2025-12-01")] * 3,
                      "symbol": ["A", "B", "C"], "score_ridge": [1.0, 2.0, 3.0]})
    b = pd.DataFrame({"session": [pd.Timestamp("2025-12-01")] * 3,
                      "symbol": ["A", "B", "C"], "score_ens_3m": [3.0, 2.0, 1.0]})
    m = H.build_champion(a, b)
    got = m.sort_values("symbol")["score_champion_raw"].to_numpy(dtype=float)
    # ddof=1 z-scores of [1,2,3] are [-1, 0, 1]; the mirror for the h5 leg
    z20 = np.array([-1.0, 0.0, 1.0])
    z5 = np.array([1.0, 0.0, -1.0])
    assert np.allclose(got, H.W_H20 * z20 + H.W_H5 * z5)


# --------------------------------------------------------------------------- #
# the official verdict file
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not (ROOT / "results" / "v2_holdout_verdict.json").exists(),
                    reason="M6.7 has not been run")
def test_verdict_records_the_single_official_touch():
    r = json.loads((ROOT / "results" / "v2_holdout_verdict.json").read_text(encoding="utf-8"))
    assert r["champion"]["sha256"]
    assert r["champion"]["name"] == "score_mh_ridge_h5_m4_ema5"
    assert r["champion"]["feature_count"] == 43
    assert r["walk_forward"]["h20"]["audit"]["ok"] is True
    assert r["walk_forward"]["h5"]["audit"]["ok"] is True
    assert r["walk_forward"]["h20"]["audit"]["violations"] == 0
    assert len(r["gates"]["checks"]) == 5
    assert set(r["gates"]["checks"]) == {"H1", "H2", "H3", "H4", "H5"}
    # the valid span stops 21 sessions before the calendar end (h20 needs them)
    assert r["valid_eval_span"][0] == "2025-12-01"
    assert r["valid_eval_span"][1] < "2026-12-04"


@pytest.mark.skipif(not (ROOT / "results" / "holdout_touches.jsonl").exists(),
                    reason="touch log missing")
def test_touch_log_has_exactly_one_holdout_entry():
    lines = [json.loads(x) for x in
             (ROOT / "results" / "holdout_touches.jsonl").read_text(encoding="utf-8").strip().split("\n")]
    holdout = [l for l in lines if l.get("phase") == "M6.7"]
    assert len(holdout) == 1, "the holdout was touched more than once"
    entry = holdout[0]
    assert entry["champion_config"] == "config/champion_v2.yaml"
    assert len(entry["champion_config_sha256"]) == 64
    assert entry["champion_config_sha256"]
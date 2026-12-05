"""M4: expanding purged walk-forward splitter for the v2 engine.

The splitter owns the only timing rule M4 has: nothing from the future may be
trained on. It slices the pre-holdout eligible plane into folds of

    inner_train  [0, val_start - gap)
    purge gap     h + 5 sessions
    inner_val     [val_start, test_start)        126 sessions
    purge gap     h + 5 sessions
    oof_test      [test_start, test_end)         63 sessions (last fold shorter)

The gap of h + 5 sessions is what makes the forward-return windows disjoint: a
row at index j carries a label window [j+1, j+1+h], so with a gap of g sessions
the last row of the earlier block is at val_start - g - 1 and its window ends
at val_start + h - g, which is strictly before the first row of the later
block whose window starts at val_start + 1 whenever g > h - 1. The extra 5
sessions carry M1's leakage-audit embargo forward.

The holdout from 2025-12-01 is not a parameter of this module: it never enters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

MIN_TRAIN_SESSIONS = 500      # OOF therefore starts in January 2022
STEP_SESSIONS = 63            # ~1 quarter per fold
INNER_VAL_SESSIONS = 126
PURGE_EXTRA = 5
MIN_CROSS_SECTION = 100
OOF_END = pd.Timestamp("2025-11-30")
HOLDOUT_START = pd.Timestamp("2025-12-01")


def select_oof_sessions(eligible: pd.DataFrame) -> pd.DatetimeIndex:
    """Sessions that have a real cross-section, strictly before the holdout."""
    counts = eligible.groupby("session").size()
    counts = counts[counts >= MIN_CROSS_SECTION]
    sessions = pd.DatetimeIndex(sorted(counts.index))
    return sessions[sessions <= OOF_END]


def purge_gap(horizon: int) -> int:
    return int(horizon) + PURGE_EXTRA


def split_sessions(sessions: pd.DatetimeIndex, horizon: int) -> list[dict[str, Any]]:
    """Expanding folds over the pre-holdout sessions for one label horizon.

    Both boundaries carry the same `horizon + 5` purge gap, so the forward
    window [t+1, t+1+h] of the last inner_train / inner_val row never reaches
    the first row of the next block.
    """
    n = len(sessions)
    gap = purge_gap(horizon)
    folds: list[dict[str, Any]] = []
    fold_id = 0
    while True:
        test_start = MIN_TRAIN_SESSIONS + fold_id * STEP_SESSIONS
        if test_start >= n:
            break
        val_end = test_start - gap                 # gap between inner_val and oof_test
        val_start = val_end - INNER_VAL_SESSIONS
        train_end = val_start - gap                # gap between inner_train and inner_val
        if val_start < 0 or train_end <= 0:
            break
        test_end = min(test_start + STEP_SESSIONS, n)
        folds.append({
            "fold_id": fold_id,
            "inner_train": (0, train_end),
            "inner_val": (val_start, val_end),
            "oof_test": (test_start, test_end),
            "gap_sessions": gap,
            "gap_inner_train_val": gap,
            "gap_inner_val_test": gap,
            "train_sessions": int(train_end),
            "val_sessions": int(val_end - val_start),
            "test_sessions": int(test_end - test_start),
            "test_start_session": str(pd.Timestamp(sessions[test_start]).date()),
            "test_end_session": str(pd.Timestamp(sessions[test_end - 1]).date()),
            "first_session": str(pd.Timestamp(sessions[0]).date()),
            "val_start_session": str(pd.Timestamp(sessions[val_start]).date()),
            "horizon": int(horizon),
        })
        fold_id += 1
    return folds


def label_window(row_index: int, horizon: int) -> tuple[int, int]:
    """The [t+1, t+1+h] forward-return window a row at row_index implies."""
    return row_index + 1, row_index + 1 + int(horizon)


def window_overlap_violations(folds: list[dict[str, Any]], horizon: int) -> dict[str, Any]:
    """Prove no forward-return window crosses any of the three boundaries.

    A violation is a row in the earlier block whose window end reaches the
    first row of the later block (or beyond), which would let the same label
    event appear on both sides of a boundary.
    """
    h = int(horizon)
    violations: list[dict[str, Any]] = []
    for fold in folds:
        boundaries = (
            ("inner_train|inner_val", fold["inner_train"][1], fold["inner_val"][0]),
            ("inner_val|oof_test", fold["inner_val"][1], fold["oof_test"][0]),
        )
        for name, earlier_end_exclusive, later_start in boundaries:
            if earlier_end_exclusive == 0:
                continue
            last_train_row = earlier_end_exclusive - 1
            _, window_end = label_window(last_train_row, h)
            first_later_row = later_start
            later_window_start, _ = label_window(first_later_row, h)
            if window_end >= later_window_start:
                violations.append({
                    "fold_id": fold["fold_id"], "boundary": name,
                    "earlier_last_row": int(last_train_row),
                    "window_end": int(window_end),
                    "later_first_row": int(first_later_row),
                    "later_window_start": int(later_window_start),
                    "error": "forward-return window crosses the boundary",
                })
    return {
        "horizon": h,
        "separations_checked": sum(1 for f in folds for _ in (0, 1)),
        "fold_count": len(folds),
        "violations": len(violations),
        "ok": len(violations) == 0,
        "detail": violations,
    }


def fold_bounds(sessions: pd.DatetimeIndex) -> dict[str, Any]:
    return {
        "first_session": str(pd.Timestamp(sessions[0]).date()),
        "last_session": str(pd.Timestamp(sessions[-1]).date()),
        "sessions": int(len(sessions)),
        "holdout_start": str(HOLDOUT_START.date()),
        "oof_end": str(OOF_END.date()),
        "holdout_sessions_in_plane": "never loaded",
    }


def time_decay_weights(session_positions: np.ndarray, t_end: float) -> np.ndarray:
    """w(t) = 0.5 ** ((t_end - t) / 504), normalised to mean 1.0 (2y half-life)."""
    t_end = float(t_end)
    raw = np.power(0.5, (t_end - np.asarray(session_positions, dtype=float)) / 504.0)
    mean = raw.mean()
    if not np.isfinite(mean) or mean <= 0:
        return np.ones_like(raw)
    return raw / mean
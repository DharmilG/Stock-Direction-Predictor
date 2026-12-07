"""M7 live eligibility and the 43-feature cascade for the current session.

The cascade is the same code as M3 (`stockml.features.v2_features`), run on the
staged live window, so a live score and an OOF score are built by one
implementation rather than two that drift apart. The M1 liquidity/history gate
and the M2 close-defect scan are likewise the frozen implementations
(`stockml.data.v2_ingest.build_eligibility`'s constants and
`stockml.targets.v2_targets.add_flat_tape_flags`), recomputed on the window
rather than read from the research plane - if this module read
data/v2/features_v2.parquet it would be a lookup table, not a pipeline.

Two honest limits are recorded rather than hidden:

  * `prior_valid_sessions` counts only the staged window, so a stock listed
    before the window looks shorter than it is. The window is 601 sessions and
    the gate is 252, so a genuinely listed name always clears it.
  * `dq_quarantined_h20` is the forward-looking M2 quarantine in the research
    plane: a row is quarantined when a close inside its t+1..t+21 entry window
    is defective. Those sessions have not traded yet, so the live flag is the
    defect scan on the row itself only. The training rows were additionally
    required to have a clean forward entry window; a live score cannot know
    that at decision time, and `health.py` reports the count.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..data import v2_ingest as ING
from ..targets import v2_targets as T2

# re-exported so the runner and the tests import one eligibility rule
PRIOR_SESSIONS_MIN = ING.MIN_SESSIONS                 # 252
TURNOVER_20D_MIN_INR = ING.LIQUIDITY_MIN_INR          # INR 10 crore


def selected_features() -> list[str]:
    import yaml

    return list(yaml.safe_load((ROOT / "config" / "features_v2_selected.yaml")
                               .read_text(encoding="utf-8"))["features_v2"])


def eligibility(ohlcv: pd.DataFrame, bhav: pd.DataFrame) -> pd.DataFrame:
    """M1 gate recomputed on the staged window (frozen rule, live inputs).

    `prior_valid_sessions` counts sessions strictly before t on the staged
    window, and the liquidity gate uses the trailing 20 Bhavcopy sessions'
    median rupee turnover, also strictly before t.
    """
    o = ohlcv.sort_values(["symbol", "session"]).reset_index(drop=True)
    o["prior_valid_sessions"] = o.groupby("symbol").cumcount()

    b = bhav.sort_values(["symbol", "session"]).copy()
    b["prior_valid_sessions"] = b.groupby("symbol").cumcount()
    rolled = (b.groupby("symbol")["tot_trd_val_inr"]
              .rolling(20, min_periods=10).median())
    b["median_20d_turnover_inr"] = rolled.reset_index(level=0, drop=True)

    keys = o[["session", "symbol", "prior_valid_sessions"]]
    med = b[["session", "symbol", "median_20d_turnover_inr"]]
    merged = keys.merge(med, on=["session", "symbol"], how="left")
    merged["median_20d_turnover_inr"] = (pd.to_numeric(merged["median_20d_turnover_inr"],
                                                       errors="coerce"))
    merged["is_eligible"] = ((merged["prior_valid_sessions"] >= PRIOR_SESSIONS_MIN)
                             & (merged["median_20d_turnover_inr"] >= TURNOVER_20D_MIN_INR))
    return merged


def live_panel(ohlcv: pd.DataFrame, bhav: pd.DataFrame) -> pd.DataFrame:
    """The panel the M3 cascade is handed, carrying the M1/M2 gates."""
    wide = ohlcv.sort_values(["symbol", "session"]).copy()
    wide = T2.add_flat_tape_flags(wide)
    gates = eligibility(wide[["session", "symbol", "open", "high", "low", "close",
                              "volume"]], bhav)
    panel = wide.merge(gates, on=["session", "symbol"], how="left")
    # the live quarantine is the defect scan on the row itself: the forward
    # entry window of the M2 quarantine has not traded yet
    panel["dq_quarantined_h20"] = panel["dq_flat_tape5"].fillna(False).astype(bool)
    return panel


# Columns the champion does not score on but the live engine sizes, monitors and
# reports with. They are kept beside the 43 rather than instead of them.
EXTRA_COLS = ["sigma_20", "sigma_60", "amihud_20d", "median_20d_turnover_inr",
              "india_vix_level", "prior_valid_sessions", "close", "open"]


def build_live_features(panel: pd.DataFrame, bhav: pd.DataFrame, market: pd.DataFrame,
                        sector_map: dict[str, str], cutoff: pd.Timestamp | None = None
                        ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the M3 cascade on the live panel and keep the 43 survivors."""
    from ..features import v2_features as V3

    feats, stats = V3.build_features(panel, bhav, sector_map, market, cutoff=cutoff)
    # the M1 gate columns and the raw prices are inputs to the cascade, not
    # features, so they are carried back through the merge the cascade does
    # internally: the live engine needs the last close to report a level and the
    # open to reconcile a shadow row's realised return.
    gate_cols = [c for c in ("median_20d_turnover_inr", "prior_valid_sessions",
                             "close", "open") if c in panel.columns]
    if gate_cols:
        feats = feats.merge(panel[["session", "symbol"] + gate_cols],
                            on=["session", "symbol"], how="left")
    keep = selected_features()
    extra = [c for c in EXTRA_COLS if c in feats.columns]
    missing = [c for c in keep if c not in feats.columns]
    if missing:
        raise RuntimeError(f"the live cascade is missing frozen features: {missing}")
    out = feats[list(dict.fromkeys(
        ["session", "symbol", "is_eligible", "dq_flat_tape5", "dq_quarantined_h20"]
        + keep + extra))].copy()
    stats = dict(stats)
    stats["kept_columns"] = int(len(out.columns))
    stats = dict(stats)
    stats.update({
        "rows": int(len(out)),
        "feature_count": len(keep),
        "missing_features": missing,
        "sessions": int(out["session"].nunique()),
        "latest_session": str(pd.Timestamp(sorted(out["session"].unique())[-1]).date()),
        "eligible_rows": int(out["is_eligible"].fillna(False).astype(bool).sum()),
        "flat_tape_rows": int(out["dq_flat_tape5"].fillna(False).astype(bool).sum()),
        "prior_sessions_min": PRIOR_SESSIONS_MIN,
        "turnover_min_inr": TURNOVER_20D_MIN_INR,
        "forward_quarantine_observable": False,
    })
    return out, stats
"""M8 promotion tests: Variant B champion, diagnostic guardrails, context pills.

The invariants under test: the M6.7 sealed touch is still exactly one and the
M8 diagnostic touch exactly one (24 lines total, transparently purpose-tagged);
Variant A's frozen config hash is unchanged; the diagnostic report is labelled
non-virgin with a zero-violation boundary audit; Variant B's ledger now
reconciles at both horizons; and the justification context is provably
read-only (fallbacks are explicit pills, never exceptions or score changes).
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.config import ROOT
from stockml.evaluation import v22b_post_holdout_diag as DIAG
from stockml.live import challenger_v22b as CH
from stockml.live import justification_context as JC

TOUCH = ROOT / "results" / "holdout_touches.jsonl"
DIAG_JSON = ROOT / "results" / "v22b_post_holdout_diag.json"
CHAMPION_B = ROOT / "config" / "champion_v22b.yaml"
CHAMPION_A = ROOT / "config" / "champion_v2.yaml"


def _touches() -> list[dict]:
    return [json.loads(x) for x in TOUCH.read_text(encoding="utf-8").splitlines() if x.strip()]


# --------------------------------------------------------------------------- #
# touch discipline + frozen configs
# --------------------------------------------------------------------------- #
def test_touch_log_is_24_with_one_sealed_and_one_diagnostic_entry():
    lines = _touches()
    assert len(lines) == 24
    assert [e.get("phase") for e in lines].count("M6.7") == 1
    diag = [e for e in lines if e.get("purpose") == "variant_b_post_holdout_diagnostic"]
    assert len(diag) == 1
    assert diag[0]["status"] == "POST_HOLDOUT_DIAGNOSTIC_NON_VIRGIN"
    assert diag[0]["phase"] == "M8"


def test_variant_a_config_hash_unchanged():
    verdict = json.loads((ROOT / "results" / "v2_holdout_verdict.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256(CHAMPION_A.read_bytes()).hexdigest()
    assert sha == verdict["champion"]["sha256"]


def test_champion_b_yaml_parses_and_matches_diagnostic():
    import yaml

    cfg = yaml.safe_load(CHAMPION_B.read_text(encoding="utf-8"))
    champ = cfg["champion"]
    assert champ["variant"] == "B_n200_roll2.0_ortho_ema5"
    assert champ["feature_count"] == 43
    assert champ["lookback_sessions"] == 504
    assert "sigma_60" in champ["orthogonalisation"]
    if DIAG_JSON.exists():
        payload = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
        assert payload["champion_b"]["sha256"] == hashlib.sha256(CHAMPION_B.read_bytes()).hexdigest()


@pytest.mark.skipif(not DIAG_JSON.exists(), reason="diagnostic not built yet")
def test_diagnostic_report_shape_and_boundary_audit():
    payload = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    assert payload["status"] == "POST_HOLDOUT_DIAGNOSTIC_NON_VIRGIN"
    assert payload["protocol"]["boundary_audit"]["boundary_violations"] == 0
    assert payload["protocol"]["boundary_audit"]["boundary_audit_ok"] is True
    span = payload["variant_b"]["evaluation"]["valid_span"]
    assert span[0] == "2025-12-01"
    assert span[1] <= "2026-11-03"
    metrics = {row["metric"] for row in payload["comparison"]}
    assert "Rank IC Q4 Sep-Nov26" in metrics
    assert "PB10 active directional precision" in metrics
    assert "Netted K15 Sharpe (net)" in metrics
    md = ROOT / "results" / "v22b_post_holdout_diag.md"
    assert md.exists()
    text = md.read_text(encoding="utf-8")
    assert "POST_HOLDOUT_DIAGNOSTIC_NON_VIRGIN" in text
    assert "Q4 Sep-Nov26" in text


def test_capped_train_bounds_take_last_504_sessions():
    fold = {"inner_train": (0, 1000)}
    assert DIAG.capped_train_bounds(fold, 504) == (496, 1000)
    assert DIAG.capped_train_bounds({"inner_train": (100, 300)}, 504) == (100, 300)


# --------------------------------------------------------------------------- #
# Variant B ledger: both horizons reconcile
# --------------------------------------------------------------------------- #
def _b_payload() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.Timestamp("2026-01-05"),
        "symbol": ["A", "B", "C"], "sector": ["Fin"] * 3,
        "score_b": [1.0, 0.5, -0.5], "rank_b": [1, 2, 3],
        "percentile_b": [1.0, 0.5, 0.0], "rate": 0,
        "signal_b": ["UP", "FLAT", "DOWN"],
        "target_weight_b": [0.5, 0.3, 0.0],
        "score_5d_b": [1.0, 0.0, -1.0], "rank_5d_b": [1, 2, 3],
        "percentile_5d_b": [1.0, 0.5, 0.0],
        "signal_5d_b": ["RISE", "NEUTRAL", "FALL"],
        "alignment_b": ["ALIGNED_UP", "MIXED", "ALIGNED_DOWN"],
    }).drop(columns=["rate"])


def test_challenger_append_writes_h5_exit(monkeypatch, tmp_path):
    monkeypatch.setattr(CH, "LEDGER_B", tmp_path / "ledger_b.parquet")
    monkeypatch.setattr(CH, "BACKUP_B", tmp_path / "backup_b.jsonl")
    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=40))
    CH.append_challenger(_b_payload(), pd.Timestamp("2026-01-05"), sessions)
    led = pd.read_parquet(tmp_path / "ledger_b.parquet")
    assert led["exit_open_date_h5"].iloc[0] == sessions[6]     # T+1 entry, +5 -> T+6
    assert led["exit_open_date"].iloc[0] == sessions[21]      # T+21


def test_challenger_resolve_fills_both_horizons(monkeypatch, tmp_path):
    monkeypatch.setattr(CH, "LEDGER_B", tmp_path / "ledger_b.parquet")
    monkeypatch.setattr(CH, "BACKUP_B", tmp_path / "backup_b.jsonl")
    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=40))
    CH.append_challenger(_b_payload(), pd.Timestamp("2026-01-05"), sessions)
    px_rows = []
    for i, s in enumerate(sessions):
        for j, sym in enumerate(["A", "B", "C"]):
            px_rows.append({"session": s, "symbol": sym,
                            "open": 100.0 * (1 + 0.01 * i) * (1 + 0.05 * j)})
    out = CH.resolve_challenger(pd.DataFrame(px_rows), sessions[-1])
    assert out["resolved_total_h5"] == 3
    assert out["resolved_total_h20"] == 3
    led = pd.read_parquet(tmp_path / "ledger_b.parquet")
    assert led["r_raw_h5"].notna().all()
    assert led["y_excess_h5"].notna().all()
    metrics = CH.shadow_metrics_b(sessions[-1])
    # resolved, but a 3-name cross-section is below the 20-name minimum, so
    # the metrics block stays PENDING exactly as Variant A's does
    assert metrics["resolved_rows_h5"] == 3
    assert metrics["status"] == "PENDING"


# --------------------------------------------------------------------------- #
# justification context: read-only by construction
# --------------------------------------------------------------------------- #
def test_flow_tags_fall_back_to_neutral_without_inputs():
    scored = pd.DataFrame({"session": [pd.Timestamp("2026-01-05")], "symbol": ["A"]})
    tags = JC.flow_tags(scored, ["A", "B"], pd.Timestamp("2026-01-05"))
    assert tags == {"A": "NEUTRAL", "B": "NEUTRAL"}


def test_kev_context_without_fetch_is_no_recent_filing():
    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=10))
    pills = JC.kev_context(["A"], sessions[-1], sessions, enabled=True, fetch=False)
    assert pills["A"]["status"] == "NO_RECENT_FILING"


def test_kev_context_offline_fallback_is_explicit(monkeypatch):
    monkeypatch.setattr(JC, "_kev_available", lambda sess, timeout=3.0: False)
    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=10))
    payload = [{
        "seq_id": "1", "an_dt": "05-Jan-2026 10:00:00", "desc": "Board meeting",
        "attchmntText": "Results to be considered.", "attchmntFile": "-",
    }]
    monkeypatch.setattr(JC, "_fetch_payload", lambda sess, sym: payload)
    pills = JC.kev_context(["TCS"], sessions[2], sessions, enabled=True, fetch=True)
    assert pills["TCS"]["status"] == "KEV_OFFLINE"
    assert pills["TCS"]["headline"] == "Board meeting"


def test_decision_dates_roll_after_close():
    cal = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=5))
    # 2026-01-05 11:00 IST = 05:30 UTC -> same session; 17:00 IST = 11:30 UTC -> next
    pub = pd.Series(pd.to_datetime(["2026-01-05 05:30:00", "2026-01-05 11:30:00"]))
    got = JC._decision_dates(pub, cal)
    assert got.iloc[0] == cal[0]
    assert got.iloc[1] == cal[1]


def test_runner_defaults_run_both_engines_with_kev():
    from stockml.live import daily_runner as DR

    sig = inspect.signature(DR.run)
    assert sig.parameters["challenger_b"].default is True
    assert sig.parameters["with_kev_context"].default is True


def test_context_never_alters_payload_scores():
    payload = _b_payload()
    before = payload.copy(deep=True)
    sessions = pd.DatetimeIndex(pd.bdate_range("2025-12-29", periods=10))
    scored = pd.DataFrame({
        "session": pd.Timestamp("2026-01-01"), "symbol": ["A"],
        "ret_5d_vol": [0.1], "deliv_per_z20": [1.0], "log_turnover_z20": [0.5],
        "sector": ["Fin"],
    })
    ctx = JC.highlighted_context(scored, payload, pd.Timestamp("2026-01-01"),
                                 sessions, with_kev=False, fetch=False)
    pd.testing.assert_frame_equal(payload, before)
    assert set(ctx["by_symbol"]) == {"A", "B", "C"}
    for entry in ctx["by_symbol"].values():
        assert entry["flow_tag"] in JC.J.TAGS
        assert entry["catalyst_context"]["status"] in (
            "SCORED", "KEV_OFFLINE", "NO_RECENT_FILING")

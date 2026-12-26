"""M8.1 unit tests: post-mortem classifier priority and scorecard math."""

from __future__ import annotations

import pandas as pd
import pytest

from stockml.live import post_mortem as PM


def _miss(**over):
    base = {"side": "RISE", "r_raw": -0.03, "y_excess": -0.01,
            "flow_tag": None, "verdict": "Clean Bullish",
            "top_driver_slug": "ret_20d_vol_xs_z", "warned": False,
            "kev_direction": None}
    base.update(over)
    return base


def test_shock_beats_everything():
    reason, _why = PM.classify_miss(
        _miss(warned=True), sector_ret=-0.05,
        shock={"filing_date": "2026-12-08", "headline": "Profit warning",
               "kev_direction": "strongly_negative"})
    assert reason == "POST_SIGNAL_FILING_SHOCK"


def test_sector_wave_beats_warning():
    reason, _why = PM.classify_miss(
        _miss(warned=True, r_raw=-0.04, y_excess=-0.005), sector_ret=-0.03,
        shock=None)
    assert reason == "SECTOR_MACRO_WAVE"


def test_warning_beats_rebound_driver():
    reason, _why = PM.classify_miss(
        _miss(warned=True, flow_tag="UNJUSTIFIED_SPIKE",
              top_driver_slug="dist_from_52w_high"),
        sector_ret=None, shock=None)
    assert reason == "IGNORED_CONTEXT_WARNING"


def test_rebound_driver_falls_through_to_slow_bleed():
    reason, _why = PM.classify_miss(
        _miss(top_driver_slug="max_dd_60d"), sector_ret=None, shock=None)
    assert reason == "SLOW_BLEED_OR_REBOUND_FAIL"


def test_small_miss_is_market_noise():
    reason, _why = PM.classify_miss(
        _miss(r_raw=-0.008), sector_ret=-0.005, shock=None)
    assert reason == "MARKET_NOISE"


def test_verdict_rules():
    assert PM.ui_verdict("RISE", "ALIGNED_UP", "JUSTIFIED_UP", None) == "Clean Bullish"
    assert PM.ui_verdict("RISE", "ALIGNED_UP", "JUSTIFIED_DOWN", None) == "Oversold · Check Risk"
    assert PM.ui_verdict("RISE", "ALIGNED_UP", "UNJUSTIFIED_SPIKE", None) == "Stretched · Watch"
    assert PM.ui_verdict("FALL", "ALIGNED_DOWN", "JUSTIFIED_DOWN", None) == "Strong Avoid"


def _ledger_b(rows: int = 40) -> pd.DataFrame:
    dec = pd.Timestamp("2026-12-04")
    data = []
    for i in range(rows):
        rise = i % 2 == 0
        data.append({
            "decision_date": dec, "symbol": f"S{i:02d}",
            "sector": "Fin" if i < 20 else "IT",
            "signal_5d_b": "RISE" if rise else "FALL",
            "score_5d_b": 2.0 if rise else -2.0,
            "alignment_b": "ALIGNED_UP" if rise else "ALIGNED_DOWN",
            "entry_open_date": pd.Timestamp("2026-12-07"),
            "exit_open_date_h5": pd.Timestamp("2026-12-14"),
            "resolved_h5": True,
            "r_raw_h5": 0.02 if rise else -0.02,
            "y_excess_h5": 0.015 if rise else -0.015,
        })
    return pd.DataFrame(data)


def test_build_variant_scorecard_on_synthetic_ledger(tmp_path):
    path = tmp_path / "ledger_b.parquet"
    _ledger_b().to_parquet(path)
    shocks = PM.ShockIndex(announcements=pd.DataFrame(), score_with_kev=False)
    out = PM.build_variant(path, "b", shocks, {})
    s = out["summary"]
    assert s["total_resolved_active"] == 40
    assert s["correct_count"] == 40
    assert s["hit_rate_pct"] == 100.0
    assert s["rank_ic"] is not None
    assert out["top_hits"]


def test_build_variant_miss_reason_attached(tmp_path):
    led = _ledger_b(4)
    led.loc[0, "y_excess_h5"] = -0.01
    led.loc[0, "r_raw_h5"] = -0.005
    path = tmp_path / "ledger_b.parquet"
    led.to_parquet(path)
    shocks = PM.ShockIndex(announcements=pd.DataFrame(), score_with_kev=False)
    out = PM.build_variant(path, "b", shocks, {})
    miss = [r for r in out["records"] if not r["correct"]]
    assert miss and miss[0]["reason"] == "MARKET_NOISE"
    assert out["summary"]["wrong_count"] == 1


@pytest.mark.skipif(not PM.OUT.exists(), reason="post-mortem artefact not built")
def test_post_mortem_artefact_shape():
    import json

    payload = json.loads(PM.OUT.read_text(encoding="utf-8"))
    for variant in ("a", "b"):
        s = payload["variants"][variant]["summary"]
        assert "total_resolved_active" in s
        assert "normal_days_hit_rate_pct" in s
        assert "driver_blame" in s


def test_post_mortem_endpoint_read_only():
    from stockml.api import dashboard_v2_live as API

    resp = API.live_post_mortem("b")
    assert resp["mode"] == API.MODE
    assert "data" in resp

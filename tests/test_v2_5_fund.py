"""Unit tests for Wave v2.5: PIT fundamentals, valuation sleeve, zero dilution.

The invariants: a filing can never be used before its decision session, the
earnings yield cannot jump at a split, the fair-value benchmark is fit on that
date's own cross-section only, and non-active rows keep the pure Variant B
score bit-for-bit.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.data import pit_fundamentals as PIT
from stockml.features import v25_val_features as VF

ROOT = Path(PIT.ROOT)
TOUCH = ROOT / "results" / "holdout_touches.jsonl"
FUND_PATH = ROOT / "data" / "v25" / "pit_fundamentals_nifty200.parquet"


def test_touch_log_is_sealed():
    lines = TOUCH.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 24  # 23 sealed + 1 transparent M8 diagnostic
    assert [json.loads(x).get("phase") for x in lines].count("M6.7") == 1


# --------------------------------------------------------------------------- #
# PIT discipline
# --------------------------------------------------------------------------- #
def test_decision_date_never_precedes_period_end_plus_one():
    if not FUND_PATH.exists():
        pytest.skip("fundamentals plane not built yet")
    df = pd.read_parquet(FUND_PATH, columns=["decision_date", "period_end"])
    assert (pd.to_datetime(df["decision_date"])
            - pd.to_datetime(df["period_end"])).dt.days.min() >= 1


def test_fundamentals_plane_is_strictly_pre_holdout():
    if not FUND_PATH.exists():
        pytest.skip("fundamentals plane not built yet")
    df = pd.read_parquet(FUND_PATH, columns=["decision_date", "broadcast_ts"])
    assert pd.to_datetime(df["decision_date"]).max() < pd.Timestamp("2025-12-01")
    assert pd.to_datetime(df["broadcast_ts"]).max() < pd.Timestamp("2025-12-01")


def test_choose_records_prefers_consolidated_per_quarter():
    records = [
        {"toDate": "31-Dec-2024", "consolidated": "Non-Consolidated", "seqNumber": "1"},
        {"toDate": "31-Dec-2024", "consolidated": "Consolidated", "seqNumber": "2"},
        {"toDate": "30-Sep-2024", "consolidated": "Non-Consolidated", "seqNumber": "3"},
        {"toDate": "", "consolidated": "Consolidated", "seqNumber": "4"},
    ]
    chosen = PIT.choose_records(records)
    assert len(chosen) == 2
    by_period = {r["toDate"]: r["seqNumber"] for r in chosen}
    assert by_period["31-Dec-2024"] == "2"
    assert by_period["30-Sep-2024"] == "3"


def test_xbrl_parser_reads_the_current_quarter_not_segments():
    """Segment facts must not masquerade as company totals."""
    xml = b"""<?xml version="1.0"?>
<xbrl xmlns="http://www.xbrl.org/2003/instance" xmlns:t="urn:test">
 <context id="OneD"><entity><identifier>X</identifier></entity>
  <period><startDate>2024-10-01</startDate><endDate>2024-12-31</endDate></period></context>
 <context id="Seg01D"><entity><identifier>X</identifier></entity>
  <period><startDate>2024-10-01</startDate><endDate>2024-12-31</endDate></period>
  <scenario><t:member>Seg</t:member></scenario></context>
 <context id="NineD"><entity><identifier>X</identifier></entity>
  <period><startDate>2024-04-01</startDate><endDate>2024-12-31</endDate></period></context>
 <t:RevenueFromOperations contextRef="Seg01D">999.0</t:RevenueFromOperations>
 <t:RevenueFromOperations contextRef="OneD">100.0</t:RevenueFromOperations>
 <t:RevenueFromOperations contextRef="NineD">280.0</t:RevenueFromOperations>
 <t:ProfitLossForPeriodFromContinuingOperations contextRef="OneD">12.0</t:ProfitLossForPeriodFromContinuingOperations>
 <t:BasicEarningsLossPerShareFromContinuingOperations contextRef="OneD">3.0</t:BasicEarningsLossPerShareFromContinuingOperations>
 <t:ProfitBeforeTax contextRef="OneD">18.0</t:ProfitBeforeTax>
 <t:FinanceCosts contextRef="OneD">2.0</t:FinanceCosts>
 <t:DepreciationDepletionAndAmortisationExpense contextRef="OneD">1.0</t:DepreciationDepletionAndAmortisationExpense>
</xbrl>"""
    out = PIT.parse_xbrl_bytes(xml, pd.Timestamp("2024-12-31"))
    assert out["revenue"] == pytest.approx(100.0)
    assert out["net_profit"] == pytest.approx(12.0)
    assert out["eps_basic"] == pytest.approx(3.0)
    assert out["operating_profit"] == pytest.approx(21.0)


def test_xbrl_parser_accepts_undefined_oned_contexts():
    """Pre-2021 instances reference OneD facts without defining the context."""
    xml = b"""<?xml version="1.0"?>
<xbrl xmlns="http://www.xbrl.org/2003/instance" xmlns:t="urn:test">
 <t:RevenueFromOperations contextRef="OneD">381720000000.0</t:RevenueFromOperations>
 <t:ProfitLossForPeriodFromContinuingOperations contextRef="OneD">81530000000.0</t:ProfitLossForPeriodFromContinuingOperations>
</xbrl>"""
    out = PIT.parse_xbrl_bytes(xml, pd.Timestamp("2019-06-30"))
    assert out["revenue"] == pytest.approx(381720000000.0)
    assert out["net_profit"] == pytest.approx(81530000000.0)


# --------------------------------------------------------------------------- #
# split-invariant earnings yield
# --------------------------------------------------------------------------- #
def _synthetic_plane(split_at: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One symbol, 60 sessions, a 2:1 split at session `split_at`.

    Adjusted close is back-adjusted (50 throughout, as retrieved today);
    unadjusted traded close halves at the split. PAT is 200 every quarter;
    EPS is 2.0 on 100 shares before the split and 1.0 on 200 after it.
    """
    dates = pd.bdate_range("2025-01-06", periods=60)
    rows = []
    for i, d in enumerate(dates):
        post = i >= split_at
        rows.append({
            "session": d, "symbol": "X", "sector": "Fin",
            "close": 50.0,
            "spot_close_unadj": 50.0 if post else 100.0,
            "sigma_60": 0.02, "ret_20d_vol_xs_z": 0.0,
        })
    base = pd.DataFrame(rows)
    # six quarterly filings; the fifth is the first filed after the split
    dec_idx = [2, 9, 16, 23, 35, 45]
    fund = pd.DataFrame({
        "symbol": ["X"] * 6,
        "period_end": pd.to_datetime(
            ["2024-09-30", "2024-12-31", "2025-03-31",
             "2025-06-30", "2025-09-30", "2025-12-31"]),
        "decision_date": [dates[i] for i in dec_idx],
        "revenue": [400.0] * 6, "operating_profit": [40.0] * 6,
        "net_profit": [200.0] * 6,
        "eps_basic": [2.0, 2.0, 2.0, 2.0, 1.0, 1.0],
    })
    return base, fund


def test_earnings_yield_does_not_jump_at_a_split():
    """PAT TTM 800 over a 10,000 market cap is 8% before the split, and must
    still read 8% immediately after it (price halved, share count doubled by
    the factor rescaling) and after the next filing lands."""
    base, fund = _synthetic_plane()
    out = VF.build(base, fund)
    x = out.sort_values("session").reset_index(drop=True)
    pre = x["earnings_yield_ttm"].iloc[29]      # last pre-split session w/ 4 filings
    post_no_filing = x["earnings_yield_ttm"].iloc[31]   # split passed, no new filing
    post_filing = x["earnings_yield_ttm"].iloc[40]      # first post-split filing in
    assert pre == pytest.approx(0.08, rel=1e-6)
    assert post_no_filing == pytest.approx(0.08, rel=1e-6)
    assert post_filing == pytest.approx(0.08, rel=1e-6)


# --------------------------------------------------------------------------- #
# fair-value benchmark causality + truncation
# --------------------------------------------------------------------------- #
def _big_synthetic(n_syms: int = 30, n_sess: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2025-01-06", periods=n_sess)
    rows = []
    for d in dates:
        for i in range(n_syms):
            rows.append({
                "session": d, "symbol": f"S{i:02d}",
                "sector": ["Fin", "Cap", "Hea"][i % 3],
                "close": 100.0 + i, "spot_close_unadj": 100.0 + i,
                "sigma_60": 0.02, "ret_20d_vol_xs_z": float(rng.normal()),
                "ret_5d_vol": float(rng.normal(0, 0.02)),
            })
    base = pd.DataFrame(rows)
    fund_rows = []
    for i in range(n_syms):
        for q, pe in enumerate(pd.DatetimeIndex(
                ["2024-09-30", "2024-12-31", "2025-03-31"])):
            fund_rows.append({
                "symbol": f"S{i:02d}", "period_end": pe,
                "decision_date": pe + pd.Timedelta(days=30),
                "revenue": 1000.0 * (1 + 0.01 * i),
                "operating_profit": 150.0, "net_profit": 100.0,
                "eps_basic": 1.0 + 0.01 * i,
            })
    return base, pd.DataFrame(fund_rows)


def test_fair_value_gap_is_same_date_only():
    """Recomputing with later sessions removed must not move earlier gaps."""
    base, fund = _big_synthetic()
    full = VF.build(base, fund)
    cut = pd.Timestamp("2025-02-14")
    sub = VF.build(base[base["session"] <= cut].copy(),
                   fund[fund["decision_date"] <= cut].copy())
    a = full[full["session"] <= cut].sort_values(
        ["session", "symbol"]).reset_index(drop=True)
    b = sub.sort_values(["session", "symbol"]).reset_index(drop=True)
    assert len(a) == len(b)
    for col in ("valuation_gap_z", "earnings_yield_ttm", "ey_sec_z"):
        av = pd.to_numeric(a[col], errors="coerce").to_numpy(dtype=float)
        bv = pd.to_numeric(b[col], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(av) & np.isfinite(bv)
        assert np.allclose(av[ok], bv[ok], atol=1e-12), col


def test_truncation_proof_is_exact_on_synthetic_plane():
    base, fund = _big_synthetic(n_syms=12, n_sess=45)
    proof = VF.truncation_proof(base, fund, sample_sessions=3)
    assert proof["passes"] is True
    assert proof["worst_abs_diff"] <= 1e-12


def test_quadrant_rule():
    frame = pd.DataFrame({
        "ret_20d_vol_xs_z": [1.0, 1.0, -1.0, -1.0, 0.0],
        "fund_health_score": [1.0, -1.0, 1.0, -1.0, 1.0],
    })
    tags = VF.quadrant(frame).tolist()
    assert tags == ["FUND_JUSTIFIED_RALLY", "UNJUSTIFIED_HYPE_SPIKE",
                    "UNJUSTIFIED_VALUE_DIP", "FUND_JUSTIFIED_BREAKDOWN", "NEUTRAL"]


# --------------------------------------------------------------------------- #
# zero dilution + artefacts
# --------------------------------------------------------------------------- #
def test_blend_leaves_stale_rows_bit_exact():
    from stockml.evaluation import v24_ablation as AB

    frame = pd.DataFrame({
        "session": pd.Timestamp("2025-01-02"),
        "score": [1.0, -1.0, 0.5], "score_val_h20": [5.0, -5.0, 5.0],
        "has_val_event": [True, True, False],
    })
    out = AB.blend(frame, "score", "score_val_h20", 0.30,
                   active_col="has_val_event")
    assert out.iloc[2] == frame["score"].iloc[2]


@pytest.mark.skipif(not FUND_PATH.exists(), reason="fundamentals plane not built yet")
def test_fundamentals_plane_coverage_shape():
    df = pd.read_parquet(FUND_PATH)
    assert df["symbol"].nunique() >= 180
    for col in ("revenue", "operating_profit", "net_profit", "eps_basic"):
        frac = pd.to_numeric(df[col], errors="coerce").notna().mean()
        assert frac > 0.7, (col, frac)


@pytest.mark.skipif(not (ROOT / "results" / "v25_valuation_ablation_report.json").exists(),
                    reason="ablation report not built yet")
def test_ablation_report_shape():
    payload = json.loads((ROOT / "results" / "v25_valuation_ablation_report.json")
                         .read_text(encoding="utf-8"))
    assert payload["guardrails"]["holdout_touches_lines"] == 23
    assert payload["truncation"]["passes"] is True
    assert "G6_PASS" in payload["gate_G6"]
    md = ROOT / "results" / "v25_valuation_ablation_report.md"
    if md.exists():
        text = md.read_text(encoding="utf-8")
        for token in ("Quadrant", "Gate G6", "B+Val"):
            assert token in text, token
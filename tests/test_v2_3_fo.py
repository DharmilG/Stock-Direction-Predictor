"""Unit tests for Wave v2.3: F&O positioning pillar + Variant B challenger.

The invariants that matter: both archive formats parse into one schema, rupee
OI is invariant to a split/lot change, the basis uses the unadjusted spot, the
features are bit-identical under truncation, and the challenger can never touch
Variant A's ledger.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.data import fo_bhavcopy as FO
from stockml.features import v23_fo_features as F23
from stockml.live import challenger_v22b as CH
from stockml.live import shadow_ledger as L

ROOT = Path(FO.ROOT)
TOUCH = ROOT / "results" / "holdout_touches.jsonl"
FO_PATH = ROOT / "data" / "v23" / "fo_bhavcopy_nifty200.parquet"


def _zip_bytes(csv_text: str, member: str = "day.csv") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(member, csv_text)
    return buf.getvalue()


LEGACY_CSV = (
    "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,"
    "SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,\n"
    "FUTSTK,RELIANCE,30-Jan-2020,0,XX,1540,1550,1530,1542,1542,1000,1542.0,"
    "50000,1200,02-JAN-2020,\n"
    "OPTSTK,RELIANCE,30-Jan-2020,1500,CE,20,25,18,22,22,3000,66.0,90000,5000,02-JAN-2020,\n"
    "OPTSTK,RELIANCE,30-Jan-2020,1500,PE,15,19,12,16,16,2500,40.0,70000,-1000,02-JAN-2020,\n"
    "FUTIDX,BANKNIFTY,30-Jan-2020,0,XX,32000,32100,31900,32050,32050,9999,999.0,"
    "111,222,02-JAN-2020,\n"
)

UDIFF_CSV = (
    "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,"
    "XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,"
    "LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,"
    "ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,"
    "Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4\n"
    "2025-01-02,2025-01-02,FO,NSE,STF,1,,RELIANCE,,2025-01-30,2025-01-30,0,XX,"
    "RELIANCE25JANFUT,2900,2950,2890,2940,2940,2900,2935,2940,60000,1500,1200,"
    "352800000,50,F1,250,,,,\n"
    "2025-01-02,2025-01-02,FO,NSE,STO,2,,RELIANCE,,2025-01-30,2025-01-30,2900,CE,"
    "RELIANCE25JAN2900CE,40,50,35,45,45,40,2935,45,80000,4000,2000,90000000,20,F1,250,,,,\n"
    "2025-01-02,2025-01-02,FO,NSE,STO,3,,RELIANCE,,2025-01-30,2025-01-30,2900,PE,"
    "RELIANCE25JAN2900PE,30,38,25,33,33,30,2935,33,60000,-2000,1500,49500000,15,F1,250,,,,\n"
)


# --------------------------------------------------------------------------- #
# guards
# --------------------------------------------------------------------------- #
def test_touch_log_is_sealed():
    lines = TOUCH.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 24  # 23 sealed + 1 transparent M8 diagnostic
    assert [json.loads(x).get("phase") for x in lines].count("M6.7") == 1


# --------------------------------------------------------------------------- #
# archive parsing: legacy + UDiFF
# --------------------------------------------------------------------------- #
def test_legacy_format_parses_and_converts_lakhs_to_rupees():
    frame = FO.parse_day_bytes(_zip_bytes(LEGACY_CSV), {"RELIANCE"})
    assert len(frame) == 3                       # FUT + CE + PE; index future dropped
    fut = frame[frame["kind"] == "FUT"].iloc[0]
    assert fut["symbol"] == "RELIANCE"
    assert fut["settle"] == 1542.0
    assert fut["oi"] == 50000.0
    # VAL_INLAKH is lakhs: 1542.0 lakh == 1542 * 1e5 rupees
    assert fut["val_inr"] == pytest.approx(1542.0 * 1e5)
    opts = frame[frame["kind"] == "OPT"].sort_values("opt_type")
    assert opts["opt_type"].tolist() == ["CE", "PE"]
    assert frame["session"].iloc[0] == pd.Timestamp("2020-01-02")


def test_udiff_format_parses_and_keeps_rupees():
    frame = FO.parse_day_bytes(_zip_bytes(UDIFF_CSV, "BhavCopy.csv"), {"RELIANCE"})
    assert len(frame) == 3
    fut = frame[frame["kind"] == "FUT"].iloc[0]
    assert fut["settle"] == 2940.0
    assert fut["oi"] == 60000.0
    # UDiFF traded value is already rupees - no lakh scaling
    assert fut["val_inr"] == pytest.approx(352_800_000.0)
    assert fut["expiry"] == pd.Timestamp("2025-01-30")


def test_parser_rejects_error_pages_and_keeps_only_requested_symbols():
    assert FO.parse_day_bytes(b"<html>404</html>", {"RELIANCE"}).empty
    frame = FO.parse_day_bytes(_zip_bytes(UDIFF_CSV), {"SBIN"})
    assert frame.empty


def test_urls_switch_format_on_2024_07_08():
    legacy = FO.urls_for_date(pd.Timestamp("2024-07-05").date())
    udiff = FO.urls_for_date(pd.Timestamp("2024-07-08").date())
    assert any("fo05JUL2024bhav.csv.zip" in u for u in legacy)
    assert any("BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip" in u for u in udiff)
    assert all("nseindia.com" in u for u in legacy + udiff)


def test_aggregation_picks_front_expiry_and_totals():
    frame = FO.parse_day_bytes(_zip_bytes(LEGACY_CSV), {"RELIANCE"})
    agg = FO.aggregate_day(frame)
    row = agg.iloc[0]
    assert bool(row["is_fo_eligible"]) is True
    assert row["fut_close_front"] == 1542.0
    assert row["fut_oi_total"] == 50000.0
    assert row["opt_ce_oi_total"] == 90000.0
    assert row["opt_pe_oi_total"] == 70000.0
    assert row["opt_ce_vol"] == 3000.0
    assert row["days_to_expiry"] == 28


# --------------------------------------------------------------------------- #
# split invariance: rupee OI and unadjusted-spot basis
# --------------------------------------------------------------------------- #
def _fo_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_rupee_oi_is_split_invariant():
    """A 2:1 split doubles contracts and halves price; rupee OI must not move."""
    dates = pd.bdate_range("2025-01-02", periods=3)
    rows = []
    # day 0-1: price 100, OI 1000 contracts. day 2: split -> price 50, OI 2000.
    for i, d in enumerate(dates):
        rows.append({
            "session": d, "symbol": "X", "is_fo_eligible": True,
            "spot_close_unadj": 100.0 if i < 2 else 50.0,
            "fut_close_front": 100.0 if i < 2 else 50.0,
            "fut_oi_total": 1000.0 if i < 2 else 2000.0,
            "fut_oi_front": 1000.0 if i < 2 else 2000.0,
            "fut_oi_next": 0.0, "fut_chg_in_oi": 0.0, "fut_contracts": 0.0,
            "fut_val_inr": 0.0, "days_to_expiry": 20,
            "opt_ce_oi_total": 0.0, "opt_pe_oi_total": 0.0,
            "opt_ce_vol": 0.0, "opt_pe_vol": 0.0,
            "ret_5d_vol": 0.01, "sigma_20": 0.02,
        })
    raw = F23.build_raw(_fo_frame(rows))
    # contracts doubled, but rupee OI is identical, so the change is exactly 0
    assert raw["oi_chg_1d_pct"].iloc[2] == pytest.approx(0.0, abs=1e-12)
    assert raw["_rupee_oi"].iloc[2] == pytest.approx(raw["_rupee_oi"].iloc[1])


def test_basis_uses_unadjusted_spot_not_adjusted():
    """With a split-adjusted spot the basis would read +120%; unadjusted it is +10%."""
    rows = []
    for d in pd.bdate_range("2025-01-02", periods=2):
        rows.append({
            "session": d, "symbol": "X", "is_fo_eligible": True,
            "spot_close_unadj": 100.0,          # traded close, unadjusted
            "close": 50.0,                      # split-adjusted close (must be ignored)
            "fut_close_front": 110.0, "fut_oi_total": 1000.0,
            "fut_oi_front": 1000.0, "fut_oi_next": 0.0, "fut_chg_in_oi": 0.0,
            "fut_contracts": 0.0, "fut_val_inr": 0.0, "days_to_expiry": 365,
            "opt_ce_oi_total": 0.0, "opt_pe_oi_total": 0.0,
            "opt_ce_vol": 0.0, "opt_pe_vol": 0.0,
            "ret_5d_vol": 0.01, "sigma_20": 0.02,
        })
    raw = F23.build_raw(_fo_frame(rows))
    # (110/100 - 1) * (365/365) = +10%; the adjusted spot would give +120%
    assert raw["fut_basis_pct"].iloc[0] == pytest.approx(0.10, abs=1e-12)


def test_basis_annualises_by_days_to_expiry():
    rows = [{
        "session": pd.Timestamp("2025-01-02"), "symbol": "X", "is_fo_eligible": True,
        "spot_close_unadj": 100.0, "fut_close_front": 101.0,
        "fut_oi_total": 1.0, "fut_oi_front": 1.0, "fut_oi_next": 0.0,
        "fut_chg_in_oi": 0.0, "fut_contracts": 0.0, "fut_val_inr": 0.0,
        "days_to_expiry": 10,
        "opt_ce_oi_total": 0.0, "opt_pe_oi_total": 0.0,
        "opt_ce_vol": 0.0, "opt_pe_vol": 0.0,
        "ret_5d_vol": 0.0, "sigma_20": 0.02,
    }]
    raw = F23.build_raw(_fo_frame(rows))
    assert raw["fut_basis_pct"].iloc[0] == pytest.approx(0.01 * 365.0 / 10.0)


# --------------------------------------------------------------------------- #
# quadrant + finalisation
# --------------------------------------------------------------------------- #
def test_quadrant_tag_matches_price_and_oi_signs():
    frame = pd.DataFrame({
        "is_fo_eligible": [True, True, True, True, False],
        "ret_5d_vol": [0.05, 0.05, -0.05, -0.05, 0.05],
        "oi_chg_5d_pct": [0.10, -0.10, 0.10, -0.10, 0.10],
    })
    tags = F23.quadrant(frame).tolist()
    assert tags == ["LONG_BUILDUP", "SHORT_COVERING", "SHORT_BUILDUP",
                    "LONG_UNWINDING", "NOT_FO"]


def test_finalize_imputes_non_fo_to_zero_and_keeps_indicator():
    rows = []
    for i in range(30):
        rows.append({
            "session": pd.Timestamp("2025-01-02"), "symbol": f"S{i:02d}",
            "is_fo_eligible": i < 20, "fut_basis_pct": float(i) if i < 20 else np.nan,
        })
    out = F23.finalize(pd.DataFrame(rows), cols=["fut_basis_pct"])
    assert out["fut_basis_pct"].iloc[20:].tolist() == [0.0] * 10
    assert out["is_fo_eligible"].iloc[:20].tolist() == [1.0] * 20
    assert out["is_fo_eligible"].iloc[20:].tolist() == [0.0] * 10
    # FO names are daily-z centred: mean ~0 over the eligible set
    assert out["fut_basis_pct"].iloc[:20].mean() == pytest.approx(0.0, abs=1e-9)


def test_truncation_proof_on_a_synthetic_frame():
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2025-01-02", periods=40)
    rows = []
    for d in dates:
        for i in range(6):
            rows.append({
                "session": d, "symbol": f"S{i}", "is_fo_eligible": i < 4,
                "spot_close_unadj": 100.0 + rng.normal(0, 1),
                "fut_close_front": 101.0 + rng.normal(0, 1),
                "fut_oi_total": 1000.0 * (1 + 0.01 * i),
                "fut_oi_front": 800.0, "fut_oi_next": 200.0,
                "fut_chg_in_oi": 0.0, "fut_contracts": 0.0, "fut_val_inr": 0.0,
                "days_to_expiry": 20,
                "opt_ce_oi_total": 500.0, "opt_pe_oi_total": 700.0,
                "opt_ce_vol": 10.0, "opt_pe_vol": 12.0,
                "ret_5d_vol": rng.normal(0, 0.02), "ret_1d_vol": rng.normal(0, 0.01),
                "sigma_20": 0.02,
            })
    raw = _fo_frame(rows)
    built = F23.build(raw)
    assert "fo_justify_5d" in built.columns
    proof = F23.truncation_proof(raw, sample_sessions=3)
    assert proof["passes"] is True
    assert proof["worst_abs_diff"] <= 1e-12


# --------------------------------------------------------------------------- #
# Variant B challenger isolation
# --------------------------------------------------------------------------- #
def test_challenger_paths_are_disjoint_from_variant_a():
    assert CH.LEDGER_B != L.LEDGER
    assert CH.BACKUP_B != L.BACKUP
    assert "v22b" in CH.LEDGER_B.name and "v22b" in CH.BACKUP_B.name
    assert str(CH.ART_ROOT_B) != str(ROOT / "artifacts" / "v2_live")
    # and the module refuses to run if that ever stops being true
    CH._assert_isolated()


def test_challenger_append_is_idempotent_and_never_touches_variant_a(
        monkeypatch, tmp_path):
    ledger_b = tmp_path / "ledger_b.parquet"
    backup_b = tmp_path / "backup_b.jsonl"
    monkeypatch.setattr(CH, "LEDGER_B", ledger_b)
    monkeypatch.setattr(CH, "BACKUP_B", backup_b)
    a_before = (hashlib.sha256(L.LEDGER.read_bytes()).hexdigest()
                if L.LEDGER.exists() else None)

    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=40))
    payload = pd.DataFrame({
        "date": pd.Timestamp("2026-01-05"),
        "symbol": ["A", "B", "C"], "sector": ["Fin"] * 3,
        "score_b": [1.0, 0.5, -0.5], "rank_b": [1, 2, 3],
        "percentile_b": [1.0, 0.5, 0.0], "signal_b": ["UP", "FLAT", "DOWN"],
        "target_weight_b": [0.5, 0.3, 0.0],
    })
    first = CH.append_challenger(payload, pd.Timestamp("2026-01-05"), sessions)
    assert first["appended"] == 3
    second = CH.append_challenger(payload, pd.Timestamp("2026-01-05"), sessions)
    assert second["appended"] == 0 and second["already_present"] is True
    assert len(pd.read_parquet(ledger_b)) == 3
    lines = [json.loads(x) for x in backup_b.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(lines) == 3
    keys = [(r["decision_date"][:10], r["symbol"]) for r in lines]
    assert len(set(keys)) == 3
    row = pd.read_parquet(ledger_b).iloc[0]
    assert row["entry_open_date"] == sessions[1]
    assert row["exit_open_date"] == sessions[21]
    a_after = (hashlib.sha256(L.LEDGER.read_bytes()).hexdigest()
               if L.LEDGER.exists() else None)
    assert a_before == a_after, "the challenger touched Variant A's ledger"


def test_challenger_training_window_is_rolling_504():
    from stockml.live import challenger_v22b as CH2

    assert CH2.CAP_SESSIONS == 504
    source = Path(CH2.__file__).read_text(encoding="utf-8")
    assert "train_end - int(cap_sessions)" in source


# --------------------------------------------------------------------------- #
# artefacts
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not FO_PATH.exists(), reason="F&O plane not built yet")
def test_fo_plane_is_strictly_pre_holdout_and_explicit():
    fo = pd.read_parquet(FO_PATH)
    assert pd.to_datetime(fo["session"]).max() < pd.Timestamp("2025-12-01")
    assert fo["is_fo_eligible"].all()
    # a name outside F&O simply has no rows - missingness is explicit, not zero-filled
    assert fo["symbol"].nunique() < 200
    for col in ("fut_close_front", "fut_oi_total", "opt_ce_oi_total", "opt_pe_oi_total",
                "days_to_expiry"):
        assert col in fo.columns, col


@pytest.mark.skipif(not (ROOT / "results" / "v23_fo_coverage.json").exists(),
                    reason="F&O coverage report not built yet")
def test_fo_coverage_report_shape():
    report = json.loads((ROOT / "results" / "v23_fo_coverage.json").read_text(encoding="utf-8"))
    assert report["future_timestamp_violations"] == 0
    assert report["range"]["last"] <= "2025-11-30"
    cov = report["coverage"]
    assert 0.2 < cov["_total"]["coverage_frac"] < 1.0
    for year in ("2020", "2021", "2022", "2023", "2024", "2025"):
        assert year in cov, year


@pytest.mark.skipif(not (ROOT / "results" / "v23_fo_ablation_report.json").exists(),
                    reason="ablation report not built yet")
def test_ablation_report_shape():
    payload = json.loads((ROOT / "results" / "v23_fo_ablation_report.json")
                         .read_text(encoding="utf-8"))
    assert payload["guardrails"]["holdout_touches_lines"] == 23
    assert payload["fo_features"]["truncation"]["passes"] is True
    for name in ("h20_composite_B", "h20_composite_BFO",
                 "h5_standalone_B", "h5_standalone_BFO"):
        assert name in payload["evaluations"], name
        assert payload["evaluations"][name]["full"]["rank_ic"]["nw_maxlags"] in (5, 20)
    assert "G6_PASS" in payload["gate_G6"]
    md = ROOT / "results" / "v23_fo_ablation_report.md"
    if md.exists():
        text = md.read_text(encoding="utf-8")
        for token in ("Quadrant", "Gate G6", "BFO"):
            assert token in text, token
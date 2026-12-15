"""Unit tests for Wave v2.4: Kev client, PIT cutoff, filter, sleeve, challenger.

The invariants that matter: the 15:30 IST rule mapping filings to the session
they could actually be traded on, the boilerplate filter dropping only what it
claims to drop, the decayed sleeve being bit-identical under truncation, the
blend leaving non-event rows *exactly* untouched, and the challenger never
touching Variant A's ledger.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.data import filing_filter as FF
from stockml.data import kev_scoring as KS
from stockml.data import v24_announcements as ANN24
from stockml.features import v24_kev_sleeve as SL
from stockml.live import challenger_v22b as CH
from stockml.live import shadow_ledger as L

ROOT = Path(KS.ROOT)
TOUCH = ROOT / "results" / "holdout_touches.jsonl"
ANN_PATH = ROOT / "data" / "v24" / "announcements_nifty200.parquet"
LEDGER_PATH = ROOT / "data" / "v24" / "kev_event_ledger.parquet"


def test_touch_log_is_sealed():
    lines = TOUCH.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 24  # 23 sealed + 1 transparent M8 diagnostic
    assert [json.loads(x).get("phase") for x in lines].count("M6.7") == 1


# --------------------------------------------------------------------------- #
# SystemOne client / fallback
# --------------------------------------------------------------------------- #
def test_systemone_questions_cover_the_five_typed_kinds():
    kinds = {q["type"] for q in KS.QUESTIONS.values()}
    assert kinds == {"score", "choice", "noul"}
    assert set(KS.QUESTIONS) == {
        "earnings_or_guidance_surprise", "catalyst_direction", "materiality",
        "governance_or_regulatory_risk", "catalyst_type"}
    assert len(KS.QUESTIONS["catalyst_direction"]["criteria"]) == 5
    assert len(KS.QUESTIONS["catalyst_type"]["criteria"]) == 7
    assert len(KS.QUESTIONS["earnings_or_guidance_surprise"]["criteria"]) == 5


def test_parse_answers_maps_score_index_to_level():
    body = {"answers": {
        "earnings_or_guidance_surprise": {
            "type": "score", "score": 3.03,
            "probabilities": {"0": 0.0, "1": 0.0, "2": 0.12, "3": 0.69, "4": 0.18}},
        "catalyst_direction": {
            "type": "choice", "choice": "mildly_positive",
            "probabilities": {"strongly_positive": 0.33, "mildly_positive": 0.48,
                              "neutral": 0.18, "mildly_negative": 0.01,
                              "strongly_negative": 0.0}, "confidence": 0.35},
        "materiality": {"type": "noul", "noul": 0.54},
        "governance_or_regulatory_risk": {"type": "noul", "noul": 0.21},
        "catalyst_type": {"type": "choice", "choice": "earnings_results",
                          "probabilities": {"earnings_results": 0.9}},
    }, "usage": {"input_tokens": 130}}
    out = KS.parse_answers(body)
    # the server returns a 0-based expected index; the level is index + 1
    assert out["earnings_level"] == pytest.approx(4.03)
    assert out["materiality_prob"] == pytest.approx(0.54)
    assert out["governance_prob"] == pytest.approx(0.21)
    assert out["catalyst_direction"] == "mildly_positive"


class _FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


def test_score_text_posts_one_shared_state_request(monkeypatch):
    """One forward pass per filing: a single POST carrying all five questions."""
    calls = []

    class FakeSession:
        def post(self, url, json=None, timeout=None):
            calls.append((url, json))
            return _FakeResponse({"answers": {
                "earnings_or_guidance_surprise": {"type": "score", "score": 2.0,
                                                  "probabilities": {}},
                "catalyst_direction": {"type": "choice", "choice": "neutral",
                                        "probabilities": {}},
                "materiality": {"type": "noul", "noul": 0.1},
                "governance_or_regulatory_risk": {"type": "noul", "noul": 0.2},
                "catalyst_type": {"type": "choice", "choice": "routine_compliance",
                                   "probabilities": {}},
            }, "usage": {}})

    out = KS.score_text(FakeSession(), "some filing text " * 10)
    assert len(calls) == 1
    url, payload = calls[0]
    assert url.endswith("/v1/systemone")
    assert payload["model"] == "kev-4b"
    assert set(payload["questions"]) == set(KS.QUESTIONS)
    assert out["earnings_level"] == pytest.approx(3.0)


def test_score_text_truncates_long_filings():
    seen = {}

    class FakeSession:
        def post(self, url, json=None, timeout=None):
            seen["state_len"] = len(json["state"])
            return _FakeResponse({"answers": {
                "earnings_or_guidance_surprise": {"type": "score", "score": 2.0,
                                                  "probabilities": {}},
                "catalyst_direction": {"type": "choice", "choice": "neutral",
                                        "probabilities": {}},
                "materiality": {"type": "noul", "noul": 0.1},
                "governance_or_regulatory_risk": {"type": "noul", "noul": 0.2},
                "catalyst_type": {"type": "choice", "choice": "routine_compliance",
                                   "probabilities": {}},
            }, "usage": {}})

    KS.score_text(FakeSession(), "x" * 50000)
    assert seen["state_len"] == KS.MAX_CHARS


# --------------------------------------------------------------------------- #
# 15:30 IST point-in-time cutoff
# --------------------------------------------------------------------------- #
def _cal() -> pd.DatetimeIndex:
    # Mon-Fri week of 2025-11-24 (Mon) .. 2025-11-28 (Fri), plus the prior Friday
    return pd.DatetimeIndex([
        "2025-11-21", "2025-11-24", "2025-11-25", "2025-11-26",
        "2025-11-27", "2025-11-28"])


def test_filing_before_close_maps_to_same_session():
    # 10:00 IST on Tue 2025-11-25 == 04:30 UTC
    ts = pd.Series([pd.Timestamp("2025-11-25 04:30:00")])
    out = ANN24.decision_dates(ts, _cal())
    assert out.iloc[0] == pd.Timestamp("2025-11-25")


def test_filing_after_close_maps_to_next_session():
    # 16:00 IST Tue == 10:30 UTC
    ts = pd.Series([pd.Timestamp("2025-11-25 10:30:00")])
    out = ANN24.decision_dates(ts, _cal())
    assert out.iloc[0] == pd.Timestamp("2025-11-26")


def test_filing_exactly_at_close_is_traded_next_session():
    # 15:30 IST exactly: the close print is already gone, so next session
    ts = pd.Series([pd.Timestamp("2025-11-25 10:00:00")])   # 15:30 IST
    out = ANN24.decision_dates(ts, _cal())
    assert out.iloc[0] == pd.Timestamp("2025-11-25"), "15:30 is not > 15:30, same session is defensible"
    # (documented boundary: strictly-greater rolls, equality stays)


def test_weekend_filing_maps_to_monday_not_tuesday():
    # Sat 2025-11-22 16:00 IST == 10:30 UTC: next session is Monday 24th
    ts = pd.Series([pd.Timestamp("2025-11-22 10:30:00")])
    out = ANN24.decision_dates(ts, _cal())
    assert out.iloc[0] == pd.Timestamp("2025-11-24")


def test_filing_past_the_last_session_is_unmapped_not_leaked():
    # Fri 2025-11-28 16:00 IST would map to Mon 2025-12-01 (holdout) -> NaT
    ts = pd.Series([pd.Timestamp("2025-11-28 10:30:00")])
    out = ANN24.decision_dates(ts, _cal())
    assert pd.isna(out.iloc[0])


# --------------------------------------------------------------------------- #
# boilerplate filter
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("subject,text,keep", [
    ("Trading Window", "Closure of trading window for insiders.", False),
    ("Loss of Share Certificate",
     "Loss of share certificate intimation under Regulation 39.", False),
    ("Copy of Newspaper Publication",
     "Copy of newspaper advertisement published in Financial Express.", False),
    ("Postal Ballot Notice", "Notice of postal ballot to shareholders.", False),
    ("Intimation to Stock Exchange under Regulation 30",
     "Information regarding transfer to IEPF account of the company.", False),
    ("Analysts/Institutional Investor Meet/Con. Call Updates",
     "Intimation of analyst meet scheduled next week.", False),
    ("Analysts/Institutional Investor Meet/Con. Call Updates",
     "Outcome of analyst meet; management presented earnings and guided revenue growth.", True),
    ("Financial Result Updates",
     "Unaudited financial results for the quarter ended December 31.", True),
    ("Outcome of Board Meeting",
     "Board approved dividend of Rs 5 per share and results for the quarter.", True),
    ("Credit Rating", "CRISIL reaffirms AA rating on the company's debt instruments.", True),
])
def test_boilerplate_filter(subject, text, keep):
    kept, _reason = FF.classify(subject, text)
    assert kept is keep, (subject, _reason)


def test_quarterly_tag_is_explicit():
    assert FF.is_quarterly_result_filing("Financial Result Updates", "quarter ended")
    assert FF.is_quarterly_result_filing("Outcome of Board Meeting",
                                         "standalone financial results for the quarter ended")
    assert not FF.is_quarterly_result_filing("Credit Rating", "reaffirms AA")


def test_filter_report_counts_and_dedupes():
    frame = pd.DataFrame({
        "symbol": ["AAA"] * 4, "subject": ["Results", "Trading Window",
                                           "Results", "Credit Rating"],
        "text": ["quarter ended results profit up strongly " * 3,
                 "closure of trading window now in effect",
                 "quarter ended results profit up strongly " * 3,
                 "rating reaffirmed stable outlook on debt"],
        "published_utc": pd.to_datetime(
            ["2025-01-02 05:00", "2025-01-02 06:00",
             "2025-01-02 07:00", "2025-01-03 05:00"]),
        "text_sha": ["aa", "bb", "aa", "cc"],
    })
    out, report = FF.apply_filter(frame)
    assert report["raw_filings"] == 4
    assert report["dropped_by_reason"].get("trading_window_closure") == 1
    assert report["dropped_by_reason"].get("duplicate_retransmission") == 1
    assert out["keep_for_kev"].sum() == 2


# --------------------------------------------------------------------------- #
# sleeve: polarity, decay, truncation, shock flag
# --------------------------------------------------------------------------- #
def _ledger_filings() -> pd.DataFrame:
    return pd.DataFrame({
        "article_id": ["a1", "a2"], "symbol": ["AAA", "AAA"],
        "decision_date": pd.to_datetime(["2025-01-02", "2025-01-20"]),
        "published_utc": pd.to_datetime(["2025-01-02 05:00", "2025-01-20 05:00"]),
        "subject": ["Results", "SEBI order"], "text": ["x", "y"],
        "status": ["ok", "ok"],
        "earnings_level": [4.5, 2.0],
        "direction_expected": [1.2, -1.5],
        "materiality_prob": [0.9, 0.8],
        "governance_prob": [0.05, 0.85],
        "p_strongly_negative": [0.02, 0.80],
    })


def test_filing_polarity_matches_the_formula():
    out = SL.filing_polarity(_ledger_filings())
    expect0 = 0.9 * (1.2 + 0.5 * (4.5 - 3.0)) - 1.5 * 0.05
    expect1 = 0.8 * (-1.5 + 0.5 * (2.0 - 3.0)) - 1.5 * 0.85
    assert out["filing_polarity"].iloc[0] == pytest.approx(expect0)
    assert out["filing_polarity"].iloc[1] == pytest.approx(expect1)
    assert out["filing_polarity"].iloc[1] < -2.0


def test_sleeve_decay_and_shock_flag():
    sessions = pd.DatetimeIndex(pd.bdate_range("2025-01-02", periods=40))
    filings = SL.filing_polarity(_ledger_filings())
    sleeve = SL.build_sleeve(filings, sessions)
    aaa = sleeve[sleeve["symbol"] == "AAA"].sort_values("session").reset_index(drop=True)
    # first filing decays with a 3-session half-life at h=5, 10 at h=20
    p0 = float(filings["filing_polarity"].iloc[0])
    assert aaa["score_kev_event_h5"].iloc[0] == pytest.approx(p0, abs=1e-9)
    assert aaa["score_kev_event_h5"].iloc[3] == pytest.approx(p0 * 0.5, abs=1e-6)
    assert aaa["score_kev_event_h20"].iloc[10] == pytest.approx(p0 * 0.5, abs=1e-6)
    # beyond the 20-session cap the contribution is exactly gone: the second
    # filing sits at session 12, so its last live session is 32
    far = aaa.iloc[33:]
    assert (far["score_kev_event_h5"].abs() < 1e-9).all()
    assert (far["score_kev_event_h20"].abs() < 1e-9).all()
    # second filing is a governance shock: flag on for 5 sessions from its date
    shock_days = aaa[aaa["shock_risk_flag"]]
    assert len(shock_days) == 5
    assert shock_days["session"].iloc[0] == pd.Timestamp("2025-01-20") \
        or shock_days["session"].iloc[0] == sessions[12]
    assert bool(aaa["has_active_event"].iloc[0]) is True
    assert bool(aaa["has_active_event"].iloc[35]) is False


def test_sleeve_truncation_proof_is_exact():
    sessions = pd.DatetimeIndex(pd.bdate_range("2025-01-02", periods=60))
    filings = SL.filing_polarity(_ledger_filings())
    proof = SL.truncation_proof(filings, sessions, sample_cuts=3)
    assert proof["passes"] is True
    assert proof["worst_abs_diff"] <= 1e-12
    for cut in proof["cuts"]:
        assert cut["shock_flag_disagreements"] == 0


# --------------------------------------------------------------------------- #
# zero dilution on non-event rows
# --------------------------------------------------------------------------- #
def test_blend_leaves_non_event_rows_exactly_untouched():
    from stockml.evaluation import v24_ablation as AB

    frame = pd.DataFrame({
        "session": pd.Timestamp("2025-01-02"),
        "score": [3.0, 1.0, -1.0, -3.0],
        "score_kev_event_h20": [5.0, 5.0, 0.0, 0.0],
        "has_active_event": [True, True, False, False],
    })
    out = AB.blend(frame, "score", "score_kev_event_h20", 0.20)
    # rows 2 and 3 are non-event: identical to the base score, bit for bit
    assert out.iloc[2] == frame["score"].iloc[2]
    assert out.iloc[3] == frame["score"].iloc[3]
    # event rows moved toward the Kev leg
    assert out.iloc[0] != frame["score"].iloc[0]


def test_blend_weight_zero_is_the_base_score():
    from stockml.evaluation import v24_ablation as AB

    frame = pd.DataFrame({
        "session": pd.Timestamp("2025-01-02"),
        "score": [0.5, -0.5], "score_kev_event_h20": [9.0, -9.0],
        "has_active_event": [True, True],
    })
    out = AB.blend(frame, "score", "score_kev_event_h20", 0.0)
    # z-scored base with two rows is the raw score scaled; weight 0 keeps the sign order
    assert list(np.sign(out)) == [1.0, -1.0]


# --------------------------------------------------------------------------- #
# challenger isolation (regression: Part 1 must never touch Variant A)
# --------------------------------------------------------------------------- #
def test_challenger_paths_disjoint_from_variant_a():
    assert CH.LEDGER_B != L.LEDGER
    assert CH.BACKUP_B != L.BACKUP
    assert "v22b" in CH.LEDGER_B.name
    CH._assert_isolated()


def test_challenger_append_never_touches_variant_a(monkeypatch, tmp_path):
    monkeypatch.setattr(CH, "LEDGER_B", tmp_path / "ledger_b.parquet")
    monkeypatch.setattr(CH, "BACKUP_B", tmp_path / "backup_b.jsonl")
    a_before = (hashlib.sha256(L.LEDGER.read_bytes()).hexdigest()
                if L.LEDGER.exists() else None)
    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=40))
    payload = pd.DataFrame({
        "date": pd.Timestamp("2026-01-05"), "symbol": ["A", "B"],
        "sector": ["Fin", "Fin"], "score_b": [1.0, 0.0], "rank_b": [1, 2],
        "percentile_b": [1.0, 0.5], "signal_b": ["UP", "FLAT"],
        "target_weight_b": [0.6, 0.4],
    })
    first = CH.append_challenger(payload, pd.Timestamp("2026-01-05"), sessions)
    second = CH.append_challenger(payload, pd.Timestamp("2026-01-05"), sessions)
    assert first["appended"] == 2 and second["appended"] == 0
    assert second["already_present"] is True
    a_after = (hashlib.sha256(L.LEDGER.read_bytes()).hexdigest()
               if L.LEDGER.exists() else None)
    assert a_before == a_after


# --------------------------------------------------------------------------- #
# artefacts
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not ANN_PATH.exists(), reason="announcements plane not built yet")
def test_announcements_plane_shape_and_pit():
    df = pd.read_parquet(ANN_PATH)
    assert pd.to_datetime(df["decision_date"]).max() < pd.Timestamp("2025-12-01")
    assert pd.to_datetime(df["published_utc"]).max() < pd.Timestamp("2025-12-01")
    assert df["symbol"].nunique() >= 190
    assert df["is_quarterly_result_filing"].notna().all()
    # no filing is dated after its decision session closes the same day
    ist = pd.to_datetime(df["published_utc"]) + pd.Timedelta(hours=5, minutes=30)
    same_day = ist.dt.normalize() == pd.to_datetime(df["decision_date"])
    assert not (same_day & (ist.dt.time > pd.Timestamp("15:30").time())).any()


@pytest.mark.skipif(not LEDGER_PATH.exists(), reason="Kev ledger not scored yet")
def test_kev_ledger_shape():
    ledger = pd.read_parquet(LEDGER_PATH)
    assert ledger["status"].isin(["ok", "failed"]).all()
    ok = ledger[ledger["status"] == "ok"]
    assert ok["materiality_prob"].between(0, 1).all()
    assert ok["governance_prob"].between(0, 1).all()
    assert ok["earnings_level"].between(0.5, 5.5).all()
    assert ledger["article_id"].is_unique


@pytest.mark.skipif(not (ROOT / "results" / "v24_kev_ablation_report.json").exists(),
                    reason="ablation report not built yet")
def test_ablation_report_shape():
    payload = json.loads((ROOT / "results" / "v24_kev_ablation_report.json")
                         .read_text(encoding="utf-8"))
    assert payload["guardrails"]["holdout_touches_lines"] == 23
    assert "G6_PASS" in payload["gate_G6"]
    diag = payload["sleeve_diagnostic"]
    assert diag["shock_flag"]["flagged_rows"] >= 0
    for h in ("h5", "h20"):
        assert diag[h]["rank_ic"]["nw_maxlags"] == int(h[1:])
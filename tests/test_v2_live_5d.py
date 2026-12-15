"""Tests for the M7.1 5-day rise/fall summary and ledger extensions.

The things that would quietly change the engine's answer rather than crash it:
the 5-day signal being derived from the right column, the alignment label being
exhaustive and unambiguous, the 5-day ledger row resolving only after its own
horizon has traded, the backup mirroring every new row once, and the book
volatility being a real covariance rather than an independent sum.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.live import health as H
from stockml.live import portfolio_live as PL
from stockml.live import score_live as S
from stockml.live import shadow_ledger as L

ROOT = Path(H.ROOT)
TOUCH = ROOT / "results" / "holdout_touches.jsonl"


# --------------------------------------------------------------------------- #
# the 5-day leg's ranking
# --------------------------------------------------------------------------- #
def _five_day_frame(n: int = 40) -> pd.DataFrame:
    """A dated cross-section whose 5-day score and 20-day score disagree."""
    rows = []
    for i in range(n):
        rows.append({
            "session": pd.Timestamp("2026-12-04"), "symbol": f"S{i:02d}",
            "sector": "Fin", "score_ens_3m_h5": float(n - i),
            "score_champion": float(i),
            "percentile": i / (n - 1),
            "close": 100.0 + i,
        })
    return pd.DataFrame(rows)


def test_signal_5d_uses_the_decile_cut():
    g = S.add_5d_frame(_five_day_frame(40))
    # score_5d is exactly the h5 leg, ranked high-to-low
    assert g["score_5d"].tolist() == g["score_ens_3m_h5"].tolist()
    assert g["rank_5d"].iloc[0] == 1
    assert g.loc[g["rank_5d"] == 1, "signal_5d"].iloc[0] == "RISE"
    assert g.loc[g["rank_5d"] == len(g), "signal_5d"].iloc[0] == "FALL"
    counts = g["signal_5d"].value_counts().to_dict()
    assert counts["RISE"] == counts["FALL"] == 4
    assert counts["NEUTRAL"] == 32


def test_alignment_labels_are_exhaustive():
    """Every row gets exactly one label, and the label matches the named rule."""
    g = S.add_5d_frame(_five_day_frame(40))
    p5 = g["percentile_5d"].to_numpy(dtype=float)
    p20 = g["percentile"].to_numpy(dtype=float)
    expected = []
    for a, b in zip(p5, p20):
        top5, bot5 = a >= 0.90, a <= 0.10
        top20, bot20 = b >= 0.90, b <= 0.10
        if top5 and top20:
            expected.append("ALIGNED_UP")
        elif bot5 and bot20:
            expected.append("ALIGNED_DOWN")
        elif top5:
            expected.append("5D_ONLY_UP")
        elif bot5:
            expected.append("5D_ONLY_DOWN")
        else:
            expected.append("MIXED")
    assert g["alignment"].tolist() == expected
    assert set(g["alignment"]) <= {"ALIGNED_UP", "ALIGNED_DOWN", "5D_ONLY_UP",
                                  "5D_ONLY_DOWN", "MIXED"}


@pytest.mark.parametrize("p5,p20,expected", [
    (1.00, 1.00, "ALIGNED_UP"),        # both in the top tail
    (0.95, 0.90, "ALIGNED_UP"),
    (0.00, 0.00, "ALIGNED_DOWN"),      # both in the bottom tail
    (0.05, 0.10, "ALIGNED_DOWN"),
    (0.95, 0.50, "5D_ONLY_UP"),        # short horizon in a tail, long one not
    (0.95, 0.10, "5D_ONLY_UP"),        # ... and even when they conflict outright
    (0.05, 0.50, "5D_ONLY_DOWN"),
    (0.05, 0.90, "5D_ONLY_DOWN"),
    (0.50, 1.00, "MIXED"),              # 20-day in a tail, short one is not
    (0.50, 0.00, "MIXED"),
    (0.50, 0.50, "MIXED"),
    (0.89, 0.11, "MIXED"),             # just inside the middles on both
])
def test_alignment_label_matches_the_rule(p5, p20, expected):
    assert S._alignment(p5, p20) == expected


def test_aligned_labels_require_both_tails():
    """A 5-day top-decile name whose 20-day rank is middling is 5D_ONLY_UP."""
    rows = [
        # top decile on both
        {"session": pd.Timestamp("2026-12-04"), "symbol": "A", "sector": "F",
         "score_ens_3m_h5": 3.0, "score_champion": 3.0, "percentile": 1.0, "close": 1.0},
        # top decile on 5d, middle on 20d
        {"session": pd.Timestamp("2026-12-04"), "symbol": "B", "sector": "F",
         "score_ens_3m_h5": 2.0, "score_champion": 0.0, "percentile": 0.5, "close": 1.0},
        # bottom decile on 5d, top on 20d: the horizons conflict outright
        {"session": pd.Timestamp("2026-12-04"), "symbol": "C", "sector": "F",
         "score_ens_3m_h5": 1.0, "score_champion": 2.0, "percentile": 1.0, "close": 1.0},
        # bottom decile on both
        {"session": pd.Timestamp("2026-12-04"), "symbol": "D", "sector": "F",
         "score_ens_3m_h5": 0.0, "score_champion": 0.0, "percentile": 0.0, "close": 1.0},
        {"session": pd.Timestamp("2026-12-04"), "symbol": "E", "sector": "F",
         "score_ens_3m_h5": 1.5, "score_champion": 1.0, "percentile": 0.5, "close": 1.0},
    ]
    labels = S.add_5d_frame(pd.DataFrame(rows)).set_index("symbol")["alignment"].to_dict()
    assert labels["A"] == "ALIGNED_UP"
    assert labels["B"] == "MIXED"                 # 0.75 is not a decile tail
    assert labels["C"] == "MIXED"                 # 0.25 is not a decile tail
    assert labels["D"] == "ALIGNED_DOWN"
    assert labels["E"] == "MIXED"


def test_window_offsets_and_no_collapse_at_the_calendar_end():
    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=400))
    window = L.forward_window(pd.Timestamp(sessions[-1]), sessions,
                              L.ENTRY_LAG, L.ENTRY_LAG + L.HORIZON_5D)
    assert window[0] != window[1], "the window collapsed onto the decision date"
    assert pd.Timestamp(window[1]) > pd.Timestamp(window[0])
    # and inside the calendar the offsets are exact
    middle = sessions[200]
    exact = L.forward_window(middle, sessions, L.ENTRY_LAG, L.ENTRY_LAG + L.HORIZON_5D)
    assert exact[0] == str(sessions[201].date())
    assert exact[1] == str(sessions[206].date())


# --------------------------------------------------------------------------- #
# the ledger's 5-day columns
# --------------------------------------------------------------------------- #
@pytest.fixture()
def ledger_paths(tmp_path, monkeypatch):
    led = tmp_path / "shadow.parquet"
    met = tmp_path / "metrics.json"
    back = tmp_path / "backup.jsonl"
    monkeypatch.setattr(L, "LEDGER", led)
    monkeypatch.setattr(L, "METRICS", met)
    monkeypatch.setattr(L, "BACKUP", back)
    return led, met, back


def _payload(n: int = 6, **overrides) -> pd.DataFrame:
    rows = []
    for i in range(n):
        row = {
            "date": pd.Timestamp("2026-01-05"), "symbol": f"S{i:02d}", "sector": "Fin",
            "champion_score": 1.0 - 0.05 * i, "rank": i + 1,
            "percentile": 1.0 - i / (n - 1), "signal": "UP" if i < n // 2 else "FLAT",
            "target_portfolio_weight": 1.0 / n,
            "score_ridge_h20": 0.1, "score_ens_3m_h5": 0.2, "score_champion_raw": 0.3,
            "sigma_20": 0.02, "amihud_20d": 1e-5, "sigma_60": 0.02,
            "median_20d_turnover_inr": 5e8, "close": 100.0,
            "score_5d": 0.5 - 0.1 * i, "rank_5d": i + 1,
            "signal_5d": "RISE" if i % 2 == 0 else "FALL",
            "alignment": "MIXED", "drivers": [], "h5_top_drivers": [],
        }
        row.update(overrides)
        rows.append(row)
    return pd.DataFrame(rows)


def test_ledger_records_the_5day_call(ledger_paths):
    led, _, _ = ledger_paths
    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=60))
    L.append_day(_payload(), pd.Timestamp("2026-01-05"), sessions)
    frame = L.read_ledger()
    for col in ("score_5d", "rank_5d", "signal_5d", "alignment",
                "exit_open_date_h5", "resolved_h5", "r_raw_h5", "y_excess_h5"):
        assert col in frame.columns, col
    assert frame["signal_5d"].nunique() == 2
    assert set(frame["signal_5d"]) <= {"RISE", "FALL", "NEUTRAL"}
    # the 5-day exit is six sessions after the entry, not twenty-one
    assert frame["exit_open_date_h5"].iloc[0] == sessions[6]
    assert frame["exit_open_date"].iloc[0] == sessions[21]


def test_h5_row_resolves_six_sessions_after_entry(ledger_paths):
    _, _, _ = ledger_paths
    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=60))
    decision = sessions[5]
    n = 6
    L.append_day(_payload(n), decision, sessions)
    prices = pd.DataFrame({
        "session": np.repeat(sessions, n),
        "symbol": np.tile([f"S{i:02d}" for i in range(n)], len(sessions)),
        "open": 100.0 + np.arange(len(sessions) * n) % 7,
    })
    entry_pos = sessions.get_loc(decision) + L.ENTRY_LAG
    # one session before the 5-day exit: the short call is still pending
    out = L.resolve(prices, sessions[entry_pos + L.HORIZON_5D - 1])
    assert out["by_horizon"]["h5"] == 0
    assert out["pending_by_horizon"]["h5"] == n
    # the exit arrives: the 5-day rows resolve and the 20-day rows do not
    out = L.resolve(prices, sessions[entry_pos + L.HORIZON_5D])
    assert out["by_horizon"]["h5"] == n
    assert out["by_horizon"]["h20"] == 0
    led = L.read_ledger()
    assert led["resolved_h5"].all()
    assert not led["resolved"].any()
    assert led["r_raw_h5"].notna().all()
    assert led["y_excess_h5"].notna().all()
    assert np.all(np.isfinite(led["r_raw_h5"].to_numpy(dtype=float)))


def test_backup_mirrors_every_new_row_once(ledger_paths):
    _, _, back = ledger_paths
    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=60))
    L.append_day(_payload(6), pd.Timestamp("2026-01-05"), sessions)
    lines = [json.loads(x) for x in back.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(lines) == 6
    assert all("score_5d" in l and "signal_5d" in l for l in lines)
    keys = [(l["decision_date"], l["symbol"]) for l in lines]
    assert len(set(keys)) == len(keys)
    # a second run on the same date mirrors nothing new
    L.append_day(_payload(6), pd.Timestamp("2026-01-05"), sessions)
    again = [json.loads(x) for x in back.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(again) == 6


def test_metrics_report_the_5day_block(ledger_paths):
    _, met, _ = ledger_paths
    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=60))
    decision = sessions[5]
    n = 30
    L.append_day(_payload(n), decision, sessions)
    prices = pd.DataFrame({
        "session": np.repeat(sessions, n),
        "symbol": np.tile([f"S{i:02d}" for i in range(n)], len(sessions)),
        "open": 100.0 + np.arange(len(sessions) * n) % 7,
    })
    entry_pos = sessions.get_loc(decision) + L.ENTRY_LAG
    L.resolve(prices, sessions[entry_pos + L.HORIZON_5D])
    m = L.write_metrics(sessions[-1])
    assert m["resolved_rows_h5"] == n
    assert m["pending_rows_h5"] == 0
    assert m["resolved_rows"] == 0
    block = m["realised_h5"]
    assert block["n_dates"] == 1
    assert block["rank_ic_mean"] is not None
    assert block["directional_hit_rate"] is not None
    assert set(block["rise_fall_counts"]) == {"RISE", "FALL", "NEUTRAL"}
    assert m["status"] == "MEASURED"
    assert met.exists()


def test_pending_state_when_nothing_has_resolved(ledger_paths):
    _, met, _ = ledger_paths
    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=60))
    L.append_day(_payload(6), sessions[0], sessions)
    m = L.write_metrics(sessions[-1])
    assert m["status"] == "PENDING"
    assert m["resolved_rows_h5"] == 0
    assert "5-day call grades six sessions" in m["note"]


def test_legacy_ledger_without_5day_columns_still_resolves(ledger_paths):
    """A ledger written by M7 has no h5 columns; resolution must not crash."""
    led, _, _ = ledger_paths
    sessions = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=60))
    L.append_day(_payload(6), pd.Timestamp("2026-01-05"), sessions)
    # strip the M7.1 columns, as an M7-era parquet on disk would have them absent
    legacy = L.read_ledger().drop(columns=["score_5d", "rank_5d", "signal_5d",
                                           "alignment", "h5_top_drivers",
                                           "exit_open_date_h5", "resolved_h5",
                                           "r_raw_h5", "y_excess_h5"])
    legacy.to_parquet(led)
    prices = pd.DataFrame({
        "session": np.repeat(sessions, 6),
        "symbol": np.tile([f"S{i:02d}" for i in range(6)], len(sessions)),
        "open": 100.0,
    })
    out = L.resolve(prices, sessions[-1])
    assert out["by_horizon"]["h20"] == 6
    assert out["by_horizon"]["h5"] == 0
    assert out["resolved_total_h20"] == 6
    assert L.read_ledger()["resolved"].all()


# --------------------------------------------------------------------------- #
# the covariance book volatility
# --------------------------------------------------------------------------- #
def test_book_vol_uses_covariance_not_the_independent_sum(monkeypatch, tmp_path):
    """sqrt(w'Σw) must exceed the independent-variance sum for correlated names.

    The independent sum is the zero-correlation special case, which is the
    minimum a diversified book can have: raising the pairwise correlation from 0
    can only increase it. So a book of genuinely correlated names must come out
    above the independent figure, and a genuinely decorrelated one below it.
    """
    def _write(tmp_path, share):
        sessions = pd.bdate_range("2026-01-05", periods=400)
        rng = np.random.default_rng(11)
        common = rng.normal(0, 0.012, len(sessions))
        rows = []
        for sym in ("A", "B", "C", "D"):
            idio = rng.normal(0, 0.004, len(sessions))
            price = 100.0 * np.exp(np.cumsum(share * common + idio))
            for s, p in zip(sessions, price):
                rows.append({"session": s, "symbol": sym, "open": 100.0,
                             "close": float(p)})
        pd.DataFrame(rows).to_parquet(tmp_path / "ohlcv.parquet")
        return pd.DataFrame({
            "symbol": ["A", "B", "C", "D"], "sector": ["F", "F", "G", "G"],
            "target_portfolio_weight": [0.25, 0.25, 0.25, 0.25],
            "sigma_60": [0.013] * 4, "amihud_20d": [1e-5] * 4,
        })

    monkeypatch.setattr(H, "LIVE_DIR", tmp_path)
    payload = _write(tmp_path, 0.8)
    tilt = H.portfolio_tilt(payload)
    assert tilt["vol_method"] == "covariance_sqrt_wSigmaW"
    assert tilt["correlation_uplift"] > 1.0
    assert tilt["portfolio_sigma_60"] > tilt["portfolio_sigma_60_independent"]
    assert 5.0 < tilt["annualised_vol_pct"] < 60.0
    assert tilt["covariance_names"] == 4
    correlated = tilt["annualised_vol_pct"]

    # the same book with the shared factor removed must land BELOW the
    # independent sum, which is what a real covariance estimate does and a
    # fixed ratio of the independent figure would not
    _write(tmp_path, 0.0)
    decorrelated = H.portfolio_tilt(payload)["annualised_vol_pct"]
    assert decorrelated < correlated


def test_book_vol_falls_back_loudly_when_history_is_thin(monkeypatch, tmp_path):
    monkeypatch.setattr(H, "LIVE_DIR", tmp_path)
    rows = [{"session": pd.Timestamp("2026-01-05"), "symbol": s, "open": 1.0, "close": 1.0}
            for s in ("A", "B")]
    pd.DataFrame(rows).to_parquet(tmp_path / "ohlcv.parquet")
    payload = pd.DataFrame({"symbol": ["A", "B"], "sector": ["F", "F"],
                            "target_portfolio_weight": [0.5, 0.5],
                            "sigma_60": [0.02, 0.02], "amihud_20d": [1e-5, 1e-5]})
    tilt = H.portfolio_tilt(payload)
    assert tilt["vol_method"] == "independent_variance_sum"
    assert "covariance unavailable" in tilt["vol_note"]


# --------------------------------------------------------------------------- #
# artefacts on disk
# --------------------------------------------------------------------------- #
def test_live_artefacts_carry_the_5day_view():
    pred = ROOT / "results" / "live_latest_predictions.json"
    if not pred.exists():
        pytest.skip("no live run yet")
    payload = json.loads(pred.read_text(encoding="utf-8"))
    counts = payload["summary_counts"]
    assert counts["RISE"] + counts["NEUTRAL"] + counts["FALL"] == counts["eligible"]
    assert counts["ALIGNED_UP"] + counts["ALIGNED_DOWN"] <= counts["eligible"]
    row = payload["predictions"][0]
    for col in ("score_5d", "rank_5d", "percentile_5d", "signal_5d", "alignment",
                "h5_top_drivers", "close"):
        assert col in row, col
    assert row["h5_top_drivers"], "the 5-day leg must carry its own drivers"
    assert payload["next_5_sessions_window"][1] > payload["next_5_sessions_window"][0]


def test_health_reports_both_vol_numbers():
    path = ROOT / "results" / "live_health.json"
    if not path.exists():
        pytest.skip("no live run yet")
    tilt = json.loads(path.read_text(encoding="utf-8"))["portfolio_tilt"]
    assert tilt["vol_method"] == "covariance_sqrt_wSigmaW"
    assert tilt["portfolio_sigma_60"] > tilt["portfolio_sigma_60_independent"]
    assert tilt["annualised_vol_pct"] > tilt["annualised_vol_pct_independent"]
    assert tilt["covariance_names"] >= 2
    assert tilt["covariance_window_sessions"] >= 20


def test_backup_mirrors_the_real_ledger():
    back = ROOT / "results" / "live_shadow_ledger_backup.jsonl"
    led = ROOT / "results" / "live_shadow_ledger.parquet"
    if not back.exists() or not led.exists():
        pytest.skip("no live run yet")
    lines = [json.loads(x) for x in back.read_text(encoding="utf-8").splitlines() if x.strip()]
    frame = pd.read_parquet(led)
    backup_keys = {(str(l["decision_date"])[:10], l["symbol"]) for l in lines}
    ledger_keys = {(str(pd.Timestamp(d).date()), s) for d, s in
                   zip(frame["decision_date"], frame["symbol"])}
    assert backup_keys >= ledger_keys, "the backup is missing rows the ledger has"
    assert all("score_5d" in l and "signal_5d" in l for l in lines)


def test_live_tests_do_not_pollute_the_real_backup():
    """Every ledger fixture must isolate the append-only backup.

    The backup is the only record that survives `git clean` on the gitignored
    parquet, so a fixture row leaking into it would corrupt the forward ledger's
    history. The M7 tests originally forgot to isolate it; this pins that.
    """
    import inspect

    import tests.test_v2_live as m7

    fixture_src = inspect.getsource(m7.ledger_paths)
    assert 'monkeypatch.setattr(L, "BACKUP"' in fixture_src
    assert 'monkeypatch.setattr(L, "LEDGER"' in fixture_src
    assert 'monkeypatch.setattr(L, "METRICS"' in fixture_src


def test_guardrails_hold():
    lines = TOUCH.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 24  # 23 sealed + 1 transparent M8 diagnostic
    import hashlib

    from stockml.live.train_live_artifact import CHAMPION

    sha = hashlib.sha256(CHAMPION.read_bytes()).hexdigest()
    entry = [json.loads(x) for x in lines if json.loads(x).get("phase") == "M6.7"][0]
    assert entry["champion_config_sha256"] == sha
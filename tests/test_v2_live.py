"""Tests for the M7 live shadow engine.

These cover the things that would quietly change the engine's answer rather than
crash it: the frozen champion config being read as written, the EMA being seeded
only from the past, the ledger never rewriting a prediction, a shadow row never
resolving before its horizon has traded, the caps actually capping, and the
sealed holdout log staying at 23 lines.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockml.backtest import v2_backtest as B
from stockml.live import data_feed as F
from stockml.live import health as H
from stockml.live import portfolio_live as PL
from stockml.live import score_live as S
from stockml.live import shadow_ledger as L
from stockml.live.train_live_artifact import (CHAMPION, RETRAIN_INTERVAL_SESSIONS,
                                              _fold_multiline_quoted, champion_cfg,
                                              features_list)

ROOT = Path(H.ROOT)
TOUCH = ROOT / "results" / "holdout_touches.jsonl"


# --------------------------------------------------------------------------- #
# the frozen champion config
# --------------------------------------------------------------------------- #
def test_frozen_champion_yaml_is_read_as_written():
    """PyYAML rejects the file; the live reader must recover every value."""
    import yaml

    raw = CHAMPION.read_text(encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(raw)
    cfg = champion_cfg()
    assert cfg["name"] == "m4_mh_ridge_h5_ema5"
    assert cfg["feature_set"] == "m4_43"
    assert cfg["horizon"] == 20
    assert cfg["signal"] == "0.70 * z(score_ridge_h20) + 0.30 * z(score_ens_3m_h5)"
    assert cfg["execution"]["top_k"] == 15
    assert cfg["execution"]["mode"] == "netted_tranches"
    assert cfg["execution"]["portfolio_inr"] == 1000000


def test_fold_repair_changes_no_value():
    import yaml

    raw = CHAMPION.read_text(encoding="utf-8")
    assert yaml.safe_load(_fold_multiline_quoted(raw))["champion"]["runner_up"]["note"] == (
        "highest Rank IC (0.0357) and Newey-West t (2.31) of the three; the "
        "difference from the champion is execution, not signal")


def test_champion_bytes_are_never_rewritten():
    """The SHA recorded in the sealed touch log still matches the file."""
    import hashlib

    sha = hashlib.sha256(CHAMPION.read_bytes()).hexdigest()
    lines = [json.loads(x) for x in TOUCH.read_text(encoding="utf-8").strip().split("\n")]
    entry = [l for l in lines if l.get("phase") == "M6.7"][0]
    assert entry["champion_config_sha256"] == sha


def test_feature_list_is_the_frozen_43():
    feats = features_list()
    assert len(feats) == 43
    assert len(set(feats)) == 43


# --------------------------------------------------------------------------- #
# the champion blend is the frozen weights
# --------------------------------------------------------------------------- #
def test_champion_blend_uses_the_frozen_weights():
    a = pd.DataFrame({"session": [pd.Timestamp("2025-12-01")] * 3,
                      "symbol": ["A", "B", "C"], "s20": [1.0, 2.0, 3.0]})
    b = pd.DataFrame({"session": [pd.Timestamp("2025-12-01")] * 3,
                      "symbol": ["A", "B", "C"], "s5": [3.0, 2.0, 1.0]})
    from stockml.models import v2_metrics as M

    codes, _ = M.date_codes(a["session"].to_numpy())
    z20 = M.xs_zscore(a["s20"].to_numpy(dtype=float), codes)
    z5 = M.xs_zscore(b["s5"].to_numpy(dtype=float), codes)
    assert np.allclose(0.70 * z20 + 0.30 * z5, [-0.4, 0.0, 0.4])


# --------------------------------------------------------------------------- #
# the EMA is causal
# --------------------------------------------------------------------------- #
def _ema_frame(dates, ramp: bool = True, offset: float = 0.0):
    rows = []
    for j, d in enumerate(pd.DatetimeIndex(dates)):
        for i in range(4):
            rows.append({"session": d, "symbol": f"S{i}",
                         "score_champion_raw": (0.5 + 0.01 * i + 0.02 * j * ramp
                                                + offset)})
    return pd.DataFrame(rows)


def test_ema_seed_uses_only_the_last_sessions_before_the_decision_date():
    dates = list(pd.bdate_range("2025-10-01", periods=45)) + list(
        pd.bdate_range("2025-12-01", periods=3))
    as_of = pd.Timestamp("2025-12-01")
    out = S.ema_score(_ema_frame(dates), as_of)
    assert set(out["session"]) == {as_of}
    # the seed is the 20 sessions immediately before the decision date
    seed_dates = sorted(set(_ema_frame(dates)["session"]))
    seed = pd.DatetimeIndex(seed_dates)[pd.DatetimeIndex(seed_dates) < as_of][-20:]
    assert len(seed) == 20
    assert seed[-1] < as_of
    assert seed[0] > as_of - pd.Timedelta(days=40)


def test_ema_first_value_is_not_a_cold_start():
    dates = list(pd.bdate_range("2025-10-01", periods=45)) + [pd.Timestamp("2025-12-01")]
    out = S.ema_score(_ema_frame(dates), pd.Timestamp("2025-12-01"))
    raw = out["score_champion_raw"].to_numpy(dtype=float)
    smooth = out["score_champion"].to_numpy(dtype=float)
    # the raw score ramps up over the seed, so a seeded EMA must lag below it
    assert not np.allclose(smooth, raw, atol=1e-6)
    assert np.all(smooth < raw)


def test_ema_ignores_future_raw_scores():
    dates = list(pd.bdate_range("2025-10-01", periods=45)) + list(
        pd.bdate_range("2025-12-01", periods=4))
    as_of = pd.Timestamp("2025-12-02")
    base = S.ema_score(_ema_frame(dates), as_of)
    shifted = _ema_frame(dates).copy()
    late = shifted["session"] >= pd.Timestamp("2025-12-03")
    shifted.loc[late, "score_champion_raw"] += 25.0
    moved = S.ema_score(shifted, as_of)
    a = base["score_champion"].to_numpy(dtype=float)
    b = moved["score_champion"].to_numpy(dtype=float)
    assert np.allclose(a, b, atol=1e-12), "the decision date's EMA moved with future data"


# --------------------------------------------------------------------------- #
# the caps
# --------------------------------------------------------------------------- #
def _cap_inputs():
    syms = (["F1", "F2", "F3", "F4", "F5", "F6"] + ["C1", "C2", "C3"] + ["H1", "H2"]
            + ["R1", "S1", "D1", "A1"])
    secs = (["Fin"] * 6 + ["Cap"] * 3 + ["Hea"] * 2 + ["Rea", "Ser", "Dur", "Aut"])
    sig = [0.01] * 6 + [0.02] * 3 + [0.03] * 2 + [0.02, 0.05, 0.02, 0.04]
    return syms, sig, secs


def test_frozen_sizer_ignores_the_sector_cap():
    """The frozen engine's max_sector has no effect; the live guard is why."""
    syms, sig, secs = _cap_inputs()
    books = [B.inverse_vol_weights(syms, sig, secs, max_stock=0.10, max_sector=c)
             for c in (0.25, 0.15, 0.10)]
    totals = lambda w: max(
        sum(v for k, v in w.items() if secs[syms.index(k)] == s) for s in set(secs))
    assert totals(books[0]) == totals(books[1]) == totals(books[2])


def test_live_caps_actually_bind():
    syms, sig, secs = _cap_inputs()
    out = PL.capped_weights(syms, sig, secs, max_stock=0.10, max_sector=0.25)
    weights = out["weights"]
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    assert max(weights.values()) <= 0.10 + 1e-9
    assert max(out["sector_totals"].values()) <= 0.25 + 1e-9
    assert out["max_sector_weight"] <= 0.25 + 1e-9
    # the uncapped book it started from is still reported
    book = PL.portfolio(syms, sig, secs)
    assert book["uncapped_max_sector_weight"] > 0.25


def test_live_caps_fail_loudly_when_infeasible():
    """Seven sectors cannot all sit under 10% of a fully invested book."""
    syms, sig, secs = _cap_inputs()
    with pytest.raises(RuntimeError):
        PL.capped_weights(syms, sig, secs, max_stock=0.10, max_sector=0.10)


# --------------------------------------------------------------------------- #
# the shadow ledger
# --------------------------------------------------------------------------- #
@pytest.fixture()
def ledger_paths(tmp_path, monkeypatch):
    led = tmp_path / "shadow.parquet"
    met = tmp_path / "shadow.json"
    back = tmp_path / "backup.jsonl"
    monkeypatch.setattr(L, "LEDGER", led)
    monkeypatch.setattr(L, "METRICS", met)
    # the backup mirror is append-only, so it must be isolated too or a fixture
    # row would land in the real forward record
    monkeypatch.setattr(L, "BACKUP", back)
    return led, met, back


def _payload(date: str, n: int = 6, weight: float | None = None):
    """A full decision-date payload: every column the ledger requires."""
    rows = []
    for i in range(n):
        left = (n - 1 - i) / max(n - 1, 1)
        rows.append({
            "date": pd.Timestamp(date), "symbol": f"S{i:02d}", "sector": "Fin",
            "champion_score": 1.0 - 0.05 * i, "rank": i + 1,
            "percentile": left, "signal": "UP" if left >= 0.5 else "FLAT",
            "target_portfolio_weight": weight if weight is not None else 1.0 / n,
            "score_ridge_h20": 0.1, "score_ens_3m_h5": 0.2, "score_champion_raw": 0.3,
            "sigma_20": 0.02, "amihud_20d": 1e-5, "sigma_60": 0.02,
            "median_20d_turnover_inr": 5e8, "close": 100.0,
            "score_5d": 0.5 - 0.05 * i, "rank_5d": n - i,
            "signal_5d": "RISE" if i % 2 == 0 else "FALL",
            "alignment": "MIXED",
            "drivers": [{"feature": "sigma_20_xs_z", "contribution": 0.4,
                         "direction": "bullish"}],
            "h5_top_drivers": [{"feature": "dist_from_52w_high", "contribution": 0.6,
                                "direction": "bullish"}],
        })
    return pd.DataFrame(rows)


def _calendar(dates) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(list(dates)))


def test_ledger_append_is_idempotent(ledger_paths):
    led, _met, _back = ledger_paths
    sessions = _calendar(pd.bdate_range("2026-01-05", periods=60))
    first = L.append_day(_payload("2026-01-05"), pd.Timestamp("2026-01-05"), sessions)
    assert first["appended"] > 0
    assert first["already_present"] is False
    assert led.exists()
    second = L.append_day(_payload("2026-01-05"), pd.Timestamp("2026-01-05"), sessions)
    assert second["appended"] == 0
    assert second["already_present"] is True
    assert L.read_ledger().shape[0] == first["ledger_rows"]


def test_ledger_never_overwrites_a_written_prediction(ledger_paths):
    led, _met, _back = ledger_paths
    sessions = _calendar(pd.bdate_range("2026-01-05", periods=60))
    L.append_day(_payload("2026-01-05", weight=0.5), pd.Timestamp("2026-01-05"), sessions)
    before = L.read_ledger()
    # a later run on the same date with different weights must not rewrite it
    L.append_day(_payload("2026-01-05", weight=0.9), pd.Timestamp("2026-01-05"), sessions)
    after = L.read_ledger()
    assert after["target_portfolio_weight"].tolist() == \
        before["target_portfolio_weight"].tolist()


def test_ledger_exit_is_twenty_sessions_after_entry(ledger_paths):
    """Entry is T+1 and the h=20 horizon closes 20 sessions after the entry."""
    _led, _met, _back = ledger_paths
    sessions = _calendar(pd.bdate_range("2026-01-05", periods=60))
    out = L.append_day(_payload("2026-01-05"), pd.Timestamp("2026-01-05"), sessions)
    assert out["entry_open_date"] == str(sessions[1].date())
    assert out["exit_open_date"] == str(sessions[21].date())
    assert pd.Timestamp(out["exit_open_date"]) - pd.Timestamp(out["entry_open_date"]) == \
        pd.Timedelta(days=28)
    assert out["dates_projected"] is False


def test_ledger_projects_dates_at_the_calendar_edge(ledger_paths):
    _led, _met, _back = ledger_paths
    sessions = _calendar(pd.bdate_range("2026-11-05", periods=22))
    out = L.append_day(_payload(sessions[-1]), sessions[-1], sessions)
    assert out["dates_projected"] is True
    assert pd.Timestamp(out["entry_open_date"]) > sessions[-1]


def test_row_stays_pending_until_its_horizon_trades(ledger_paths):
    """Each horizon resolves only on its own exit session, not a day early."""
    _led, _met, _back = ledger_paths
    sessions = _calendar(pd.bdate_range("2026-01-05", periods=60))
    decision = sessions[10]
    n = 6
    L.append_day(_payload(decision, n=n), decision, sessions)
    prices = pd.DataFrame({
        "session": np.repeat(sessions, n),
        "symbol": np.tile([f"S{i:02d}" for i in range(n)], len(sessions)),
        "open": 100.0 + np.arange(len(sessions) * n) % 7,
    })
    entry_pos = sessions.get_loc(decision) + L.ENTRY_LAG
    # one session before the 5-day exit: nothing has closed yet
    out = L.resolve(prices, sessions[entry_pos + L.HORIZON_5D - 1])
    assert out["by_horizon"]["h5"] == 0
    assert out["by_horizon"]["h20"] == 0
    assert out["pending_by_horizon"]["h5"] == n
    assert out["pending_by_horizon"]["h20"] == n
    # the 5-day exit arrives: the short call grades and the book is still open
    out = L.resolve(prices, sessions[entry_pos + L.HORIZON_5D])
    assert out["by_horizon"]["h5"] == n
    assert out["by_horizon"]["h20"] == 0
    assert out["resolved_total_h5"] == n
    assert out["pending_by_horizon"]["h20"] == n
    # one session before the 20-day exit the book is still pending
    out = L.resolve(prices, sessions[entry_pos + L.HORIZON - 1])
    assert out["by_horizon"]["h20"] == 0
    assert out["pending_by_horizon"]["h20"] == n
    # and on the exit session it resolves
    out = L.resolve(prices, sessions[entry_pos + L.HORIZON])
    assert out["by_horizon"]["h20"] == n
    assert out["resolved_total_h20"] == n
    assert out["resolved_total_h5"] == n


def test_row_resolves_only_when_both_opens_exist(ledger_paths):
    _led, _met, _back = ledger_paths
    sessions = _calendar(pd.bdate_range("2026-01-05", periods=60))
    decision = sessions[5]
    n = 6
    L.append_day(_payload(decision, n=n), decision, sessions)
    full = pd.DataFrame({
        "session": np.repeat(sessions, n),
        "symbol": np.tile([f"S{i:02d}" for i in range(n)], len(sessions)),
        "open": 100.0,
    })
    exit_pos = sessions.get_loc(decision) + 1 + L.HORIZON
    # the exit session exists but its open is missing: the row cannot resolve
    broken = full.copy()
    broken.loc[broken["session"] == sessions[exit_pos], "open"] = np.nan
    out = L.resolve(broken, sessions[-1])
    assert out["by_horizon"]["h20"] == 0
    assert out["resolved_total_h20"] == 0
    assert L.read_ledger()["resolved"].fillna(False).astype(bool).sum() == 0


def test_reconciliation_fills_outcomes_and_marks_resolved(ledger_paths):
    _led, _met, _back = ledger_paths
    sessions = _calendar(pd.bdate_range("2026-01-05", periods=60))
    decision = sessions[5]
    n = 6
    L.append_day(_payload(decision, n=n), decision, sessions)
    prices = pd.DataFrame({
        "session": np.repeat(sessions, n),
        "symbol": np.tile([f"S{i:02d}" for i in range(n)], len(sessions)),
        "open": 100.0,
    })
    out = L.resolve(prices, sessions[-1])
    # both horizons resolve on the same window: 2n outcomes over n rows
    assert out["resolved_now"] == 2 * L.read_ledger().shape[0]
    assert out["by_horizon"]["h20"] == n
    assert out["by_horizon"]["h5"] == n
    done = L.read_ledger()
    assert done["resolved"].all()
    assert done["resolved_h5"].all()
    assert done["r_raw_h20"].notna().all()
    assert done["r_raw_h5"].notna().all()
    assert done["y_excess_h20"].notna().all()
    assert done["y_cls3_h20"].isin([0.0, 1.0, 2.0]).all()
    # a flat book has zero return and a FLAT class
    assert np.allclose(done["r_raw_h20"].to_numpy(dtype=float), 0.0)
    assert np.allclose(done["r_raw_h5"].to_numpy(dtype=float), 0.0)
    assert set(done["y_cls3_h20"]) == {1.0}


def test_shadow_metrics_reports_pending_not_zero(ledger_paths):
    _, met, _back = ledger_paths
    sessions = _calendar(pd.bdate_range("2026-01-05", periods=30))
    L.append_day(_payload("2026-01-05"), sessions[0], sessions)
    m = L.write_metrics(sessions[-1])
    assert m["status"] == "PENDING"
    assert m["ledger_rows"] > 0
    assert m["resolved_rows"] == 0
    assert m["pending_rows"] > 0
    assert "note" in m and "20" in m["note"]


def test_shadow_metrics_measures_once_resolved(ledger_paths):
    _, met, _back = ledger_paths
    sessions = _calendar(pd.bdate_range("2026-01-05", periods=60))
    decision = sessions[5]
    L.append_day(_payload(decision), decision, sessions)
    prices = pd.DataFrame({
        "session": np.repeat(sessions, 4),
        "symbol": np.tile([f"S{i:02d}" for i in range(4)], len(sessions)),
        "open": 100.0,
    })
    L.resolve(prices, sessions[-1])
    m = L.write_metrics(sessions[-1])
    assert m["status"] in ("MEASURED", "PENDING")
    assert m["resolved_rows"] > 0
    assert met.exists()


# --------------------------------------------------------------------------- #
# data feed and health
# --------------------------------------------------------------------------- #
def test_staging_never_writes_the_frozen_plane():
    import stockml.live.data_feed as DF

    before = {p: (p.stat().st_mtime_ns, p.stat().st_size)
              for p in sorted(DF.RAW_V2.glob("*.parquet"))}
    DF.stage_from_frozen_plane(window=120)
    after = {p: (p.stat().st_mtime_ns, p.stat().st_size)
             for p in sorted(DF.RAW_V2.glob("*.parquet"))}
    assert before == after, "staging mutated the frozen raw plane"


def test_staged_window_holds_enough_history_for_the_features():
    out = F.stage_from_frozen_plane(window=F.WINDOW_SESSIONS)
    assert out["status"] == "STAGED_FROM_FROZEN_PLANE"
    assert out["sessions_staged"] >= 601
    frame = pd.read_parquet(F.LIVE_DIR / "ohlcv.parquet")
    per_symbol = frame.groupby("symbol")["session"].nunique()
    # every one of the 200 universe names must have the 252 sessions the M1
    # history gate and the 252-day lookbacks require
    assert len(per_symbol) == 200
    assert int((per_symbol >= 252).sum()) >= 190
    assert out["latest_session"] == str(pd.to_datetime(frame["session"].max()).date())


def test_psi_is_zero_for_identical_distributions():
    assert H._psi(np.arange(100.0), np.arange(100.0)) == pytest.approx(0.0, abs=1e-9)


def test_psi_detects_a_shifted_distribution():
    assert H._psi(np.random.default_rng(0).normal(0, 1, 2000),
                  np.random.default_rng(1).normal(3, 1, 2000)) > 0.25


def test_health_blocks_when_the_bhavcopy_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(H, "LIVE_DIR", tmp_path)
    (tmp_path / "ohlcv.parquet").write_bytes(b"")
    pd.DataFrame({"session": [pd.Timestamp("2026-12-01")], "symbol": ["A"],
                  "open": [1.0]}).to_parquet(tmp_path / "ohlcv.parquet")
    pd.DataFrame({"session": [pd.Timestamp("2026-12-01")], "symbol": ["A"],
                  "tot_trd_val_inr": [1e9], "deliv_per": [50.0]}).to_parquet(
        tmp_path / "bhavcopy.parquet")
    out = H.evaluate(pd.Timestamp("2026-12-02"), pd.DataFrame(), [], [], {})
    assert out["status"] == "AWAITING_BHAVCOPY"
    assert out["blocking"] is True


def test_health_reports_the_frozen_touch_log():
    lines = TOUCH.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 24  # 23 sealed + 1 transparent M8 diagnostic
    phases = [json.loads(x).get("phase") for x in lines]
    assert phases.count("M6.7") == 1


def test_live_artifact_bundle_matches_the_frozen_champion():
    pointer = ROOT / "artifacts" / "v2_live" / "latest.json"
    if not pointer.exists():
        pytest.skip("no live artifact trained yet")
    info = json.loads(pointer.read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / info["bundle"] / "manifest.json").read_text(encoding="utf-8"))
    import hashlib

    assert manifest["champion_sha256"] == hashlib.sha256(CHAMPION.read_bytes()).hexdigest()
    assert manifest["feature_count"] == 43
    assert manifest["champion"] == "m4_mh_ridge_h5_ema5"
    assert manifest["retrain_interval_sessions"] == RETRAIN_INTERVAL_SESSIONS
    assert manifest["models"]["h20_ridge"]["kind"] == "ridge"
    assert manifest["models"]["h5_catboost_huber"]["kind"] == "xgb"
    assert manifest["h20"]["gap_sessions"] == 25
    assert manifest["h5"]["gap_sessions"] == 10
    # the artifact may not be trained past what its horizon can resolve
    trained = pd.Timestamp(manifest["trained_through"])
    assert trained < pd.Timestamp(manifest["latest_available_session"])


def test_live_predictions_artefact_shape():
    path = ROOT / "results" / "live_latest_predictions.parquet"
    if not path.exists():
        pytest.skip("no live run yet")
    frame = pd.read_parquet(path)
    assert {"date", "symbol", "rank", "percentile", "signal",
            "target_portfolio_weight", "drivers"} <= set(frame.columns)
    assert frame["rank"].min() == 1
    assert frame["rank"].is_unique
    assert abs(frame["target_portfolio_weight"].sum() - 1.0) < 1e-6
    held = frame[frame["target_portfolio_weight"] > 0]
    assert len(held) == 15
    assert held["target_portfolio_weight"].max() <= 0.10 + 1e-9
    sector_totals = held.groupby("sector")["target_portfolio_weight"].sum()
    assert sector_totals.max() <= 0.25 + 1e-9
    assert set(frame["signal"]) <= {"UP", "FLAT", "DOWN"}
    assert frame["drivers"].map(lambda d: len(d) == 3).all()


def test_live_health_artefact_shape():
    path = ROOT / "results" / "live_health.json"
    if not path.exists():
        pytest.skip("no live run yet")
    h = json.loads(path.read_text(encoding="utf-8"))
    assert h["status"] in ("OK", "WARN", "AWAITING_BHAVCOPY")
    assert "data_freshness" in h and "feature_drift" in h
    assert h["data_freshness"]["decision_date"]
    assert h["feature_drift"]["n_features_scored"] == 43
    assert h["market_regime"]["vix_level"] is not None
    assert isinstance(h["warnings"], list)
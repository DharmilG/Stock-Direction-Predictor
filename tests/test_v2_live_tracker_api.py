"""M9 frontend tracker aggregates: additive fields on /shadow-performance.

The pre-existing response fields must be returned unchanged; the new keys
(next_resolution_date, graded_log, quintile_outcome, equity_series) are
purely additive and computed read-only from each variant's own ledger.
"""

from __future__ import annotations

import pytest

from stockml.api import dashboard_v2_live as API

PRE_EXISTING_A = {
    "status", "ledger_rows", "resolved_rows", "pending_rows",
    "distinct_decision_dates", "realised", "paper_equity", "paper_cagr",
    "paper_bench_cagr", "per_day", "note",
}
PRE_EXISTING_B = PRE_EXISTING_A | {
    "variant", "resolved_rows_h5", "pending_rows_h5", "realised_h5",
    "per_day_h5",
}
NEW_KEYS = {"next_resolution_date", "graded_log", "quintile_outcome",
            "equity_series", "first_gradeable_h5_date"}


@pytest.mark.parametrize("variant,pre", [("a", PRE_EXISTING_A), ("b", PRE_EXISTING_B)])
def test_shadow_performance_keeps_existing_fields_and_adds_aggregates(variant, pre):
    data = API.live_shadow_performance(variant)["data"]
    if data is None:
        pytest.skip("no shadow metrics artefact yet")
    assert pre <= set(data), pre - set(data)
    assert NEW_KEYS <= set(data)


def test_graded_log_rows_are_well_formed():
    data = API.live_shadow_performance("a")["data"]
    if not data:
        pytest.skip("no shadow metrics artefact yet")
    for row in data["graded_log"]:
        assert set(row) == {"decision_date", "horizon", "symbol", "signal",
                            "score", "actual_return_pct", "outcome"}
    # Variant A's Dec-4 cohort resolved at h=5 on Dec-14
    assert any(r["horizon"] == 5 for r in data["graded_log"])
    assert data["next_resolution_date"] is not None


def test_variant_b_rows_carry_last_close_and_driver():
    summary = API.live_summary_5d("b")["data"]
    portfolio = API.live_portfolio("b")["data"]
    if not summary or not portfolio:
        pytest.skip("no Variant B live run yet")
    rows = (summary.get("top_risers") or []) + (portfolio.get("member_detail") or [])
    assert rows
    assert all(r.get("last_close") is not None for r in rows), rows[:2]
    assert any(
        r.get("top_driver") or (r.get("h5_top_drivers") or [])
        for r in rows
    )


def test_quintile_outcome_shape():
    data = API.live_shadow_performance("a")["data"]
    if not data:
        pytest.skip("no shadow metrics artefact yet")
    if data["quintile_outcome"]:
        assert [b["quintile"] for b in data["quintile_outcome"]] == [1, 2, 3, 4, 5]

"""M8.1 unit tests: feasible-basket selector + exact capped solver."""

from __future__ import annotations

import pandas as pd
import pytest

from stockml.live import portfolio_live as PL


def _ranked(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["symbol", "sector", "sigma_20"])


def _crowded() -> pd.DataFrame:
    """2026-12-24 shape: 6 Healthcare, 4 Capital Goods, 4 Financials, 1 Metals."""
    rows = [(f"H{i}", "Healthcare", 0.02) for i in range(6)]
    rows += [(f"C{i}", "Capital Goods", 0.02) for i in range(4)]
    rows += [(f"F{i}", "Financial Services", 0.02) for i in range(4)]
    rows += [("M0", "Metals & Mining", 0.02)]
    rows += [("N1", "IT", 0.02), ("N2", "Energy", 0.02),
             ("N3", "Auto", 0.02), ("N4", "FMCG", 0.02)]
    return _ranked(rows)


def test_feasible_day_is_pure_topk_unchanged():
    ranked = _ranked([(f"S{i}", f"Sec{i % 5}", 0.02) for i in range(20)])
    top, record = PL.feasible_basket(ranked, 15)
    assert top["symbol"].tolist() == ranked["symbol"].head(15).tolist()
    assert record["feasible_without_swaps"] is True
    assert record["swapped_out"] == []


def test_crowded_basket_swaps_until_feasible():
    top, record = PL.feasible_basket(_crowded(), 15)
    assert record["feasible_without_swaps"] is False
    assert record["capacity_before"] == pytest.approx(0.85)
    assert record["capacity"] >= 1.0 - 1e-12
    assert record["feasible_after_swaps"] is True
    assert len(top) == 15
    book = PL.portfolio(top["symbol"].tolist(), top["sigma_20"].tolist(),
                        top["sector"].tolist())
    assert sum(book["weights"].values()) == pytest.approx(1.0, abs=1e-9)
    assert max(book["weights"].values()) <= 0.10 + 1e-9
    assert max(book["sector_totals"].values()) <= 0.25 + 1e-9


def test_twelve_financials_plus_three_solos():
    rows = [(f"F{i:02d}", "Financial Services", 0.02) for i in range(12)]
    rows += [("A0", "IT", 0.02), ("B0", "Energy", 0.02), ("C0", "Auto", 0.02)]
    rows += [("N1", "Metals & Mining", 0.02), ("N2", "FMCG", 0.02),
             ("N3", "Pharma", 0.02), ("N4", "Media", 0.02),
             ("N5", "Realty", 0.02), ("N6", "Infra", 0.02)]
    top, record = PL.feasible_basket(_ranked(rows), 15)
    assert record["feasible_after_swaps"] is True
    book = PL.portfolio(top["symbol"].tolist(), top["sigma_20"].tolist(),
                        top["sector"].tolist())
    assert max(book["weights"].values()) <= 0.10 + 1e-9
    assert max(book["sector_totals"].values()) <= 0.25 + 1e-9
    assert sum(book["weights"].values()) == pytest.approx(1.0, abs=1e-9)


def test_capacity_error_matches_sector_counts():
    sectors = ["H"] * 6 + ["C"] * 4 + ["F"] * 4 + ["M"]
    assert PL.capacity_error(sectors) == pytest.approx(0.15)


def test_capped_weights_on_normal_basket():
    ranked = _ranked([(f"S{i}", f"Sec{i % 5}", 0.01 + 0.001 * i) for i in range(15)])
    out = PL.capped_weights(ranked["symbol"].tolist(),
                            ranked["sigma_20"].tolist(),
                            ranked["sector"].tolist())
    assert sum(out["weights"].values()) == pytest.approx(1.0, abs=1e-9)
    assert out["max_stock_weight"] <= 0.10 + 1e-9
    assert out["max_sector_weight"] <= 0.25 + 1e-9

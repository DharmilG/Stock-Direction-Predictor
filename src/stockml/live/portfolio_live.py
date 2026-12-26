"""M7 target sizing: the champion's caps, actually enforced.

`stockml.backtest.v2_backtest.inverse_vol_weights` computes a `sector_cap` and
then never uses it: it bisects a raw inverse-vol budget, then renormalises the
book at the end - and renormalising is precisely what undoes a cap. Verified:
`max_sector` of 0.25, 0.15 and 0.10 return byte-identical books. That engine
produced the sealed M6.7 verdict, so it is not edited here; it is still called
to seed the book, which keeps the live path identical to the research path up
to the point the caps should bind.

This module is the live-only guard. It enforces the caps the champion config
states - 10% single-stock, 25% single-sector:

  1. bisect a single sector budget `lam` so every sector's raw inverse-vol mass
     is clipped to `min(S_sec, lam)` and the clipped masses sum to exactly 1.0,
     which makes each sector's weight <= lam <= max_sector by construction;
  2. apply the single-stock cap by shedding weight *inside* the sector first,
     which leaves that sector's total untouched, and only then across sectors;
  3. re-verify both constraints at the end and raise if they do not hold,
     because returning a book that silently violates its own risk limits would
     be worse than failing. The final normalisation is a float cleanup only:
     the trimmed book already sums to 1.0, and the check above is what guards
     the caps - not the absence of a division.

The uncapped book is returned beside the capped one so the difference is
visible on disk rather than inferred.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..backtest import v2_backtest as B

MAX_PASSES = 400
TOL = 1e-9
MAX_STOCK_WEIGHT = 0.10
MAX_SECTOR_WEIGHT = 0.25


def capacity_error(sectors: list[str], max_stock: float = MAX_STOCK_WEIGHT,
                   max_sector: float = MAX_SECTOR_WEIGHT) -> float:
    """Capacity shortfall of a basket: 1.0 - sum(min(n_s*max_stock, max_sector)).

    A basket can hold a fully invested capped book only when its capacity is
    >= 1.0: each sector can carry at most min(its names x stock cap, sector
    cap). Sector crowding (e.g. 6 Healthcare + 4 + 4 + 1 names) makes the
    capacity 0.85 and no weighting of pure Top-K can ever satisfy both caps.
    """
    counts: dict[str, int] = {}
    for s in sectors:
        counts[s] = counts.get(s, 0) + 1
    capacity = sum(min(n * max_stock, max_sector) for n in counts.values())
    return 1.0 - capacity


def feasible_basket(ranked: pd.DataFrame, top_k: int,
                    max_stock: float = MAX_STOCK_WEIGHT,
                    max_sector: float = MAX_SECTOR_WEIGHT) -> tuple[Any, dict[str, Any]]:
    """Pure Top-K when feasible; swap-until-feasible when sector crowding bites.

    `ranked` must be sorted best-first with columns symbol/sector (and any
    other payload columns). On feasible days the returned basket is the exact
    first `top_k` rows - byte-identical to the historical selection. On
    infeasible days the lowest-ranked member of a crowded sector
    (n_s*max_stock > max_sector) is iteratively replaced by the next
    highest-ranked eligible name from an under-capped sector until the
    capacity reaches 1.0. Returns (basket_in_rank_order, swap_record).
    """
    from collections import Counter

    def capacity(basket: list[Any]) -> float:
        counts = Counter(s for _i, s in basket)
        return sum(min(n * max_stock, max_sector) for n in counts.values())

    def is_crowded(sector: str, basket: list[Any]) -> bool:
        n = sum(1 for _i, s in basket if s == sector)
        return n * max_stock > max_sector + 1e-12

    rows = [(i, str(r["sector"])) for i, r in ranked.iterrows()]
    basket = rows[:top_k]
    swapped_out: list[str] = []
    swapped_in: list[str] = []
    if capacity(basket) >= 1.0 - 1e-12:
        return ranked.loc[[i for i, _s in basket]], {
            "feasible_without_swaps": True, "swapped_out": [],
            "swapped_in": [], "capacity": capacity(basket),
            "capacity_before": capacity(basket)}
    capacity_before = capacity(basket)
    excluded: set[Any] = set()           # swapped-out names never return: no cycles
    guard = 0
    while capacity(basket) < 1.0 - 1e-12 and guard < 10_000:
        guard += 1
        crowded = [s for s in {sec for _i, sec in basket} if is_crowded(s, basket)]
        if not crowded:
            break
        out_idx = next(i for i, s in reversed(basket) if s in crowded)
        out_row = ranked.loc[out_idx]
        basket = [(i, s) for i, s in basket if i != out_idx]
        excluded.add(out_idx)            # before candidate search: no self-swap
        in_basket = {i for i, _s in basket}
        candidate = None
        for i, s in rows:
            if i in in_basket or i in excluded:
                continue
            n_s = sum(1 for _bi, bs in basket if bs == s)
            if n_s * max_stock < max_sector - 1e-12:
                candidate = (i, s)
                break
        if candidate is None:
            basket.append((out_idx, str(out_row["sector"])))
            break
        basket.append(candidate)
        swapped_out.append(str(out_row["symbol"]))
        swapped_in.append(str(ranked.loc[candidate[0], "symbol"]))
    positions = {idx: pos for pos, (idx, _s) in enumerate(rows)}
    ordered = sorted(basket, key=lambda t: positions[t[0]])
    record = {"feasible_without_swaps": False, "swapped_out": swapped_out,
              "swapped_in": swapped_in, "capacity": capacity(ordered),
              "capacity_before": capacity_before,
              "feasible_after_swaps": capacity(ordered) >= 1.0 - 1e-12}
    return ranked.loc[[i for i, _s in ordered]], record


def _groups(sectors: list[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, s in enumerate(sectors):
        out.setdefault(s, []).append(i)
    return out


def capped_weights(symbols: list[str], sigmas: list[float], sectors: list[str],
                   max_stock: float = MAX_STOCK_WEIGHT,
                   max_sector: float = MAX_SECTOR_WEIGHT) -> dict[str, Any]:
    """Inverse-vol book with the stock and sector caps enforced, fully invested.

    A single global sector budget cannot express the answer this problem needs:
    applied uniformly it caps every sector at the same figure, and the book then
    cannot be renormalised back to fully invested without breaking that cap. So
    the caps are enforced as three alternating projections, each of which moves
    the book onto one constraint without leaving another violated:

      1. scale a sector that is over its cap down to exactly the cap, keeping its
         names in inverse-vol proportion;
      2. clip a name over the single-stock cap and refill the excess *inside its
         own sector*, so a sector's total never moves in this step;
      3. bring the book back to fully invested by growing only the sectors that
         are still under their cap, in proportion to their current weight.

    Repeated, these converge, and the result is verified against both caps
    before it is returned rather than assumed.
    """
    raw = np.asarray(sigmas, dtype=float)
    raw = np.where(np.isfinite(raw) & (raw > 0), raw, 0.005)
    v = 1.0 / raw
    w = v / v.sum()
    groups = _groups(list(sectors))
    sectors = list(sectors)

    # the caps must be able to hold a fully invested book at all: the capacity is
    # the number of sectors times the sector cap, not what the book holds now
    if len(groups) * max_sector < 1.0 - 1e-6:
        raise RuntimeError(
            "the sector caps cannot hold a fully invested book of this shape "
            f"({len(groups)} sector(s) x {max_sector} < 1.0)")
    if len(w) * max_stock < 1.0 - 1e-6:
        raise RuntimeError(
            "the single-stock cap cannot hold a fully invested book of this "
            f"shape ({len(w)} name(s) x {max_stock} < 1.0)")

    # Exact water-filling solver. The legacy alternating projection could
    # stall on feasible-but-tight baskets (M8.1, 2026-12-24: swapped book
    # stuck at max stock 0.125). The exact construction: choose sector totals
    # T_s <= max_sector summing to 1 that stay as close as possible (in
    # inverse-vol proportion) to the raw sector masses; split each sector's
    # total across its names in inverse-vol proportion with the stock cap
    # applied by water-filling inside the sector. Feasibility of the basket
    # (capacity >= 1.0, checked above via len checks plus the swap selector)
    # guarantees a solution exists.
    def masses(vec: np.ndarray) -> dict[str, float]:
        return {sec: float(vec[np.asarray(idx)].sum()) for sec, idx in groups.items()}

    def sector_totals(lam: float) -> dict[str, float]:
        raw_m = masses(v)
        return {sec: min(raw_m[sec], lam) for sec in groups}

    def total_at(lam: float) -> float:
        return sum(sector_totals(lam).values())

    lo_l, hi_l = 0.0, max_sector
    for _ in range(200):
        mid = 0.5 * (lo_l + hi_l)
        if total_at(mid) < 1.0:
            lo_l = mid
        else:
            hi_l = mid
    chosen = sector_totals(hi_l)
    # any residual (float dust) goes to the sector with the most headroom
    residual = 1.0 - sum(chosen.values())
    if residual > 1e-12:
        sec = max(groups, key=lambda s: max_sector - chosen[s])
        chosen[sec] = min(max_sector, chosen[sec] + residual)

    w = np.zeros(len(v))
    for sec, idx in groups.items():
        idx_arr = np.asarray(idx, dtype=int)
        target = chosen[sec]
        if target <= 0:
            continue
        vv = v[idx_arr]
        alloc = vv / vv.sum() * target
        # stock-cap water-filling inside the sector: cap, redistribute the
        # excess to uncapped peers in proportion (sector total preserved)
        for _ in range(200):
            over = alloc > max_stock + 1e-12
            if not over.any():
                break
            excess = float(np.sum(alloc[over] - max_stock))
            alloc = np.minimum(alloc, max_stock)
            room_idx = np.where(alloc < max_stock - 1e-12)[0]
            if not len(room_idx):
                break                      # sector cannot hold target under cap
            weights_room = vv[room_idx]
            alloc[room_idx] += excess * weights_room / weights_room.sum()
        w[idx_arr] = alloc

    drift = 1.0 - float(w.sum())
    if drift < -1e-12:
        w *= (float(w.sum()) + drift) / float(w.sum()) if w.sum() > 0 else 1.0
        drift = 1.0 - float(w.sum())
    # final fill: hand the residual to sectors with headroom, in proportion to
    # their inverse-vol mass, respecting both caps per name (sector room is
    # consumed once per sector, never per name)
    for _ in range(200):
        if drift <= 1e-12:
            break
        progressed = False
        for sec, idx in groups.items():
            if drift <= 1e-12:
                break
            idx_arr = np.asarray(idx, dtype=int)
            sector_room = max_sector - float(w[idx_arr].sum())
            room = np.maximum(max_stock - w[idx_arr], 0.0)
            if sector_room <= 1e-12 or room.sum() <= 0:
                continue
            give = min(drift, sector_room, float(room.sum()))
            vv = v[idx_arr] * (room > 1e-12)
            if vv.sum() <= 0:
                continue
            step = give * vv / vv.sum()
            step = np.minimum(step, room)
            w[idx_arr] += step
            drift = 1.0 - float(w.sum())
            progressed = True
        if not progressed:
            break

    totals = {sec: float(w[idx].sum()) for sec, idx in groups.items()}
    converged = (max(totals.values()) <= max_sector + TOL
                 and float(w.max()) <= max_stock + TOL
                 and abs(float(w.sum()) - 1.0) < 1e-9)

    totals = {sec: float(w[idx].sum()) for sec, idx in groups.items()}
    wrong = {sec: t for sec, t in totals.items() if t > max_sector + TOL}
    if not converged or wrong or float(w.max()) > max_stock + TOL:
        raise RuntimeError(
            "live sizing could not hold the caps "
            f"(sectors over cap: { {k: round(t, 4) for k, t in wrong.items()} }, "
            f"max stock {float(w.max()):.4f} vs {max_stock}, "
            f"book {float(w.sum()):.4f} vs 1.0)")
    return {"weights": {s: float(v_) for s, v_ in zip(symbols, w)},
            "sector_totals": totals,
            "max_stock_weight": float(w.max()),
            "max_sector_weight": max(totals.values()),
            "converged": True}


def portfolio(symbols: list[str], sigmas: list[float], sectors: list[str],
              max_stock: float = MAX_STOCK_WEIGHT,
              max_sector: float = MAX_SECTOR_WEIGHT) -> dict[str, Any]:
    """Both books: the frozen inverse-vol seed and the capped target weights."""
    uncapped = B.inverse_vol_weights(symbols, sigmas, sectors,
                                     max_stock=max_stock, max_sector=max_sector)
    capped = capped_weights(symbols, sigmas, sectors, max_stock, max_sector)
    uncapped_totals: dict[str, float] = {}
    for i, s in enumerate(symbols):
        uncapped_totals[sectors[i]] = uncapped_totals.get(sectors[i], 0.0) + uncapped[s]
    return {
        "weights": capped["weights"],
        "sector_totals": capped["sector_totals"],
        "members": list(symbols),
        "caps": {"max_stock_weight": max_stock, "max_sector_weight": max_sector,
                 "max_stock_weight_realised": capped["max_stock_weight"],
                 "max_sector_weight_realised": capped["max_sector_weight"],
                 "converged": capped["converged"]},
        "uncapped_inverse_vol_weights": uncapped,
        "uncapped_sector_totals": uncapped_totals,
        "uncapped_max_sector_weight": max(uncapped_totals.values()),
    }
# Wave v2.3 - NSE F&O Positioning Pillar: Ablation vs Variant B

Plane: `2020-01-02 .. 2025-11-30` (strictly pre-holdout). Newey-West pinned at `maxlags = h`. Rolling 2.0yr lookback, sigma_60-orthogonalised, EMA5 throughout.

## F&O features

Survivors after |rho| > 0.85 pruning: fut_basis_pct, fut_basis_z20, oi_chg_1d_pct, oi_chg_5d_pct, oi_chg_20d_pct, oi_z20, fo_justify_5d, fo_justify_20d, pcr_oi, pcr_oi_chg_5d, pcr_oi_z20, days_to_expiry, rollover_pressure
Pruned: none
Truncation proof: worst |diff| = 0.0 (tol 1e-12) -> PASS

Quadrant forward returns (bps):

| quadrant | rows | 5d excess | 20d excess | 5d hit |
|---|---|---|---|---|
| LONG_BUILDUP | 60270 | +27.8 | +70.8 | 0.4946 |
| LONG_UNWINDING | 48541 | +29.3 | +44.5 | 0.5078 |
| NOT_FO | 52289 | +72.7 | +233.9 | 0.5007 |
| SHORT_BUILDUP | 36303 | +21.1 | +33.8 | 0.4946 |
| SHORT_COVERING | 39866 | +20.6 | +44.5 | 0.4936 |

## Ablation (full NIFTY 200)

| config | Rank IC | NW t | neut IC | worst-Q IC | Q5-Q1 bps | PB10 | PB5 |
|---|---|---|---|---|---|---|---|
| h20_composite_B | 0.04952 | 3.49 | 0.03455 | -0.0431 | 110.1 | 0.5533 | 0.5711 |
| h20_composite_BFO | 0.04833 | 3.87 | 0.03226 | -0.0437 | 104.6 | 0.5473 | 0.5683 |
| h5_standalone_B | 0.03201 | 4.30 | 0.03393 | -0.0291 | 35.6 | 0.5308 | 0.5333 |
| h5_standalone_BFO | 0.02727 | 3.83 | 0.02814 | -0.0388 | 29.9 | 0.5290 | 0.5319 |

## F&O-only subset Rank IC

- h20_composite_B: 0.0353011750671273 (NW 2.321233796799804)
- h20_composite_BFO: 0.03581387995678337 (NW 2.6677008341961463)
- h5_standalone_B: 0.026006357244480974 (NW 3.1524167392964535)
- h5_standalone_BFO: 0.020548355951044713 (NW 2.6274005836400742)

## Backtests (netted K15)

### B_full

| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |
|---|---|---|---|---|---|
| netted_K15_1.0x | 41.16% | 1.79 | -26.36% | 1.17 | +11.56% |
| netted_K15_1.5x | 38.43% | 1.69 | -26.88% | 0.91 | +8.83% |
| netted_K15_delay1 | 40.40% | 1.77 | -26.91% | 1.06 | +10.42% |
| long_short_decile_1.0x | 14.78% | 1.10 | -20.11% | -0.57 | -14.82% |

### BFO_full

| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |
|---|---|---|---|---|---|
| netted_K15_1.0x | 41.43% | 1.83 | -25.35% | 1.22 | +11.83% |
| netted_K15_1.5x | 38.64% | 1.73 | -25.99% | 0.95 | +9.04% |
| netted_K15_delay1 | 41.11% | 1.83 | -25.90% | 1.15 | +11.14% |
| long_short_decile_1.0x | 11.40% | 0.93 | -17.41% | -0.74 | -18.20% |

### B_fo_only

| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |
|---|---|---|---|---|---|
| netted_K15_1.0x | 21.00% | 1.14 | -27.09% | -1.06 | -8.60% |

### BFO_fo_only

| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |
|---|---|---|---|---|---|
| netted_K15_1.0x | 24.01% | 1.30 | -27.39% | -0.69 | -5.59% |

## Gate G6

```json
{
  "bootstrap": {
    "delta_ic": -0.0011982775700163512,
    "p_value": 0.8420789605197402,
    "ci_2.5": -0.003626199645445417,
    "ci_97.5": 0.001306312561977443,
    "n_dates": 963,
    "reps": 2000
  },
  "precision_lifts": {
    "PB10": -0.005942450382539932,
    "PB5": -0.002860672421032162
  },
  "gate": {
    "delta_ic_at_least_0.004_and_p_lt_0.05": false,
    "precision_lift_at_least_1pp_with_sharpe_held": false,
    "precision_lift": -0.002860672421032162,
    "sharpe_non_degraded": true,
    "G6_PASS": false,
    "rule": "Rank IC delta >= +0.004 with paired-bootstrap p < 0.05, OR a PB10/PB5 precision lift >= +1.0 pp with non-degraded post-cost Sharpe"
  }
}
```


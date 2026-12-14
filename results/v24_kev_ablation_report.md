# Wave v2.4 - Kev Event Sleeve Ablation

Plane: `2020-01-02 .. 2025-11-30` (strictly pre-holdout). Newey-West pinned at `maxlags = h`.

## Standalone sleeve diagnostic (event-active rows only)

- h5: Rank IC 0.009070746394754454 (NW 1.8237973556412639), Q5-Q1 16.221227439279644 bps, rows 158826
- h20: Rank IC 0.015767500180591205 (NW 1.3573971257195026), Q5-Q1 45.5421786124772 bps, rows 158826
- Shock flag: 2230 flagged rows; 5d excess flagged 42.07716804638406 vs clean 29.49135630174767 bps; 20d flagged 139.62498427469683 vs clean 75.18186039511231 bps

## Ablation vs Variant B

| config | Rank IC | NW t | neut IC | worst-Q | Q5-Q1 bps | PB10 | PB5 |
|---|---|---|---|---|---|---|---|
| B (baseline) | 0.04952 | 3.49 | 0.03455 | -0.0431 | 110.1 | 0.5533 | 0.5711 |
| B+Kev w=w0.10 h20 | 0.05026 | 3.47 | 0.03537 | -0.0431 | 112.4 | 0.5548 | 0.5677 |
| B+Kev w=w0.10 h5 | 0.03245 | 4.34 | 0.03434 | -0.0300 | 35.9 | 0.5315 | 0.5310 |
| B+Kev w=w0.20 h20 | 0.05133 | 3.51 | 0.03628 | -0.0397 | 118.0 | 0.5566 | 0.5670 |
| B+Kev w=w0.20 h5 | 0.03235 | 4.35 | 0.03379 | -0.0293 | 36.1 | 0.5314 | 0.5348 |

## Backtests (netted K15)

### B

| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |
|---|---|---|---|---|---|
| netted_K15_1.0x | 41.16% | 1.79 | -26.36% | 1.17 | +11.56% |
| netted_K15_1.5x | 38.43% | 1.69 | -26.88% | 0.91 | +8.83% |
| netted_K15_delay1 | 40.40% | 1.77 | -26.91% | 1.06 | +10.42% |

### B_plus_veto

| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |
|---|---|---|---|---|---|
| netted_K15_1.0x | 40.57% | 1.77 | -26.36% | 1.12 | +10.97% |
| netted_K15_1.5x | 37.82% | 1.68 | -26.89% | 0.86 | +8.22% |
| netted_K15_delay1 | 39.91% | 1.76 | -26.87% | 1.03 | +9.93% |

### B_plus_blend_w020

| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |
|---|---|---|---|---|---|
| netted_K15_1.0x | 41.76% | 1.82 | -25.94% | 1.25 | +12.16% |
| netted_K15_1.5x | 39.04% | 1.73 | -26.47% | 0.99 | +9.44% |
| netted_K15_delay1 | 41.49% | 1.82 | -26.48% | 1.18 | +11.51% |

## Gate G6

```json
{
  "bootstrap": {
    "delta_ic": 0.0018061101648666616,
    "p_value": 0.00849575212393803,
    "ci_2.5": 0.00032422436254795283,
    "ci_97.5": 0.0032887391235857945,
    "n_dates": 963
  },
  "precision_lifts": {
    "PB10": 0.003318223274157095,
    "PB5": -0.004167901051696066
  },
  "gate": {
    "delta_ic_pass": false,
    "precision_pass": false,
    "veto_pass": false,
    "G6_PASS": false,
    "veto_maxdd_gain": -6.318493386192614e-05,
    "veto_worst_quarter_gain": 0.0034545349097529557,
    "sharpe_non_degraded": true,
    "rule": "paired-bootstrap delta IC >= +0.004 with p < 0.05, OR PB10/PB5 precision lift >= +1.0 pp with Sharpe held, OR a meaningful worst-quarter/MaxDD improvement from the shock veto with Sharpe held"
  }
}
```


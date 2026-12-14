# Wave v2.5 - Valuation/Fundamental Sleeve Ablation

Plane: `2020-01-02 .. 2025-11-30` (strictly pre-holdout). Newey-West pinned at `maxlags = h`. Rolling 2.0yr, sigma_60-orthogonalised throughout.

## Standalone valuation sleeve diagnostic

- h20: Rank IC 0.020122549953730338 (NW 1.896149709862804), Q5-Q1 44.95301146667373 bps, monotone False, rows 166674
- h5: Rank IC 0.011872517438287844 (NW 2.4010106980950945), Q5-Q1 7.352504489252151 bps, monotone False, rows 166674
- correlation with Variant B (h20): 0.03681893927341931

Quadrant forward returns (bps):

| quadrant | rows | 5d excess | 20d excess | 5d hit |
|---|---|---|---|---|
| FUND_JUSTIFIED_BREAKDOWN | 53053 | +25.1 | +49.2 | 0.4935 |
| FUND_JUSTIFIED_RALLY | 38316 | +42.4 | +121.3 | 0.5108 |
| NEUTRAL | 61163 | +46.7 | +129.6 | 0.4975 |
| UNJUSTIFIED_HYPE_SPIKE | 46777 | +29.6 | +66.0 | 0.4922 |
| UNJUSTIFIED_VALUE_DIP | 37960 | +34.1 | +89.2 | 0.5024 |

## Ablation vs Variant B

| config | Rank IC | NW t | neut IC | worst-Q | Q5-Q1 bps | PB10 | PB5 |
|---|---|---|---|---|---|---|---|
| B baseline | 0.04952 | 3.49 | 0.03455 | -0.0431 | 110.1 | 0.5533 | 0.5711 |
| ens_h5 baseline | 0.03197 | 4.30 | 0.03393 | -0.0291 | 35.6 | 0.5307 | 0.5333 |
| B+Val w=w0.10 h20 | 0.05017 | 3.53 | 0.03570 | -0.0436 | 116.2 | 0.5522 | 0.5743 |
| B+Val w=w0.10 h5 | 0.03268 | 4.44 | 0.03462 | -0.0284 | 35.5 | 0.5313 | 0.5379 |
| B+Val w=w0.20 h20 | 0.05058 | 3.58 | 0.03669 | -0.0413 | 118.8 | 0.5516 | 0.5730 |
| B+Val w=w0.20 h5 | 0.03256 | 4.52 | 0.03449 | -0.0297 | 33.8 | 0.5318 | 0.5388 |
| B+Val w=w0.30 h20 | 0.05038 | 3.60 | 0.03729 | -0.0374 | 117.5 | 0.5528 | 0.5709 |
| B+Val w=w0.30 h5 | 0.03146 | 4.51 | 0.03360 | -0.0307 | 30.4 | 0.5316 | 0.5421 |
| B+Val+Kev w.2/.2 h20 | 0.05249 | 3.62 | 0.03844 | -0.0405 | 118.3 | 0.5588 | 0.5689 |

## Backtests (netted K15)

### B

| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |
|---|---|---|---|---|---|
| netted_K15_1.0x | 41.16% | 1.79 | -26.36% | 1.17 | +11.56% |
| netted_K15_1.5x | 38.43% | 1.69 | -26.88% | 0.91 | +8.83% |
| netted_K15_delay1 | 40.40% | 1.77 | -26.91% | 1.06 | +10.42% |
| long_short_decile_1.0x | 14.78% | 1.10 | -20.11% | -0.57 | -14.82% |

### B_plus_valfund_w020

| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |
|---|---|---|---|---|---|
| netted_K15_1.0x | 40.97% | 1.76 | -26.19% | 1.15 | +11.37% |
| netted_K15_1.5x | 38.28% | 1.67 | -26.78% | 0.90 | +8.68% |
| netted_K15_delay1 | 40.57% | 1.76 | -26.78% | 1.08 | +10.59% |
| long_short_decile_1.0x | 15.03% | 1.13 | -22.49% | -0.56 | -14.57% |

### B_plus_veto

| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |
|---|---|---|---|---|---|
| netted_K15_1.0x | 35.03% | 1.60 | -27.65% | 0.62 | +5.43% |
| netted_K15_1.5x | 32.33% | 1.50 | -28.22% | 0.34 | +2.73% |
| netted_K15_delay1 | 36.07% | 1.64 | -27.79% | 0.69 | +6.09% |
| long_short_decile_1.0x | 14.78% | 1.10 | -20.11% | -0.57 | -14.82% |

## Gate G6

```json
{
  "bootstrap": {
    "delta_ic": 0.0010575153774600374,
    "p_value": 0.08345827086456771,
    "ci_2.5": -0.00036365543395069954,
    "ci_97.5": 0.002554897147053503,
    "n_dates": 963
  },
  "precision_lifts": {
    "PB10": -0.0016294441347992628,
    "PB5": 0.0018899944101934407
  },
  "gate": {
    "delta_ic_pass": false,
    "precision_pass": false,
    "sharpe_non_degraded": false,
    "G6_PASS": false,
    "veto_maxdd_gain": -0.012914029204549093,
    "rule": "paired-bootstrap delta IC >= +0.004 with p < 0.05, OR PB10/PB5 precision lift >= +1.0 pp with non-degraded post-cost Sharpe"
  }
}
```


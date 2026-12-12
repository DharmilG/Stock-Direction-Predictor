# Research Wave v2.2 - Liquid NIFTY 500 + Rolling Lookback + sigma_60 Orthogonalisation + Falling-Knife Veto

Plane: `2020-01-02 .. 2025-11-30` (strictly pre-holdout). Every Newey-West t uses `maxlags = h`.
Touch log: 23 lines, 1 M6.7 entry.

> **Evaluation spans differ by design.** A/B use the frozen 200 plane (OOF to 2025-11-28, 16 folds). C/D labels are never computed from opens on or after 2025-12-01, so their last 21 sessions carry no h=20 label and their span ends 2025-10-29 (15 folds).


## Variant comparison (OOF)

| variant | Rank IC | NW t | neut IC | sig60 tilt | worst-qtr IC | Q5-Q1 bps | PB10 prec | PB5 prec | net Sharpe | net CAGR | MaxDD | cov vol % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_baseline_n200 | 0.03558 | 2.21 | 0.02323 | 0.2717 | -0.0937 | 120.6 | 0.5408 | 0.5490 | 1.55 | 39.80 | -28.17 | 12.58 |
| B_n200_roll2.0 | 0.04952 | 3.49 | 0.03455 | 0.0146 | -0.0431 | 110.1 | 0.5533 | 0.5711 | 1.79 | 41.16 | -26.36 | 11.66 |
| B_n200_roll2.5 | 0.04474 | 3.19 | 0.03148 | 0.0064 | -0.0584 | 116.4 | 0.5475 | 0.5618 | 1.75 | 39.98 | -26.38 | 11.70 |
| C_n500_roll2.0 | 0.02618 | 2.07 | 0.01751 | 0.0151 | -0.0672 | 73.4 | 0.5277 | 0.5379 | 1.38 | 32.50 | -27.10 | 13.51 |
| C_n500_roll2.5 | 0.02810 | 2.23 | 0.02084 | 0.0046 | -0.0604 | 72.0 | 0.5269 | 0.5322 | 1.36 | 31.62 | -26.20 | 12.37 |
| D_n500_roll2.0_veto | 0.02618 | 2.07 | 0.01751 | 0.0151 | -0.0672 | 73.4 | 0.5277 | 0.5379 | 1.40 | 32.33 | -27.17 | 13.29 |
| D_n500_roll2.5_veto | 0.02810 | 2.23 | 0.02084 | 0.0046 | -0.0604 | 72.0 | 0.5269 | 0.5322 | 1.35 | 31.02 | -25.92 | 12.23 |

## Backtests (netted tranches, M7 caps)

### A_baseline_n200

| config | net CAGR | Sharpe | MaxDD | turnover % | cost bps/yr | IR vs EW500 | excess vs EW500 |
|---|---|---|---|---|---|---|---|
| netted_K15_1.0x | 39.80% | 1.55 | -28.17% | 916 | 375 | 0.65 | +7.17% |
| netted_K15_1.5x | 37.20% | 1.47 | -28.72% | 916 | 562 | 0.45 | +4.58% |
| netted_K15_2.0x | 34.66% | 1.39 | -29.26% | 916 | 750 | 0.24 | +2.04% |
| netted_K15_delay1 | 40.00% | 1.55 | -28.43% | 916 | 375 | 0.63 | +6.88% |
| netted_K15_1cr_1.5x | 37.19% | 1.47 | -28.72% | 916 | 564 | 0.44 | +4.57% |
| netted_K20_1.0x | 34.95% | 1.45 | -27.39% | 895 | 366 | 0.32 | +2.78% |
| long_short_decile_1.0x | 11.12% | 0.72 | -19.60% | 1790 | 732 | -0.91 | -22.00% |

### B_n200_roll2.0

| config | net CAGR | Sharpe | MaxDD | turnover % | cost bps/yr | IR vs EW500 | excess vs EW500 |
|---|---|---|---|---|---|---|---|
| netted_K15_1.0x | 41.16% | 1.79 | -26.36% | 956 | 392 | 0.88 | +9.75% |
| netted_K15_1.5x | 38.43% | 1.69 | -26.88% | 956 | 587 | 0.64 | +7.00% |
| netted_K15_2.0x | 35.75% | 1.60 | -27.41% | 956 | 783 | 0.40 | +4.29% |
| netted_K15_delay1 | 40.40% | 1.77 | -26.91% | 956 | 392 | 0.75 | +8.32% |
| netted_K15_1cr_1.5x | 38.41% | 1.69 | -26.89% | 956 | 589 | 0.64 | +6.98% |
| netted_K20_1.0x | 36.34% | 1.69 | -26.41% | 927 | 380 | 0.49 | +4.95% |
| long_short_decile_1.0x | 14.78% | 1.10 | -20.11% | 1920 | 787 | -0.63 | -17.39% |

### B_n200_roll2.5

| config | net CAGR | Sharpe | MaxDD | turnover % | cost bps/yr | IR vs EW500 | excess vs EW500 |
|---|---|---|---|---|---|---|---|
| netted_K15_1.0x | 39.98% | 1.75 | -26.38% | 951 | 389 | 0.75 | +8.08% |
| netted_K15_1.5x | 37.28% | 1.65 | -26.91% | 951 | 584 | 0.51 | +5.37% |
| netted_K15_2.0x | 34.64% | 1.56 | -27.44% | 951 | 779 | 0.26 | +2.72% |
| netted_K15_delay1 | 39.52% | 1.74 | -26.85% | 951 | 390 | 0.66 | +7.01% |
| netted_K15_1cr_1.5x | 37.27% | 1.65 | -26.92% | 951 | 585 | 0.50 | +5.36% |
| netted_K20_1.0x | 35.04% | 1.64 | -26.44% | 922 | 377 | 0.33 | +3.38% |
| long_short_decile_1.0x | 11.52% | 0.93 | -22.31% | 1907 | 781 | -0.79 | -21.20% |

### C_n500_roll2.0

| config | net CAGR | Sharpe | MaxDD | turnover % | cost bps/yr | IR vs EW500 | excess vs EW500 |
|---|---|---|---|---|---|---|---|
| netted_K15_1.0x | 32.50% | 1.38 | -27.10% | 1004 | 412 | 0.03 | -0.16% |
| netted_K15_1.5x | 29.80% | 1.29 | -27.68% | 1004 | 618 | -0.20 | -2.86% |
| netted_K15_2.0x | 27.16% | 1.20 | -28.26% | 1004 | 824 | -0.43 | -5.50% |
| netted_K15_delay1 | 31.66% | 1.36 | -28.05% | 1007 | 413 | -0.08 | -1.37% |
| netted_K15_1cr_1.5x | 29.78% | 1.29 | -27.68% | 1004 | 620 | -0.20 | -2.88% |
| netted_K20_1.0x | 31.81% | 1.41 | -26.57% | 993 | 407 | -0.06 | -0.85% |
| long_short_decile_1.0x | -0.89% | -0.01 | -23.55% | 2018 | 827 | -1.28 | -33.55% |

### C_n500_roll2.5

| config | net CAGR | Sharpe | MaxDD | turnover % | cost bps/yr | IR vs EW500 | excess vs EW500 |
|---|---|---|---|---|---|---|---|
| netted_K15_1.0x | 31.62% | 1.36 | -26.20% | 998 | 409 | -0.05 | -1.04% |
| netted_K15_1.5x | 28.96% | 1.26 | -26.75% | 998 | 614 | -0.29 | -3.70% |
| netted_K15_2.0x | 26.35% | 1.17 | -27.29% | 998 | 818 | -0.52 | -6.31% |
| netted_K15_delay1 | 30.86% | 1.33 | -27.12% | 1000 | 410 | -0.15 | -2.18% |
| netted_K15_1cr_1.5x | 28.94% | 1.26 | -26.75% | 998 | 616 | -0.29 | -3.72% |
| netted_K20_1.0x | 30.55% | 1.37 | -26.57% | 984 | 403 | -0.19 | -2.11% |
| long_short_decile_1.0x | 1.01% | 0.15 | -21.07% | 1995 | 817 | -1.21 | -31.65% |

### D_n500_roll2.0_veto

| config | net CAGR | Sharpe | MaxDD | turnover % | cost bps/yr | IR vs EW500 | excess vs EW500 |
|---|---|---|---|---|---|---|---|
| netted_K15_1.0x | 32.33% | 1.40 | -27.17% | 1026 | 421 | 0.01 | -0.33% |
| netted_K15_1.5x | 29.58% | 1.30 | -27.76% | 1026 | 631 | -0.24 | -3.08% |
| netted_K15_2.0x | 26.88% | 1.20 | -28.35% | 1026 | 842 | -0.49 | -5.78% |
| netted_K15_delay1 | 31.95% | 1.39 | -27.84% | 1025 | 420 | -0.06 | -1.08% |
| netted_K15_1cr_1.5x | 29.55% | 1.30 | -27.77% | 1026 | 633 | -0.24 | -3.11% |
| netted_K20_1.0x | 31.04% | 1.40 | -25.81% | 1022 | 419 | -0.15 | -1.62% |
| long_short_decile_1.0x | -0.89% | -0.01 | -23.55% | 2018 | 827 | -1.28 | -33.55% |

### D_n500_roll2.5_veto

| config | net CAGR | Sharpe | MaxDD | turnover % | cost bps/yr | IR vs EW500 | excess vs EW500 |
|---|---|---|---|---|---|---|---|
| netted_K15_1.0x | 31.02% | 1.35 | -25.92% | 1019 | 418 | -0.11 | -1.64% |
| netted_K15_1.5x | 28.31% | 1.25 | -26.48% | 1019 | 627 | -0.37 | -4.35% |
| netted_K15_2.0x | 25.66% | 1.16 | -27.04% | 1019 | 835 | -0.62 | -7.00% |
| netted_K15_delay1 | 30.62% | 1.34 | -26.72% | 1018 | 417 | -0.19 | -2.42% |
| netted_K15_1cr_1.5x | 28.29% | 1.25 | -26.49% | 1019 | 628 | -0.37 | -4.37% |
| netted_K20_1.0x | 30.32% | 1.37 | -26.42% | 1009 | 414 | -0.22 | -2.34% |
| long_short_decile_1.0x | 1.01% | 0.15 | -21.07% | 1995 | 817 | -1.21 | -31.65% |

## Overfitting (CSCV PBO + DSR)

{
  "n_trials": 7,
  "trials": [
    "A_baseline_n200",
    "B_n200_roll2.0",
    "B_n200_roll2.5",
    "C_n500_roll2.0",
    "C_n500_roll2.5",
    "D_n500_roll2.0_veto",
    "D_n500_roll2.5_veto"
  ],
  "days": 941,
  "pbo": {
    "pbo": 0.21428571428571427,
    "n_trials": 7,
    "n_blocks": 8,
    "n_combinations": 70,
    "possible_combinations": 70,
    "mean_oos_rank_of_is_best": 0.7244897959183674
  },
  "dsr": {
    "dsr": 0.9990178102301054,
    "p_value": 0.0009821897698946147,
    "n_trials": 7,
    "best_sharpe": 0.8411671103347242,
    "expected_sharpe_under_null": 0.7495651270382159,
    "trial_sharpe_mean": 0.27180550331707304,
    "trial_sharpe_std": 0.4632940773778099,
    "z": 3.0955655411659064,
    "skew": 0.0,
    "kurtosis": 0.0
  },
  "annualised_trial_sharpes": {
    "A_baseline_n200": 0.6146505687142687,
    "B_n200_roll2.0": 0.8411671103347242,
    "B_n200_roll2.5": 0.7112230683678658,
    "C_n500_roll2.0": -0.00487434579782749,
    "C_n500_roll2.5": -0.0823606435618995,
    "D_n500_roll2.0_veto": -0.028082137951785716,
    "D_n500_roll2.5_veto": -0.1490850968858348
  },
  "best_trial": "B_n200_roll2.0",
  "note": "PBO by combinatorial symmetric CV over the seven compared configurations; DSR judges the best trial against the distribution of Sharpes the search produced"
}

## Summary

- **A_baseline_n200**: {'rank_ic': 0.035577057395669756, 'newey_west_t': 2.2060812761231148, 'worst_quarter_ic': -0.09373287515334379, 'sigma_60_tilt': 0.27166728159404685, 'q5_minus_q1_bps': 120.60748961821906, 'policy_b_precision': 0.5408258001465918, 'policy5_precision': 0.5490252568904255, 'net_sharpe': 1.545548867279554, 'net_cagr': 0.39797346245379783, 'max_drawdown': -0.281660875056825, 'covariance_vol_pct': 12.575384533383533}
- **B_n200_roll2.0**: {'rank_ic': 0.049524632791904215, 'newey_west_t': 3.489365190437999, 'worst_quarter_ic': -0.04310771627876883, 'sigma_60_tilt': 0.014637812986947057, 'q5_minus_q1_bps': 110.1154178120562, 'policy_b_precision': 0.5532776882901352, 'policy5_precision': 0.5711252653927813, 'net_sharpe': 1.7864317454469996, 'net_cagr': 0.4116080069096206, 'max_drawdown': -0.2635817630787085, 'covariance_vol_pct': 11.655087866890531}
- **B_n200_roll2.5**: {'rank_ic': 0.044740355778502904, 'newey_west_t': 3.1876232959383146, 'worst_quarter_ic': -0.05838447890044872, 'sigma_60_tilt': 0.006380722057122589, 'q5_minus_q1_bps': 116.43810208813392, 'policy_b_precision': 0.5474991443797976, 'policy5_precision': 0.5617510630073445, 'net_sharpe': 1.7475159616923817, 'net_cagr': 0.3998043200505692, 'max_drawdown': -0.2637703539284181, 'covariance_vol_pct': 11.6971042110837}
- **C_n500_roll2.0**: {'rank_ic': 0.026183013069341832, 'newey_west_t': 2.0657723774704664, 'worst_quarter_ic': -0.06716463060020549, 'sigma_60_tilt': 0.015098041134401212, 'q5_minus_q1_bps': 73.36592219030308, 'policy_b_precision': 0.527693856998993, 'policy5_precision': 0.5378616969102501, 'net_sharpe': 1.3844933531630887, 'net_cagr': 0.3249858710954334, 'max_drawdown': -0.2709590280730544, 'covariance_vol_pct': 13.505226460694884}
- **C_n500_roll2.5**: {'rank_ic': 0.028097429735009605, 'newey_west_t': 2.2288673295054666, 'worst_quarter_ic': -0.06037105105043593, 'sigma_60_tilt': 0.004627249388458176, 'q5_minus_q1_bps': 72.01920167632714, 'policy_b_precision': 0.5268513977439921, 'policy5_precision': 0.5321694305305646, 'net_sharpe': 1.3557449433959343, 'net_cagr': 0.3162387829685436, 'max_drawdown': -0.2620450502906948, 'covariance_vol_pct': 12.372033368002263}
- **D_n500_roll2.0_veto**: {'rank_ic': 0.026183013069341832, 'newey_west_t': 2.0657723774704664, 'worst_quarter_ic': -0.06716463060020549, 'sigma_60_tilt': 0.015098041134401212, 'q5_minus_q1_bps': 73.36592219030308, 'policy_b_precision': 0.527693856998993, 'policy5_precision': 0.5378616969102501, 'net_sharpe': 1.395543380039399, 'net_cagr': 0.32330195680563434, 'max_drawdown': -0.27167850013903283, 'covariance_vol_pct': 13.288862148854092}
- **D_n500_roll2.5_veto**: {'rank_ic': 0.028097429735009605, 'newey_west_t': 2.2288673295054666, 'worst_quarter_ic': -0.06037105105043593, 'sigma_60_tilt': 0.004627249388458176, 'q5_minus_q1_bps': 72.01920167632714, 'policy_b_precision': 0.5268513977439921, 'policy5_precision': 0.5321694305305646, 'net_sharpe': 1.3487669076115392, 'net_cagr': 0.3101588828363937, 'max_drawdown': -0.2591900806286842, 'covariance_vol_pct': 12.233933686721207}
- **_overfitting**: {'pbo': 0.21428571428571427, 'dsr_p_value': 0.0009821897698946147, 'n_trials': 7}

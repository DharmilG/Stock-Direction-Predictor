# Alpha Engine v2 - M6.7 sealed holdout verdict

Champion `score_mh_ridge_h5_m4_ema5`, 43 M3 features, sha256 `71d88d99e4a48d0f...`

Valid evaluation span (y_reg_h20 needs 21 forward sessions): **2025-12-01 .. 2026-11-03**

## Registry

| gate | criterion | evidence | verdict |
|---|---|---|---|
| H1 | Daily Mean Rank IC >= +0.015 AND Factor-Neutralized IC > 0.00 | {"daily_rank_ic": 0.02984874300246929, "factor_neutralised_ic": 0.018907865102822555} | **PASS** |
| H2 | Q5 - Q1 spread > +30 bps per 20d period (Q5 > Q1) | {"q5_q1_bps_per_period": 89.99340769338518, "q5_bps": 115.12722489188951, "q1_bps": 25.133817198504325, "monotone": false} | **PASS** |
| H3 | Policy B Active Directional Precision >= 51.5% AND Active Binary MCC > 0.03 | {"active_directional_precision": 0.5057688670323435, "active_binary_mcc": 0.011509286152322416} | FAIL |
| H4 | netted_K15_1.0x beats EW NIFTY 200 (Excess CAGR > 0%, IR > 0) AND netted_K15_1.5x Excess CAGR > -1.0% | {"k15_excess_cagr_vs_ew": 0.07532592152660944, "k15_ir_vs_ew": 0.8239511443843442, "k15_1p5x_excess_cagr_vs_ew": 0.055205183542972214} | **PASS** |
| H5 | long_short_decile_1.0x Gross CAGR > 0% | {"long_short_gross_cagr": 0.17961828382302292} | **PASS** |

## Rank IC

Daily Mean Rank IC +0.02985, ICIR 0.207, Newey-West t 0.88, annualised non-overlapping ICIR 0.734, positive-day share 64.9%, factor-neutralised IC +0.01891

## Quintile ladder

| Q1 | Q2 | Q3 | Q4 | Q5 | Q5-Q1 bps | monotone |
|---|---|---|---|---|---|---|
| +25.1 | +19.2 | +36.1 | +53.9 | +115.1 | +90.0 | False |

## Policy B (top/bottom 10%)

Active directional precision 0.5058, active binary MCC +0.0115, coverage 19.9%

## Backtest (holdout)

| variant | net CAGR | Sharpe | IR vs EW200 | turnover %/yr | cost bps | excess CAGR |
|---|---|---|---|---|---|---|
| netted_K15_1.0x | +5.86% | 0.37 | 0.82 | 980 | 384 | +7.53% |
| netted_K15_1.5x | +3.85% | 0.28 | 0.63 | 980 | 576 | +5.52% |
| netted_K15_2.0x | +1.88% | 0.19 | 0.44 | 980 | 768 | +3.55% |
| netted_K10_1.0x | +9.55% | 0.50 | 0.93 | 1031 | 405 | +11.22% |
| netted_K15_1cr_1.5x | +3.84% | 0.28 | 0.63 | 980 | 577 | +5.51% |
| netted_K15_delay1 | +1.43% | 0.17 | 0.65 | 984 | 385 | +5.59% |
| long_short_decile_1.0x | +8.63% | 0.75 | 0.53 | 2096 | 824 | +10.30% |

## Quarterly breakdown

- Q1 Dec25-Feb26: n=11764, IC +0.05348 over 62 days, Q5-Q1 +187.4 bps
- Q2 Mar-May26: n=11078, IC +0.08606 over 58 days, Q5-Q1 +338.8 bps
- Q3 Jun-Aug26: n=12461, IC +0.06837 over 65 days, Q5-Q1 +171.2 bps
- Q4 Sep-Nov26: n=8275, IC -0.13827 over 43 days, Q5-Q1 -391.9 bps

## Overall

**FAIL** (passed ['H1', 'H2', 'H4', 'H5'], failed ['H3'])
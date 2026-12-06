# Alpha Engine v2 - M6.5 audit fixes, orthogonal features and gates

OOF span 2022-01-06 .. 2025-11-28; holdout_touches 22 lines

## 1. New feature univariate Rank IC (pre-holdout eligible)

| feature | h5 IC | h20 IC |
|---|---|---|
| beta_60d | +0.00699 | +0.00783 |
| beta_60d_xs_z | +0.00699 | +0.00783 |
| deliv_trend_5_20 | +0.01694 | +0.00990 |
| deliv_trend_5_20_signed | -0.00182 | -0.00680 |
| deliv_trend_5_20_signed_xs_z | -0.00180 | -0.00679 |
| deliv_trend_5_20_xs_z | +0.01680 | +0.00980 |
| resid_mom_120d | +0.00826 | +0.02005 |
| resid_mom_120d_xs_z | +0.00826 | +0.02005 |
| resid_mom_60d | -0.00048 | +0.00673 |
| resid_mom_60d_xs_z | -0.00048 | +0.00673 |
| ret_intraday_20d | +0.00642 | +0.01657 |
| ret_intraday_20d_xs_z | +0.00642 | +0.01657 |
| ret_overnight_20d | -0.00823 | -0.00711 |
| ret_overnight_20d_xs_z | -0.00823 | -0.00711 |

## 2. Rank IC, NW t, non-overlapping and factor-neutralised IC

| signal | h | IC | NW t | non-overlap IC | neutral IC (NW t) |
|---|---|---|---|---|---|
| score_h5_ens3m | 5 | +0.02660 | 3.61 | +0.02660 | +0.02765 (4.26) |
| score_h20_ens | 20 | +0.02127 | 1.49 | +0.02127 | +0.01790 (2.11) |
| score_ridge_h20 | 20 | +0.03069 | 1.96 | +0.03069 | +0.02158 (2.48) |
| score_mh_70_30 | 20 | +0.02563 | 1.70 | +0.02565 | +0.02250 (2.57) |
| score_mh_ridge_h5 | 20 | +0.03289 | 2.08 | +0.03290 | +0.02575 (2.90) |
| score_mh_ridge_h5_ema5 | 20 | +0.03309 | 2.01 | +0.03310 | +0.02456 (2.70) |

## 5. Netted tranches vs weekly hysteresis: turnover and cost drag

| config | label | turnover %/yr | cost bps/yr | bps per 100% turnover | net CAGR |
|---|---|---|---|---|---|
| h5::score_h5_ens3m | netted_tranche_K15_1.0x | 2781 | 1151 | 41.37 | +22.95% |
| h5::score_h5_ens3m | long_short_decile_1.0x | 26916 | 11190 | 41.57 | -62.98% |
| h5::score_h5_ens3m | weekly_hysteresis_K15_1.0x | 2422 | 1003 | 41.41 | +16.26% |
| h20::score_h20_ens | netted_tranche_K15_1.0x | 929 | 380 | 40.95 | +34.39% |
| h20::score_h20_ens | long_short_decile_1.0x | 25404 | 10559 | 41.56 | -60.27% |
| h20::score_h20_ens | weekly_hysteresis_K15_1.0x | 1985 | 821 | 41.37 | +30.38% |
| h20::score_ridge_h20 | netted_tranche_K15_1.0x | 937 | 384 | 40.96 | +37.89% |
| h20::score_ridge_h20 | long_short_decile_1.0x | 25422 | 10567 | 41.56 | -59.04% |
| h20::score_ridge_h20 | weekly_hysteresis_K15_1.0x | 2035 | 842 | 41.38 | +35.02% |
| h20::score_mh_70_30 | netted_tranche_K15_1.0x | 941 | 385 | 40.96 | +33.74% |
| h20::score_mh_70_30 | long_short_decile_1.0x | 25411 | 10561 | 41.56 | -60.72% |
| h20::score_mh_70_30 | weekly_hysteresis_K15_1.0x | 1984 | 821 | 41.36 | +26.01% |
| h20::score_mh_ridge_h5 | netted_tranche_K15_1.0x | 955 | 391 | 40.97 | +36.95% |
| h20::score_mh_ridge_h5 | long_short_decile_1.0x | 25422 | 10566 | 41.56 | -59.45% |
| h20::score_mh_ridge_h5 | weekly_hysteresis_K15_1.0x | 2064 | 854 | 41.38 | +32.81% |
| h20::score_mh_ridge_h5_ema5 | netted_tranche_K15_1.0x | 901 | 369 | 40.93 | +37.86% |
| h20::score_mh_ridge_h5_ema5 | long_short_decile_1.0x | 25366 | 10545 | 41.57 | -59.46% |
| h20::score_mh_ridge_h5_ema5 | weekly_hysteresis_K15_1.0x | 1861 | 769 | 41.35 | +32.56% |

## 6. Honest G5

Trials 24 (M6 trials added: 12), PBO 0.4857142857142857, DSR p 0.0

## 7. Gates

- **PASS** G1 (h5 score_h5_ens3m): Daily Mean Rank IC >= 0.025 (NW t > 2.5) AND annualised non-overlapping ICIR >= 0.45
- **FAIL** G2 (h5 score_h5_ens3m): Monotonic Q5>..>Q1 AND Q5-Q1 > 2 x round-trip delivery (63.0 bps); also logged vs total delivery+slippage
- **FAIL** G3 (h5 score_h5_ens3m): Active directional precision >= 54% (top/bottom 10%), active MCC >= 0.08, positive IC in >= 75% of years
- **FAIL** G4 (h5 score_h5_ens3m): Net Sharpe >= 1.0 (or long-only IR vs equal-weight universe >= 0.50) surviving 1.5x costs
- **FAIL** G5 (h5 score_h5_ens3m): PBO < 0.30 and DSR p < 0.05, computed on realized daily net backtest returns (n_days >= 900)
- **FAIL** G1 (h20 score_h20_ens): Daily Mean Rank IC >= 0.025 (NW t > 2.5) AND annualised non-overlapping ICIR >= 0.45
- **PASS** G2 (h20 score_h20_ens): Monotonic Q5>..>Q1 AND Q5-Q1 > 2 x round-trip delivery (63.0 bps); also logged vs total delivery+slippage
- **FAIL** G3 (h20 score_h20_ens): Active directional precision >= 54% (top/bottom 10%), active MCC >= 0.08, positive IC in >= 75% of years
- **PASS** G4 (h20 score_h20_ens): Net Sharpe >= 1.0 (or long-only IR vs equal-weight universe >= 0.50) surviving 1.5x costs
- **FAIL** G5 (h20 score_h20_ens): PBO < 0.30 and DSR p < 0.05, computed on realized daily net backtest returns (n_days >= 900)
- **FAIL** G1 (h20 score_ridge_h20): Daily Mean Rank IC >= 0.025 (NW t > 2.5) AND annualised non-overlapping ICIR >= 0.45
- **PASS** G2 (h20 score_ridge_h20): Monotonic Q5>..>Q1 AND Q5-Q1 > 2 x round-trip delivery (63.0 bps); also logged vs total delivery+slippage
- **FAIL** G3 (h20 score_ridge_h20): Active directional precision >= 54% (top/bottom 10%), active MCC >= 0.08, positive IC in >= 75% of years
- **PASS** G4 (h20 score_ridge_h20): Net Sharpe >= 1.0 (or long-only IR vs equal-weight universe >= 0.50) surviving 1.5x costs
- **FAIL** G5 (h20 score_ridge_h20): PBO < 0.30 and DSR p < 0.05, computed on realized daily net backtest returns (n_days >= 900)
- **FAIL** G1 (h20 score_mh_70_30): Daily Mean Rank IC >= 0.025 (NW t > 2.5) AND annualised non-overlapping ICIR >= 0.45
- **PASS** G2 (h20 score_mh_70_30): Monotonic Q5>..>Q1 AND Q5-Q1 > 2 x round-trip delivery (63.0 bps); also logged vs total delivery+slippage
- **FAIL** G3 (h20 score_mh_70_30): Active directional precision >= 54% (top/bottom 10%), active MCC >= 0.08, positive IC in >= 75% of years
- **PASS** G4 (h20 score_mh_70_30): Net Sharpe >= 1.0 (or long-only IR vs equal-weight universe >= 0.50) surviving 1.5x costs
- **FAIL** G5 (h20 score_mh_70_30): PBO < 0.30 and DSR p < 0.05, computed on realized daily net backtest returns (n_days >= 900)
- **FAIL** G1 (h20 score_mh_ridge_h5): Daily Mean Rank IC >= 0.025 (NW t > 2.5) AND annualised non-overlapping ICIR >= 0.45
- **PASS** G2 (h20 score_mh_ridge_h5): Monotonic Q5>..>Q1 AND Q5-Q1 > 2 x round-trip delivery (63.0 bps); also logged vs total delivery+slippage
- **FAIL** G3 (h20 score_mh_ridge_h5): Active directional precision >= 54% (top/bottom 10%), active MCC >= 0.08, positive IC in >= 75% of years
- **PASS** G4 (h20 score_mh_ridge_h5): Net Sharpe >= 1.0 (or long-only IR vs equal-weight universe >= 0.50) surviving 1.5x costs
- **FAIL** G5 (h20 score_mh_ridge_h5): PBO < 0.30 and DSR p < 0.05, computed on realized daily net backtest returns (n_days >= 900)
- **FAIL** G1 (h20 score_mh_ridge_h5_ema5): Daily Mean Rank IC >= 0.025 (NW t > 2.5) AND annualised non-overlapping ICIR >= 0.45
- **PASS** G2 (h20 score_mh_ridge_h5_ema5): Monotonic Q5>..>Q1 AND Q5-Q1 > 2 x round-trip delivery (63.0 bps); also logged vs total delivery+slippage
- **FAIL** G3 (h20 score_mh_ridge_h5_ema5): Active directional precision >= 54% (top/bottom 10%), active MCC >= 0.08, positive IC in >= 75% of years
- **PASS** G4 (h20 score_mh_ridge_h5_ema5): Net Sharpe >= 1.0 (or long-only IR vs equal-weight universe >= 0.50) surviving 1.5x costs
- **FAIL** G5 (h20 score_mh_ridge_h5_ema5): PBO < 0.30 and DSR p < 0.05, computed on realized daily net backtest returns (n_days >= 900)
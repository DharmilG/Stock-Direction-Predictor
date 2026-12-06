# Alpha Engine v2 - M5/M6 institutional evaluation

Built 2026-12-06T13:10:26.162131+00:00 | OOF span 2022-01-06 .. 2025-11-28 | holdout 2025-12-01 never read

## 1. Out-of-fold Rank IC (4 candidates x 3 horizons)

| signal | h | IC | ICIR | NW t | ann. non-overlap ICIR | +days |
|---|---|---|---|---|---|---|
| score_catboost | 10 | +0.01703 | 0.150 | 1.96 | 0.751 | 54.5% |
| score_ens_3m | 10 | +0.01632 | 0.128 | 1.63 | 0.644 | 56.0% |
| score_ens_icw | 10 | +0.01610 | 0.135 | 1.76 | 0.679 | 57.1% |
| score_ridge | 10 | +0.02054 | 0.151 | 1.91 | 0.756 | 56.5% |
| score_catboost | 20 | +0.01115 | 0.088 | 0.79 | 0.313 | 55.7% |
| score_ens_3m | 20 | +0.02627 | 0.209 | 1.89 | 0.741 | 60.3% |
| score_ens_icw | 20 | +0.02381 | 0.190 | 1.72 | 0.675 | 60.1% |
| score_ridge | 20 | +0.03518 | 0.247 | 2.29 | 0.876 | 62.2% |
| score_catboost | 5 | +0.02727 | 0.229 | 4.16 | 1.626 | 59.4% |
| score_ens_3m | 5 | +0.02885 | 0.231 | 4.13 | 1.637 | 59.2% |
| score_ens_icw | 5 | +0.02304 | 0.193 | 3.43 | 1.373 | 58.4% |
| score_ridge | 5 | +0.02500 | 0.188 | 3.31 | 1.337 | 58.3% |

## 2. Factor tilt and neutralised IC

| signal | h | tilt amihud | tilt sigma_60 | neutral IC | NW t |
|---|---|---|---|---|---|
| score_catboost | 10 | +0.1715 | +0.0904 | +0.01791 | 2.86 |
| score_ens_3m | 10 | +0.2125 | +0.1729 | +0.01413 | 1.94 |
| score_ens_icw | 10 | +0.1909 | +0.1042 | +0.01637 | 2.37 |
| score_ridge | 10 | +0.1431 | +0.2269 | +0.01747 | 2.15 |
| score_catboost | 20 | +0.2034 | +0.2242 | +0.00693 | 0.84 |
| score_ens_3m | 20 | +0.2521 | +0.2921 | +0.01436 | 1.84 |
| score_ens_icw | 20 | +0.2399 | +0.2389 | +0.01440 | 1.75 |
| score_ridge | 20 | +0.1953 | +0.3226 | +0.02271 | 2.60 |
| score_catboost | 5 | +0.1090 | +0.0203 | +0.02547 | 4.32 |
| score_ens_3m | 5 | +0.1233 | +0.0575 | +0.02978 | 4.71 |
| score_ens_icw | 5 | +0.0853 | -0.0297 | +0.02352 | 3.81 |
| score_ridge | 5 | +0.1075 | +0.1255 | +0.02645 | 3.88 |

## 3. Five-quintile ladder (excess return, bps per period)

| signal | h | Q1 | Q2 | Q3 | Q4 | Q5 | Q5-Q1 | x cost | monotone |
|---|---|---|---|---|---|---|---|---|---|
| score_catboost | 10 | 40.1 | 39.3 | 38.8 | 57.8 | 63.0 | 22.9 | 0.36 | False |
| score_ens_3m | 10 | 31.9 | 40.1 | 46.7 | 50.3 | 69.3 | 37.4 | 0.59 | True |
| score_ens_icw | 10 | 34.0 | 40.8 | 48.8 | 45.7 | 69.1 | 35.1 | 0.56 | False |
| score_ridge | 10 | 24.5 | 39.3 | 45.2 | 54.3 | 74.8 | 50.3 | 0.80 | True |
| score_catboost | 20 | 54.0 | 55.5 | 93.1 | 71.3 | 106.7 | 52.7 | 0.84 | False |
| score_ens_3m | 20 | 41.7 | 57.1 | 79.8 | 72.0 | 128.7 | 87.0 | 1.38 | False |
| score_ens_icw | 20 | 43.2 | 63.7 | 80.9 | 73.0 | 118.6 | 75.4 | 1.20 | False |
| score_ridge | 20 | 31.2 | 47.5 | 71.8 | 80.0 | 148.4 | 117.3 | 1.86 | True |
| score_catboost | 5 | 18.7 | 23.6 | 27.9 | 38.1 | 39.6 | 20.9 | 0.33 | True |
| score_ens_3m | 5 | 14.3 | 23.9 | 32.8 | 32.9 | 43.9 | 29.6 | 0.47 | True |
| score_ens_icw | 5 | 20.5 | 21.7 | 33.4 | 30.9 | 41.4 | 20.9 | 0.33 | False |
| score_ridge | 5 | 15.4 | 20.0 | 31.4 | 40.8 | 40.4 | 24.9 | 0.40 | False |

## 4. Backtest (Rs 10 lakh reference, 1x costs)

| config | net CAGR | Sharpe | IR vs EW200 | cost bps/yr | turnover % | maxDD |
|---|---|---|---|---|---|---|
| h10::score_catboost | 19.58% | 1.08 | -1.22 | 1053 | 5066% | -20.8% |
| h10::score_ens_3m | 24.84% | 1.15 | -0.38 | 1054 | 5071% | -24.2% |
| h10::score_ens_icw | 22.69% | 1.15 | -0.66 | 1053 | 5069% | -22.8% |
| h10::score_ridge | 25.16% | 1.07 | -0.25 | 1054 | 5072% | -29.3% |
| h20::score_catboost | 28.20% | 1.36 | -0.12 | 530 | 2551% | -27.3% |
| h20::score_ens_3m | 32.05% | 1.36 | 0.31 | 531 | 2555% | -28.6% |
| h20::score_ens_icw | 29.29% | 1.32 | 0.04 | 530 | 2552% | -29.1% |
| h20::score_ridge | 37.48% | 1.41 | 0.67 | 532 | 2560% | -28.3% |
| h5::score_catboost | 8.48% | 0.53 | -2.53 | 2100 | 10105% | -26.9% |
| h5::score_ens_3m | 10.37% | 0.58 | -1.83 | 2101 | 10107% | -30.2% |
| h5::score_ens_icw | 6.62% | 0.43 | -2.45 | 2100 | 10103% | -34.0% |
| h5::score_ridge | 8.49% | 0.47 | -1.79 | 2101 | 10106% | -32.7% |

## 5. Gates

- **PASS** G1: Daily Mean Rank IC >= 0.025 (Newey-West t > 2.5) AND annualised non-overlapping ICIR >= 0.45
- **FAIL** G2: Monotonic Q5>Q4>Q3>Q2>Q1 AND Q5-Q1 spread > 2x the round-trip cost (2 x 63 bps = 126 bps per holding period)
- **FAIL** G3: Active directional precision >= 54% (top/bottom 10%), active MCC >= 0.08, positive IC in >= 75% of OOF years
- **FAIL** G4: Net Sharpe >= 1.0 (or long-only IR vs equal-weight universe >= 0.50) surviving 1.5x costs
- **PASS** G5: PBO < 0.30 and DSR p < 0.05
- **FAIL** G1: Daily Mean Rank IC >= 0.025 (Newey-West t > 2.5) AND annualised non-overlapping ICIR >= 0.45
- **FAIL** G2: Monotonic Q5>Q4>Q3>Q2>Q1 AND Q5-Q1 spread > 2x the round-trip cost (2 x 63 bps = 126 bps per holding period)
- **FAIL** G3: Active directional precision >= 54% (top/bottom 10%), active MCC >= 0.08, positive IC in >= 75% of OOF years
- **FAIL** G4: Net Sharpe >= 1.0 (or long-only IR vs equal-weight universe >= 0.50) surviving 1.5x costs
- **PASS** G5: PBO < 0.30 and DSR p < 0.05
- **FAIL** G1: Daily Mean Rank IC >= 0.025 (Newey-West t > 2.5) AND annualised non-overlapping ICIR >= 0.45
- **PASS** G2: Monotonic Q5>Q4>Q3>Q2>Q1 AND Q5-Q1 spread > 2x the round-trip cost (2 x 63 bps = 126 bps per holding period)
- **FAIL** G3: Active directional precision >= 54% (top/bottom 10%), active MCC >= 0.08, positive IC in >= 75% of OOF years
- **PASS** G4: Net Sharpe >= 1.0 (or long-only IR vs equal-weight universe >= 0.50) surviving 1.5x costs
- **PASS** G5: PBO < 0.30 and DSR p < 0.05
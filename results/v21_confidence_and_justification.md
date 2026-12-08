# Research Wave v2.1 - Confidence Engine, Justification, Learning Curves

Plane: `2020-01-02 .. 2025-11-30` (strictly pre-holdout).
Touch log: 23 lines, 1 M6.7 entry.

## 1. Learning curves

### History window (same 16 folds, same evaluation span)

| lookback | train sessions (min→max) | OOF sessions | Rank IC | Policy-B precision | active MCC |
|---|---|---|---|---|---|
| 1.5yr | 324→378 | 963 | +0.04959 | 0.5556 | 0.1100 |
| 2.5yr | 324→630 | 963 | +0.04664 | 0.5521 | 0.1032 |
| 4yr | 324→1008 | 963 | +0.03701 | 0.5430 | 0.0853 |
| expanding_all | 324→1269 | 963 | +0.03573 | 0.5416 | 0.0824 |

### Universe breadth

| universe | eligible | Rank IC (full) | Rank IC (top-50) | Policy-B precision |
|---|---|---|---|---|
| top_50 | 44092 | -0.00825 | -0.00825 | 0.4865 |
| top_100 | 88862 | +0.01020 | +0.00842 | 0.5044 |
| full_200 | 166674 | +0.03573 | +0.02304 | 0.5416 |

## 2. Flow justification tags

| tag | rows | 5d excess (bps) | 20d excess (bps) | 5d hit | 20d hit |
|---|---|---|---|---|---|
| JUSTIFIED_DOWN | 20797 | +22.0 | +37.9 | 0.4971 | 0.4762 |
| JUSTIFIED_UP | 26641 | +36.5 | +96.3 | 0.4995 | 0.5023 |
| NEUTRAL | 123592 | +38.2 | +94.9 | 0.4996 | 0.4995 |
| UNJUSTIFIED_DIP | 20084 | +45.2 | +88.6 | 0.5205 | 0.5084 |
| UNJUSTIFIED_SPIKE | 46155 | +30.9 | +104.1 | 0.4861 | 0.4993 |

## 3. Quantile spread calibration

| horizon | % actuals inside [q10, q90] | q10 | q50 | q90 |
|---|---|---|---|---|
| h20 | 0.7853 | -1.0917 | -0.0166 | +1.2554 |
| h5 | 0.7939 | -1.0261 | +0.0074 | +1.2440 |

## 4. Selective-prediction risk-coverage curve

### h=h20

| coverage | rows | precision | active MCC | mean excess (bps) | ECE |
|---|---|---|---|---|---|
| 2% | 3333 | 0.5283 | 0.0553 | -24.2 | 0.0870 |
| 5% | 8334 | 0.5316 | 0.0649 | +23.8 | 0.0620 |
| 10% | 16667 | 0.5480 | 0.0985 | +19.0 | 0.0323 |
| 20% | 33335 | 0.5251 | 0.0487 | +98.5 | 0.0260 |
| 40% | 66670 | 0.5420 | 0.0828 | +110.3 | 0.0075 |
| 100% | 166674 | 0.5409 | 0.0816 | +102.9 | 0.0141 |

### h=h5

| coverage | rows | precision | active MCC | mean excess (bps) | ECE |
|---|---|---|---|---|---|
| 2% | 3334 | 0.5013 | 0.0030 | +86.4 | 0.0942 |
| 5% | 8335 | 0.4842 | -0.0307 | +64.6 | 0.0768 |
| 10% | 16670 | 0.4975 | -0.0050 | +56.9 | 0.0538 |
| 20% | 33341 | 0.5226 | 0.0449 | +57.7 | 0.0188 |
| 40% | 66682 | 0.5255 | 0.0518 | +33.7 | 0.0099 |
| 100% | 166704 | 0.5290 | 0.0585 | +26.3 | 0.0035 |

## 5. sigma_60-capped vs uncapped champion

| variant | Rank IC | NW t | sigma_60 tilt | worst-year IC | worst-quarter IC | net Sharpe | net CAGR | MaxDD |
|---|---|---|---|---|---|---|---|---|
| champion | +0.03597 | 3.5476 | 0.2601 | 0.0246 | -0.0847 | n/a | n/a | n/a |
| orthogonalised | +0.03662 | 4.0865 | -0.0025 | 0.0281 | -0.0335 | n/a | n/a | n/a |

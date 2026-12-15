# Variant B Post-Holdout Diagnostic (M8)

**Status: `POST_HOLDOUT_DIAGNOSTIC_NON_VIRGIN`** - transparent diagnostic, not a virgin confirmation. The 2025-12-01..2026-11-03 era was spent once by Variant A's sealed M6.7 run; this changes no frozen definition.

Champion B config sha256 `02c6e643d863909e...`; Variant A sha256 `71d88d99e4a48d0f...` (unchanged). Touch log: 23 -> 24 lines.

Boundary audit: 0 violations across both horizons. Valid B span: 2025-12-01 .. 2026-11-03.

## Variant A (sealed) vs Variant B (2026 diagnostic)

| metric | A sealed (M6.7) | B diagnostic (M8) |
|---|---|---|
| Rank IC (mean daily) | 0.02985 | 0.01393 |
| Rank IC Newey-West t (maxlags=20 for B) | 0.87805 | 0.49187 |
| Factor-neutralised IC | 0.01891 | 0.02833 |
| PB10 active directional precision | 50.58% | 51.61% |
| PB5 active directional precision | 50.34% | 52.75% |
| Active binary MCC (PB10) | 0.01151 | 0.03184 |
| Netted K15 net CAGR | 0.0586 | -0.0235 |
| Netted K15 Sharpe (net) | 0.36840 | -0.02393 |
| Netted K15 IR vs EW NIFTY 200 | 0.82395 | -0.03634 |
| Netted K15 MaxDD | -0.15059 | -0.14880 |
| Long/short decile Sharpe (net) | 0.74822 | 0.39411 |
| Rank IC Q1 Dec25-Feb26 | 0.05348 | 0.04019 |
| Rank IC Q2 Mar-May26 | 0.08606 | 0.03904 |
| Rank IC Q3 Jun-Aug26 | 0.06837 | 0.05351 |
| Rank IC Q4 Sep-Nov26 | -0.13827 | -0.11762 |

## Quarterly Rank IC blocks (M6.7 bins)

| block | A sealed | B diagnostic | B Q5-Q1 bps |
|---|---|---|---|
| Q1 Dec25-Feb26 | 0.05348 | 0.04019 | 145.3 |
| Q2 Mar-May26 | 0.08606 | 0.03904 | 272.6 |
| Q3 Jun-Aug26 | 0.06837 | 0.05351 | 142.7 |
| Q4 Sep-Nov26 | -0.13827 | -0.11762 | -371.6 |

## Variant B backtest (M7 caps)

| config | net CAGR | Sharpe | MaxDD | IR vs EW200 | excess vs EW200 |
|---|---|---|---|---|---|
| netted_K15_1.0x | -2.35% | -0.02 | -14.88% | -0.04 | -0.68% |
| netted_K15_1.5x | -4.20% | -0.12 | -15.27% | -0.29 | -2.53% |
| netted_K15_2.0x | -6.02% | -0.22 | -15.66% | -0.54 | -4.35% |
| netted_K15_delay1 | -6.52% | -0.25 | -14.95% | -0.28 | -2.36% |
| netted_K15_1cr_1.5x | -4.21% | -0.12 | -15.27% | -0.29 | -2.54% |
| netted_K20_1.0x | -3.12% | -0.07 | -14.91% | -0.17 | -1.45% |
| long_short_decile_1.0x | 3.96% | 0.39 | -9.73% | 0.25 | 5.63% |

## Notes

- NON-VIRGIN diagnostic: this era was spent by Variant A's sealed M6.7 run; nothing here retunes or re-freezes any definition.
- Variant B book uses M7 alternating-projection caps (10%/25%); Variant A's sealed book used the frozen M6.6 sizer whose sector cap is dead code - disclosed, not hidden.
- Variant A PB5 is derived from the sealed holdout scores artefact (no retraining); every other A figure is read from the frozen verdict.
- Newey-West t-statistics for B use maxlags=20 (h), matching the sealed evaluator convention.

# Run 015 — The supplied "Lorentzian+" Pine strategy, original vs fixed   [pre-registered 2026-12-08]

Python replica of the Pine logic (long only). Variants:
- ORIGINAL: as supplied (target = same bar's candle colour; ADX(20) filter; no stop).
- FIXED: target = price change over the 4 bars after the features; ADX filter uses the "ADX length" 14; 8% stop (research/tv_export/lorentzian_plus_fixed.pine).
- NULL: FIXED machine, but its prediction series is rotated by a random offset >= 250 bars (same distribution and persistence, no link to the present).
Defaults otherwise (k=8, window 2000, norm 200, decay 4, dead-zone 0.15, exit 0.05, vol + EMA200 + ADX>20 filters). Nothing tuned.

## Setup
Today's S&P 500 minus excluded sectors; price >= $5 and 20-day average $ volume >= $5M/day; one position per stock; entry/exit at next open; stop filled intrabar
(at the open if gapped through); positions still open at the end are valued at the last close. Cost 0.10% per side. Daily (primary) and 4h (information).
Periods: A = 2024-01-01..2025-06-30 (4h from 2024-07-01), B = 2025-07-01..now. Benchmark: SPY over the same moments per trade; 20-slot portfolio (5% each,
3 seeds) vs SPY buy-and-hold.

## Verdict rule (daily)
FIXED "works" only if in BOTH periods: net average minus SPY-same-moments > 0, AND net average beats NULL by >= 0.2 points, AND the portfolio beats SPY buy-and-hold.
Otherwise not supported.

## Caveats
Python replica, not TradingView's engine (EMA/RMA seeding differs slightly); survivorship; short mostly-bull window; 4h bars are not TradingView's feed.

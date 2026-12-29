# Run 019 — Machine Learning Supertrend [Aslan], alone and with FVG   [pre-registered 2026-12-29]

Goal (Gianluca): daily chart, hold a few days, long only.
H-1: the script's Buy signals (default settings, Reversal mode) beat SPY over the same days, the same script with auto-tune OFF, and random entry days.
H-2: an FVG retest while the ML Supertrend is bullish beats SPY, the FVG retest alone, and random entry days.

## Setup
Python copy (research/mlst.py), checked against a DGX screenshot: line 264.51, band 1.45, ATR 24, probe WR 63/37, cell [3,2], signals 49/91 (chart 50/91).
FVG definition and retest exactly as run 016. Today's S&P 500 minus excluded sectors; price >= $5, 20-day average $ volume >= $5M; data from 2000 so
the adaptive part has warmed up. Periods A = 2018-01-01..2021-12-31, B = 2022-01-01..now. Entry next open, 8% stop, exit at close of 5th day.
Information only: 10 days; and hold until the trend line turns bearish (8% stop). One position per stock per arm, 0.10% per side.
RANDOM = per stock as many random liquid days as it had ML Buy signals, times 5 draws.

## Verdict rule (primary exit)
H-1 SUPPORTED only if in BOTH periods: ML Buy net-minus-SPY-same-days > 0 AND avg net beats FIXED and RANDOM by >= 0.2 points.
H-2 SUPPORTED only if in BOTH periods: FVG+ML net-minus-SPY > 0 AND avg net beats FVG and RANDOM by >= 0.2 points.

## Caveats
Survivorship; reused price history; the script has many settings and only the defaults are tested; only long signals.

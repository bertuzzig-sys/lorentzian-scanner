# Run 016 — Fair Value Gap retest paired with Lorentzian   [pre-registered 2026-12-08]

Hypothesis: buying the first retest of a bullish FVG while Lorentzian is in "buy" state makes more than the FVG retest alone, a similar dip
without a gap, and SPY over the same days. Rationale: the gap marks fast one-sided buying; the retest gives an entry; Lorentzian filters direction.
Kill: the pair does not clear the rule below.

## Definitions (daily candles, one version, nothing tuned)
- Strong candle i-1: green, body >= ATR(14) measured at i-2.
- FVG: strong candle and low[i] > high[i-2]. Zone: top = low[i], bottom = high[i-2].
- Retest: first bar j in i+1..i+10 with low <= top. Signal only if close[j] >= bottom (otherwise the zone is void). Entry next open.
- Lorentzian state: AI Edge port, RSI9 first feature (other settings default), all earlier history; "buy" = latest label at or before j is Buy.
- CONTROL (dip, no gap): strong candle with low[i] <= high[i-2]. Zone is synthetic: top = close[i] - D*ATR, bottom = top - G*ATR, where D and G are
  the median pullback distance and median gap size of all FVGs (measured from the setups only, no returns used). Same retest rule.
Arms: FVG, FVG+LOR, CONTROL. Exit (primary): 8% stop or 10 trading days. Information only: stop at the zone bottom or 10 days.
One position per stock per arm. Cost 0.10% per side.

## Setup
Today's S&P 500 minus excluded sectors; price >= $5, 20-day average $ volume >= $5M. Data from 2015.
Periods: A = 2018-01-01..2021-12-31, B = 2022-01-01..now. Report win %, PF, avg net, minus SPY same days, trades; 20-slot portfolio (15 orderings,
median) vs SPY buy-and-hold; breakdown by dollar-volume third (stand-in for market-cap segment: all are large caps).

## Verdict rule
SUPPORTED only if in BOTH periods FVG+LOR: avg net minus SPY-same-days > 0, AND avg net beats FVG and CONTROL each by >= 0.2 points.
Otherwise not supported.

## Caveats
Survivorship (today's members) flatters every arm, especially against SPY. Price history already reused by earlier runs: a pass would need
confirmation on new live signals. FVG definitions vary between traders; this tests one.

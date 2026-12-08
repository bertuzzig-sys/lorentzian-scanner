"""
Live scorecard: every closed trade, net of fees, against SPY over the same days.

Review rule (agreed 2026-11-30): at 200 closed trades keep the scanner only if the
average net trade beats SPY on the same days by >= 0.3 points AND profit factor >= 1.2.

Entry = the real opening price on the scan date, taken from price history, NOT the
Sheet's entry_price (wrong for many rows from 2026-11-02, see _entry_open in scanner_b.py).
Exit = the Sheet's exit_price (previous close at the exit scan: slightly optimistic).
Counts S&P 500 era signals only. Reporting only: it never changes signals.
"""
import logging

import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

START           = "2026-09-17"   # universe switched to S&P 500
COST_PER_SIDE   = 0.001
REVIEW_TRADES   = 200
MIN_EDGE_PTS    = 0.3
MIN_PF          = 1.2


def closed_trades(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["scan_date"] = pd.to_datetime(df["scan_date"], errors="coerce")
    df["exit_date"] = pd.to_datetime(df["exit_date"], errors="coerce")
    df["exit_price"] = pd.to_numeric(df["exit_price"], errors="coerce")
    df = df[(df["status"].astype(str).str.upper() == "CLOSED") & (df["scan_date"] >= START)]
    df = df.dropna(subset=["exit_date", "exit_price"])
    return df.drop_duplicates(["scan_date", "ticker"], keep="last")


def _history(ticker: str) -> pd.DataFrame:
    bars = yf.Ticker(ticker).history(start=START, interval="1d", auto_adjust=False)
    if bars.index.tz is not None:
        bars.index = bars.index.tz_localize(None)
    return bars


def score(trades: pd.DataFrame, history=_history) -> pd.DataFrame:
    """One row per trade: entry, exit, net %, SPY % over the same days."""
    spy, cache, out = history("SPY"), {}, []
    for t in trades.itertuples():
        try:
            bars = cache.setdefault(t.ticker, history(str(t.ticker)))
            entry_bars = bars[bars.index >= t.scan_date]
            spy_in = spy[spy.index >= t.scan_date]
            spy_out = spy[spy.index < t.exit_date]
            if entry_bars.empty or spy_in.empty or spy_out.empty or spy_out.index[-1] < spy_in.index[0]:
                continue
            entry = float(entry_bars["Open"].iloc[0])
            net = (t.exit_price * (1 - COST_PER_SIDE) / (entry * (1 + COST_PER_SIDE)) - 1) * 100
            bench = (float(spy_out["Close"].iloc[-1]) / float(spy_in["Open"].iloc[0]) - 1) * 100
            out.append({"scan_date": t.scan_date, "ticker": t.ticker, "entry": entry,
                        "exit": t.exit_price, "net": net, "spy": bench})
        except Exception as exc:
            log.warning("Scorecard: %s skipped (%s)", t.ticker, exc)
    return pd.DataFrame(out)


def summarise(s: pd.DataFrame) -> dict:
    wins, losses = s.net[s.net > 0].sum(), -s.net[s.net < 0].sum()
    return {"n": len(s), "win": (s.net > 0).mean() * 100, "net": s.net.mean(), "spy": s.spy.mean(),
            "edge": (s.net - s.spy).mean(), "pf": wins / losses if losses else float("inf")}


def build_message(rows: list, history=_history) -> str:
    trades = closed_trades(rows)
    scored = score(trades, history) if not trades.empty else trades
    if scored.empty:
        return "📒 <b>Scorecard</b>\nNo closed trades to score."
    m = summarise(scored)
    passing = m["edge"] >= MIN_EDGE_PTS and m["pf"] >= MIN_PF
    skipped = len(trades) - len(scored)
    return (f"📒 <b>Scorecard since {START}</b> (after {COST_PER_SIDE*200:.1f}% costs)\n"
            f"Closed trades: {m['n']} of {REVIEW_TRADES} before review"
            + (f" ({skipped} could not be priced)" if skipped else "") + "\n"
            f"Win rate: {m['win']:.0f}% · Profit factor: {m['pf']:.2f}\n"
            f"Avg trade: {m['net']:+.2f}% · SPY same days: {m['spy']:+.2f}% · Difference: {m['edge']:+.2f}\n"
            f"Against the review rule: {'on track' if passing else 'NOT passing'}"
            + ("" if m["n"] >= REVIEW_TRADES else " (too early to decide)"))

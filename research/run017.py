"""
Run 017 — Minervini gate on the live setup. Pre-registered: research/runs/2026-12-28_minervini-sp500.md
Usage: python research/run017.py --workers 4 --out DIR [--limit N]
"""
import argparse, concurrent.futures, logging, os, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
if not hasattr(np, "NaN"):
    np.NaN = np.nan          # advanced_ta predates NumPy 2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import minervini
import run001 as R
import run004 as P4
import run007 as S7
import run013 as L
from backtest import get_universe, simulate_exit, _LC_FEATURES, _lc_filters, MIN_PRICE, MIN_DOLLAR_VOLUME, VOLUME_MIN_RATIO, MIN_ENTRY_MOMENTUM
from tickers import filter_excluded

log = logging.getLogger("run017")
START, SPLIT, COST = pd.Timestamp("2019-01-01"), pd.Timestamp("2023-01-01"), 0.001


def run_ticker(ticker, df, rs):
    warnings.filterwarnings("ignore")
    c, v = df["close"], df["volume"]
    avg20 = v.rolling(20).mean().shift(1)
    ema50 = c.ewm(span=50, adjust=False).mean()
    d = c.diff()
    g = d.clip(lower=0).ewm(com=13, adjust=False).mean()
    ls = (-d.clip(upper=0)).ewm(com=13, adjust=False).mean()
    rsi = 100 - 100 / (1 + g / ls.replace(0, np.nan))
    ok = ((df.index >= START) & (c >= MIN_PRICE) & (c * v >= MIN_DOLLAR_VOLUME) & (avg20.isna() | (avg20 <= 0) | (v >= VOLUME_MIN_RATIO * avg20))
          & (c.pct_change() >= MIN_ENTRY_MOMENTUM) & (ema50.isna() | (c >= ema50)) & (rsi.isna() | ((rsi >= 40) & (rsi <= 70))))
    trend = minervini.template_series(df)
    rs = rs.reindex(df.index) if rs is not None else pd.Series(np.nan, index=df.index)
    out = []
    for t in [int(i) for i in np.flatnonzero(ok.to_numpy()) if R.LC_MIN_BARS <= i < len(df) - 1]:
        try:
            row = S7.LC(df.iloc[max(0, t - S7.WINDOW + 1):t + 1].copy(), features=_LC_FEATURES, filterSettings=_lc_filters()).df.iloc[-1]
        except Exception:
            continue
        if pd.isna(row.get("startLongTrade")) or int(row["prediction"]) < R.MIN_VOTE_NO_IWM:
            continue
        tr = simulate_exit(df, t, R.RULES, None, ticker, 0, "NA")
        if not tr:
            continue
        e = df.index.get_loc(tr.entry_date); x = df.index.get_loc(tr.exit_date)
        tpl = bool(t >= minervini.MIN_BARS and trend.iloc[t])
        out.append({"ticker": ticker, "signal_date": df.index[t], "entry_date": tr.entry_date, "exit_date": tr.exit_date, "entry": tr.entry,
                    "exit": tr.exit, "tpl": tpl, "mv": bool(tpl and rs.iloc[t] >= 70),
                    "path_dates": list(df.index[e:x]), "path_close": [float(z) for z in c.iloc[e:x]]})
    return out


def report(df, spy):
    d = S7.with_cost(df, COST)
    arms = (("OFF (live)", d.entry > 0), ("ON (Minervini)", d.mv), ("info: no RS rank", d.tpl))
    rows = []
    for per, a, b in (("A 2019-2022", START, SPLIT), ("B 2023-now", SPLIT, spy.index[-1] + pd.Timedelta(days=1))):
        days = spy.index[(spy.index >= a) & (spy.index < b)]
        hold = (spy.close.loc[days[-1]] / spy.close.loc[days[0]] - 1) * 100
        for name, m in arms:
            t = d[m & (d.signal_date >= a) & (d.signal_date < b)]
            res = [P4.stats(P4.simulate(t[t.entry_date < b], days, s)[0]) for s in range(15)]
            r = {k: v for k, v in R.row("", t.pnl_pct).items() if k}
            rows.append({"period": per, "arm": name, **r, "portfolio%": round(float(np.median([x["total %"] for x in res])), 1),
                         "maxDD%": round(float(np.median([x["max DD %"] for x in res])), 1), "SPY%": round(float(hold), 1)})
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    names = filter_excluded(get_universe("sp500"))
    if a.limit:
        names = names[::max(1, len(names) // a.limit)][:a.limit]
    spy = L.spy_bars(); today = pd.Timestamp.today().normalize()
    L.START = START
    bars = {k: v[(v.index >= "2017-06-01") & (v.index < today)] for k, v in L.fetch_long(names).items()}
    panel = minervini.rs_rank_panel(bars)
    log.info("run017 | %d tickers", len(bars))
    rows, t0 = [], time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(run_ticker, s, d, panel[s] if s in panel else None): s for s, d in bars.items()}
        for n, f in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                rows += f.result()
            except Exception as exc:
                log.warning("%s failed: %s", futs[f], exc)
            if n % 25 == 0:
                log.info("%d/%d | %d signals | %.0fs", n, len(futs), len(rows), time.time() - t0)
    df = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True); df.to_pickle(os.path.join(a.out, "run017_trades.pkl"))
    report(df, spy)


if __name__ == "__main__":
    main()

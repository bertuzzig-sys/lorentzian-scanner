"""
Run 014 — daily vs 4h. Pre-registered: research/runs/2026-12-08_daily-vs-4h.md
Needs the AI Edge port: AIEDGE_PORT=/path/to/ports/python.  Usage: python research/run014.py --workers 4 --out DIR [--limit N]
"""
import argparse, concurrent.futures, logging, os, sys, time
import numpy as np, pandas as pd, yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.environ["AIEDGE_PORT"])
from tickers import get_universe, filter_excluded

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("run014")
for n in ("yfinance", "tickers"):
    logging.getLogger(n).setLevel(logging.CRITICAL)
START, SPLIT, COST, STOP = pd.Timestamp("2024-07-01"), pd.Timestamp("2026-01-01"), 0.001, 0.08
MAXBARS = {"daily": 10, "4h": 20}


def download(tickers, **kw):
    out = {}
    for i in range(0, len(tickers), 25):
        chunk = tickers[i:i + 25]
        raw = yf.download(chunk, group_by="ticker", auto_adjust=False, progress=False, threads=False, **kw)
        for s in chunk:
            try:
                d = (raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw).dropna(subset=["Close"]).copy()
                d.columns = [str(c).lower() for c in d.columns]
                if len(d):
                    out[s] = d
            except KeyError:
                pass
        if i % 100 == 0:
            log.info("downloaded %d/%d (%s)", i + len(chunk), len(tickers), kw.get("interval"))
    return out


def to_4h(h):
    h = h.copy(); h.index = h.index.tz_convert("America/New_York")
    key = np.where(h.index.hour * 60 + h.index.minute < 13 * 60 + 30, 0, 1)
    o = h.groupby([h.index.normalize(), key]).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
    o.index = pd.DatetimeIndex([d.tz_localize(None) + pd.Timedelta(hours=9.5 if k == 0 else 13.5) for d, k in o.index])
    return o


def signals(df):
    from lorentzian_classification import LorentzianClassification as AI, Settings
    recs = [{"time": int(ts.value // 10**9), "open": r.open, "high": r.high, "low": r.low, "close": r.close} for ts, r in zip(df.index, df.itertuples())]
    out = AI(recs, Settings(f1=("RSI", 9, 1))).to_dataframe()
    flag = lambda c: out[c].astype(str).str.strip().isin(["1", "1.0", "True", "true"]).to_numpy()
    return flag("Buy"), flag("Sell")


def trade(df, t, maxbars, sell):
    """Enter at open of t+1. sell=None -> time exit, else exit after a sell label. Returns (entry_i, exit_i, price, where) or None."""
    o, h, lo, c = df.open.to_numpy(), df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    n, e = len(df), t + 1
    if e >= n:
        return None
    stop = o[e] * (1 - STOP)
    for d in range(e, n):
        if d > e and o[d] <= stop:
            return e, d, o[d], "open"
        if lo[d] <= stop:
            return e, d, stop, "close"
        if sell is None:
            if d - e + 1 >= maxbars:
                return e, d, c[d], "close"
        elif sell[d] and d + 1 < n:
            return e, d + 1, o[d + 1], "open"
    return None          # still open at the end of the data: not counted


def run_frame(ticker, tf, df, spy):
    perday = 1 if tf == "daily" else 2
    dollar = (df.close * df.volume).rolling(20 * perday).mean() * perday
    buy, sell = signals(df)
    rows = []
    for t in np.flatnonzero(buy):
        if df.index[t] < START or not (df.close.iloc[t] >= 5 and dollar.iloc[t] >= 5e6):
            continue
        for exit_name, s in (("time", None), ("sell", sell)):
            r = trade(df, int(t), MAXBARS[tf], s)
            if r is None:
                continue
            e, x, price, where = r
            ei, xi = df.index[e], df.index[x]
            if ei not in spy.index or xi not in spy.index:
                continue
            bench = (spy.at[xi, where if where == "open" else "close"] / spy.at[ei, "open"] - 1) * 100
            entry, ex = df.open.iloc[e] * (1 + COST), price * (1 - COST)
            rows.append({"ticker": ticker, "tf": tf, "exit_rule": exit_name, "signal": df.index[t], "entry_date": ei, "exit_date": xi,
                         "entry": entry, "exit": ex, "net": (ex / entry - 1) * 100, "spy": bench,
                         "path_dates": list(df.index[e:x]), "path_close": [float(z) for z in df.close.iloc[e:x]]})
    return rows


def run_ticker(ticker, daily, four, spy_d, spy_4):
    rows = []
    for tf, df, spy in (("daily", daily, spy_d), ("4h", four, spy_4)):
        if df is not None and len(df) > 300:
            rows += run_frame(ticker, tf, df, spy)
    return rows


def portfolio(trades, bars, seed):
    rng = np.random.default_rng(seed); cash, pos, eq = 1.0, {}, []
    groups = {k: g for k, g in trades.groupby("entry_date")}
    for now in bars:
        for k in [k for k, p in pos.items() if p["xd"] <= now]:
            p = pos.pop(k); cash += p["sh"] * p["x"]
        if now in groups:
            g = groups[now]
            for r in g.iloc[rng.permutation(len(g))].itertuples():
                if len(pos) >= 20 or r.ticker in pos:
                    continue
                value = cash + sum(p["sh"] * p["last"] for p in pos.values()); amt = min(0.05 * value, cash)
                if amt <= 0:
                    continue
                pos[r.ticker] = {"sh": amt / r.entry, "x": r.exit, "xd": r.exit_date, "last": r.entry, "path": dict(zip(r.path_dates, r.path_close))}
                cash -= amt
        for p in pos.values():
            p["last"] = p["path"].get(now, p["last"])
        eq.append(cash + sum(p["sh"] * p["last"] for p in pos.values()))
    s = pd.Series(eq, index=bars)
    return (s.iloc[-1] - 1) * 100, ((s / s.cummax()) - 1).min() * 100


def report(df, spy_bars):
    end = max(spy_bars["daily"].index)
    for exit_name, label in (("time", "PRIMARY exit: 8% stop / 10 trading days"), ("sell", "SECOND exit: 8% stop / next sell label")):
        rows = []
        for per, a, b in (("A 2024-07..2025-12", START, SPLIT), ("B 2026-01..now", SPLIT, end + pd.Timedelta(days=1))):
            weeks = (min(b, end) - a).days / 7
            for tf in ("daily", "4h"):
                t = df[(df.tf == tf) & (df.exit_rule == exit_name) & (df.signal >= a) & (df.signal < b)]
                wins, loss = t.net[t.net > 0].sum(), -t.net[t.net < 0].sum()
                bars = spy_bars[tf].index[(spy_bars[tf].index >= a) & (spy_bars[tf].index < b)]
                res = [portfolio(t[t.entry_date < b], bars, s) for s in range(3)]
                sp = spy_bars[tf].loc[bars]
                rows.append({"period": per, "tf": tf, "trades": len(t), "per week": round(len(t) / weeks), "win%": round((t.net > 0).mean() * 100, 1),
                             "PF": round(wins / loss, 2) if loss else None, "net avg%": round(t.net.mean(), 2), "SPY same%": round(t.spy.mean(), 2),
                             "net-SPY": round((t.net - t.spy).mean(), 2), "portfolio%": round(float(np.median([r[0] for r in res])), 1),
                             "maxDD%": round(float(np.median([r[1] for r in res])), 1), "SPY hold%": round((sp.close.iloc[-1] / sp.open.iloc[0] - 1) * 100, 1)})
        print(f"\n===== {label} ====="); print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    names, src = get_universe(); names = filter_excluded(names)
    if a.limit:
        names = names[::max(1, len(names) // a.limit)][:a.limit]
    log.info("universe %s -> %d tickers", src, len(names))
    today = pd.Timestamp.today().normalize()
    daily = download(names + ["SPY"], period="7y", interval="1d")
    hourly = download(names + ["SPY"], period="730d", interval="60m")
    for k, d in daily.items():
        d.index = d.index.tz_localize(None) if d.index.tz is not None else d.index
        daily[k] = d[d.index < today]
    four = {k: to_4h(v) for k, v in hourly.items()}
    four = {k: v[v.index < today] for k, v in four.items()}
    spy_bars = {"daily": daily["SPY"], "4h": four["SPY"]}
    log.info("4h data from %s to %s", four["SPY"].index[0], four["SPY"].index[-1])
    rows, t0 = [], time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(run_ticker, s, daily.get(s), four.get(s), spy_bars["daily"], spy_bars["4h"]): s for s in names}
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                rows += f.result()
            except Exception as exc:
                log.info("%s failed: %s", futs[f], exc)
            if i % 50 == 0:
                log.info("%d/%d | %d rows | %.0fs", i, len(futs), len(rows), time.time() - t0)
    df = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True); df.to_pickle(os.path.join(a.out, "run014_trades.pkl"))
    report(df, spy_bars)


if __name__ == "__main__":
    main()

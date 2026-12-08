"""
Run 016 — FVG retest + Lorentzian. Pre-registered: research/runs/2026-12-08_fvg-lorentzian.md
Usage: AIEDGE_PORT=... python research/run016.py --workers 4 --out DIR [--limit N]
"""
import argparse, concurrent.futures, logging, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run014 as R
from run015 import rma, true_range
from tickers import get_universe, filter_excluded

log = logging.getLogger("run016")
WAIT, HOLD, COST = 10, 10, 0.001
A0, SPLIT = pd.Timestamp("2018-01-01"), pd.Timestamp("2022-01-01")


def setups(d):
    """Strong candles. Returns (i, atr, is_gap) per setup; i is the third candle."""
    atr = rma(true_range(d), 14).to_numpy()
    o, h, lo, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    return [(i, atr[i - 2], lo[i] > h[i - 2]) for i in range(16, len(d)) if c[i - 1] > o[i - 1] and c[i - 1] - o[i - 1] >= atr[i - 2]]


def retest(d, i, top, bottom):
    lo, c = d.low.to_numpy(), d.close.to_numpy()
    for j in range(i + 1, min(i + WAIT + 1, len(d))):
        if lo[j] <= top:
            return j if c[j] >= bottom else None
    return None


def lorentzian_state(d):
    from lorentzian_classification import LorentzianClassification as AI, Settings
    recs = [{"time": int(ts.value // 10**9), "open": r.open, "high": r.high, "low": r.low, "close": r.close} for ts, r in zip(d.index, d.itertuples())]
    out = AI(recs, Settings(f1=("RSI", 9, 1), max_bars_back=100000)).to_dataframe()
    flag = lambda k: out[k].astype(str).str.strip().isin(["1", "1.0", "True", "true"]).to_numpy()
    buy, sell = flag("Buy"), flag("Sell")
    return pd.Series(np.where(buy, 1.0, np.where(sell, 0.0, np.nan))).ffill().eq(1.0).to_numpy()


def signals(d, D, G, state):
    """{arm: {signal bar: zone bottom}}"""
    h, lo, c = d.high.to_numpy(), d.low.to_numpy(), d.close.to_numpy()
    out = {"FVG": {}, "FVG+LOR": {}, "CONTROL": {}}
    for i, atr, gap in setups(d):
        top, bottom = (lo[i], h[i - 2]) if gap else (c[i] - D * atr, c[i] - (D + G) * atr)
        j = retest(d, i, top, bottom)
        if j is None:
            continue
        out["FVG" if gap else "CONTROL"].setdefault(j, bottom)
        if gap and state[j]:
            out["FVG+LOR"].setdefault(j, bottom)
    return out


def trade(d, j, stop_level):
    """Enter next open; exit at stop or after HOLD bars. stop_level=None -> 8% under entry."""
    o, lo, c = d.open.to_numpy(), d.low.to_numpy(), d.close.to_numpy()
    e = j + 1
    if e >= len(d):
        return None
    stop = o[e] * 0.92 if stop_level is None else stop_level
    for x in range(e, len(d)):
        if o[x] <= stop:
            return e, x, o[x], "open"
        if lo[x] <= stop:
            return e, x, stop, "close"
        if x - e + 1 >= HOLD:
            return e, x, c[x], "close"
    return None


def run_ticker(ticker, d, spy, D, G):
    dollar = (d.close * d.volume).rolling(20).mean()
    liquid = ((d.close >= 5) & (dollar >= 5e6)).to_numpy()
    rows = []
    for arm, sig in signals(d, D, G, lorentzian_state(d)).items():
        for rule in ("time", "zone"):
            free = 0
            for j in sorted(sig):
                if j < free or d.index[j] < A0 or not liquid[j]:
                    continue
                r = trade(d, j, None if rule == "time" else sig[j])
                if r is None:
                    continue
                e, x, price, where = r
                free = x
                ei, xi = d.index[e], d.index[x]
                if ei not in spy.index or xi not in spy.index:
                    continue
                entry, ex = d.open.iloc[e] * (1 + COST), price * (1 - COST)
                rows.append({"ticker": ticker, "arm": arm, "rule": rule, "signal": d.index[j], "entry_date": ei, "exit_date": xi, "entry": entry,
                             "exit": ex, "net": (ex / entry - 1) * 100, "spy": (spy.at[xi, where] / spy.at[ei, "open"] - 1) * 100,
                             "dollar": float(dollar.iloc[j]), "path_dates": list(d.index[e:x]), "path_close": [float(z) for z in d.close.iloc[e:x]]})
    return rows


def stats(t):
    wins, loss = t.net[t.net > 0].sum(), -t.net[t.net < 0].sum()
    return {"trades": len(t), "win%": round((t.net > 0).mean() * 100, 1), "PF": round(wins / loss, 2) if loss else None,
            "net avg%": round(t.net.mean(), 2), "SPY same%": round(t.spy.mean(), 2), "net-SPY": round((t.net - t.spy).mean(), 2)}


def report(df, spy):
    end = spy.index[-1] + pd.Timedelta(days=1)
    df["third"] = pd.qcut(df.dollar, 3, labels=["low $vol", "mid $vol", "high $vol"])
    periods = (("A 2018-2021", A0, SPLIT), ("B 2022-now", SPLIT, end))
    for rule, label in (("time", "PRIMARY: 8% stop / 10 days"), ("zone", "INFO: stop at zone bottom / 10 days")):
        rows, seg = [], []
        for per, a, b in periods:
            bars = spy.index[(spy.index >= a) & (spy.index < b)]
            hold = (spy.close.loc[bars[-1]] / spy.open.loc[bars[0]] - 1) * 100
            for arm in ("FVG", "FVG+LOR", "CONTROL"):
                t = df[(df.arm == arm) & (df.rule == rule) & (df.signal >= a) & (df.signal < b)]
                res = [R.portfolio(t[t.entry_date < b], bars, s) for s in range(15)]
                rows.append({"period": per, "arm": arm, **stats(t), "portfolio%": round(float(np.median([r[0] for r in res])), 1),
                             "maxDD%": round(float(np.median([r[1] for r in res])), 1), "SPY hold%": round(hold, 1)})
                seg += [{"period": per, "arm": arm, "segment": str(k), **stats(g)} for k, g in t.groupby("third", observed=True)]
        print(f"\n===== {label} ====="); print(pd.DataFrame(rows).to_string(index=False))
        if rule == "time":
            print("\n--- by dollar-volume third ---"); print(pd.DataFrame(seg).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    names, _ = get_universe(); names = filter_excluded(names)
    if a.limit:
        names = names[::max(1, len(names) // a.limit)][:a.limit]
    today = pd.Timestamp.today().normalize()
    daily = R.download(names + ["SPY"], start="2015-01-01", interval="1d")
    for k, d in daily.items():
        d.index = d.index.tz_localize(None) if d.index.tz is not None else d.index
        daily[k] = d[d.index < today]
    spy = daily["SPY"]
    names = [s for s in names if s in daily and len(daily[s]) > 300]
    depth, size = [], []
    for s in names:
        d = daily[s]
        for i, atr, gap in setups(d):
            if gap:
                depth.append((d.close.iloc[i] - d.low.iloc[i]) / atr); size.append((d.low.iloc[i] - d.high.iloc[i - 2]) / atr)
    D, G = float(np.median(depth)), float(np.median(size))
    log.info("%d stocks | %d FVG setups | D=%.2f G=%.2f", len(names), len(depth), D, G)
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(run_ticker, s, daily[s], spy, D, G): s for s in names}
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                rows += f.result()
            except Exception as exc:
                log.info("%s failed: %s", futs[f], exc)
            if i % 50 == 0:
                log.info("%d/%d | %d trades", i, len(futs), len(rows))
    df = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True); df.to_pickle(os.path.join(a.out, "run016_trades.pkl"))
    report(df, spy)


if __name__ == "__main__":
    main()

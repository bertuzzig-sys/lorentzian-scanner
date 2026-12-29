"""Run 019 — ML Supertrend alone and with FVG. Pre-registered: research/runs/2026-12-29_ml-supertrend.md
Usage: python research/run019.py --workers 4 --out DIR [--limit N]"""
import argparse, concurrent.futures, logging, os, sys, zlib, warnings
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("AIEDGE_PORT", ".")
import run014 as R
import run016 as F
import mlst
from tickers import get_universe, filter_excluded

log = logging.getLogger("run019")
COST = 0.001
A0, SPLIT = pd.Timestamp("2018-01-01"), pd.Timestamp("2022-01-01")
ARMS = ("ML Buy", "FIXED Buy", "RANDOM", "FVG", "FVG+ML")


def trade(d, j, hold, up):
    """Enter next open, 8% stop. Exit after `hold` days, or (hold=None) at the open after the trend turns bearish."""
    o, lo, c = d.open.to_numpy(), d.low.to_numpy(), d.close.to_numpy()
    e = j + 1
    if e >= len(d):
        return None
    stop = o[e] * 0.92
    for x in range(e, len(d)):
        if o[x] <= stop:
            return e, x, o[x], "open"
        if lo[x] <= stop:
            return e, x, stop, "close"
        if hold and x - e + 1 >= hold:
            return e, x, c[x], "close"
        if not hold and not up[x] and x + 1 < len(d):
            return e, x + 1, o[x + 1], "open"
    return None


def run_ticker(ticker, d, spy):
    warnings.filterwarnings("ignore")
    ml, fixed = mlst.run(d), mlst.run(d, adapt=False)
    liquid = ((d.close >= 5) & ((d.close * d.volume).rolling(20).mean() >= 5e6)).to_numpy()
    in_test = liquid & (d.index >= A0)
    fvg = []
    h, lo = d.high.to_numpy(), d.low.to_numpy()
    for i, _, gap in F.setups(d):
        if gap:
            j = F.retest(d, i, lo[i], h[i - 2])
            if j is not None:
                fvg.append(j)
    fvg = sorted(set(fvg))
    buys = np.flatnonzero(ml["buy"] & in_test)
    pool = np.flatnonzero(in_test); rng = np.random.default_rng(zlib.crc32(ticker.encode()))
    events = {"ML Buy": [buys], "FIXED Buy": [np.flatnonzero(fixed["buy"])], "FVG": [fvg], "FVG+ML": [[j for j in fvg if ml["up"][j]]],
              "RANDOM": [np.sort(rng.choice(pool, size=min(len(buys), len(pool)), replace=False)) for _ in range(5)] if len(pool) else []}
    rows = []
    for arm, draws in events.items():
        for sig in draws:
            for rule, hold in (("5d", 5), ("10d", 10), ("trend", None)):
                free = 0
                for j in sig:
                    j = int(j)
                    if j < free or not in_test[j]:
                        continue
                    r = trade(d, j, hold, ml["up"])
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
                                 "path_dates": list(d.index[e:x]), "path_close": [float(z) for z in d.close.iloc[e:x]]})
    return rows


def report(df, spy):
    end = spy.index[-1] + pd.Timedelta("1D")
    for rule, label in (("5d", "PRIMARY: 8% stop / 5 days"), ("10d", "INFO: 10 days"), ("trend", "INFO: hold until trend turns bearish")):
        rows = []
        for per, a, b in (("A 2018-2021", A0, SPLIT), ("B 2022-now", SPLIT, end)):
            bars = spy.index[(spy.index >= a) & (spy.index < b)]
            hold = (spy.close.loc[bars[-1]] / spy.open.loc[bars[0]] - 1) * 100
            for arm in ARMS:
                t = df[(df.arm == arm) & (df.rule == rule) & (df.signal >= a) & (df.signal < b)]
                if t.empty:
                    continue
                wins, loss = t.net[t.net > 0].sum(), -t.net[t.net < 0].sum()
                row = {"period": per, "arm": arm, "trades": len(t), "win%": round((t.net > 0).mean() * 100, 1), "PF": round(wins / loss, 2) if loss else None,
                       "net avg%": round(t.net.mean(), 2), "SPY same%": round(t.spy.mean(), 2), "net-SPY": round((t.net - t.spy).mean(), 2)}
                if arm != "RANDOM":
                    res = [R.portfolio(t[t.entry_date < b], bars, s) for s in range(7)]
                    row["portfolio%"] = round(float(np.median([r[0] for r in res])), 1); row["maxDD%"] = round(float(np.median([r[1] for r in res])), 1)
                row["SPY hold%"] = round(hold, 1); rows.append(row)
        print(f"\n===== {label} ====="); print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    names, _ = get_universe(); names = filter_excluded(names)
    if a.limit:
        names = names[::max(1, len(names) // a.limit)][:a.limit]
    today = pd.Timestamp.today().normalize()
    daily = R.download(names + ["SPY"], start="2000-01-01", interval="1d")
    for k, d in daily.items():
        d.index = d.index.tz_localize(None) if d.index.tz is not None else d.index
        daily[k] = d[d.index < today]
    spy = daily["SPY"]
    names = [s for s in names if s in daily and len(daily[s]) > 300]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(run_ticker, s, daily[s], spy): s for s in names}
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                rows += f.result()
            except Exception as exc:
                log.info("%s failed: %s", futs[f], exc)
            if i % 50 == 0:
                log.info("%d/%d | %d trades", i, len(futs), len(rows))
    df = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True); df.to_pickle(os.path.join(a.out, "run019_trades.pkl"))
    report(df, spy)


if __name__ == "__main__":
    main()

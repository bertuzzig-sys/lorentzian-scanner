"""
Run 018 — Raschke setups. Pre-registered: research/runs/2026-12-28_raschke.md
Usage: python research/run018.py --out DIR [--limit N]
"""
import argparse, logging, os, sys, types
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("AIEDGE_PORT", ".")          # run014 wants it; not used here
import run014 as R
from run015 import rma, ema, true_range
from tickers import get_universe, filter_excluded

log = logging.getLogger("run018")
COST, HOLD = 0.001, 5
A0, SPLIT = pd.Timestamp("2018-01-01"), pd.Timestamp("2022-01-01")


def dmi(d, n=14):
    up, dn = d.high.diff(), -d.low.diff()
    tr = rma(true_range(d), n)
    p = 100 * rma(up.where((up > dn) & (up > 0), 0.0), n) / tr
    m = 100 * rma(dn.where((dn > up) & (dn > 0), 0.0), n) / tr
    return rma(100 * (p - m).abs() / (p + m).replace(0, np.nan), n), p, m


def setups(d):
    """{arm: [(setup bar, fill bar, fill price, stop, target)]} using only data up to the fill."""
    o, h, lo, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    adx, p, m = (x.to_numpy() for x in dmi(d))
    e20, e50 = ema(d.close, 20).to_numpy(), ema(d.close, 50).to_numpy()
    out = {"HolyGrail": [], "HG control": [], "TurtleSoup": [], "TS control": []}
    for t in range(60, len(d) - 1):
        if lo[t] <= e20[t] and (lo[t - 10:t] > e20[t - 10:t]).all():
            strong = adx[t - 5:t + 1].max() > 30
            arm = None
            if strong and adx[t - 5] > adx[t - 10] and p[t - 5] > m[t - 5]:
                arm = "HolyGrail"
            elif not strong and c[t - 5] > e50[t - 5]:
                arm = "HG control"
            if arm:
                for j in range(t + 1, min(t + 4, len(d))):
                    if h[j] >= h[t]:
                        out[arm].append((t, j, max(o[j], h[t]), lo[t:j].min(), h[t - 20:t].max()))
                        break
        prior = lo[t - 20:t]
        L, age = prior.min(), 20 - int(np.argmin(prior))          # argmin = oldest occurrence
        if lo[t] < L and c[t] <= L and age >= 4 and (prior[-3:] > L).all():
            j, target = t + 1, h[t - 20:t].max()
            if h[j] >= L:
                out["TurtleSoup"].append((t, j, max(o[j], L), lo[t], target))
            out["TS control"].append((t, j, o[j], o[j] - (L - lo[t]), target))
    return out


def trade(d, j, price, stop, target, rule):
    """rule: worst | best | target. Returns (exit bar, exit price, where) or None if still open."""
    o, h, lo, c = d.open.to_numpy(), d.high.to_numpy(), d.low.to_numpy(), d.close.to_numpy()
    for x in range(j, len(d)):
        if x > j and o[x] <= stop:
            return x, o[x], "open"
        if lo[x] <= stop and not (rule == "best" and x == j):
            return x, min(stop, price), "close"
        if rule == "target" and x > j and h[x] >= target > price:
            return x, max(o[x], target), "close"
        if x - j + 1 >= HOLD:
            return x, c[x], "close"
    return None


def run_ticker(ticker, d, spy):
    dollar = (d.close * d.volume).rolling(20).mean()
    liquid = ((d.close >= 5) & (dollar >= 5e6)).to_numpy()
    rows = []
    for arm, events in setups(d).items():
        for rule in ("worst", "best", "target"):
            free = 0
            for t, j, price, stop, target in events:
                if j < free or d.index[t] < A0 or not liquid[t]:
                    continue
                r = trade(d, j, price, stop, target, rule)
                if r is None:
                    continue
                x, exit_price, where = r
                free = x + 1
                ei, xi = d.index[j], d.index[x]
                if ei not in spy.index or xi not in spy.index:
                    continue
                entry, ex = price * (1 + COST), exit_price * (1 - COST)
                rows.append({"ticker": ticker, "arm": arm, "rule": rule, "signal": d.index[t], "entry_date": ei, "exit_date": xi,
                             "entry": entry, "exit": ex, "net": (ex / entry - 1) * 100, "spy": (spy.at[xi, where] / spy.at[ei, "open"] - 1) * 100,
                             "path_dates": list(d.index[j:x]), "path_close": [float(z) for z in d.close.iloc[j:x]]})
    return rows


def report(df, spy):
    end = spy.index[-1] + pd.Timedelta(days=1)
    for rule, label in (("worst", "PRIMARY: stop or 5 days (worst case on fill day)"), ("best", "INFO: best case on fill day"), ("target", "INFO: with target")):
        rows = []
        for per, a, b in (("A 2018-2021", A0, SPLIT), ("B 2022-now", SPLIT, end)):
            bars = spy.index[(spy.index >= a) & (spy.index < b)]
            hold = (spy.close.loc[bars[-1]] / spy.open.loc[bars[0]] - 1) * 100
            for arm in ("HolyGrail", "HG control", "TurtleSoup", "TS control"):
                t = df[(df.arm == arm) & (df.rule == rule) & (df.signal >= a) & (df.signal < b)]
                if t.empty:
                    continue
                wins, loss = t.net[t.net > 0].sum(), -t.net[t.net < 0].sum()
                res = [R.portfolio(t[t.entry_date < b], bars, s) for s in range(15)]
                rows.append({"period": per, "arm": arm, "trades": len(t), "win%": round((t.net > 0).mean() * 100, 1), "PF": round(wins / loss, 2) if loss else None,
                             "net avg%": round(t.net.mean(), 2), "SPY same%": round(t.spy.mean(), 2), "net-SPY": round((t.net - t.spy).mean(), 2),
                             "portfolio%": round(float(np.median([r[0] for r in res])), 1), "maxDD%": round(float(np.median([r[1] for r in res])), 1),
                             "SPY hold%": round(hold, 1)})
        print(f"\n===== {label} ====="); print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", required=True); a = ap.parse_args()
    names, _ = get_universe(); names = filter_excluded(names)
    if a.limit:
        names = names[::max(1, len(names) // a.limit)][:a.limit]
    today = pd.Timestamp.today().normalize()
    daily = R.download(names + ["SPY"], start="2016-06-01", interval="1d")
    for k, d in daily.items():
        d.index = d.index.tz_localize(None) if d.index.tz is not None else d.index
        daily[k] = d[d.index < today]
    spy = daily["SPY"]
    rows = []
    for s in names:
        if s in daily and len(daily[s]) > 300:
            rows += run_ticker(s, daily[s], spy)
    df = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True); df.to_pickle(os.path.join(a.out, "run018_trades.pkl"))
    log.info("%d trades", len(df))
    report(df, spy)


if __name__ == "__main__":
    main()

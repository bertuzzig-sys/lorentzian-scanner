"""
Run 015 — Python replica of the "Lorentzian+" Pine strategy. Pre-registered: research/runs/2026-12-08_lorentzian-plus.md
Usage: AIEDGE_PORT=... python research/run015.py --workers 4 --out DIR [--limit N]   (AIEDGE_PORT only because run014 is imported for its helpers)
"""
import argparse, concurrent.futures, logging, os, sys, zlib
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run014 as R
from tickers import get_universe, filter_excluded

log = logging.getLogger("run015")
K, WINDOW, NORM, DECAY, MINCONF, EXITCONF, H, COST, STOP = 8, 2000, 200, 4.0, 0.15, 0.05, 4, 0.001, 0.08
PERIODS = {"daily": ("2024-01-01", "2025-07-01"), "4h": ("2024-07-01", "2025-07-01")}


def rma(s, n): return s.ewm(alpha=1 / n, adjust=False).mean()
def ema(s, n): return s.ewm(span=n, adjust=False).mean()


def rsi(s, n):
    d = s.diff()
    return 100 - 100 / (1 + rma(d.clip(lower=0), n) / rma((-d).clip(lower=0), n).replace(0, np.nan))


def norm01(x, n):
    lo, hi = x.rolling(n).min(), x.rolling(n).max()
    return ((x - lo) / (hi - lo).replace(0, np.nan)).where(hi != lo, 0.5).where(hi.notna())


def cci(s, n):
    out = np.full(len(s), np.nan); w = np.lib.stride_tricks.sliding_window_view(s.to_numpy(), n)
    mean = w.mean(axis=1); dev = np.abs(w - mean[:, None]).mean(axis=1)
    out[n - 1:] = (w[:, -1] - mean) / (0.015 * np.where(dev == 0, np.nan, dev))
    return pd.Series(out, index=s.index)


def true_range(d):
    return pd.concat([d.high - d.low, (d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs()], axis=1).max(axis=1)


def adx(d, n):
    up, dn = d.high.diff(), -d.low.diff()
    plus = up.where((up > dn) & (up > 0), 0.0); minus = dn.where((dn > up) & (dn > 0), 0.0)
    tr = rma(true_range(d), n)
    p, m = 100 * rma(plus, n) / tr, 100 * rma(minus, n) / tr
    return rma(100 * (p - m).abs() / (p + m).replace(0, np.nan), n)


def features(d):
    hlc3 = (d.high + d.low + d.close) / 3
    esa = ema(hlc3, 10); dev = ema((hlc3 - esa).abs(), 10)
    wt = ema(((hlc3 - esa) / (0.015 * dev.replace(0, np.nan))).fillna(0.0), 11)
    return np.column_stack([rsi(d.close, 14) / 100, norm01(wt, NORM), norm01(cci(d.close, 20), NORM), adx(d, 20).clip(upper=100) / 100, rsi(d.close, 9) / 100])


def predictions(d, f, fixed, first):
    """predict[t] from pairs admitted before bar t, for t >= first."""
    c, o = d.close.to_numpy(), d.open.to_numpy()
    ok = ~np.isnan(f).any(axis=1)
    if fixed:   # admitted at bar s: features of s-H, label = move from s-H to s
        s = np.arange(H, len(d)); keep = ok[s - H]; admitted, X, y = s[keep], f[s[keep] - H], np.where(c[s[keep]] > c[s[keep] - H], 1.0, -1.0)
    else:       # admitted at bar s: features of s, label = colour of bar s
        admitted = np.flatnonzero(ok); X, y = f[admitted], np.where(c[admitted] > o[admitted], 1.0, -1.0)
    w = np.exp(-np.arange(K) / DECAY); out = np.zeros(len(d))
    for t in range(first, len(d)):
        n = np.searchsorted(admitted, t)                 # strictly before t
        lo = max(0, n - WINDOW)
        if n - lo <= K + 5 or not ok[t]:
            continue
        dist = np.log1p(np.abs(X[lo:n] - f[t])).sum(axis=1)
        near = np.argpartition(dist, K)[:K]; near = near[np.argsort(dist[near], kind="stable")]
        out[t] = (w * y[lo + near]).sum() / w.sum()
    return out


def trades(d, pred, adx_f, vol_ok, regime_ok, liquid, start, stop, spy):
    o, lo, c, idx = d.open.to_numpy(), d.low.to_numpy(), d.close.to_numpy(), d.index
    sig = (pred > MINCONF) & vol_ok & regime_ok & (adx_f > 20) & liquid & (idx >= start)
    rows, t, n = [], 0, len(d)
    while t < n - 1:
        if not sig[t]:
            t += 1; continue
        e = t + 1; x = price = None; where = "open"
        for j in range(e, n):
            if stop and j > e and o[j] <= o[e] * (1 - STOP):
                x, price = j, o[j]; break
            if stop and lo[j] <= o[e] * (1 - STOP):
                x, price, where = j, o[e] * (1 - STOP), "close"; break
            if pred[j] < -EXITCONF and j + 1 < n:
                x, price = j + 1, o[j + 1]; break
        still_open = x is None
        if still_open:
            x, price, where = n - 1, c[n - 1], "close"
        ei, xi = idx[e], idx[x]
        if ei in spy.index and xi in spy.index:
            entry, ex = o[e] * (1 + COST), price * (1 - COST)
            rows.append({"signal": idx[t], "entry_date": ei, "exit_date": xi, "entry": entry, "exit": ex, "net": (ex / entry - 1) * 100,
                         "spy": (spy.at[xi, where] / spy.at[ei, "open"] - 1) * 100, "bars": x - e, "open_at_end": still_open,
                         "path_dates": list(idx[e:x]), "path_close": [float(z) for z in c[e:x]]})
        if still_open:
            break
        t = max(x, t + 1)          # one position at a time
    return rows


def run_ticker(ticker, daily, four, spy_d, spy_4):
    out = []
    for tf, d, spy in (("daily", daily, spy_d), ("4h", four, spy_4)):
        if d is None or len(d) < 600:
            continue
        start = pd.Timestamp(PERIODS[tf][0]); first = max(int(d.index.searchsorted(start)), NORM)
        if first >= len(d) - 2:
            continue
        perday = 1 if tf == "daily" else 2
        liquid = ((d.close >= 5) & ((d.close * d.volume).rolling(20 * perday).mean() * perday >= 5e6)).to_numpy()
        f = features(d); atr = rma(true_range(d), 10)
        vol_ok = (atr > atr.rolling(50).mean()).to_numpy(); regime = (d.close > ema(d.close, 200)).to_numpy()
        a20, a14 = adx(d, 20).to_numpy(), adx(d, 14).to_numpy()
        orig = predictions(d, f, False, first); fixed = predictions(d, f, True, first)
        rng = np.random.default_rng(zlib.crc32((ticker + tf).encode()))
        null = np.zeros(len(d)); span = len(d) - first
        if span > 520:
            null[first:] = np.roll(fixed[first:], int(rng.integers(250, span - 250)))
        for name, pred, a, stop in (("ORIGINAL", orig, a20, False), ("FIXED", fixed, a14, True), ("NULL", null, a14, True)):
            if name == "NULL" and span <= 520:
                continue
            for r in trades(d, pred, a, vol_ok, regime, liquid, start, stop, spy):
                r.update(ticker=ticker, tf=tf, variant=name); out.append(r)
    return out


def report(df, spy_bars):
    end = spy_bars["daily"].index[-1] + pd.Timedelta(days=1)
    for tf in ("daily", "4h"):
        a0, split = (pd.Timestamp(x) for x in PERIODS[tf]); rows = []
        for per, a, b in (("A", a0, split), ("B", split, end)):
            bars = spy_bars[tf].index[(spy_bars[tf].index >= a) & (spy_bars[tf].index < b)]
            hold = (spy_bars[tf].close.loc[bars[-1]] / spy_bars[tf].open.loc[bars[0]] - 1) * 100
            for v in ("ORIGINAL", "FIXED", "NULL"):
                t = df[(df.tf == tf) & (df.variant == v) & (df.signal >= a) & (df.signal < b)]
                if t.empty:
                    continue
                wins, loss = t.net[t.net > 0].sum(), -t.net[t.net < 0].sum()
                res = [R.portfolio(t[t.entry_date < b], bars, s) for s in range(3)]
                rows.append({"period": per, "variant": v, "trades": len(t), "win%": round((t.net > 0).mean() * 100, 1), "PF": round(wins / loss, 2) if loss else None,
                             "net avg%": round(t.net.mean(), 2), "SPY same%": round(t.spy.mean(), 2), "net-SPY": round((t.net - t.spy).mean(), 2),
                             "avg bars": round(t.bars.mean()), "worst%": round(t.net.min(), 1), "portfolio%": round(float(np.median([r[0] for r in res])), 1),
                             "maxDD%": round(float(np.median([r[1] for r in res])), 1), "SPY hold%": round(hold, 1)})
        print(f"\n===== {tf} ====="); print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    names, _ = get_universe(); names = filter_excluded(names)
    if a.limit:
        names = names[::max(1, len(names) // a.limit)][:a.limit]
    today = pd.Timestamp.today().normalize()
    daily = R.download(names + ["SPY"], period="10y", interval="1d")
    hourly = R.download(names + ["SPY"], period="730d", interval="60m")
    for k, d in daily.items():
        d.index = d.index.tz_localize(None) if d.index.tz is not None else d.index
        daily[k] = d[d.index < today]
    four = {k: R.to_4h(v) for k, v in hourly.items()}; four = {k: v[v.index < today] for k, v in four.items()}
    spy_bars = {"daily": daily["SPY"], "4h": four["SPY"]}
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(run_ticker, s, daily.get(s), four.get(s), spy_bars["daily"], spy_bars["4h"]): s for s in names}
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                rows += f.result()
            except Exception as exc:
                log.info("%s failed: %s", futs[f], exc)
            if i % 50 == 0:
                log.info("%d/%d | %d trades", i, len(futs), len(rows))
    df = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True); df.to_pickle(os.path.join(a.out, "run015_trades.pkl"))
    report(df, spy_bars)


if __name__ == "__main__":
    main()

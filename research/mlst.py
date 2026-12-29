"""Python copy of the "Machine Learning Supertrend [Aslan]" Pine script (default settings). adapt=False = fixed-parameter supertrend."""
import math
import numpy as np, pandas as pd

BASE_LEN, BASE_MULT, PIVOT, SPACING, RSI_MEM, REG_LEN, REG_EVERY = 24, 1.4, 30, 10, 50, 64, 7
STEP, ROLL, WIN_HI, WIN_LO, UPD, REVERT, REVERT_STEP = 0.25, 30, 0.62, 0.38, 3, 200, 0.02
GX, GY, SIGMA, HALF, CONF_N, MAX_W, VOL_CEIL, HOLD, SLOTS = 8, 8, 0.8, 50, 20, 0.65, 2.5, 5, 5
K = 9 / 19
CAP_M, CAP_L, DB_M, ALPHA = 0.02 + 0.10 * K, 0.5 + 2.5 * K, max(0.003, 0.01 * (1 - 0.6 * K)), min(max(0.20 + 0.45 * K, 0.2), 0.65)


def clamp(v, a, b): return max(a, min(b, v))
def rnd(x): return math.floor(x + 0.5)


def wilder(x, n):
    """Pine ta.rma: seeded with the SMA of the first n valid values."""
    out = np.full(len(x), np.nan); valid = np.flatnonzero(~np.isnan(x))
    if len(valid) < n:
        return out
    s = valid[n - 1]; out[s] = np.mean(x[valid[:n]])
    for i in range(s + 1, len(x)):
        out[i] = out[i - 1] + ((0 if np.isnan(x[i]) else x[i]) - out[i - 1]) / n
    return out


def propose(rets, mae):
    n = len(rets)
    if n < 5:
        return 0.0, 0.0
    wr = sum(r > 0 for r in rets) / n; avg = sum(rets) / n
    neg = [r * r for r in rets if r < 0]
    sortino = avg / math.sqrt(sum(neg) / len(neg)) if neg and sum(neg) > 0 else None
    step = STEP / math.sqrt(n); dm = dl = 0.0
    if wr < WIN_LO and avg < 0: dm += 0.30 * step; dl += 0.25 * step
    if wr > WIN_HI and avg > 0: dm -= 0.20 * step; dl -= 0.15 * step
    if mae > 0.60: dm += 0.15 * step
    if sortino is not None:
        if sortino < 0: dm += 0.18 * step
        if sortino > 1.2: dm -= 0.14 * step
    return dm, dl


def run(d, adapt=True):
    """d: open/high/low/close. Returns dict of arrays (buy, sell, up) and the dashboard values of the last bar."""
    o, h, lo, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(c); pc = np.r_[np.nan, c[:-1]]
    tr = np.where(np.isnan(pc), h - lo, np.maximum.reduce([h - lo, np.abs(h - pc), np.abs(lo - pc)]))
    atr14 = wilder(tr, 14); atr_avg = pd.Series(atr14).rolling(100).mean().to_numpy()
    ch = c - pc
    up_, dn_ = wilder(np.where(np.isnan(ch), np.nan, np.maximum(ch, 0)), 14), wilder(np.where(np.isnan(ch), np.nan, np.maximum(-ch, 0)), 14)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = np.where(dn_ == 0, 100.0, 100 - 100 / (1 + up_ / dn_)); rsi[np.isnan(up_)] = np.nan
        um, dm_ = h - np.r_[np.nan, h[:-1]], np.r_[np.nan, lo[:-1]] - lo
        plus = np.where(np.isnan(um), np.nan, np.where((um > dm_) & (um > 0), um, 0.0))
        minus = np.where(np.isnan(um), np.nan, np.where((dm_ > um) & (dm_ > 0), dm_, 0.0))
        trur = wilder(np.where(np.isnan(pc), np.nan, tr), 14)
        p, m = 100 * wilder(plus, 14) / trur, 100 * wilder(minus, 14) / trur
        adx = 100 * wilder(np.abs(p - m) / np.where(p + m == 0, 1, p + m), 14)
    mean = pd.Series(c).rolling(REG_LEN).mean().to_numpy(); std = pd.Series(c).rolling(REG_LEN).std(ddof=0).to_numpy()
    dev = np.nan_to_num(c - mean)
    src = (h + lo + 2 * c) / 4
    piv_hi = pd.Series(h).rolling(PIVOT).max().shift(PIVOT // 10).to_numpy(); piv_lo = pd.Series(lo).rolling(PIVOT).min().shift(PIVOT // 10).to_numpy()
    cur_hi = pd.Series(h).rolling(PIVOT).max().to_numpy(); cur_lo = pd.Series(lo).rolling(PIVOT).min().to_numpy()

    regime, hurst, entropy = 0.5, 0.5, 1.0
    grid = [[0.0, 0, 0.0, 0.0, 0.0] for _ in range(GX * GY)]          # mean, count, conf, dmult, dlen
    books = {1: [], -1: []}; rets = {1: [], -1: []}; maes = []
    mult, length, last_upd = BASE_MULT, float(BASE_LEN), None
    rma_tr = lb = ub = None; t = 1; top = bot = 0; last_sig = -100000; last_cold = last_hot = None
    buy, sell, up = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)

    def read(ix, iy):
        ws = wc = mm = ml = 0.0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                g = grid[clamp(ix + dx, 0, GX - 1) * GY + clamp(iy + dy, 0, GY - 1)]
                if g[1] > 0:
                    w = math.exp(-(dx * dx + dy * dy) / (2 * SIGMA * SIGMA)); ws += w; wc += w * g[2]; mm += w * g[2] * g[3]; ml += w * g[2] * g[4]
        if ws == 0:
            return 0.0, 0.0, 0.0
        den = wc if wc != 0 else ws
        return mm / den, ml / den, clamp(wc / ws, 0, 1)

    for i in range(n):
        if i % REG_EVERY == 0:
            if not np.isnan(std[i]) and std[i] != 0:
                cum = np.cumsum(dev[max(0, i - REG_LEN + 1):i + 1][::-1])
                R = max(cum.max(), 0) - min(cum.min(), 0)
                hurst = clamp(math.log(max(R, 1e-10) / std[i]) / math.log(REG_LEN), 0, 1)
            else:
                hurst = 0.5
            diff = np.diff(c[max(0, i - REG_LEN):i + 1]); u, dd = int((diff > 0).sum()), int((diff < 0).sum())
            entropy = 1.0
            if u + dd > 0:
                e = -sum(q * math.log(q) for q in (u / (u + dd), dd / (u + dd)) if q > 0)
                entropy = clamp(e / math.log(2), 0, 1)
            adx_n = 0.5 if np.isnan(adx[i]) else clamp(adx[i] / 50, 0, 1)
            regime = clamp(0.35 * (1 - entropy) + 0.35 * clamp((hurst - 0.5) * 2, 0, 1) + 0.30 * adx_n, 0, 1)
        ratio = 1.0 if np.isnan(atr_avg[i]) or atr_avg[i] == 0 else atr14[i] / atr_avg[i]
        cell = (clamp(int(regime * GX), 0, GX - 1), clamp(int(clamp(ratio / VOL_CEIL, 0, 1) * GY), 0, GY - 1))

        if adapt:
            matured = {}
            for side in (1, -1):
                for q in books[side]:
                    if q["live"]:
                        q["mae"] = max(q["mae"], q["entry"] - lo[i] if side == 1 else h[i] - q["entry"], 0.0)
            for side in (1, -1):
                ripe = [q for q in books[side] if q["live"] and i - q["bar"] + 1 >= HOLD]
                if ripe:
                    q = min(ripe, key=lambda z: z["bar"]); ok = q["atr"] > 0
                    matured[side] = (c[i] - q["entry"]) * side / q["atr"] if ok else 0.0
                    q["live"] = False
                    rets[side].append(matured[side]); del rets[side][:-ROLL]
                    maes.append(q["mae"] / q["atr"] if ok else 0.0); del maes[:-ROLL * 2]
            for side in (1, -1):
                if sum(q["live"] for q in books[side]) < SLOTS:
                    new = {"entry": o[i], "bar": i, "live": True, "atr": atr14[i], "mae": 0.0}
                    free = next((k for k, q in enumerate(books[side]) if not q["live"]), None)
                    if free is None: books[side].append(new)
                    else: books[side][free] = new
            avg_mae = sum(maes) / len(maes) if maes else 0.0
            a, b = propose(rets[1], avg_mae), propose(rets[-1], avg_mae)
            net_m, net_l = clamp(a[0] + b[0], -CAP_M, CAP_M), clamp(a[1] + b[1], -CAP_L, CAP_L)
            g_m, g_l, g_conf = read(*cell)
            w = clamp(g_conf, 0, MAX_W)
            tgt_m = BASE_MULT * (1 + g_m) * w + mult * (1 + net_m) * (1 - w)
            tgt_l = (BASE_LEN + g_l) * w + (length + net_l) * (1 - w)
            if (last_upd is None or i - last_upd >= UPD) and (abs(tgt_m - mult) > DB_M or abs(tgt_l - length) > 0.25):
                nm = clamp(rnd(tgt_m / 0.05) * 0.05, 0.3, 6.0); nl = clamp(rnd(tgt_l), 5, 300)
                mult += (nm - mult) * ALPHA; length += (nl - length) * ALPHA; last_upd = i
            if i % REVERT == 0:
                mult += (BASE_MULT - mult) * REVERT_STEP; length += (BASE_LEN - length) * REVERT_STEP
            for side in (1, -1):
                if side in matured:
                    g = grid[cell[0] * GY + cell[1]]; al = 1 - math.exp(-math.log(2) / HALF)
                    g[0] = g[0] * (1 - al) + matured[side] * al; g[1] += 1; g[2] = 1 - math.exp(-g[1] / CONF_N)
                    g[3] = g[3] * (1 - al) + net_m * al; g[4] = g[4] * (1 - al) + net_l * al

        rma_tr = tr[i] if rma_tr is None else rma_tr + (tr[i] - rma_tr) / max(1.0, length)
        l_, u_ = src[i] - mult * rma_tr, src[i] + mult * rma_tr
        prev_lb, prev_ub = (l_, u_) if lb is None else (lb, ub)
        if i and c[i - 1] > prev_lb: l_ = max(l_, prev_lb)
        if i and c[i - 1] < prev_ub: u_ = min(u_, prev_ub)
        prev_lb2, prev_ub2 = (l_, u_) if lb is None else (lb, ub)
        if t == -1 and c[i] > prev_ub2: t = 1
        elif t == 1 and c[i] < prev_lb2: t = -1
        lb, ub = l_, u_
        up[i] = t == 1

        if rsi[i] < 30: last_cold = i
        if rsi[i] > 70: last_hot = i
        new_hi = i >= 3 and not np.isnan(piv_hi[i]) and cur_hi[i] != piv_hi[i] and c[i] > piv_hi[i]
        new_lo = i >= 3 and not np.isnan(piv_lo[i]) and cur_lo[i] != piv_lo[i] and c[i] < piv_lo[i]
        prev_top, prev_bot = top, bot
        top = 0 if not up[i] else (1 if new_hi else top)
        bot = 0 if up[i] else (1 if new_lo else bot)
        if i - last_sig >= SPACING:
            if prev_bot == 1 and bot == 0 and last_cold is not None and i - last_cold < RSI_MEM:
                buy[i] = True; last_sig = i
            elif prev_top == 1 and top == 0 and last_hot is not None and i - last_hot < RSI_MEM:
                sell[i] = True; last_sig = i
    cnt = lambda r: round(100 * sum(x > 0 for x in r) / len(r)) if r else 50
    dash = {"mult": round(mult, 2), "len": round(length), "wr": (cnt(rets[1]), cnt(rets[-1])), "cell": cell,
            "conf": round(100 * read(*cell)[2]), "signals": (int(buy.sum()), int(sell.sum())), "regime": round(regime, 2),
            "hurst": round(hurst, 2), "entropy": round(entropy, 2), "trend": "up" if up[-1] else "down", "line": round(float(lb if up[-1] else ub), 2)}
    return {"buy": buy, "sell": sell, "up": up, "dash": dash}

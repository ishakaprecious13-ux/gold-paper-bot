import numpy as np, pandas as pd

def mk(long, short):
    return np.where(long, 1, np.where(short, -1, 0))

def lab(df):
    """Extra strategies shared by both bots. Returns (signals, config)."""
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    e8, e9, e12, e21, e26, e50, e55, e200 = (ema(c, n) for n in (8, 9, 12, 21, 26, 50, 55, 200))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    ma20 = c.rolling(20).mean(); sd20 = c.rolling(20).std()
    up, dn = ma20 + 2 * sd20, ma20 - 2 * sd20
    S, CFG = {}, {}

    def add(name, fn, rr=2.0, k=1.5):
        try:
            S[name] = np.asarray(fn(), dtype=int); CFG[name] = dict(k=k, rr=rr)
        except Exception as ex:
            print("strategy", name, "skipped:", ex)

    def squeeze():
        width = (up - dn) / ma20
        tight = (width <= width.rolling(100).quantile(0.2)).astype(float)
        recent = tight.shift().rolling(3).max() > 0
        vol_ok = v > 1.5 * v.rolling(20).mean().shift()
        return mk(recent & vol_ok & (c > up), recent & vol_ok & (c < dn))

    def ema_x():
        return mk((e9 > e21) & (e9.shift() <= e21.shift()) & (c > e200),
                  (e9 < e21) & (e9.shift() >= e21.shift()) & (c < e200))

    def rsi2():
        d = c.diff()
        r2 = 100 - 100 / (1 + d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean() /
                              (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean())
        return mk((r2 < 10) & (c > e200), (r2 > 90) & (c < e200))

    def donchian():
        return mk(c > h.rolling(40).max().shift(), c < l.rolling(40).min().shift())

    def macd():
        m = e12 - e26; s = ema(m, 9)
        return mk((m > s) & (m.shift() <= s.shift()) & (m < 0),
                  (m < s) & (m.shift() >= s.shift()) & (m > 0))

    def vwap_trend():
        vw = (c * v).rolling(48).sum() / v.rolling(48).sum()
        return mk((c > vw) & (c.shift() <= vw.shift()) & (c > e50),
                  (c < vw) & (c.shift() >= vw.shift()) & (c < e50))

    def supertrend():
        hl2 = ((h + l) / 2).values; a = atr.values; cv = c.values
        ub, lb = hl2 + 3 * a, hl2 - 3 * a
        n = len(cv); fub, flb, dr = ub.copy(), lb.copy(), np.zeros(n)
        i0 = int(np.argmax(~np.isnan(a)))
        dr[i0] = 1
        for i in range(i0 + 1, n):
            fub[i] = ub[i] if (ub[i] < fub[i-1] or cv[i-1] > fub[i-1]) else fub[i-1]
            flb[i] = lb[i] if (lb[i] > flb[i-1] or cv[i-1] < flb[i-1]) else flb[i-1]
            if dr[i-1] == 1: dr[i] = -1 if cv[i] < flb[i] else 1
            else: dr[i] = 1 if cv[i] > fub[i] else -1
        d = pd.Series(dr, index=c.index)
        return mk((d == 1) & (d.shift() == -1), (d == -1) & (d.shift() == 1))

    def stoch():
        ll, hh = l.rolling(14).min(), h.rolling(14).max()
        k_ = 100 * (c - ll) / (hh - ll); d_ = k_.rolling(3).mean()
        return mk((k_ > d_) & (k_.shift() <= d_.shift()) & (k_ < 20),
                  (k_ < d_) & (k_.shift() >= d_.shift()) & (k_ > 80))

    def bb_rev():
        return mk((c.shift() < dn.shift()) & (c > dn), (c.shift() > up.shift()) & (c < up))

    def keltner():
        kt = ema(c, 20)
        ubk, lbk = kt + 2 * atr, kt - 2 * atr
        return mk((c > ubk) & (c.shift() <= ubk.shift()), (c < lbk) & (c.shift() >= lbk.shift()))

    def adx_di():
        upm, dnm = h.diff(), -l.diff()
        pdm = np.where((upm > dnm) & (upm > 0), upm, 0.0)
        mdm = np.where((dnm > upm) & (dnm > 0), dnm, 0.0)
        w = lambda x: pd.Series(x, index=c.index).ewm(alpha=1/14, adjust=False).mean()
        a = tr.ewm(alpha=1/14, adjust=False).mean()
        pdi, mdi = 100 * w(pdm) / a, 100 * w(mdm) / a
        adx = (100 * (pdi - mdi).abs() / (pdi + mdi)).ewm(alpha=1/14, adjust=False).mean()
        return mk((pdi > mdi) & (pdi.shift() <= mdi.shift()) & (adx > 25),
                  (pdi < mdi) & (pdi.shift() >= mdi.shift()) & (adx > 25))

    def cci():
        tp = (h + l + c) / 3
        m = tp.rolling(20).mean(); md = (tp - m).abs().rolling(20).mean()
        x = (tp - m) / (0.015 * md)
        return mk((x > -100) & (x.shift() <= -100), (x < 100) & (x.shift() >= 100))

    def inside_bar():
        inside = (h.shift() <= h.shift(2)) & (l.shift() >= l.shift(2))
        return mk(inside & (c > h.shift(2)), inside & (c < l.shift(2)))

    def engulf():
        bull = (c > o) & (c.shift() < o.shift()) & (c >= o.shift()) & (o <= c.shift()) & (c > e50)
        bear = (c < o) & (c.shift() > o.shift()) & (c <= o.shift()) & (o >= c.shift()) & (c < e50)
        return mk(bull, bear)

    def triple_ema():
        al = (e8 > e21) & (e21 > e55); be = (e8 < e21) & (e21 < e55)
        return mk(al & ~al.shift().fillna(False).astype(bool), be & ~be.shift().fillna(False).astype(bool))

    def momo():
        body = c - o
        return mk((body > 1.5 * atr) & ((h - c) < 0.25 * (h - l)),
                  (-body > 1.5 * atr) & ((c - l) < 0.25 * (h - l)))

    add("SQUEEZE", squeeze);      add("EMA_X", ema_x);        add("RSI2", rsi2, rr=1.0)
    add("DONCHIAN", donchian);    add("MACD", macd);          add("VWAP_TREND", vwap_trend)
    add("SUPERTREND", supertrend); add("STOCH", stoch, rr=1.0); add("BB_REV", bb_rev, rr=1.0)
    add("KELTNER", keltner);      add("ADX_DI", adx_di);      add("CCI", cci, rr=1.0)
    add("INSIDE_BAR", inside_bar); add("ENGULF", engulf);     add("TRIPLE_EMA", triple_ema)
    add("MOMO", momo)
    return S, CFG

import json, os, csv
import numpy as np, pandas as pd, yfinance as yf

START_BAL = 20.0
RISK = 0.02          # risk 2% of balance per trade
LEV = 5              # leverage (futures)
FEE = 0.0005         # 0.05% per side (typical futures taker fee)
FUND = 0.0001        # funding: 0.01% per 8h on position size (charged as a cost)
MAX_HOLD = 96        # close after 96 candles (24h on 15m)
BARS_8H = 32         # 15m candles in 8 hours
SYMBOL = "BTC-USD"
CFG = {"TREND": dict(k=1.5, rr=2.0), "RSI": dict(k=1.5, rr=2.0), "BREAKOUT": dict(k=1.5, rr=2.0)}

df = yf.download(SYMBOL, period="7d", interval="15m", progress=False)
if df is None or len(df) < 260:
    raise SystemExit("not enough data")
df.columns = df.columns.get_level_values(0)
df = df.dropna()
c = df["Close"]
o, hi, lo, cl = df["Open"].values, df["High"].values, df["Low"].values, c.values
e20 = c.ewm(span=20, adjust=False).mean()
e50 = c.ewm(span=50, adjust=False).mean()
e200 = c.ewm(span=200, adjust=False).mean()
dl = c.diff()
g = dl.clip(lower=0).rolling(14).mean()
ls = (-dl.clip(upper=0)).rolling(14).mean()
rsi = 100 - 100 / (1 + g / ls)
tr = pd.concat([df["High"]-df["Low"], (df["High"]-c.shift()).abs(),
                (df["Low"]-c.shift()).abs()], axis=1).max(axis=1)
atr = tr.rolling(14).mean().values
hh = df["High"].rolling(20).max().shift(1)
ll = df["Low"].rolling(20).min().shift(1)

def mk(long, short):
    return np.where(long, 1, np.where(short, -1, 0))
SIG = {
    "TREND": mk((e20 > e50) & (e20.shift() <= e50.shift()) & (c > e200),
                (e20 < e50) & (e20.shift() >= e50.shift()) & (c < e200)),
    "RSI": mk((rsi.shift() < 30) & (rsi >= 30), (rsi.shift() > 70) & (rsi <= 70)),
    "BREAKOUT": mk(c > hh, c < ll),
}

import strategies
LAB_SIG, LAB_CFG = strategies.lab(df)
SIG.update(LAB_SIG)
CFG.update(LAB_CFG)

SF, TF = "crypto_state.json", "crypto_trades.csv"
S = json.load(open(SF)) if os.path.exists(SF) else {}
for n in CFG:
    S.setdefault(n, {"pos": None, "bal": START_BAL})
rows = []
idx = df.index
N = len(df)

def close_trade(name, st, p, exit_price, exit_time, why):
    units = p["units"]
    fund = FUND * units * p["entry"] * p.get("bars", 1) / BARS_8H
    pnl = p["side"] * units * (exit_price - p["entry"]) - FEE * (units * p["entry"] + units * exit_price) - fund
    R = pnl / p["risk_usd"]
    st["bal"] += pnl
    rows.append([name, SYMBOL, "BUY" if p["side"] == 1 else "SELL", p["entry_time"], str(exit_time),
                 round(p["entry"], 2), round(exit_price, 2), why, round(R, 3), round(pnl, 4), round(st["bal"], 4)])
    st["pos"] = None

for name, cfg in CFG.items():
    st = S[name]
    if st.get("last_ts") is None:
        start = N - 2                       # first run: only the latest completed candle
    else:
        start = int(idx.searchsorted(pd.Timestamp(st["last_ts"]), side="right"))
    for j in range(start, N - 1):           # completed candles only, oldest first
        p = st["pos"]
        if p and idx[j] >= pd.Timestamp(p["entry_time"]):
            p["bars"] = p.get("bars", 0) + 1
            if p["side"] == 1:
                hit_sl = lo[j] <= p["sl"]; hit_tp = hi[j] >= p["tp"]
            else:
                hit_sl = hi[j] >= p["sl"]; hit_tp = lo[j] <= p["tp"]
            if hit_sl:
                close_trade(name, st, p, p["sl"], idx[j], "SL")
            elif hit_tp:
                close_trade(name, st, p, p["tp"], idx[j], "TP")
            elif p["bars"] > MAX_HOLD:
                close_trade(name, st, p, float(cl[j]), idx[j], "TIME")
        if st["pos"] is None and st["bal"] > 1:
            sg = int(SIG[name][j])
            if sg != 0 and not np.isnan(atr[j]):
                e = float(o[j + 1]); sld = float(cfg["k"] * atr[j])
                liq_dist = e * (1 / LEV - 0.005)              # distance to liquidation
                if liq_dist < sld * 1.2:                      # stop too close to liquidation: skip
                    continue
                units = st["bal"] * RISK / sld
                units = min(units, st["bal"] * 0.95 * LEV / (e * (1 + FEE)))   # margin cap
                st["pos"] = dict(side=sg, entry=e, units=units, sl=e - sg * sld,
                                 tp=e + sg * sld * cfg["rr"], risk_usd=units * sld,
                                 margin=units * e / LEV, entry_time=str(idx[j + 1]), bars=0)
                print(name, "BUY" if sg == 1 else "SELL", round(e, 2))
    st["last_ts"] = str(idx[N - 2])
    st.pop("last_sig", None)

new = not os.path.exists(TF)
with open(TF, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["strat","symbol","side","entry_time","exit_time","entry","exit","why","R","pnl_usd","balance"])
    w.writerows(rows)
json.dump(S, open(SF, "w"), indent=1)
print("done", {k: round(v["bal"], 4) for k, v in S.items()})

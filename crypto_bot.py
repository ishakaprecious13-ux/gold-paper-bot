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
e20 = c.ewm(span=20, adjust=False).mean()
e50 = c.ewm(span=50, adjust=False).mean()
e200 = c.ewm(span=200, adjust=False).mean()
dl = c.diff()
g = dl.clip(lower=0).rolling(14).mean()
ls = (-dl.clip(upper=0)).rolling(14).mean()
rsi = 100 - 100 / (1 + g / ls)
tr = pd.concat([df["High"]-df["Low"], (df["High"]-c.shift()).abs(),
                (df["Low"]-c.shift()).abs()], axis=1).max(axis=1)
atr = tr.rolling(14).mean()
hh = df["High"].rolling(20).max().shift(1)
ll = df["Low"].rolling(20).min().shift(1)
i = -2  # last completed candle

def sig_TREND():
    if e20.iloc[i] > e50.iloc[i] and e20.iloc[i-1] <= e50.iloc[i-1] and c.iloc[i] > e200.iloc[i]: return 1
    if e20.iloc[i] < e50.iloc[i] and e20.iloc[i-1] >= e50.iloc[i-1] and c.iloc[i] < e200.iloc[i]: return -1
    return 0
def sig_RSI():
    if rsi.iloc[i-1] < 30 <= rsi.iloc[i]: return 1
    if rsi.iloc[i-1] > 70 >= rsi.iloc[i]: return -1
    return 0
def sig_BREAKOUT():
    if c.iloc[i] > hh.iloc[i]: return 1
    if c.iloc[i] < ll.iloc[i]: return -1
    return 0
SIG = {"TREND": sig_TREND, "RSI": sig_RSI, "BREAKOUT": sig_BREAKOUT}

SF, TF = "crypto_state.json", "crypto_trades.csv"
S = json.load(open(SF)) if os.path.exists(SF) else {}
for n in CFG:
    S.setdefault(n, {"pos": None, "last_sig": None, "bal": START_BAL})
rows = []

def close_trade(n, st, p, exit_price, exit_time, why):
    units = p["units"]
    held = len(df[(df.index >= pd.Timestamp(p["entry_time"])) & (df.index <= pd.Timestamp(exit_time))])
    fund = FUND * units * p["entry"] * held / BARS_8H
    pnl = p["side"] * units * (exit_price - p["entry"]) - FEE * (units * p["entry"] + units * exit_price) - fund
    R = pnl / p["risk_usd"]
    st["bal"] += pnl
    rows.append([n, SYMBOL, "BUY" if p["side"] == 1 else "SELL", p["entry_time"], exit_time, round(p["entry"], 2),
                 round(exit_price, 2), why, round(R, 3), round(pnl, 4), round(st["bal"], 4)])
    st["pos"] = None

for n, cfg in CFG.items():
    st = S[n]; p = st["pos"]
    if p:
        et = pd.Timestamp(p["entry_time"])
        sub = df[df.index >= et]
        done = False
        for ts, r in sub.iterrows():
            if p["side"] == 1:
                hit_sl = r["Low"] <= p["sl"]; hit_tp = r["High"] >= p["tp"]
            else:
                hit_sl = r["High"] >= p["sl"]; hit_tp = r["Low"] <= p["tp"]
            if hit_sl:
                close_trade(n, st, p, p["sl"], str(ts), "SL"); done = True; break
            if hit_tp:
                close_trade(n, st, p, p["tp"], str(ts), "TP"); done = True; break
        if not done and len(sub) > MAX_HOLD:
            close_trade(n, st, p, float(c.iloc[i]), str(df.index[i]), "TIME")
    if st["pos"] is None and st["bal"] > 1:
        sts = str(df.index[i])
        sg = SIG[n]()
        if sg != 0 and sts != st["last_sig"] and not pd.isna(atr.iloc[i]):
            e = float(df["Open"].iloc[-1]); sld = float(cfg["k"] * atr.iloc[i])
            risk_usd = st["bal"] * RISK
            units = risk_usd / sld
            liq_dist = e * (1 / LEV - 0.005)                  # distance to liquidation
            if liq_dist < sld * 1.2:                          # stop too close to liquidation: skip
                print(n, "skipped: leverage too high for stop"); continue
            max_units = st["bal"] * 0.95 * LEV / (e * (1 + FEE))   # margin cap
            units = min(units, max_units)
            risk_usd = units * sld                            # actual risk after cap
            st["pos"] = dict(side=int(sg), entry=e, units=units, sl=e - sg * sld, tp=e + sg * sld * cfg["rr"],
                             risk_usd=risk_usd, margin=units * e / LEV, entry_time=str(df.index[-1]))
            st["last_sig"] = sts
            print(n, "BUY" if sg == 1 else "SELL", round(e, 2))

new = not os.path.exists(TF)
with open(TF, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["strat","symbol","side","entry_time","exit_time","entry","exit","why","R","pnl_usd","balance"])
    w.writerows(rows)
json.dump(S, open(SF, "w"), indent=1)
print("done", {k: round(v["bal"], 4) for k, v in S.items()})

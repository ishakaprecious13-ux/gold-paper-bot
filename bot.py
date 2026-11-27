import json, os, csv
import numpy as np, pandas as pd, yfinance as yf

SPREAD, RISK = 0.20, 0.02
CFG = {"A": dict(k=2, rr=2), "B": dict(k=2, rr=1.5)}

df = yf.download("GC=F", period="5d", interval="5m", progress=False)
if df is None or len(df) < 300:
    raise SystemExit("not enough data (market closed?)")
df.columns = df.columns.get_level_values(0)
df = df.dropna()
c = df["Close"]
ma = c.rolling(20).mean(); mat = c.rolling(240).mean()
dl = c.diff()
g = dl.clip(lower=0).rolling(14).mean()
ls = (-dl.clip(upper=0)).rolling(14).mean()
rsi = 100 - 100 / (1 + g / ls)
tr = pd.concat([df["High"]-df["Low"], (df["High"]-c.shift()).abs(),
                (df["Low"]-c.shift()).abs()], axis=1).max(axis=1)
atr = tr.rolling(14).mean()
hh = df["High"].rolling(10).max().shift(1)
ll = df["Low"].rolling(10).min().shift(1)
i = -2  # last completed candle

def sig_A():
    if c.iloc[i] > ma.iloc[i] and rsi.iloc[i] > 55: return 1
    if c.iloc[i] < ma.iloc[i] and rsi.iloc[i] < 45: return -1
    return 0

def sig_B():
    s = 1 if c.iloc[i] > hh.iloc[i] else (-1 if c.iloc[i] < ll.iloc[i] else 0)
    if not (13 <= df.index[i].hour < 17): return 0
    if s == 1 and not c.iloc[i] > mat.iloc[i]: return 0
    if s == -1 and not c.iloc[i] < mat.iloc[i]: return 0
    return s

SIG = {"A": sig_A, "B": sig_B}
S = json.load(open("state.json")) if os.path.exists("state.json") else {}
for n in CFG:
    S.setdefault(n, {"pos": None, "last_sig": None, "bal": 1000.0})
rows = []

for n, cfg in CFG.items():
    st = S[n]; closed = False
    p = st["pos"]
    if p:
        et = pd.Timestamp(p["entry_time"])
        for ts, r in df[df.index >= et].iterrows():
            if p["side"] == 1:
                hit_sl = r["Low"] <= p["sl"]; hit_tp = r["High"] >= p["tp"]
            else:
                hit_sl = r["High"] >= p["sl"]; hit_tp = r["Low"] <= p["tp"]
            if hit_sl or hit_tp:
                out = -1.0 if hit_sl else cfg["rr"]
                R = out - SPREAD / p["sld"]
                st["bal"] *= 1 + RISK * R
                rows.append([n, p["side"], p["entry_time"], str(ts),
                             p["entry"], p["sl"], p["tp"], round(R, 3),
                             round(st["bal"], 2)])
                st["pos"] = None; closed = True
                break
    if st["pos"] is None and not closed:
        s = SIG[n]()
        sts = str(df.index[i])
        if s != 0 and sts != st["last_sig"] and not pd.isna(atr.iloc[i]):
            e = float(df["Open"].iloc[-1]); sld = float(cfg["k"] * atr.iloc[i])
            st["pos"] = dict(side=int(s), entry=e, sld=sld,
                             sl=e - s * sld, tp=e + s * sld * cfg["rr"],
                             entry_time=str(df.index[-1]))
            st["last_sig"] = sts
            print(n, "opened", "BUY" if s == 1 else "SELL", e)

new = not os.path.exists("trades.csv")
with open("trades.csv", "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["strat","side","entry_time","exit_time","entry","sl","tp","R","balance"])
    w.writerows(rows)
json.dump(S, open("state.json", "w"), indent=1)
print("done", {k: round(v["bal"], 2) for k, v in S.items()})

import json, os, csv
import numpy as np, pandas as pd, yfinance as yf

SPREAD, RISK = 0.20, 0.02
CFG = {"A": dict(k=2, rr=2), "B": dict(k=2, rr=1.5)}

df = yf.download("GC=F", period="7d", interval="5m", progress=False)
if df is None or len(df) < 300:
    raise SystemExit("not enough data (market closed?)")
df.columns = df.columns.get_level_values(0)
df = df.dropna()
c = df["Close"]
o, hi, lo = df["Open"].values, df["High"].values, df["Low"].values
ma = c.rolling(20).mean(); mat = c.rolling(240).mean()
dl = c.diff()
g = dl.clip(lower=0).rolling(14).mean()
ls = (-dl.clip(upper=0)).rolling(14).mean()
rsi = 100 - 100 / (1 + g / ls)
tr = pd.concat([df["High"]-df["Low"], (df["High"]-c.shift()).abs(),
                (df["Low"]-c.shift()).abs()], axis=1).max(axis=1)
atr = tr.rolling(14).mean().values
hh = df["High"].rolling(10).max().shift(1)
ll = df["Low"].rolling(10).min().shift(1)

sigA = np.where((c > ma) & (rsi > 55), 1, np.where((c < ma) & (rsi < 45), -1, 0))
raw = np.where(c > hh, 1, np.where(c < ll, -1, 0))
sess = (df.index.hour >= 13) & (df.index.hour < 17)
ok = sess & (((raw == 1) & (c > mat)) | ((raw == -1) & (c < mat)))
sigB = np.where(ok, raw, 0)
SIG = {"A": sigA, "B": sigB}

import strategies
LAB_SIG, LAB_CFG = strategies.lab(df)
SIG.update(LAB_SIG)
CFG.update(LAB_CFG)

SF, TF = "state.json", "trades.csv"
S = json.load(open(SF)) if os.path.exists(SF) else {}
for n in CFG:
    S.setdefault(n, {"pos": None, "bal": 1000.0})
rows = []
idx = df.index
N = len(df)

for name, cfg in CFG.items():
    st = S[name]
    if st.get("last_ts") is None:
        start = N - 2                       # first run: only the latest completed candle
    else:
        start = int(idx.searchsorted(pd.Timestamp(st["last_ts"]), side="right"))
    for j in range(start, N - 1):           # completed candles only, oldest first
        p = st["pos"]
        if p and idx[j] >= pd.Timestamp(p["entry_time"]):
            if p["side"] == 1:
                hit_sl = lo[j] <= p["sl"]; hit_tp = hi[j] >= p["tp"]
            else:
                hit_sl = hi[j] >= p["sl"]; hit_tp = lo[j] <= p["tp"]
            if hit_sl or hit_tp:
                out = -1.0 if hit_sl else cfg["rr"]
                R = out - SPREAD / p["sld"]
                st["bal"] *= 1 + RISK * R
                rows.append([name, p["side"], p["entry_time"], str(idx[j]),
                             round(p["entry"], 2), round(p["sl"], 2), round(p["tp"], 2),
                             round(R, 3), round(st["bal"], 2)])
                st["pos"] = None
        if st["pos"] is None:
            s = int(SIG[name][j])
            if s != 0 and not np.isnan(atr[j]):
                e = float(o[j + 1]); sld = float(cfg["k"] * atr[j])
                st["pos"] = dict(side=s, entry=e, sld=sld, sl=e - s * sld,
                                 tp=e + s * sld * cfg["rr"], entry_time=str(idx[j + 1]))
                print(name, "BUY" if s == 1 else "SELL", round(e, 2))
    st["last_ts"] = str(idx[N - 2])
    st.pop("last_sig", None)

new = not os.path.exists(TF)
with open(TF, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["strat","side","entry_time","exit_time","entry","sl","tp","R","balance"])
    w.writerows(rows)
json.dump(S, open(SF, "w"), indent=1)
print("done", {k: round(v["bal"], 2) for k, v in S.items()})

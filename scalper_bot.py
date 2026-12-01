import json, os, csv
import numpy as np, pandas as pd, yfinance as yf

START_BAL = 20.0
SPREAD = 0.20                       # gold spread in price points (assumption)
LEV_USED = 20                       # all positions of a basket together = balance x 20
TPS = [0.3, 0.4, 0.5, 0.6, 0.8]     # take-profit distance (points) of each position in a basket
STOP_PTS = 2.0                      # stop distance (points) for the STOP variants
MAX_BARS = {"SL": 15, "NS": 600}    # minutes before leftovers are closed
STOPOUT = 0.20                      # NOSTOP variants: liquidate all if equity <= 20% of balance at basket open

df = yf.download("GC=F", period="7d", interval="1m", progress=False)
if df is None or len(df) < 300:
    raise SystemExit("not enough data (market closed?)")
df.columns = df.columns.get_level_values(0)
df = df.dropna()
o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
oa, ha, la, ca = o.values, h.values, l.values, c.values
tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
atr = tr.rolling(14).mean()
rng = (h - l).replace(0, np.nan)

def mk(long, short):
    return np.where(long, 1, np.where(short, -1, 0))
brk = mk((c > h.rolling(5).max().shift()) & ((c - l) / rng > 0.75),
         (c < l.rolling(5).min().shift()) & ((h - c) / rng > 0.75))
e3, e8 = c.ewm(span=3, adjust=False).mean(), c.ewm(span=8, adjust=False).mean()
ema = mk((e3 > e8) & (e3.shift() <= e8.shift()), (e3 < e8) & (e3.shift() >= e8.shift()))
body = c - o
big = (body.abs() > 1.2 * atr) & (v > 2 * v.rolling(20).mean().shift())
vol = mk(big & (body > 0), big & (body < 0))
SIG = {}
for nm, s in (("BRK", brk), ("EMA", ema), ("VOL", vol)):
    SIG["SC_" + nm + "_SL"] = s
    SIG["SC_" + nm + "_NS"] = s

SF, TF = "scalper_state.json", "scalper_trades.csv"
S = json.load(open(SF)) if os.path.exists(SF) else {}
for n in SIG:
    S.setdefault(n, {"pos": [], "bal": START_BAL, "base": START_BAL, "bars": 0})
rows = []
idx = df.index
N = len(df)

def close_pos(name, st, p, price, t, why):
    pnl = p["side"] * (price - p["entry"]) * p["units"] - SPREAD * p["units"]
    st["bal"] = max(0.0, st["bal"] + pnl)
    rows.append([name, p["side"], p["entry_time"], str(t), round(p["entry"], 2), round(price, 2),
                 round(p["tp"], 2), why, round(pnl, 4), round(st["bal"], 4)])
    st["pos"].remove(p)

for name in SIG:
    st = S[name]; mode = name[-2:]
    if st.get("last_ts") is None:
        start = N - 2
    else:
        start = int(idx.searchsorted(pd.Timestamp(st["last_ts"]), side="right"))
    for j in range(start, N - 1):
        P = st["pos"]
        if P and idx[j] >= pd.Timestamp(P[0]["entry_time"]):
            st["bars"] += 1
            side = P[0]["side"]
            if mode == "NS":
                worst = la[j] if side == 1 else ha[j]
                unreal = sum(side * (worst - p["entry"]) * p["units"] - SPREAD * p["units"] for p in P)
                if st["bal"] + unreal <= STOPOUT * st["base"]:
                    for p in list(P): close_pos(name, st, p, worst, idx[j], "STOPOUT")
            for p in list(P):
                if mode == "SL":
                    sl = p["entry"] - side * STOP_PTS
                    if (la[j] <= sl) if side == 1 else (ha[j] >= sl):
                        close_pos(name, st, p, sl, idx[j], "SL"); continue
                tp = p["entry"] + side * p["tp"]
                if (ha[j] >= tp) if side == 1 else (la[j] <= tp):
                    close_pos(name, st, p, tp, idx[j], "TP")
            if P and st["bars"] > MAX_BARS[mode]:
                for p in list(P): close_pos(name, st, p, float(ca[j]), idx[j], "TIME")
            if not P: st["bars"] = 0
        if not st["pos"]:
            sg = int(SIG[name][j])
            if sg != 0 and st["bal"] > 1:
                e = float(oa[j + 1]); units = st["bal"] * LEV_USED / len(TPS) / e
                st["base"] = st["bal"]; st["bars"] = 0
                for tp in TPS:
                    st["pos"].append(dict(side=sg, entry=e, tp=tp, units=units, entry_time=str(idx[j + 1])))
                print(name, "BUY" if sg == 1 else "SELL", round(e, 2), "x", len(TPS))
    st["last_ts"] = str(idx[N - 2])

# ---- TWINS: paper copies of the MT5 bot rules (max 4 positions, stop on every trade, 0.5% risk each, 3% daily limit)
# TWIN = exact MT5 rules (3-4pm Nigeria time). TW_* = same rules but ALL DAY, to collect evidence faster.
TWINS = {
    "TWIN":       dict(w0=15, w1=16, sl=2.0, tp=1.5, sig=brk),
    "TW_ALL":     dict(w0=0, w1=24, sl=2.0, tp=1.5, sig=brk),
    "TW_ALL_SL1": dict(w0=0, w1=24, sl=1.0, tp=1.5, sig=brk),
    "TW_ALL_SL3": dict(w0=0, w1=24, sl=3.0, tp=1.5, sig=brk),
    "TW_ALL_TP3": dict(w0=0, w1=24, sl=2.0, tp=3.0, sig=brk),
    "TW_ALL_EMA": dict(w0=0, w1=24, sl=2.0, tp=1.5, sig=ema),
}
MAXPOS, RISK_PCT, DLIM = 4, 0.005, 0.03
for tname, cfg in TWINS.items():
    S.setdefault(tname, {"pos": [], "bal": START_BAL, "day": None, "day_eq": START_BAL, "halted": False})
    tw = S[tname]
    def in_win(ts, cfg=cfg):
        return cfg["w0"] <= (ts.hour + 1) % 24 < cfg["w1"]
    def tw_close(p, price, t, why, tw=tw, tname=tname, cfg=cfg):
        pnl = p["side"] * (price - p["entry"]) * p["units"] - SPREAD * p["units"]
        tw["bal"] = max(0.0, tw["bal"] + pnl)
        rows.append([tname, p["side"], p["entry_time"], str(t), round(p["entry"], 2), round(price, 2),
                     cfg["tp"], why, round(pnl, 4), round(tw["bal"], 4)])
        tw["pos"].remove(p)
    tstart = N - 2 if tw.get("last_ts") is None else int(idx.searchsorted(pd.Timestamp(tw["last_ts"]), side="right"))
    for j in range(tstart, N - 1):
        day = str(idx[j].date())
        if tw["day"] != day:
            tw["day"], tw["day_eq"], tw["halted"] = day, tw["bal"], False
        if tw["pos"] and not in_win(idx[j]):
            for p in list(tw["pos"]): tw_close(p, float(oa[j]), idx[j], "WINDOW")
        for p in list(tw["pos"]):
            if idx[j] < pd.Timestamp(p["entry_time"]): continue
            sl = p["entry"] - p["side"] * cfg["sl"]; tp = p["entry"] + p["side"] * cfg["tp"]
            if (la[j] <= sl) if p["side"] == 1 else (ha[j] >= sl): tw_close(p, sl, idx[j], "SL")
            elif (ha[j] >= tp) if p["side"] == 1 else (la[j] <= tp): tw_close(p, tp, idx[j], "TP")
        if tw["pos"]:
            eq = tw["bal"] + sum(p["side"] * (float(ca[j]) - p["entry"]) * p["units"] - SPREAD * p["units"] for p in tw["pos"])
            if eq <= tw["day_eq"] * (1 - DLIM):
                for p in list(tw["pos"]): tw_close(p, float(ca[j]), idx[j], "DAYLIMIT")
                tw["halted"] = True
        sg = int(cfg["sig"][j])
        if sg != 0 and not tw["halted"] and in_win(idx[j + 1]) and tw["bal"] > 1:
            same = all(p["side"] == sg for p in tw["pos"])
            if len(tw["pos"]) < MAXPOS and same:
                e = float(oa[j + 1]); units = tw["bal"] * RISK_PCT / cfg["sl"]
                tw["pos"].append(dict(side=sg, entry=e, units=units, tp=cfg["tp"], entry_time=str(idx[j + 1])))
                print(tname, "BUY" if sg == 1 else "SELL", round(e, 2))
    tw["last_ts"] = str(idx[N - 2])

new = not os.path.exists(TF)
with open(TF, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["strat","side","entry_time","exit_time","entry","exit","tp_pts","why","pnl_usd","balance"])
    w.writerows(rows)
json.dump(S, open(SF, "w"), indent=1)
print("done", {k: round(x["bal"], 3) for k, x in S.items()})

"""Position-level sim: what do exits look like (win rate / payoff in THB per 900k slot)?
Also test: take-profit closing whole lots at +3%, and a stop at -10%."""
import glob, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
C = pd.DataFrame({os.path.basename(f)[:-4]: pd.read_csv(f, parse_dates=["Date"]).set_index("Date")["Close"]
                  for f in glob.glob("marketInfo/daily_history/*.csv")}).sort_index()
idx = C.pop("SET50"); ret = C.pct_change()
SLOT = 900_000; FEE = 0.00168  # per side, excl. slippage (~1 tick each side)

def score(sma=100, vol=60, wt=0.5, wv=1.0):
    return wt * (C / C.rolling(sma).mean() - 1).rank(axis=1, pct=True) + wv * (-ret.rolling(vol).std()).rank(axis=1, pct=True)

def sim(k=10, exit_rank=18, exit_losing=30, tp=None, tp_frac=1/3, sl=0.10, start="2024-06-01"):
    s = score().loc[start:]
    held = {}  # sym -> [cost, value]  (value scaled to SLOT at entry)
    trips = []
    days = list(s.index)
    for i, day in enumerate(days[:-1]):
        nxt = days[i+1]
        r = s.loc[day].dropna().rank(ascending=False)
        # 1) exits by rank (decided from closes up to `day`, executed at next open ~ use next close as proxy)
        for sym in list(held):
            cost, val = held[sym]
            losing = C.loc[day, sym] < cost
            lim = exit_losing if losing else exit_rank
            if sym not in r or r[sym] > lim:
                px = C.loc[nxt, sym]
                pnl = val * (px / cost - 1) - val * FEE * 2
                trips.append(("exit", pnl)); del held[sym]
        # 2) entries
        for sym in r.sort_values().index:
            if len(held) >= k: break
            if sym in held: continue
            held[sym] = [C.loc[nxt, sym], SLOT]
        # 3) intraday-ish tp/sl using next close
        for sym in list(held):
            cost, val = held[sym]
            px = C.loc[nxt, sym]
            if px <= cost * (1 - sl):
                trips.append(("stop", val * (px / cost - 1) - val * FEE * 2)); del held[sym]
            elif tp and px >= cost * (1 + tp):
                part = val * tp_frac
                trips.append(("tp", part * (px / cost - 1) - part * FEE * 2))
                held[sym] = [cost, val - part]  # remaining lots; re-top-up next day at new price
                held[sym + "_topup"] = [px, part]  # new lot at current price
                # merge key hack: treat topup lot as separate position with same symbol rank
        # clean topup keys: map back into base symbol rank check
        for key in [k_ for k_ in held if k_.endswith("_topup")]:
            base = key[:-6]
            if base in held:
                c1, v1 = held[base]; c2, v2 = held[key]
                held[base] = [(c1 * v1 + c2 * v2) / (v1 + v2), v1 + v2]
            else:
                held[base] = held[key]
            del held[key]
    t = pd.DataFrame(trips, columns=["kind", "pnl"])
    wins = (t.pnl > 0).mean() if len(t) else float("nan")
    print(f"tp={tp} sl={sl}: trips {len(t):3d} ({t.kind.value_counts().to_dict()})  win {wins:.0%}  "
          f"payoff {t.pnl.mean():8.0f}  median {t.pnl.median():8.0f}  sum {t.pnl.sum():9.0f}  "
          f"exit-only win {(t[t.kind=='exit'].pnl>0).mean():.0%} payoff {t[t.kind=='exit'].pnl.mean():.0f}")
    return t

sim(tp=None)
sim(tp=0.03)
sim(tp=0.05)
sim(tp=0.03, sl=0.07)
sim(tp=0.03, exit_losing=18)
print("days simulated:", len(C.loc['2024-06-01':]))

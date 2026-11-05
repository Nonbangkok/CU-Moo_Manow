"""Simulate the composite basket daily (close-to-close, cost per swap) and
check the competition criteria on every rolling window of W trading days:
  portfolio maxDD < 1.5 * benchmark maxDD  (benchmark = equal-weight universe proxy or SET50 if present)
Variants: baseline, sector cap, index trend filter (exposure 0.9 -> 0.5).
"""
import glob, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
C = pd.DataFrame({os.path.basename(f)[:-4]: pd.read_csv(f, parse_dates=["Date"]).set_index("Date")["Close"]
                  for f in glob.glob("marketInfo/daily_history/*.csv")}).sort_index()
sect = pd.read_csv("marketInfo/symbolSET50/Symbol_SET50.csv", encoding="utf-8-sig")
sect.columns = [c.strip() for c in sect.columns]
SECTOR = dict(zip(sect.Symbol, sect.Sector))
idx = C.pop("SET50") if "SET50" in C else None
ret = C.pct_change(); fwd = ret.shift(-1)
COST = 0.0055
if idx is not None:
    bench_fwd = idx.pct_change().shift(-1)
else:
    bench_fwd = fwd.mean(axis=1)

def score(sma=100, vol=60, wt=0.5, wv=1.0):
    trend = (C / C.rolling(sma).mean() - 1).rank(axis=1, pct=True)
    lowvol = (-ret.rolling(vol).std()).rank(axis=1, pct=True)
    return wt * trend + wv * lowvol

def run(sc, k=10, exit_rank=18, start="2024-06-01", sector_cap=None, expo=None, base_expo=0.9):
    s = sc.loc[start:]; f = fwd.loc[start:]
    held = set(); navs = []
    nav = 1.0
    for day in s.index:
        r = s.loc[day].dropna().rank(ascending=False)
        keep = {x for x in held if x in r and r[x] <= exit_rank}
        for x in r.sort_values().index:
            if len(keep) >= k: break
            if x in keep: continue
            if sector_cap and sum(SECTOR.get(y) == SECTOR.get(x) for y in keep) >= sector_cap: continue
            keep.add(x)
        changed = len(keep ^ held) / 2 / k
        held = keep
        e = base_expo if expo is None else expo.get(day, base_expo)
        day_ret = f.loc[day, list(held)].mean() if held else 0.0
        if np.isnan(day_ret): day_ret = 0.0
        nav *= 1 + e * day_ret - changed * COST * e
        navs.append(nav)
    return pd.Series(navs, index=s.index)

def window_stats(navs, W=20):
    b = (1 + bench_fwd.loc[navs.index].fillna(0)).cumprod()
    rows = []
    for i in range(0, len(navs) - W):
        p = navs.iloc[i:i+W]; q = b.iloc[i:i+W]
        pdd = (1 - p / p.cummax()).max() * 100
        bdd = (1 - q / q.cummax()).max() * 100
        pr = p.iloc[-1] / p.iloc[0] - 1; br = q.iloc[-1] / q.iloc[0] - 1
        rows.append((pdd, bdd, pdd < 1.5 * bdd, pr - br, pr))
    d = pd.DataFrame(rows, columns=["pdd", "bdd", "pass", "excess", "ret"])
    return d

def report(name, navs):
    daily = navs.pct_change().dropna()
    for W in (20, 40):
        d = window_stats(navs, W)
        print(f"{name:28s} W={W:2d} passDD {d['pass'].mean():5.1%}  excess>0 {(d.excess>0).mean():5.1%}  "
              f"med pdd {d.pdd.median():.2f} med bdd {d.bdd.median():.2f}  sharpe {daily.mean()/daily.std()*np.sqrt(245):.2f}  "
              f"tot {navs.iloc[-1]-1:.3f}")

sc = score()
base = run(sc)
report("baseline K10 ex18 e0.9", base)
report("K8 ex15", run(sc, k=8, exit_rank=15))
report("sector cap 2", run(sc, sector_cap=2))
report("sector cap 3", run(sc, sector_cap=3))
# index filter: when index (or EW proxy) below its SMA50 -> exposure 0.5
proxy = idx if idx is not None else (1 + fwd.mean(axis=1).shift(1).fillna(0)).cumprod()
below = proxy < proxy.rolling(50).mean()
expo = below.map({True: 0.5, False: 0.9})
report("idx<SMA50 -> expo 0.5", run(sc, expo=expo))
below20 = proxy < proxy.rolling(20).mean()
report("idx<SMA20 -> expo 0.5", run(sc, expo=below20.map({True: 0.5, False: 0.9})))
report("sector cap 2 + idx50", run(sc, sector_cap=2, expo=expo))
# beta of basket vs bench
d = base.pct_change().dropna(); b = bench_fwd.loc[base.index].shift(1).dropna()
j = pd.concat([d, b], axis=1).dropna()
print("beta vs bench:", np.polyfit(j.iloc[:,1], j.iloc[:,0], 1)[0].round(3), "corr", j.corr().iloc[0,1].round(3))
print("bench source:", "SET50 index" if idx is not None else "EW proxy")

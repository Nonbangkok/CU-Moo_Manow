"""Composite trend + low-vol ranking with hysteresis (buy top K, keep while rank <= exit_rank).

Mirrors what the live strategy can do: signal from closes up to yesterday,
rebalance once a day, ~0.55% cost per full buy+sell of a position.
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

C = pd.DataFrame({os.path.basename(f)[:-4]: pd.read_csv(f, parse_dates=["Date"]).set_index("Date")["Close"]
                  for f in glob.glob("marketInfo/daily_history/*.csv")}).sort_index()
ret = C.pct_change()
fwd = ret.shift(-1)
COST = 0.0055


def composite(sma=50, vol=60, w_trend=1.0, w_vol=1.0):
    trend = (C / C.rolling(sma).mean() - 1).rank(axis=1, pct=True)
    lowvol = (-ret.rolling(vol).std()).rank(axis=1, pct=True)
    return w_trend * trend + w_vol * lowvol


def run(score, k, exit_rank, start="2024-01-01", trend_filter=None):
    s = score.loc[start:]
    f = fwd.loc[start:]
    held = set()
    nav, navs, turnovers = 1.0, [], []
    for day in s.index:
        r = s.loc[day].dropna().rank(ascending=False)
        if trend_filter is not None:
            ok = trend_filter.loc[day]
        else:
            ok = pd.Series(True, index=r.index)
        keep = {x for x in held if x in r and r[x] <= exit_rank and ok.get(x, False)}
        for x in r.sort_values().index:
            if len(keep) >= k:
                break
            if ok.get(x, False):
                keep.add(x)
        changed = len(keep ^ held) / 2 / max(k, 1)
        held = keep
        day_ret = f.loc[day, list(held)].mean() if held else 0.0
        if np.isnan(day_ret):
            day_ret = 0.0
        nav *= 1 + day_ret - changed * COST
        navs.append(nav)
        turnovers.append(changed)
    navs = pd.Series(navs, index=s.index)
    daily = navs.pct_change().dropna()
    dd = (navs / navs.cummax() - 1).min()
    return navs.iloc[-1] - 1, daily.mean() / daily.std() * np.sqrt(245), dd, np.mean(turnovers)


above = C > C.rolling(50).mean()
rows = []
for sma in (50, 100):
    for wt, wv in ((1, 1), (1, 0.5), (0.5, 1)):
        sc = composite(sma=sma, w_trend=wt, w_vol=wv)
        for k, ex in ((8, 15), (10, 18), (12, 20), (15, 25)):
            for start in ("2024-01-01", "2026-04-01"):
                tot, sh, dd, to = run(sc, k, ex, start=start)
                rows.append((sma, wt, wv, k, ex, start, tot, sh, dd, to))
df = pd.DataFrame(rows, columns=["sma", "wT", "wV", "K", "exit", "start", "total", "sharpe", "maxdd", "turn"])
pd.set_option("display.width", 200)
fmt = lambda x: f"{x:.3f}"
for start in ("2024-01-01", "2026-04-01"):
    print(f"\n=== from {start}")
    print(df[df.start == start].sort_values("sharpe", ascending=False).head(10).to_string(index=False, float_format=fmt))

ew = fwd.loc["2024-01-01":].mean(axis=1)
n = (1 + ew).cumprod()
print(f"\nEW benchmark from 2024: total {n.iloc[-1]-1:.3f} sharpe {ew.mean()/ew.std()*np.sqrt(245):.2f} dd {(n/n.cummax()-1).min():.3f}")
ew = fwd.loc["2026-04-01":].mean(axis=1)
n = (1 + ew).cumprod()
print(f"EW benchmark from 2026-04: total {n.iloc[-1]-1:.3f} sharpe {ew.mean()/ew.std()*np.sqrt(245):.2f} dd {(n/n.cummax()-1).min():.3f}")

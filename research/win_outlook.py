"""Statistical outlook for 23-27 Nov 2026: what SET50 and the hardest-hit names did after set-ups like today's.
Uses the engine's daily history (2023-09 .. 2026-11-06) plus the 9-20 Nov closes from set.or.th."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import bt, win_search as w
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
pd.set_option("display.width", 250)
C, O, H, L, V, IDX = bt.load()
N = 5

# ---- index series extended to 20 Nov
idx = IDX.copy()
for d, v in zip(w.ALLD, w.BENCH):
    idx.loc[pd.Timestamp(d)] = v
idx = idx.sort_index()
r = idx.pct_change()
fwd = idx.shift(-N) / idx - 1
def stats(mask, label):
    x = fwd[mask].dropna() * 100
    if len(x) == 0: print(f"{label:58s} n 0"); return None
    eff = max(1, int(len(x) / 3))
    print(f"{label:58s} n {len(x):3d}  mean {x.mean():+5.2f}  median {x.median():+5.2f}  sd {x.std():4.2f}  P(>0) {(x > 0).mean():.2f}  "
          f"P(>=+0.5) {(x >= 0.5).mean():.2f}  P(>=+1) {(x >= 1).mean():.2f}  P(>=+2) {(x >= 2).mean():.2f}  P(<=-1) {(x <= -1).mean():.2f}  P(<=-2) {(x <= -2).mean():.2f}")
    return x
print("SET50 forward 5-day return (%), engine history 2023-09..2026-11")
r4 = idx / idx.shift(4) - 1; r1 = r; r10 = idx / idx.shift(10) - 1
lo20 = idx <= idx.rolling(20).min(); ma50 = idx.rolling(50).mean(); ma200 = idx.rolling(200).mean()
vol20 = r.rolling(20).std() * 100
print(f"today: 4-day {r4.iloc[-1] * 100:+.2f}%  1-day {r1.iloc[-1] * 100:+.2f}%  10-day {r10.iloc[-1] * 100:+.2f}%  20-day low {bool(lo20.iloc[-1])}  "
      f"vs MA50 {(idx.iloc[-1] / ma50.iloc[-1] - 1) * 100:+.2f}%  vs MA200 {(idx.iloc[-1] / ma200.iloc[-1] - 1) * 100:+.2f}%  20d vol {vol20.iloc[-1]:.2f}%/day")
print(f"  high since 2023-09: {idx.max():.2f} on {idx.idxmax().date()}  today vs that high {(idx.iloc[-1] / idx.max() - 1) * 100:+.1f}%  "
      f"low last 60d {idx.iloc[-60:].min():.2f}  low last 120d {idx.iloc[-120:].min():.2f}")
all_ = pd.Series(True, index=idx.index)
stats(all_, "all days")
stats(idx.index >= pd.Timestamp("2025-11-20"), "last 12 months")
stats(r4 <= -0.03, "after a 4-day fall of 3% or more")
stats(r4 <= -0.025, "after a 4-day fall of 2.5% or more")
stats((r4 <= -0.025) & (r1 <= -0.008), "  ... and the last day down 0.8% or more")
stats(r1 <= -0.012, "after a 1-day fall of 1.2% or more")
stats(lo20, "close at a 20-day low")
stats(lo20 & (idx > ma200), "20-day low while above the 200-day average")
stats(lo20 & (idx < ma50) & (idx > ma200), "20-day low, below MA50, above MA200 (today)")
stats((r4 <= -0.025) & (idx > ma200), "4-day fall >= 2.5% while above MA200")
stats((r4 <= -0.025) & (idx < ma200), "4-day fall >= 2.5% while below MA200")
stats(r10 <= -0.03, "after a 10-day fall of 3% or more")
dow = pd.Series(idx.index.dayofweek, index=idx.index)
stats(dow == 4, "from a Friday close (the coming week)")
stats((dow == 4) & (r1 < -0.005), "from a Friday close after a down Friday (>0.5%)")
mon = pd.Series(idx.index.month, index=idx.index); dom = pd.Series(idx.index.day, index=idx.index)
stats((mon == 11) & (dom >= 18) & (dom <= 24), "from 18-24 Nov closes (2023-2025)")

# ---- names: what the hardest-hit do next (excess over beta x index)
print("\nNames: forward 5-day return in excess of beta x index (%), all 48 names, 2023-09..2026-11-06")
R = C.pct_change(fill_method=None); Mi = IDX.pct_change()
beta = pd.Series(w.BETA, index=w.SYMS)
c4 = C / C.shift(4) - 1; c20 = C / C.shift(20) - 1; c120 = C / C.shift(120) - 1
f5 = C.shift(-N) / C - 1; m5 = IDX.shift(-N) / IDX - 1
ex5 = f5.sub(m5, axis=0).copy()
ex5 = f5 - np.outer(m5.values, beta.values)
x4 = c4 - np.outer((IDX / IDX.shift(4) - 1).values, beta.values)
def ev(mask, label):
    v = ex5.values[mask.values & ~np.isnan(ex5.values)] * 100
    raw = f5.values[mask.values & ~np.isnan(f5.values)] * 100
    if len(v) == 0: print(f"{label:62s} n 0"); return
    print(f"{label:62s} n {len(v):4d}  excess mean {v.mean():+5.2f} median {np.median(v):+5.2f}  P(>0) {(v > 0).mean():.2f}  raw mean {raw.mean():+5.2f}  raw P(>=+3%) {(raw >= 3).mean():.2f}  raw P(<=-3%) {(raw <= -3).mean():.2f}")
ev(c4 <= -0.07, "4-day return <= -7%")
ev(x4 <= -0.05, "4-day return 5% or more below beta x index")
ev((c4 <= -0.07) & (c20 <= -0.12), "4-day <= -7% and 20-day <= -12%")
ev((c4 <= -0.05) & (c120 <= -0.30), "4-day <= -5% and 120-day <= -30% (a falling name, like DELTA)")
ev((R <= -0.04), "1-day return <= -4%")
ev((R <= -0.04) & (c20 <= -0.10), "1-day <= -4% and 20-day <= -10%")
ev(c120 <= -0.30, "120-day return <= -30% (any day)")
ev(c120 >= 0.30, "120-day return >= +30% (any day)")
d = C["DELTA"]; fd = (d.shift(-N) / d - 1) * 100; rd = d.pct_change()
for lab, m in (("DELTA all days", rd.notna()), ("DELTA after a day <= -4%", rd <= -0.04), ("DELTA after 4-day <= -7%", (d / d.shift(4) - 1) <= -0.07),
               ("DELTA last 126 days", pd.Series(d.index >= d.index[-126], index=d.index)), ("DELTA after 4-day <= -7%, last 250 days", ((d / d.shift(4) - 1) <= -0.07) & (d.index >= d.index[-250]))):
    x = fd[m].dropna()
    print(f"{lab:42s} n {len(x):3d}  mean {x.mean():+5.2f} median {x.median():+5.2f} sd {x.std():4.2f}  P(>=+3%) {(x >= 3).mean():.2f}  P(>=+5%) {(x >= 5).mean():.2f}  P(<=-3%) {(x <= -3).mean():.2f}  P(<=-5%) {(x <= -5).mean():.2f}")
# max close within 5 days (the lock rule looks at closes)
mx = pd.concat([d.shift(-k) for k in range(1, N + 1)], axis=1).max(axis=1) / d - 1
print(f"DELTA: P(some close in the next 5 days >= +3%) {(mx.dropna() >= 0.03).mean():.2f}   >= +4% {(mx.dropna() >= 0.04).mean():.2f}   >= +5% {(mx.dropna() >= 0.05).mean():.2f}"
      f"   last 250 days: >= +3% {(mx.dropna().iloc[-250:] >= 0.03).mean():.2f}  >= +4% {(mx.dropna().iloc[-250:] >= 0.04).mean():.2f}")
print("\nrecent closes: DELTA", w.REC["DELTA"].round(1).tolist())
print("4-day return by name (16->20 Nov), worst 12:", (w.REC.iloc[-1] / w.REC.iloc[-5] - 1).sort_values().head(12).mul(100).round(1).to_dict())

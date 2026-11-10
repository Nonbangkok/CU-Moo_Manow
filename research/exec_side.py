"""Execution timing under the engine's fill rule (market IOC fills at last price -/+ one price step,
at most the tick's volume). The last trade alternates between bid and ask, so a sell placed when
the last price is the upper of the two recent price levels gets one step more than a sell placed
on the lower level. Measures, on the September tapes, the average net sell / buy price of a
900k-baht order worked from 10:00 (sells) or 10:10 (buys) under three rules:
  any    : act on every Nth tick whatever the price (what the strategy does now, N = 20)
  side   : act only when the last price is on the favourable level (upper for sells, lower for buys)
  side+  : same, but after `patience` minutes act on any tick (never left unfilled)
Prices are reported in basis points against the 10:00-11:00 VWAP of the symbol (higher = better for
sells, lower = better for buys)."""
import os, sys, glob
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
TICKS = ((2, 0.01), (5, 0.02), (10, 0.05), (25, 0.10), (100, 0.25), (200, 0.50), (400, 1.00), (1e12, 2.00))
step = lambda p: next(t for b, t in TICKS if p < b)
SYMS = ["ADVANC", "CPN", "BBL", "KBANK", "SCB", "MINT", "EGCO", "BH", "TISCO", "GULF", "PTT", "DELTA", "BDMS", "CPALL", "OR", "AOT"]

def work(px, vol, clk, side, rule, every, value=900_000, start="10:00", patience=20):
    """Returns (avg fill price, filled fraction, minutes to finish)."""
    want = int(value / px[0]) // 100 * 100; left = want; cash = 0.0
    prev = None; level = 0  # +1 last price on the upper level, -1 lower
    n = 0; t0 = None; done_at = None
    for p, v, c in zip(px, vol, clk):
        if prev is not None and p != prev: level = 1 if p > prev else -1
        prev = p
        if c < start or left <= 0: continue
        if t0 is None: t0 = c
        mins = (int(c[:2]) - int(t0[:2])) * 60 + int(c[3:5]) - int(t0[3:5])
        good = level == (1 if side == "Sell" else -1)
        if rule == "any":
            n += 1
            if n % every: continue
        elif rule == "side":
            if not good: continue
            n += 1
            if n % every: continue
        else:  # side+
            if not good and mins < patience: continue
            n += 1
            if n % every: continue
        q = min(left, int(v) // 100 * 100)
        if q <= 0: continue
        fill = p - step(p) if side == "Sell" else p + step(p)
        cash += q * fill; left -= q
        if left <= 0: done_at = mins
    filled = want - left
    return (cash / filled if filled else np.nan), filled / want, done_at

rows = []
for f in sorted(glob.glob("marketInfo/ticks/*.csv")):
    d = pd.read_csv(f); d = d[~d.Flag.isin(["OPEN1_E", "OPEN2_E", "ATC"])]
    d["clk"] = d.TradeDateTime.str[11:16]
    d = d[((d.clk >= "10:00") & (d.clk < "12:28")) | ((d.clk >= "14:02") & (d.clk < "16:25"))]
    for s, g in d.groupby("ShareCode"):
        if s not in SYMS: continue
        px, vol, clk = g.LastPrice.values, g.Volume.values, g.clk.values
        m = (g.clk >= "10:00") & (g.clk < "11:00")
        vwap = (g.LastPrice[m] * g.Volume[m]).sum() / g.Volume[m].sum()
        for side, start in (("Sell", "10:00"), ("Buy", "10:10")):
            for rule, every in (("any", 20), ("any", 1), ("side", 1), ("side", 3), ("side+", 1), ("side+", 3)):
                p, fr, mins = work(px, vol, clk, side, rule, every, start=start)
                rows.append(dict(day=os.path.basename(f)[:-4], sym=s, side=side, rule=f"{rule}/{every}", bps=(p / vwap - 1) * 1e4,
                                 tick_bps=step(vwap) / vwap * 1e4, filled=fr, mins=mins))
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
out = df.groupby(["side", "rule"]).agg(bps=("bps", "mean"), bps_med=("bps", "median"), tick_bps=("tick_bps", "mean"),
                                       filled=("filled", "mean"), unfinished=("mins", lambda x: x.isna().mean()), mins=("mins", "median")).round(2)
print(out.to_string())
print("\nper symbol, improvement of side+/1 over any/20 (bps; positive = better):")
pv = df.pivot_table(index=["sym", "side"], columns="rule", values="bps")
imp = (pv["side+/1"] - pv["any/20"]).unstack(); imp["Buy"] = -imp["Buy"]
print(imp.round(1).to_string())

print("\nper day, improvement of side+/1 over any/20 (bps, mean over symbols; positive = better), and the worst single symbol-day:")
pd_ = df.pivot_table(index=["day", "sym", "side"], columns="rule", values="bps")
d1 = (pd_["side+/1"] - pd_["any/20"]).unstack(); d1["Buy"] = -d1["Buy"]
print(d1.groupby("day").mean().round(1).T.to_string())
print("share of symbol-days better: sell %.0f%%  buy %.0f%%   worst sell %.0f bps  worst buy %.0f bps   5th pct sell %.0f buy %.0f" % (
    (d1.Sell > 0).mean() * 100, (d1.Buy > 0).mean() * 100, d1.Sell.min(), d1.Buy.min(), d1.Sell.quantile(.05), d1.Buy.quantile(.05)))

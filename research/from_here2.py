"""Replay from the latest official portfolio (holdings.csv / results.csv) instead of the hard-coded
2026-11-06 state in from_here.py. Reuses from_here.simulate by overriding its module globals.
Usage: python research/from_here2.py [days_left]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import from_here as fh
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
h = pd.read_csv("holdings.csv"); day = h["Daily Ticks Time"].max(); h = h[h["Daily Ticks Time"] == day]
r = pd.read_csv("results.csv"); last = r.iloc[-1]
fh.HOLD = {x.Symbol: (int(x["Actual Volume"]), float(x["Average Cost"])) for _, x in h.iterrows()}
fh.PX0 = {x.Symbol: float(x["Market Price"]) for _, x in h.iterrows()}
fh.CASH0 = float(last["Cash Balance"]); fh.PEAK = float(last["Max NAV"])
idx = pd.read_csv("marketInfo/daily_history/SET50.csv"); idx["Date"] = idx["Date"].astype(str)
bench = list(idx[idx.Date >= "2026-11-02"].Close)
extra = {"2026-11-09": 1003.04}  # closes not yet in daily_history
for d, c in extra.items():
    if d > idx.Date.max() and d <= day: bench.append(c)
fh.BENCH0 = bench
n_days = len(r); fh.EXPO_DONE = [float(last["Average Portfolio Exposure"])] * n_days
fh.CUSHION0 = float(last["Expected Payoff"]) * int(last["Total Round-Trip"])
fh.DAYS_LEFT = int(sys.argv[1]) if len(sys.argv) > 1 else 20 - n_days
fh.nav0 = fh.CASH0 + sum(sh * fh.PX0[s] for s, (sh, c) in fh.HOLD.items())
print(f"state {day}: NAV {fh.nav0:,.0f} cash {fh.CASH0:,.0f} peak {fh.PEAK:,.0f} cushion {fh.CUSHION0:,.0f} "
      f"bench {fh.BENCH0[0]} -> {fh.BENCH0[-1]} ({len(fh.BENCH0)} days) expo so far {fh.EXPO_DONE[0]:.3f} x {n_days}  days left {fh.DAYS_LEFT}")
out = []
variants = [("hold as is", "hold", (), 0), ("v3 rules (no TP: cushion > 10k)", "v3", (), 10_000), ("v3 + TP until 40k", "v3", (), 40_000),
            ("v3 + add OR/CPALL/BDMS", "v3", ("OR", "CPALL", "BDMS"), 10_000), ("all cash", "cash", (), 0)]
for name, rule, add, tpu in variants:
    df = fh.run(rule, add, tp_until=tpu)
    for label, d in (("all paths", df), ("since 2026-05", df.iloc[-130:])):
        q = d.excess.quantile
        out.append(dict(variant=name, paths=label, n=len(d), excess_mean=d.excess.mean(), excess_med=d.excess.median(), q10=q(.1), q90=q(.9),
                        p_excess_gt0=(d.excess > 0).mean(), ret_mean=d.ret.mean(), p_ret_ge0=(d.ret >= 0).mean(),
                        pass_mdd=(d.pmdd < 1.5 * d.bmdd).mean(), pass_expo=(d.expo >= 0.5).mean(), pass_ep=(d.cushion > 0).mean(),
                        best_alpha=((d.pmdd < 1.5 * d.bmdd) & (d.expo >= 0.5) & (d.cushion > 0) & (d.excess >= 0) & (d.ret >= 0)).mean(),
                        guard=(d.guard > 0).mean(), tp=d.tp.mean()))
pd.set_option("display.width", 260)
d = pd.DataFrame(out)
fmt = {c: "{:.2f}".format for c in ["excess_mean", "excess_med", "q10", "q90", "ret_mean", "tp"]}
fmt.update({c: "{:.0%}".format for c in ["p_excess_gt0", "p_ret_ge0", "pass_mdd", "pass_expo", "pass_ep", "best_alpha", "guard"]})
print(d.to_string(index=False, formatters=fmt))

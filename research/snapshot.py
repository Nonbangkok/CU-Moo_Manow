"""Universe snapshot as of the last close: cost of trading, momentum, vol, beta, trend, liquidity."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
import bt, rules as R
C, O, H, L, V, IDX = bt.load()
comp = pd.read_csv("research/data/set50_composition_2026-11-06.csv").set_index("symbol")
r = C.pct_change(fill_method=None); m = IDX.pct_change()
last = C.iloc[-1]
rows = []
for s in C.columns:
    p = last[s]
    if not p > 0: continue
    t_old, t_new = bt.tick(p, "2026-11-09"), bt.tick(p, "2026-11-16")
    hist = C[s].dropna()
    rows.append(dict(sym=s, price=p, tick_old=f"{t_old/p*100:.2f}%", tick_new=f"{t_new/p*100:.2f}%",
        rt_cost_new=f"{(2*t_new/p+2*bt.FEE)*100:.2f}%",
        r1=r[s].iloc[-1]*100, r5=(p/C[s].iloc[-6]-1)*100, r20=(p/C[s].iloc[-21]-1)*100, r60=(p/C[s].iloc[-61]-1)*100,
        vol60=r[s].iloc[-60:].std()*100, beta60=r[s].iloc[-60:].cov(m.iloc[-60:])/m.iloc[-60:].var(),
        sma100=(p/C[s].iloc[-100:].mean()-1)*100, sma20=(p/C[s].iloc[-20:].mean()-1)*100,
        hi52=(p/comp.loc[s,"high52"]-1)*100 if s in comp.index else np.nan,
        val_mB=(C[s]*V[s]).iloc[-20:].mean()/1e6, sector=comp.loc[s,"sector"] if s in comp.index else "",
        divy=comp.loc[s,"divYield"] if s in comp.index else np.nan))
df = pd.DataFrame(rows).set_index("sym")
tl = R.composite([(0.5, R.trend(100)), (1.0, R.lowvol(60))])(C, IDX).iloc[-1]
df["tl_rank"] = tl.rank(ascending=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
print("as of", C.index[-1].date(), " SET50", IDX.iloc[-1], " idx r1 %.2f r5 %.2f r20 %.2f r60 %.2f  idx/sma100 %.2f%% idx/sma200 %.2f%%" % (
    m.iloc[-1]*100, (IDX.iloc[-1]/IDX.iloc[-6]-1)*100, (IDX.iloc[-1]/IDX.iloc[-21]-1)*100, (IDX.iloc[-1]/IDX.iloc[-61]-1)*100,
    (IDX.iloc[-1]/IDX.iloc[-100:].mean()-1)*100, (IDX.iloc[-1]/IDX.iloc[-200:].mean()-1)*100))
print(df.sort_values("tl_rank").round(2).to_string())

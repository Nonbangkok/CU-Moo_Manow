"""Quick cross-sectional signal research on marketInfo/daily_history (SET50).

For each signal: each day rank stocks, hold top-K equally for the next day
(close-to-close), compare with equal-weight all-stocks and the SET50 index.
Costs: a turnover charge of ~0.55% per full round of buy+sell (fees+slippage).
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

closes, opens, vols = {}, {}, {}
for f in glob.glob("marketInfo/daily_history/*.csv"):
    sym = os.path.basename(f)[:-4]
    d = pd.read_csv(f, parse_dates=["Date"]).set_index("Date")
    closes[sym], opens[sym], vols[sym] = d["Close"], d["Open"], d["Close"] * d["Volume"]
C = pd.DataFrame(closes).sort_index()
O = pd.DataFrame(opens).sort_index()
V = pd.DataFrame(vols).sort_index()
idx = pd.read_csv("marketInfo/benchmark/SET50.csv")
print("symbols", C.shape[1], "days", C.shape[0], C.index[0].date(), "->", C.index[-1].date())
print("benchmark cols", list(idx.columns), len(idx))

ret = C.pct_change()
fwd = ret.shift(-1)  # next day's close-to-close return
COST = 0.0055

signals = {
    "mom20": C / C.shift(20) - 1,
    "mom60": C / C.shift(60) - 1,
    "mom120_skip5": C.shift(5) / C.shift(120) - 1,
    "rev1": -ret,
    "rev5": -(C / C.shift(5) - 1),
    "lowvol20": -ret.rolling(20).std(),
    "lowvol60": -ret.rolling(60).std(),
    "trend_above_sma50": (C / C.rolling(50).mean() - 1),
    "mom60_lowvol": (C / C.shift(60) - 1).rank(axis=1) + (-ret.rolling(60).std()).rank(axis=1),
}


def evaluate(sig, k, hold=1, start="2024-01-01"):
    s = sig.loc[start:]
    f = fwd.loc[start:]
    rank = s.rank(axis=1, ascending=False)
    pos = (rank <= k).astype(float)
    # rebalance only every `hold` days
    pos = pos.iloc[::hold].reindex(pos.index).ffill()
    w = pos.div(pos.sum(axis=1), axis=0)
    gross = (w * f).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(1) / 2
    net = gross - turnover * COST
    nav = (1 + net).cumprod()
    dd = (nav / nav.cummax() - 1).min()
    ann = net.mean() * 245
    sharpe = net.mean() / net.std() * np.sqrt(245)
    return ann, sharpe, dd, turnover.mean()


ew = fwd.loc["2024-01-01":].mean(axis=1)
nav = (1 + ew).cumprod()
print(f"\nEqual-weight all: ann {ew.mean()*245:.1%} sharpe {ew.mean()/ew.std()*np.sqrt(245):.2f} dd {(nav/nav.cummax()-1).min():.1%}")
rows = []
for name, sig in signals.items():
    for k in (5, 10, 15):
        for hold in (1, 5, 20):
            ann, sh, dd, to = evaluate(sig, k, hold)
            rows.append((name, k, hold, ann, sh, dd, to))
df = pd.DataFrame(rows, columns=["signal", "K", "hold", "ann_net", "sharpe", "maxdd", "turnover"])
pd.set_option("display.width", 200)
print(df.sort_values("sharpe", ascending=False).head(25).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# recent sub-period check (last ~6 months)
print("\nLast 120 days, top configs:")
rows = []
for name, sig in signals.items():
    for k in (10, 15):
        for hold in (5, 20):
            ann, sh, dd, to = evaluate(sig, k, hold, start=str(C.index[-120].date()))
            rows.append((name, k, hold, ann, sh, dd))
print(pd.DataFrame(rows, columns=["signal", "K", "hold", "ann_net", "sharpe", "maxdd"]).sort_values("sharpe", ascending=False).head(12).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

"""Intraday seasonality from marketInfo/intraday_history (60m bars Jul-Oct 2026, 5m bars Sep 21-Oct 21)
and overnight vs intraday from daily OHLC. Equal-weight across the universe."""
import os, glob, pandas as pd, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
syms = [os.path.basename(f)[:-4] for f in glob.glob("marketInfo/daily_history/*.csv") if "SET50" not in f]
# --- daily: overnight (prev close -> open) vs intraday (open -> close)
on, intra = [], []
for s in syms:
    d = pd.read_csv(f"marketInfo/daily_history/{s}.csv", parse_dates=["Date"]).set_index("Date")
    d = d[d.index >= "2025-11-01"]
    on.append(d["Open"] / d["Close"].shift(1) - 1); intra.append(d["Close"] / d["Open"] - 1)
on = pd.concat(on, axis=1).mean(axis=1); intra = pd.concat(intra, axis=1).mean(axis=1)
print(f"since 2025-11 ({len(on)} days): mean overnight {on.mean()*1e4:.1f} bp/day, mean open->close {intra.mean()*1e4:.1f} bp/day; "
      f"last 60d: overnight {on.iloc[-60:].mean()*1e4:.1f}, intraday {intra.iloc[-60:].mean()*1e4:.1f}")
# --- 60m bars: return by hour bucket (bar close / prev bar close), EW across stocks
def bucket_stats(interval):
    rets = {}
    for s in syms:
        p = f"marketInfo/intraday_history/{interval}/{s}.csv"
        if not os.path.exists(p): continue
        d = pd.read_csv(p, parse_dates=["Timestamp"]).set_index("Timestamp").sort_index()
        d = d[~d.index.duplicated()]
        c = d["Close"]; o = d["Open"]
        day = c.index.date
        prev_close = c.groupby(day).shift(1)
        r = (c / prev_close - 1)
        # first bar of the day: vs previous day's last close
        last_prev = c.groupby(day).last().shift(1)
        first_mask = prev_close.isna()
        r[first_mask] = c[first_mask].values / pd.Series(day[first_mask]).map(last_prev).values - 1
        rets[s] = r
    R = pd.DataFrame(rets)
    R["t"] = [ts.strftime("%H:%M") for ts in R.index]
    g = R.groupby("t").agg(["mean", "count"]).stack(level=0, future_stack=True)
    out = R.drop(columns="t").groupby(R["t"]).mean().mean(axis=1) * 1e4
    cnt = R.drop(columns="t").groupby(R["t"]).count().mean(axis=1)
    return pd.DataFrame({"mean_bp": out.round(1), "n_days": cnt.round(0)})
print("\n60m bars (bar start time; first bar includes overnight gap), EW mean return per bucket in bp:")
print(bucket_stats("60m").to_string())
print("\n5m bars, first 12 and last 12 buckets:")
b5 = bucket_stats("5m"); print(b5.head(14).to_string()); print(b5.tail(14).to_string())

"""Append the Yahoo rows (after the engine's last date) to marketInfo/daily_history/<sym>.csv,
and extend SET50 closes (daily_history/SET50.csv and benchmark/SET50.csv) from the SET API series.
Originals are backed up once to research/data/orig_daily_history/."""
import os, shutil, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
bk = "research/data/orig_daily_history"
if not os.path.isdir(bk):
    shutil.copytree("marketInfo/daily_history", bk); shutil.copy("marketInfo/benchmark/SET50.csv", bk + "/benchmark_SET50.csv")
yf = pd.read_csv("research/data/yf_recent.csv")
for s, g in yf.groupby("Symbol"):
    p = f"marketInfo/daily_history/{s}.csv"
    e = pd.read_csv(bk + f"/{s}.csv"); e["Date"] = e["Date"].astype(str)
    add = g[g.Date > e.Date.max()][["Date", "Open", "High", "Low", "Close", "Volume"]]
    out = pd.concat([e, add], ignore_index=True)
    out.to_csv(p, index=False)
idx = pd.read_csv("research/data/set50_index_1y.csv"); idx["Date"] = idx["Date"].astype(str)
e = pd.read_csv(bk + "/SET50.csv"); e["Date"] = e["Date"].astype(str)
chk = e.merge(idx, on="Date", suffixes=("_e", "_api"))
print("SET50 overlap", len(chk), "max abs diff", (chk.Close_e - chk.Close_api).abs().max())
add = idx[idx.Date > e.Date.max()].copy()
add["Open"] = add["High"] = add["Low"] = add["Close"]; add["Volume"] = 0
out = pd.concat([e, add[["Date", "Open", "High", "Low", "Close", "Volume"]]], ignore_index=True)
out.to_csv("marketInfo/daily_history/SET50.csv", index=False)
# benchmark file: the engine computes Benchmark Return/MaxDD from closes >= university start date
bench = idx[idx.Date >= "2026-09-09"][["Date", "Close"]]
bench.to_csv("marketInfo/benchmark/SET50.csv", index=False)
print("daily_history SET50 ->", out.Date.iloc[-1], "rows", len(out), "| benchmark rows", len(bench), bench.Date.iloc[0], "->", bench.Date.iloc[-1])
print("PTT ->", pd.read_csv("marketInfo/daily_history/PTT.csv").Date.iloc[-1])

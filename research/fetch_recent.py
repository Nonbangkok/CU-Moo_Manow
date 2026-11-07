"""Fetch daily OHLCV for the SET50 universe from Yahoo Finance for the dates after the
engine's daily_history ends, validate the overlap, and write the extension to
research/data/yf_recent.csv (unadjusted prices)."""
import os, sys, glob
import pandas as pd, yfinance as yf
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
syms = pd.read_csv("marketInfo/symbolSET50/Symbol_SET50.csv", encoding="utf-8-sig")
syms.columns = [c.strip() for c in syms.columns]
symbols = [s.strip() for s in syms["Symbol"]]
start, end = "2026-10-01", "2026-11-08"
raw = yf.download([s + ".BK" for s in symbols], start=start, end=end, auto_adjust=False, progress=False, group_by="ticker", threads=True)
rows = []
for s in symbols:
    t = s + ".BK"
    if t not in raw.columns.get_level_values(0):
        print("missing", s); continue
    d = raw[t].dropna(subset=["Close"])
    for dt, r in d.iterrows():
        rows.append({"Symbol": s, "Date": dt.strftime("%Y-%m-%d"), "Open": float(r["Open"]), "High": float(r["High"]),
                     "Low": float(r["Low"]), "Close": float(r["Close"]), "Volume": int(r["Volume"])})
df = pd.DataFrame(rows)
os.makedirs("research/data", exist_ok=True)
df.to_csv("research/data/yf_recent.csv", index=False)
print("rows", len(df), "dates", df.Date.min(), "->", df.Date.max(), "symbols", df.Symbol.nunique())
# validate overlap with engine daily_history
bad = []
for s in symbols:
    p = f"marketInfo/daily_history/{s}.csv"
    if not os.path.exists(p): print("no engine file", s); continue
    e = pd.read_csv(p); e["Date"] = e["Date"].astype(str)
    m = e.merge(df[df.Symbol == s], on="Date", suffixes=("_e", "_y"))
    if m.empty: bad.append((s, "no overlap")); continue
    diff = (m["Close_e"] - m["Close_y"]).abs() / m["Close_e"]
    vdiff = ((m["Volume_e"] - m["Volume_y"]).abs() / m["Volume_e"].clip(lower=1)).median()
    if diff.max() > 0.002: bad.append((s, f"close diff max {diff.max():.4f} on {m.loc[diff.idxmax(),'Date']}"))
    print(f"{s:7s} overlap {len(m):2d}  max close diff {diff.max():.5f}  median vol diff {vdiff:.3f}  last engine {e.Date.iloc[-1]}  last yf {df[df.Symbol==s].Date.max()}")
print("PROBLEMS:", bad)

"""An estimated book at a close for which the official holdings.csv / results.csv are not out yet: the last official
book plus the trades the live code is expected to have made that day, at the prices given (one price step and
commission per side, as the engine charges). Writes research/data/state_est_<date>.json for WIN_STATE.

Usage: python research/est_state.py <date> '<json>'
  json: {"sell": {"BBL": 180.0, ...}, "buy": {"DELTA": 172.0}, "sell_to": {"DELTA": 2500}}
  "sell": holdings sold in full at that tape price; "sell_to": holdings cut to that many shares at "px"[sym];
  "buy": names bought with all free cash (0.3% of NAV kept), split equally if more than one."""
import os, sys, json
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
FEE = 0.00157 * 1.07
def tick(p): return [0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00, 2.00][int(np.searchsorted([2, 10, 25, 50, 100, 200, 400], p, side="right"))]

if __name__ == "__main__":
    date, spec = sys.argv[1], json.loads(sys.argv[2])
    h = pd.read_csv("holdings.csv"); day = h["Daily Ticks Time"].max(); h = h[h["Daily Ticks Time"] == day].set_index("Symbol")
    res = pd.read_csv("results.csv").iloc[-1]; assert str(res["Daily Ticks Time"])[:10] == str(day)[:10]
    book = {s: [float(r["Actual Volume"]), float(r["Average Cost"])] for s, r in h.iterrows()}
    cash = float(res["Cash Balance"]); cush = float(res["Expected Payoff"]) * int(res["Total Round-Trip"]); nav0 = float(res["Net Asset Value"]); log = []
    for s, px in spec.get("sell", {}).items():
        q, c = book.pop(s); net = (px - tick(px)) * (1 - FEE); cash += q * net; cush += q * (net - c); log.append(f"sell {s} {q:.0f} @ {px - tick(px):.2f} pnl {q * (net - c):+,.0f}")
    for s, keep in spec.get("sell_to", {}).items():
        q, c = book[s]; px = spec["px"][s]; net = (px - tick(px)) * (1 - FEE); d = q - keep
        if d > 0: cash += d * net; cush += d * (net - c); book[s] = [keep, c]; log.append(f"sell {s} {d:.0f} @ {px - tick(px):.2f} pnl {d * (net - c):+,.0f} (average-cost basis)")
    buys = spec.get("buy", {}); free = cash - 0.003 * nav0
    for s, px in buys.items():
        cin = (px + tick(px)) * (1 + FEE); q = int(free / len(buys) / cin / 100) * 100
        if q > 0:
            q0, c0 = book.get(s, [0.0, 0.0]); book[s] = [q0 + q, (q0 * c0 + q * cin) / (q0 + q)]; cash -= q * cin; log.append(f"buy {s} {q} @ {px + tick(px):.2f}")
    out = dict(date=date, from_official=str(day)[:10], book=book, cash=cash, cushion=cush, trades=log)
    json.dump(out, open(f"research/data/state_est_{date}.json", "w"), indent=1)
    print(f"estimated book for the {date} close (official {str(day)[:10]} plus {len(log)} trades): cash {cash:,.0f}, realized round-trip P&L {cush:,.0f}")
    for l in log: print("  " + l)

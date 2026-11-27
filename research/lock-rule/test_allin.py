"""Seeded tick-engine test of the all-in contingency (BET_ALLIN) in strategy/Moo_Manow.py.
Live-like book at the close before TAPE: BH 4,400 (1 lot), GULF 14,700 (2 lots: 11,200 + 3,500, avg 60.88),
PTT 10,800 (1 lot) at the live cost / Thursday-close ratios, DELTA in the live FIFO layers (2,400 / 22,200 / rest) at
live cost ratios sized so NAV = 10M x (1 + R0), cash 39,947, 67 round trips worth 19,584 (EP 292.3).
Usage: python research/lock-rule/test_allin.py TAPE [R0 %] [allin on|off]"""
import os, sys, json, shutil, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(ROOT); sys.path.insert(0, ROOT)
import pandas as pd
import strategy.Moo_Manow as mod
from tradeSim import TradeSim, StrategyHandler
cls = mod.Moo_Manow
TAPE = sys.argv[1]; R0 = float(sys.argv[2]) if len(sys.argv) > 2 else -3.9; ON = (sys.argv[3] if len(sys.argv) > 3 else "on") == "on"
tapes = sorted(f[:-4] for f in os.listdir("marketInfo/ticks") if f.endswith(".csv")); SEED = tapes[tapes.index(TAPE) - 1]
cls.LEAGUE_START = "2026-09-09"; cls.NEW_TICKS_AFTER = "2026-09-01"
cls.BET_STAGES = (("2026-09-01", None, cls.BET_STAGES[0][2]), ("2026-09-02", -0.5, cls.BET_STAGES[1][2]))
cls.BET_RETRY = "2026-09-01"; cls.BET_INTRADAY_AFTER = SEED
if not ON: cls.BET_ALLIN = ()
team = f"allin_{TAPE}_{R0}_{int(ON)}"; shutil.rmtree(f"result/{team}", ignore_errors=True); os.makedirs(f"result/{team}")
def close(s, d):
    c = pd.read_csv(f"marketInfo/daily_history/{s}.csv"); return float(c[c.Date == d].Close.iloc[0])
lots, t0 = [], 1780000000.0
def lot(s, vol, ratio):
    px = close(s, SEED); uc = px * ratio
    lots.append({"symbol": s, "buy_price": uc, "actual_vol": vol, "start_vol": vol, "buy_time": t0 + len(lots) * 600, "amount_cost": uc * vol,
                 "market_value": px * vol, "unrealized": (px - uc) * vol, "realized": 0.0, "order_opened_at": None})
lot("BH", 4400, 196.33 / 182.5); lot("GULF", 11200, 60.5 / 56.5); lot("GULF", 3500, 62.10 / 56.5); lot("PTT", 10800, 38.82 / 37.0)
cash = 39947.0; nav = 1e7 * (1 + R0 / 100)
pD = close("DELTA", SEED); d_val = nav - cash - sum(l["market_value"] for l in lots)
d_sh = int(d_val / pD) // 100 * 100
a = int(2400 * 169.0 / pD) // 100 * 100; b = int(22200 * 169.0 / pD) // 100 * 100; c = d_sh - a - b
for vol, ratio, n in ((a, 183.14 / 169.0, 1), (b, 172.79 / 169.0, 9), (c, 176.296 / 169.0, 9)):
    each = vol // n // 100 * 100
    for i in range(n): lot("DELTA", each if i < n - 1 else vol - each * (n - 1), ratio)
invested = sum(l["market_value"] for l in lots); cash = nav - invested
def rt(p): return {"symbol": "X", "opened_at_order": None, "closed_at_order": None, "open_volume": 100, "open_timestamp": 0, "close_timestamp": "x", "realized_pnl": p, "outcome": "win" if p > 0 else "loss"}
rts = [rt(19584.0 / 67)] * 67
days0 = [d for d in tapes if d <= SEED]
snaps = [{"date": d, "nav": nav, "invested_value": 0.85 * nav, "cash_balance": 0.15 * nav} for d in days0]
snaps[-1] = {"date": SEED, "nav": nav, "invested_value": invested, "cash_balance": cash}
max_nav = 10_294_303.02
json.dump({"owner": team, "cashbalance_start": cash, "cashbalance": cash, "realized": 19584.0, "stocksList": lots, "round_trips": rts, "buy_order_count": 160,
           "sell_order_count": 95, "daily_snapshots": snaps, "prevousDay_maxDD": (max_nav - nav) / max_nav * 100, "max_nav": max_nav, "min_nav": nav},
          open(f"result/{team}/{team}_portfolio.json", "w"))
def book(runner):
    out = {}
    for s in ("BH", "GULF", "PTT", "DELTA"):
        L = sorted(runner.get_stock_by_symbol(s), key=lambda x: x.buy_time); out[s] = [int(x.get_actual_vol()) for x in L if x.get_actual_vol() > 0]
    return out
print(f"seed {SEED} -> tape {TAPE}: NAV {nav:,.0f} Return {R0:+.2f}% cash {cash:,.0f} DELTA {d_sh} sh @ {pD} ({d_sh * pD / nav:.1%}) all-in {'on ' + str(cls.BET_ALLIN) if ON else 'off'}")
df = pd.read_csv(f"marketInfo/ticks/{TAPE}.csv"); df["TradeDateTime"] = pd.to_datetime(df["TradeDateTime"])
ticks = {s: g.to_dict("records") for s, g in df.groupby("ShareCode")}; date = df["TradeDateTime"].dt.date.iloc[0]
sim = TradeSim.tradeSim(team, current_date=date); runner = sim.get_strategy_runner()
i0 = runner.get_portfolio_info(); print(f"  before: RT {i0['Round-Trip Count']} EP {i0['Expected Payoff']} lots {book(runner)}")
handlers = {s: StrategyHandler.StrategyHandler(cls, runner, os.path.dirname(mod.__file__)) for s in ticks}
for i in range(max(len(r) for r in ticks.values())):
    for s, rs in ticks.items():
        if i >= len(rs): continue
        row = rs[i]; handlers[s].process_row(row)
        if not sim.isOrderbooksEmpty(): sim.isMatch(row)
        sim.update_market_prices({row["ShareCode"]: row["LastPrice"]})
sim.flushTransactionLog(); sim.flushErrorLogger(); sim.create_transaction_summarize(team)
sn = sim.portfolio.daily_snapshots; sim.save_summary_csv(date, university_start_date=sn[0]["date"] if sn else str(date)); sim.save_portfolio()
info = runner.get_portfolio_info()
print(f"  after:  RT {info['Round-Trip Count']} EP {info['Expected Payoff']} Realized P&L {info['Realized P&L']:,.0f} Return {runner.get_roi():+.3f}% cash {info['Cash Balance'] / info['Net Asset Value']:.1%} lots {book(runner)}")
print("  holdings % NAV:", sorted((x["Symbol"], int(x["Actual Volume"]), round(x["Market Value"] / info["Net Asset Value"] * 100, 1)) for x in runner.get_all_stocks_info()))
tl = pd.read_csv(f"result/{team}/{team}_transaction_log.csv"); tl["t"] = tl["Timestamp"].astype(str).str[11:19]
print(tl.groupby(["Side", "Symbol"]).agg(orders=("Volume", "size"), shares=("Volume", "sum"), first=("t", "min"), last=("t", "max"), avg_px=("Price", "mean")).round(2).to_string())
err = open(f"result/{team}/{team}_error_log.txt").read().strip() if os.path.exists(f"result/{team}/{team}_error_log.txt") else ""
print("  error log:", (err[:600] or "empty"))

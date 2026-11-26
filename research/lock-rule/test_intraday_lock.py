"""Seeded tick-engine test of the Friday intraday lock (BET_INTRADAY_LOCK) in strategy/Moo_Manow.py.
A book shaped like the live one after stage 2 (26 Nov 2026: DELTA ~79% of NAV in three FIFO layers with the live cost
ratios, GULF/BH/PTT at their live weights and losses, cash 0.3%) is placed at the close of the day before TAPE and run
through TAPE on the real engine with the lock armed (BET_INTRADAY_AFTER = seed day).
Usage: python research/lock-rule/test_intraday_lock.py TAPE [seed Total Return %] [lock level] [realized RT cushion THB]
       (lock level 99 = lock off, for the counterfactual; -99 = fire on the first tick)"""
import os, sys, json, shutil, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(ROOT); sys.path.insert(0, ROOT)
import pandas as pd
import strategy.Moo_Manow as mod
from tradeSim import TradeSim, StrategyHandler
cls = mod.Moo_Manow
TAPE = sys.argv[1]
R0 = float(sys.argv[2]) if len(sys.argv) > 2 else -0.16
LOCK = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
CUSHION = float(sys.argv[4]) if len(sys.argv) > 4 else 20_000.0
tapes = sorted(f[:-4] for f in os.listdir("marketInfo/ticks") if f.endswith(".csv"))
SEED = tapes[tapes.index(TAPE) - 1]
cls.LEAGUE_START = "2026-09-09"; cls.NEW_TICKS_AFTER = "2026-09-01"
cls.BET_STAGES = (("2026-09-01", None, cls.BET_STAGES[0][2]), ("2026-09-02", -0.5, cls.BET_STAGES[1][2]))
cls.BET_RETRY = "2026-09-01"; cls.BET_INTRADAY_AFTER = SEED; cls.BET_INTRADAY_LOCK = LOCK
team = f"lock_test_{TAPE}_{R0}_{LOCK}_{int(CUSHION)}"; shutil.rmtree(f"result/{team}", ignore_errors=True); os.makedirs(f"result/{team}")
def close(s, d):
    c = pd.read_csv(f"marketInfo/daily_history/{s}.csv"); return float(c[c.Date == d].Close.iloc[0])
nav = 10_000_000 * (1 + R0 / 100)
# live weights (holdings.csv 25 Nov) and cost/price ratios; DELTA layers: 2,400 @183.14, 22,200 @171.67 (stage 1), rest stage 2 at ~Thursday price
others = {"GULF": (0.0858, 62.10 / 57.25), "BH": (0.0816, 196.33 / 182.0), "PTT": (0.0407, 38.82 / 37.0)}
cash = 0.003 * nav
delta_val = nav - cash - sum(w for w, _ in others.values()) * nav
lots, invested = [], 0.0
def add(s, value, ratio, n, t0):
    global invested
    px = close(s, SEED); vol = int(value / px) // 100 * 100; each = vol // n // 100 * 100
    for i in range(n):
        v = each if i < n - 1 else vol - each * (n - 1); uc = px * ratio
        lots.append({"symbol": s, "buy_price": uc, "actual_vol": v, "start_vol": v, "buy_time": t0 + i * 60 + len(lots), "amount_cost": uc * v,
                     "market_value": px * v, "unrealized": (px - uc) * v, "realized": 0.0, "order_opened_at": None})
        invested += px * v
for s, (w, ratio) in others.items():
    add(s, w * nav, ratio, 2, 1780000000.0)
add("DELTA", 2400 * 170.5, 183.14 / 170.5, 1, 1781000000.0)
add("DELTA", 22200 * 170.5, 171.67 / 170.5, 10, 1782000000.0)
add("DELTA", delta_val - 24600 * 170.5, 1.0, 10, 1783000000.0)
cash = nav - invested
def rt(p): return {"symbol": "X", "opened_at_order": None, "closed_at_order": None, "open_volume": 100, "open_timestamp": 0, "close_timestamp": "x", "realized_pnl": p, "outcome": "win" if p > 0 else "loss"}
n_rt = 49; rts = [rt(CUSHION / n_rt)] * n_rt
days0 = [d for d in tapes if d <= SEED]
snaps = [{"date": d, "nav": nav, "invested_value": 0.85 * nav, "cash_balance": 0.15 * nav} for d in days0]
snaps[-1] = {"date": SEED, "nav": nav, "invested_value": invested, "cash_balance": cash}
max_nav = 10_294_303.02
state = {"owner": team, "cashbalance_start": cash, "cashbalance": cash, "realized": CUSHION, "stocksList": lots, "round_trips": rts, "buy_order_count": 160, "sell_order_count": 75,
         "daily_snapshots": snaps, "prevousDay_maxDD": (max_nav - nav) / max_nav * 100, "max_nav": max_nav, "min_nav": nav}
json.dump(state, open(f"result/{team}/{team}_portfolio.json", "w"))
dl = close("DELTA", SEED)
print(f"seed {SEED} -> tape {TAPE}: NAV {nav:,.0f} Return {R0:+.2f}% cash {cash:,.0f} | DELTA {sum(l['actual_vol'] for l in lots if l['symbol'] == 'DELTA')} sh @ {dl} "
      f"= {sum(l['market_value'] for l in lots if l['symbol'] == 'DELTA') / nav:.1%} | lock {LOCK} | RT cushion {CUSHION:,.0f} ({n_rt} RT)")
t0 = time.time()
df = pd.read_csv(f"marketInfo/ticks/{TAPE}.csv"); df["TradeDateTime"] = pd.to_datetime(df["TradeDateTime"])
ticks = {s: g.to_dict("records") for s, g in df.groupby("ShareCode")}
date = df["TradeDateTime"].dt.date.iloc[0]
sim = TradeSim.tradeSim(team, current_date=date); runner = sim.get_strategy_runner()
handlers = {s: StrategyHandler.StrategyHandler(cls, runner, os.path.dirname(mod.__file__)) for s in ticks}
path = []  # (DELTA clock, engine Total Return) sampled on DELTA ticks
for i in range(max(len(r) for r in ticks.values())):
    for s, rs in ticks.items():
        if i >= len(rs): continue
        row = rs[i]; handlers[s].process_row(row)
        if not sim.isOrderbooksEmpty(): sim.isMatch(row)
        sim.update_market_prices({row["ShareCode"]: row["LastPrice"]})
        if s == "DELTA" and i % 50 == 0: path.append((str(row["TradeDateTime"])[11:19], runner.get_roi()))
sim.flushTransactionLog(); sim.flushErrorLogger(); sim.create_transaction_summarize(team)
snaps_ = sim.portfolio.daily_snapshots
sim.save_summary_csv(date, university_start_date=snaps_[0]["date"] if snaps_ else str(date)); sim.save_portfolio()
info = runner.get_portfolio_info()
hold = sorted((x["Symbol"], int(x["Actual Volume"]), round(x["Market Value"] / info["Net Asset Value"] * 100, 1)) for x in runner.get_all_stocks_info())
print(f"{TAPE}: close NAV {info['Net Asset Value']:,.0f} Return {runner.get_roi():+.3f}% (seed {R0:+.2f}%) cash {info['Cash Balance'] / info['Net Asset Value']:.1%} "
      f"sells {info['Sell Order Count']} RT {info['Round-Trip Count']} EP {info['Expected Payoff']:.1f} realized RT P&L {info['Expected Payoff'] * info['Round-Trip Count']:,.0f} ({time.time() - t0:.0f}s)")
print("  holdings (symbol, shares, % NAV):", hold)
rmax = max(path, key=lambda x: x[1]); rmin = min(path, key=lambda x: x[1])
print(f"  engine Total Return on DELTA's clock: max {rmax[1]:+.3f}% at {rmax[0]}, min {rmin[1]:+.3f}% at {rmin[0]}")
tlp = f"result/{team}/{team}_transaction_log.csv"
if os.path.exists(tlp):
    tl = pd.read_csv(tlp); print("  transaction log columns:", list(tl.columns))
    tl["t"] = tl["Timestamp"].astype(str).str[11:19]
    d = tl[(tl.Symbol == "DELTA") & (tl.Side == "Sell")]
    if len(d):
        sh = d.Volume.sum(); vwap = (d.Price * d.Volume).sum() / sh
        print(f"  DELTA sells: {len(d)} fills, {sh:,} shares, {d.t.min()}-{d.t.max()}, VWAP fill {vwap:.2f}")
        mk = [c for c in tl.columns if "Market" in c]
        if mk:
            m = d[mk[0]]; slip = ((m - d.Price) * d.Volume).sum(); comm = (d.Price * d.Volume).sum() * 0.00157 * 1.07
            print(f"  cost of the sale: slippage {slip:,.0f} + commission/VAT {comm:,.0f} = {slip + comm:,.0f} THB = {(slip + comm) / nav * 100:.3f}% of NAV")
err = open(f"result/{team}/{team}_error_log.txt").read().strip() if os.path.exists(f"result/{team}/{team}_error_log.txt") else ""
print("  error log:", (err[:800] or "empty"))

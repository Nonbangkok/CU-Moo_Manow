"""Seeded tick-engine test of the two-stage endgame bet. A book shaped like the live one (same names, weights and
unrealized gains/losses, 25 round trips worth +20,389) is placed at the 2026-09-24 close and run through the
2026-09-25, 28, 29 and 30 tick tapes on the real engine.
  normal: stage 1 on the 25 Sep tape, stage 2 on 29 Sep, lock checked every morning from 28 Sep.
  late:   the 25 Sep tape runs with the bet not live (the code missed Monday's cut-off); stage 1 then runs on
          28 Sep through BET_RETRY, stage 2 on 29 Sep.
Usage: python test_bet2.py [stage-2 threshold] [lock level, or one per tape separated by commas] [normal|late]
       (BET_CAND = directory holding the strategy/ package under test; default: the repository root.
        BET_FREE_LOCK=1 lets a forced lock sell at a loss, which the Expected-Payoff check otherwise refuses:
        only for checking what the code does on the days after a lock.)"""
import os, sys, json, shutil, time
REPO = "/Users/nonbangkok/Documents/Workspace/Project/CU-Moo_Manow"
HERE = os.environ.get("BET_CAND", REPO)
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import pandas as pd
import strategy.Moo_Manow as mod
assert mod.__file__.startswith(HERE), mod.__file__
from tradeSim import TradeSim, StrategyHandler
cls = mod.Moo_Manow
thr2 = float(sys.argv[1]) if len(sys.argv) > 1 else 99.0
SEED_DAY = "2026-09-24"; DAYS = ("2026-09-25", "2026-09-28", "2026-09-29", "2026-09-30")
locks = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1.0").split(",")]
locks = locks * len(DAYS) if len(locks) == 1 else locks
assert len(locks) == len(DAYS), "one lock level, or one per tape"
mode = sys.argv[3] if len(sys.argv) > 3 else "normal"
assert mode in ("normal", "late"), mode
cls.LEAGUE_START = "2026-09-09"; cls.NEW_TICKS_AFTER = "2026-09-01"
SELL1, SELL2 = cls.BET_STAGES[0][2], cls.BET_STAGES[1][2]
STAGES = ((SEED_DAY, None, SELL1), ("2026-09-28", thr2, SELL2))
NOT_LIVE = (("2099-01-01", None, SELL1), ("2099-01-05", thr2, SELL2))
cls.BET_RETRY = "2026-09-25"
team = "bet_test"; shutil.rmtree(f"result/{team}", ignore_errors=True); os.makedirs(f"result/{team}")
live = pd.read_csv("holdings.csv"); live = live[live["Daily Ticks Time"] == live["Daily Ticks Time"].max()]
lots, invested = [], 0.0
for _, x in live.iterrows():
    s = x.Symbol; c = pd.read_csv(f"marketInfo/daily_history/{s}.csv"); px = float(c[c.Date == SEED_DAY].Close.iloc[0])
    wgt = float(x["Market Value"]) / 10_040_023.54; un = float(x["Unrealized %"]) / 100
    vol = int(wgt * 10_000_000 / px) // 100 * 100; n = 3 if s in ("DELTA", "PTT") else 4; each = vol // n // 100 * 100
    for i in range(n):
        v = each if i < n - 1 else vol - each * (n - 1); uc = px / (1 + un) * (1 + 0.004 * (i - (n - 1) / 2))
        lots.append({"symbol": s, "buy_price": uc, "actual_vol": v, "start_vol": v, "buy_time": 1790000000.0 + i * 3600 + len(lots), "amount_cost": uc * v,
                     "market_value": px * v, "unrealized": (px - uc) * v, "realized": 0.0, "order_opened_at": None})
    invested += px * vol
cash = 10_000_000 - invested - 26_000; nav = cash + invested            # Total Return about -0.26%
def rt(p): return {"symbol": "X", "opened_at_order": None, "closed_at_order": None, "open_volume": 100, "open_timestamp": 0, "close_timestamp": "x", "realized_pnl": p, "outcome": "win" if p > 0 else "loss"}
rts = [rt(2100.0)] * 16 + [rt(-1467.9)] * 9
days0 = sorted(f[:-4] for f in os.listdir("marketInfo/ticks") if f.endswith(".csv") and f[:-4] <= SEED_DAY)
snaps = [{"date": d, "nav": nav, "invested_value": 0.8 * nav, "cash_balance": 0.2 * nav} for d in days0]
snaps[-1] = {"date": SEED_DAY, "nav": nav, "invested_value": invested, "cash_balance": cash}
state = {"owner": team, "cashbalance_start": cash, "cashbalance": cash, "realized": 20389.0, "stocksList": lots, "round_trips": rts, "buy_order_count": 101, "sell_order_count": 41,
         "daily_snapshots": snaps, "prevousDay_maxDD": 3.11, "max_nav": nav / (1 - 0.0311), "min_nav": nav}
json.dump(state, open(f"result/{team}/{team}_portfolio.json", "w"))
print(f"seed {SEED_DAY}: NAV {nav:,.0f} cash {cash:,.0f} ({cash / nav:.1%}) lots {len(lots)} | mode {mode} | stage-2 threshold {thr2} | lock level by tape {locks}")
for n_day, day in enumerate(DAYS):
    cls.BET_LOCK_RETURN = locks[n_day]
    cls.BET_EP_MARGIN = -1e12 if (os.environ.get("BET_FREE_LOCK") and locks[n_day] < -50) else 3000.0
    cls.BET_STAGES = NOT_LIVE if (mode == "late" and n_day == 0) else STAGES
    t0 = time.time()
    df = pd.read_csv(f"marketInfo/ticks/{day}.csv"); df["TradeDateTime"] = pd.to_datetime(df["TradeDateTime"])
    ticks = {s: g.to_dict("records") for s, g in df.groupby("ShareCode")}
    date = df["TradeDateTime"].dt.date.iloc[0]
    sim = TradeSim.tradeSim(team, current_date=date); runner = sim.get_strategy_runner()
    handlers = {s: StrategyHandler.StrategyHandler(cls, runner, os.path.dirname(mod.__file__)) for s in ticks}
    for i in range(max(len(r) for r in ticks.values())):
        for s, rs in ticks.items():
            if i >= len(rs): continue
            row = rs[i]; handlers[s].process_row(row)
            if not sim.isOrderbooksEmpty(): sim.isMatch(row)
            sim.update_market_prices({row["ShareCode"]: row["LastPrice"]})
    sim.flushTransactionLog(); sim.flushErrorLogger(); sim.create_transaction_summarize(team)
    snaps_ = sim.portfolio.daily_snapshots
    sim.save_summary_csv(date, university_start_date=snaps_[0]["date"] if snaps_ else str(date)); sim.save_portfolio()
    info = runner.get_portfolio_info()
    hold = sorted((x["Symbol"], int(x["Actual Volume"]), round(x["Market Value"] / info["Net Asset Value"] * 100, 1)) for x in runner.get_all_stocks_info())
    print(f"\n{day}: NAV {info['Net Asset Value']:,.0f} ret {runner.get_roi():+.2f}% cash {info['Cash Balance']:,.0f} ({info['Cash Balance'] / info['Net Asset Value']:.1%}) "
          f"buys {info['Buy Order Count']} sells {info['Sell Order Count']} RT {info['Round-Trip Count']} wins {info['Profitable Round-Trips']} EP {info['Expected Payoff']:.0f} "
          f"realized RT P&L {info['Expected Payoff'] * info['Round-Trip Count']:,.0f} MDD {info['Max Drawdown (%)']:.2f} ({time.time() - t0:.0f}s)")
    print("  holdings (symbol, shares, % NAV):", hold)
tl = pd.read_csv(f"result/{team}/{team}_transaction_log.csv")
tl["day"] = tl["Timestamp"].astype(str).str[:10]; tl["t"] = tl["Timestamp"].astype(str).str[11:16]
g = tl.groupby(["day", "Side", "Symbol"]).agg(orders=("Volume", "size"), shares=("Volume", "sum"), first=("t", "min"), last=("t", "max"), avg_px=("Price", "mean")).round(2)
print("\norders by day:"); print(g.to_string())
err = open(f"result/{team}/{team}_error_log.txt").read().strip() if os.path.exists(f"result/{team}/{team}_error_log.txt") else ""
print("\nerror log:", (err[:600] or "empty"))

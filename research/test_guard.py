"""Guard mechanics test: seed a portfolio bought at the 2026-09-28 close with an inflated Max NAV,
set the league start to 2026-09-29 (one benchmark close) and run the 2026-09-30 tape (SET50 -2.5%)."""
import os, sys, json, shutil, importlib, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, ROOT)
import pandas as pd
from tradeSim import TradeSim, StrategyHandler
mod = importlib.import_module("strategy.Moo_Manow"); cls = mod.Moo_Manow
cls.LEAGUE_START = "2026-09-29"
team = "guard_test"; shutil.rmtree(f"result/{team}", ignore_errors=True); os.makedirs(f"result/{team}")
names = ["ADVANC", "AOT", "BDMS", "BH", "CPN", "KBANK", "PTTEP", "SCB", "SCC", "TISCO"]
lots, cash = [], 10_000_000.0
for s in names:
    c = pd.read_csv(f"marketInfo/daily_history/{s}.csv"); px = float(c[c.Date == "2026-09-28"].Close.iloc[0])
    vol = int(900_000 / px) // 100 * 100; uc = px * 1.0017
    lots.append({"symbol": s, "buy_price": uc, "actual_vol": vol, "start_vol": vol, "buy_time": 1790000000.0, "amount_cost": uc * vol,
                 "market_value": px * vol, "unrealized": 0.0, "realized": 0.0, "order_opened_at": None}); cash -= uc * vol
nav = cash + sum(l["market_value"] for l in lots)
state = {"owner": team, "cashbalance_start": cash, "cashbalance": cash, "realized": 0.0, "stocksList": lots, "round_trips": [],
         "buy_order_count": 10, "sell_order_count": 0, "daily_snapshots": [{"date": "2026-09-29", "nav": nav, "invested_value": nav - cash, "cash_balance": cash}],
         "prevousDay_maxDD": 3.9, "max_nav": nav * 1.04, "min_nav": nav}
json.dump(state, open(f"result/{team}/{team}_portfolio.json", "w"))
day = "2026-09-30"
df = pd.read_csv(f"marketInfo/ticks/{day}.csv"); df["TradeDateTime"] = pd.to_datetime(df["TradeDateTime"])
ticks = {s: g.to_dict("records") for s, g in df.groupby("ShareCode")}
sim = TradeSim.tradeSim(team, current_date=pd.Timestamp(day).date()); runner = sim.get_strategy_runner()
handlers = {s: StrategyHandler.StrategyHandler(cls, runner, "strategy") for s in ticks}
for i in range(max(len(r) for r in ticks.values())):
    for s, rs in ticks.items():
        if i >= len(rs): continue
        row = rs[i]; handlers[s].process_row(row)
        if not sim.isOrderbooksEmpty(): sim.isMatch(row)
        sim.update_market_prices({row["ShareCode"]: row["LastPrice"]})
info = runner.get_portfolio_info()
print("end of day: NAV", round(info["Net Asset Value"]), "cash", round(info["Cash Balance"]), "holdings", [(x["Symbol"], x["Actual Volume"]) for x in runner.get_all_stocks_info()],
      "sell orders", info["Sell Order Count"], "guard state", cls._guard)

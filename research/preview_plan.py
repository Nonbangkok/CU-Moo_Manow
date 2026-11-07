"""Load the rebuilt live portfolio and ask the strategy for its plan on a given date (no ticks needed).
Usage: python research/preview_plan.py [YYYY-MM-DD] [StrategyName]"""
import os, sys, shutil, importlib, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, ROOT)
date = sys.argv[1] if len(sys.argv) > 1 else "2026-11-09"
name = sys.argv[2] if len(sys.argv) > 2 else "Moo_Manow"
team = "Moo_Manow"
os.makedirs(f"result/{team}", exist_ok=True)
shutil.copy("research/data/live_state/Moo_Manow_portfolio.json", f"result/{team}/{team}_portfolio.json")
from tradeSim import TradeSim, StrategyHandler
mod = importlib.import_module(f"strategy.{name}"); cls = getattr(mod, name)
sim = TradeSim.tradeSim(team, current_date=pd.Timestamp(date).date())
runner = sim.get_strategy_runner()
hd = StrategyHandler.StrategyHandler(cls, runner, os.path.dirname(mod.__file__))
st = hd.strategy
plan = getattr(st, "plan", None)
print("portfolio:", {k: runner.get_portfolio_info()[k] for k in ["Net Asset Value", "Cash Balance", "Max NAV", "Max Drawdown (%)", "Round-Trip Count", "Expected Payoff", "Average Exposure"]})
print("held:", sorted(s["Symbol"] for s in runner.get_all_stocks_info()))
if isinstance(plan, dict):
    for k, v in plan.items():
        print(f"{k}: {sorted(v) if isinstance(v, (set, list)) else v}")
for attr in ("risk", "state", "info"):
    if hasattr(st, attr):
        print(attr, getattr(st, attr))

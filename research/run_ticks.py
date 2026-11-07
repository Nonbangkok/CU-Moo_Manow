"""Tick-engine run of a strategy over the September tick days (same loop as tools/backtest.py),
with the league start patched to the first day so the risk budget logic is exercised.
Usage: python research/run_ticks.py Moo_Manow [--league-start 2026-09-09] [--days ...]"""
import argparse, importlib, os, shutil, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, ROOT)
import pandas as pd
from tradeSim import TradeSim, StrategyHandler
ap = argparse.ArgumentParser(); ap.add_argument("strategy"); ap.add_argument("--league-start", default=None)
ap.add_argument("--days", nargs="*"); ap.add_argument("--team", default=None)
args = ap.parse_args()
team = args.team or args.strategy + "_test"
days = args.days or sorted(f[:-4] for f in os.listdir("marketInfo/ticks") if f.endswith(".csv"))
mod = importlib.import_module(f"strategy.{args.strategy}"); cls = getattr(mod, args.strategy)
if args.league_start and hasattr(cls, "LEAGUE_START"):
    cls.LEAGUE_START = args.league_start
shutil.rmtree(os.path.join("result", team), ignore_errors=True)
rows = []
for day in days:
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
    snaps = sim.portfolio.daily_snapshots
    sim.save_summary_csv(date, university_start_date=snaps[0]["date"] if snaps else str(date)); sim.save_portfolio()
    info = runner.get_portfolio_info()
    rows.append({"Date": day, "Ret%": round(runner.get_roi(), 3), "Bench%": round(runner.get_benchmark_return() or 0, 3),
                 "Excess%": round(runner.get_excess_return() or 0, 3), "MDD%": round(info["Max Drawdown (%)"], 3),
                 "BenchMDD%": round(info["Benchmark Max DD"] or 0, 3), "Expo": round(info["Average Exposure"], 3),
                 "Buys": info["Buy Order Count"], "Sells": info["Sell Order Count"], "RT": info["Round-Trip Count"],
                 "EP": round(info["Expected Payoff"], 0), "Cash": round(info["Cash Balance"] / 1e6, 2), "n": len(runner.get_all_stocks_info()), "sec": round(time.time() - t0, 1)})
    print(rows[-1], flush=True)
pd.set_option("display.width", 220); print(pd.DataFrame(rows).to_string(index=False))

"""Headless multi-day backtest, same loop as the notebook's "Run Several Days in a Row" cell.

Usage (from repo root, with .venv):
    python tools/backtest.py                      # Moo_Manow over every day in marketInfo/ticks
    python tools/backtest.py --days 2026-09-09 2026-09-10
    python tools/backtest.py --strategy Example_strategy --team example
"""
import argparse
import importlib
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402
from tradeSim import TradeSim, StrategyHandler  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="Moo_Manow")
    ap.add_argument("--team", default=None, help="defaults to the strategy name")
    ap.add_argument("--days", nargs="*", help="YYYY-MM-DD, oldest first; default = all tick files")
    ap.add_argument("--keep", action="store_true", help="continue from saved portfolio instead of fresh 10M")
    args = ap.parse_args()

    team = args.team or args.strategy
    days = args.days or sorted(f[:-4] for f in os.listdir("marketInfo/ticks") if f.endswith(".csv"))

    module = importlib.import_module(f"strategy.{args.strategy}")
    strategy_class = getattr(module, args.strategy)
    strategy_dir = os.path.dirname(module.__file__)

    if not args.keep:
        shutil.rmtree(os.path.join("result", team), ignore_errors=True)

    rows_out = []
    for day in days:
        t0 = time.time()
        day_df = pd.read_csv(f"marketInfo/ticks/{day}.csv")
        day_df["TradeDateTime"] = pd.to_datetime(day_df["TradeDateTime"])
        day_ticks = {s: g.to_dict("records") for s, g in day_df.groupby("ShareCode")}
        trading_date = day_df["TradeDateTime"].dt.date.iloc[0]

        sim = TradeSim.tradeSim(team, current_date=trading_date)
        runner = sim.get_strategy_runner()
        handlers = {s: StrategyHandler.StrategyHandler(strategy_class, runner, strategy_dir) for s in day_ticks}

        for tick in range(max(len(r) for r in day_ticks.values())):
            for symbol, rows in day_ticks.items():
                if tick >= len(rows):
                    continue
                row = rows[tick]
                handlers[symbol].process_row(row)
                if not sim.isOrderbooksEmpty():
                    sim.isMatch(row)
                sim.update_market_prices({row["ShareCode"]: row["LastPrice"]})

        sim.flushTransactionLog()
        sim.flushErrorLogger()
        sim.create_transaction_summarize(team)
        snaps = sim.portfolio.daily_snapshots
        bench_start = snaps[0]["date"] if snaps else str(trading_date)
        sim.save_summary_csv(trading_date, university_start_date=bench_start)
        sim.save_portfolio()

        rows_out.append({
            "Date": day,
            "Return%": round(runner.get_roi(), 4),
            "Bench%": round(runner.get_benchmark_return(), 4),
            "Excess%": round(runner.get_excess_return(), 4),
            "Buys": runner.get_buy_order_count(),
            "Sells": runner.get_sell_order_count(),
            "RT": runner.get_round_trip_count(),
            "Holding": ", ".join(f"{s['Symbol']} {s['Actual Volume']}" for s in runner.get_all_stocks_info()) or "-",
            "sec": round(time.time() - t0, 1),
        })
        print(rows_out[-1], flush=True)

    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows_out).to_string(index=False))
    print(f"\nDetailed metrics: result/{team}/")


if __name__ == "__main__":
    main()

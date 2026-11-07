"""Rebuild result/Moo_Manow/Moo_Manow_portfolio.json from the organizers' holdings.csv / results.csv
(state after 2026-11-05) so the engine can load the live portfolio for plan previews."""
import os, json, shutil, pandas as pd
from datetime import datetime
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
h = pd.read_csv("holdings.csv"); h = h[h["Daily Ticks Time"] == "2026-11-05"]
r = pd.read_csv("results.csv")
lots = []
for _, x in h.iterrows():
    bt = datetime.strptime(x["Buy time"], "%Y-%m-%d %H:%M:%S").timestamp()
    lots.append({"symbol": x["Symbol"], "buy_price": float(x["Average Cost"]), "actual_vol": int(x["Actual Volume"]),
                 "start_vol": int(x["Actual Volume"]), "buy_time": bt, "amount_cost": float(x["Amount Cost"]),
                 "market_value": float(x["Market Value"]), "unrealized": float(x["Unrealized P&L"]),
                 "realized": float(x["Realized P&L"]), "order_opened_at": None})
def rt(p, d):
    return {"symbol": "X", "opened_at_order": None, "closed_at_order": None, "open_volume": 100, "open_timestamp": 0,
            "close_timestamp": d, "realized_pnl": p, "outcome": "win" if p > 0 else "loss"}
rts = [rt(-184.77, "2026-11-02")] * 5 + [rt(-150.0, "2026-11-03")] * 4 + [rt(201.79, "2026-11-03")] + [rt(346.2, "2026-11-05")] * 5
snaps = []
for _, x in r.iterrows():
    snaps.append({"date": x["Daily Ticks Time"][:10], "nav": float(x["Net Asset Value"]), "invested_value": float(x["Net Asset Value"]) - float(x["Cash Balance"]), "cash_balance": float(x["Cash Balance"])})
last = r.iloc[-1]
data = {"owner": "Moo_Manow", "cashbalance_start": float(last["Cash Balance"]), "cashbalance": float(last["Cash Balance"]),
        "realized": float(last["Realized P&L"]), "stocksList": lots, "round_trips": rts,
        "buy_order_count": int(last["Buy Order Count"]), "sell_order_count": int(last["Sell Order Count"]),
        "daily_snapshots": snaps, "prevousDay_maxDD": float(last["Portfolio Maximum Drawdown (%)"]),
        "max_nav": float(last["Max NAV"]), "min_nav": float(last["Min NAV"])}
os.makedirs("research/data/live_state", exist_ok=True)
json.dump(data, open("research/data/live_state/Moo_Manow_portfolio.json", "w"), indent=2)
print("lots", len(lots), "cash", data["cashbalance"], "rts", len(rts), "sum rt", round(sum(x["realized_pnl"] for x in rts), 2), "snapshots", len(snaps))

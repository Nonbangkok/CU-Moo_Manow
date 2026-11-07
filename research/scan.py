"""Rolling-window scan of candidate rules with the competition's metrics."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
import bt, rules as R

C, O, H, L, V, IDX = bt.load()
comp = pd.read_csv("research/data/set50_composition_2026-11-06.csv").set_index("symbol")
shares = {s: comp.loc[s, "listedShare"] for s in C.columns if s in comp.index}
CUR = ["MINT", "ADVANC", "CPN", "BBL", "KBANK", "SCB", "EGCO", "BH", "TISCO", "GULF"]

tl = R.composite([(0.5, R.trend(100)), (1.0, R.lowvol(60))])
cands = {
    "cur_composite_K10": (R.topk_factory(tl, k=10, exit_rank=18, expo=0.9), {}),
    "composite_K8": (R.topk_factory(tl, k=8, exit_rank=15, expo=0.9), {}),
    "composite_K12": (R.topk_factory(tl, k=12, exit_rank=20, expo=0.9), {}),
    "composite_K15": (R.topk_factory(tl, k=15, exit_rank=25, expo=0.9), {}),
    "composite_K10_e100": (R.topk_factory(tl, k=10, exit_rank=18, expo=1.0), {}),
    "lowvol60_K10": (R.topk_factory(R.lowvol(60), k=10, exit_rank=18, expo=0.9), {}),
    "lowvol60_K15": (R.topk_factory(R.lowvol(60), k=15, exit_rank=25, expo=0.9), {}),
    "lowvol20_K10": (R.topk_factory(R.lowvol(20), k=10, exit_rank=18, expo=0.9), {}),
    "trend100_K10": (R.topk_factory(R.trend(100), k=10, exit_rank=18, expo=0.9), {}),
    "trend50_K10": (R.topk_factory(R.trend(50), k=10, exit_rank=18, expo=0.9), {}),
    "mom60_K10": (R.topk_factory(R.mom(60), k=10, exit_rank=18, expo=0.9), {}),
    "mom120s5_K10": (R.topk_factory(R.mom(120, 5), k=10, exit_rank=18, expo=0.9), {}),
    "rev5_K10_rb5": (R.topk_factory(R.rev(5), k=10, exit_rank=10, expo=0.9, rebalance_every=5), {}),
    "relrev5_K10_rb5": (R.topk_factory(R.rel_rev(5), k=10, exit_rank=10, expo=0.9, rebalance_every=5), {}),
    "rev10_K10_rb5": (R.topk_factory(R.rev(10), k=10, exit_rank=10, expo=0.9, rebalance_every=5), {}),
    "rev1_K10_rb1": (R.topk_factory(R.rev(1), k=10, exit_rank=10, expo=0.9, rebalance_every=1), {}),
    "lowvol_relrev5": (R.topk_factory(R.composite([(1.0, R.lowvol(60)), (0.5, R.rel_rev(5))]), k=10, exit_rank=18, expo=0.9), {}),
    "tl_relrev5": (R.topk_factory(R.composite([(0.5, R.trend(100)), (1.0, R.lowvol(60)), (0.5, R.rel_rev(5))]), k=10, exit_rank=18, expo=0.9), {}),
    "lowbeta60_K10": (R.topk_factory(lambda C, I: -R.beta(60)(C, I), k=10, exit_rank=18, expo=0.9), {}),
    "lowbeta_lowvol": (R.topk_factory(R.composite([(1.0, R.lowvol(60)), (1.0, lambda C, I: -R.beta(60)(C, I))]), k=10, exit_rank=18, expo=0.9), {}),
    "ew_all_e95": (R.ew_all_factory(0.95), {}),
    "capweight_e95": (R.capweight_factory(shares, 0.95), {}),
    "cur_basket_hold": (R.fixed_factory(CUR, 0.9), {}),
    "cur_composite_close_exec": (R.topk_factory(tl, k=10, exit_rank=18, expo=0.9), {"exec_at": "close"}),
    "cur_composite_guard80": (R.topk_factory(tl, k=10, exit_rank=18, expo=0.9), {"guard": {"frac": 0.8, "sell": 0.5}}),
    "cur_composite_guard70all": (R.topk_factory(tl, k=10, exit_rank=18, expo=0.9), {"guard": {"frac": 0.7, "sell": 1.0}}),
}
W = int(sys.argv[1]) if len(sys.argv) > 1 else 20
first = sys.argv[2] if len(sys.argv) > 2 else "2024-04-01"
rows, rows_recent = [], []
for name, (fac, kw) in cands.items():
    t = time.time()
    df = bt.rolling(C, O, IDX, fac, W=W, first=first, step=1, **kw)
    rows.append(bt.summarize(df, name))
    rows_recent.append(bt.summarize(df[df.start >= "2026-05-01"], name))
    print(f"{name:28s} done {time.time()-t:.1f}s", flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
fmt = {c: "{:.2f}" for c in ["excess_mean", "excess_med", "q10", "q90", "pdd", "bdd", "ret_mean", "expo", "rt"]}
fmt.update({c: "{:.0%}" for c in ["p_excess_pos", "pass_dd", "pass_expo", "ep_pos"]})
for title, rr in (("ALL windows", rows), ("windows starting since 2026-05-01", rows_recent)):
    d = pd.DataFrame(rr).sort_values("excess_mean", ascending=False)
    print(f"\n=== W={W} {title} (starts from {first})")
    print(d.to_string(index=False, formatters={k: v.format for k, v in fmt.items()}))

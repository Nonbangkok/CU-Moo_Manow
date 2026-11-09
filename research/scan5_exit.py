"""Exit-rank check for the live score (tlb2 K10): does holding to rank 30 beat swapping at 18/24?
Rolling 20- and 15-day windows, all starts since 2024-04 and starts since 2026-05."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import bt, rules as R
C, O, H, L, V, IDX = bt.load()
lb = lambda C, I: -R.beta(60)(C, I)
tlb2 = R.composite([(0.5, R.trend(100)), (1.0, R.lowvol(60)), (1.0, lb)])
cands = {f"tlb2_K10_ex{ex}_e{int(e*100)}": R.topk_factory(tlb2, k=10, exit_rank=ex, expo=e)
         for ex, e in ((18, 0.9), (24, 0.9), (30, 0.9), (40, 0.9), (30, 0.82))}
rows = {W: ([], []) for W in (20, 15)}
for name, fac in cands.items():
    for W in (20, 15):
        df = bt.rolling(C, O, IDX, fac, W=W, first="2024-04-01", step=1)
        rows[W][0].append(bt.summarize(df, name)); rows[W][1].append(bt.summarize(df[df.start >= "2026-05-01"], name))
    print(name, "done", flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
fmt = {c: "{:.2f}" for c in ["excess_mean", "excess_med", "q10", "q90", "pdd", "bdd", "ret_mean", "expo", "rt"]}
fmt.update({c: "{:.0%}" for c in ["p_excess_pos", "pass_dd", "pass_expo", "ep_pos"]})
for W in (20, 15):
    for title, rr in (("ALL", rows[W][0]), ("since 2026-05-01", rows[W][1])):
        d = pd.DataFrame(rr)
        print(f"\n=== W={W} {title}"); print(d.to_string(index=False, formatters={k: v.format for k, v in fmt.items()}))

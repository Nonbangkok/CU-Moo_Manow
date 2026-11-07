"""Third scan: defensive blends (lowvol + trend + lowbeta), regime exposure, exit-rank variants."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
import bt, rules as R
C, O, H, L, V, IDX = bt.load()
lb = lambda C, I: -R.beta(60)(C, I)
tl = R.composite([(0.5, R.trend(100)), (1.0, R.lowvol(60))])
tlb = R.composite([(0.5, R.trend(100)), (1.0, R.lowvol(60)), (0.5, lb)])
tlb2 = R.composite([(0.5, R.trend(100)), (1.0, R.lowvol(60)), (1.0, lb)])
lvb = R.composite([(1.0, R.lowvol(60)), (1.0, lb)])
def regime(score_fn, k=10, exit_rank=18, hi=0.92, lo=0.7, n=50):
    base = R.topk_factory(score_fn, k=k, exit_rank=exit_rank, expo=1.0)
    def factory(C, O, IDX):
        rule0 = base(C, O, IDX); ma = IDX.rolling(n).mean()
        def rule(i):
            w = rule0(i); e = hi if IDX.iloc[i - 1] >= ma.iloc[i - 1] else lo
            return {s: v * e for s, v in w.items()}
        return rule
    return factory
cands = {
    "tl_K10_ex18 (ref)": R.topk_factory(tl, k=10, exit_rank=18, expo=0.9),
    "tlb_K10_ex18": R.topk_factory(tlb, k=10, exit_rank=18, expo=0.9),
    "tlb2_K10_ex18": R.topk_factory(tlb2, k=10, exit_rank=18, expo=0.9),
    "lvb_K10_ex18": R.topk_factory(lvb, k=10, exit_rank=18, expo=0.9),
    "lowbeta_K10_ex18": R.topk_factory(lb, k=10, exit_rank=18, expo=0.9),
    "tlb_K8_ex15": R.topk_factory(tlb, k=8, exit_rank=15, expo=0.9),
    "tlb_K10_ex14": R.topk_factory(tlb, k=10, exit_rank=14, expo=0.9),
    "tlb_K10_ex24": R.topk_factory(tlb, k=10, exit_rank=24, expo=0.9),
    "tlb_K10_e95": R.topk_factory(tlb, k=10, exit_rank=18, expo=0.95),
    "tlb_K10_regime50_92/70": regime(tlb, 10, 18, 0.92, 0.70, 50),
    "tlb_K10_regime50_92/60": regime(tlb, 10, 18, 0.92, 0.60, 50),
    "tl_K10_regime50_92/70": regime(tl, 10, 18, 0.92, 0.70, 50),
    "lowbeta_K10_regime50_92/70": regime(lb, 10, 18, 0.92, 0.70, 50),
}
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
        d = pd.DataFrame(rr).sort_values("excess_mean", ascending=False)
        print(f"\n=== W={W} {title}"); print(d.to_string(index=False, formatters={k: v.format for k, v in fmt.items()}))
# Monday targets of the main candidates vs current holdings
CUR = {"MINT", "ADVANC", "CPN", "BBL", "KBANK", "SCB", "EGCO", "BH", "TISCO", "GULF"}
for name, fn in (("tl", tl), ("tlb", tlb), ("tlb2", tlb2), ("lvb", lvb), ("lowbeta", lb)):
    s = fn(C, IDX).iloc[-1].dropna().sort_values(ascending=False)
    top = list(s.index[:14]); rank = {x: i + 1 for i, x in enumerate(s.index)}
    print(f"\n{name}: top14 {top}\n   current holdings ranks: {sorted((rank.get(x, 99), x) for x in CUR)}")

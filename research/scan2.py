"""Second scan: mixtures, overlays and structural variants."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
import bt, rules as R

C, O, H, L, V, IDX = bt.load()
comp = pd.read_csv("research/data/set50_composition_2026-11-06.csv").set_index("symbol")
ff = pd.read_csv("research/data/set50_ff_beta_xd.csv").set_index("symbol")
ffshares = {s: comp.loc[s, "listedShare"] * ff.loc[s, "freeFloat"] / 100 for s in C.columns if s in comp.index}
SECTOR = {s: comp.loc[s, "sector"] for s in C.columns if s in comp.index}
tl = R.composite([(0.5, R.trend(100)), (1.0, R.lowvol(60))])

def mix_factory(f1, f2, w1=0.7, w2=0.2):
    def factory(C, O, IDX):
        r1, r2 = f1(C, O, IDX), f2(C, O, IDX)
        def rule(i):
            a, b = r1(i), r2(i)
            sa, sb = sum(a.values()) or 1, sum(b.values()) or 1
            out = {}
            for s, v in a.items(): out[s] = out.get(s, 0) + w1 * v / sa
            for s, v in b.items(): out[s] = out.get(s, 0) + w2 * v / sb
            return out
        return rule
    return factory

def filtered_topk(score_fn, k, exit_rank, expo, max_beta=None, sector_cap=None, min_val=None):
    def factory(C, O, IDX):
        S = score_fn(C, IDX); B = R.beta(60)(C, IDX); VAL = (C * V).rolling(20).mean()
        state = {"held": set()}
        def rule(i):
            row = S.iloc[i - 1].dropna(); b = B.iloc[i - 1]; val = VAL.iloc[i - 1]
            ranked = list(row.sort_values(ascending=False).index)
            rank = {s: r + 1 for r, s in enumerate(ranked)}
            keep = {s for s in state["held"] if rank.get(s, 10**9) <= exit_rank}
            for s in ranked:
                if len(keep) >= k: break
                if s in keep: continue
                if max_beta is not None and b.get(s, 0) > max_beta: continue
                if min_val is not None and val.get(s, 0) < min_val: continue
                if sector_cap and sum(SECTOR.get(x) == SECTOR.get(s) for x in keep) >= sector_cap: continue
                keep.add(s)
            state["held"] = keep
            return {s: expo / len(keep) for s in keep} if keep else {}
        return rule
    return factory

def jump_overlay_factory(k=10, exit_rank=18, expo=0.9, jump=0.03, volx=2.0, lookback=3, bonus=0.5):
    """Composite rank plus a bonus for recent volume-confirmed up-jumps (earnings-style news momentum)."""
    def factory(C, O, IDX):
        S = tl(C, IDX)
        r = C.pct_change(fill_method=None); vr = V / V.rolling(20).mean().shift(1)
        J = ((r >= jump) & (vr >= volx)).rolling(lookback).max().fillna(0)
        D = ((r <= -jump) & (vr >= volx)).rolling(lookback).max().fillna(0)
        S2 = S + bonus * J - bonus * D
        state = {"held": set()}
        def rule(i):
            row = S2.iloc[i - 1].dropna(); ranked = list(row.sort_values(ascending=False).index)
            rank = {s: r_ + 1 for r_, s in enumerate(ranked)}
            keep = {s for s in state["held"] if rank.get(s, 10**9) <= exit_rank}
            for s in ranked:
                if len(keep) >= k: break
                keep.add(s)
            state["held"] = keep
            return {s: expo / len(keep) for s in keep}
        return rule
    return factory

def regime_expo_factory(score_fn, k=10, exit_rank=18, hi=0.95, lo=0.6, n=50):
    """Composite basket; exposure hi when SET50 above its n-day mean, lo below."""
    base = R.topk_factory(score_fn, k=k, exit_rank=exit_rank, expo=1.0)
    def factory(C, O, IDX):
        rule0 = base(C, O, IDX); ma = IDX.rolling(n).mean()
        def rule(i):
            w = rule0(i); e = hi if IDX.iloc[i - 1] >= ma.iloc[i - 1] else lo
            return {s: v * e for s, v in w.items()}
        return rule
    return factory

cands = {
    "composite_K10_e90 (ref)": (R.topk_factory(tl, k=10, exit_rank=18, expo=0.9), {}),
    "composite_K12_e95": (R.topk_factory(tl, k=12, exit_rank=20, expo=0.95), {}),
    "composite_K15_e95": (R.topk_factory(tl, k=15, exit_rank=24, expo=0.95), {}),
    "composite_K20_e95": (R.topk_factory(tl, k=20, exit_rank=30, expo=0.95), {}),
    "comp_K12_maxbeta1.2": (filtered_topk(tl, 12, 20, 0.95, max_beta=1.2), {}),
    "comp_K12_sectorcap3": (filtered_topk(tl, 12, 20, 0.95, sector_cap=3), {}),
    "comp_K12_sectorcap4": (filtered_topk(tl, 12, 20, 0.95, sector_cap=4), {}),
    "comp_K12_jump_overlay": (jump_overlay_factory(k=12, exit_rank=20, expo=0.95), {}),
    "comp_K10_jump_overlay": (jump_overlay_factory(k=10, exit_rank=18, expo=0.9), {}),
    "ffcap_core50+comp_K10_45": (mix_factory(R.capweight_factory(ffshares, 1.0), R.topk_factory(tl, k=10, exit_rank=18, expo=1.0), 0.5, 0.45), {}),
    "ffcap_core30+comp_K12_65": (mix_factory(R.capweight_factory(ffshares, 1.0), R.topk_factory(tl, k=12, exit_rank=20, expo=1.0), 0.3, 0.65), {}),
    "ffcap_e95": (R.capweight_factory(ffshares, 0.95), {}),
    "comp_K10_70+relrev5_K5_25": (mix_factory(R.topk_factory(tl, k=10, exit_rank=18, expo=1.0), R.topk_factory(R.rel_rev(5), k=5, exit_rank=5, expo=1.0, rebalance_every=5), 0.7, 0.25), {}),
    "comp_K10_70+lowvolrelrev_K5_25": (mix_factory(R.topk_factory(tl, k=10, exit_rank=18, expo=1.0), R.topk_factory(R.composite([(1.0, R.lowvol(60)), (1.0, R.rel_rev(5))]), k=5, exit_rank=8, expo=1.0, rebalance_every=5), 0.7, 0.25), {}),
    "regime_expo_sma50_95/60": (regime_expo_factory(tl, hi=0.95, lo=0.6, n=50), {}),
    "regime_expo_sma20_95/60": (regime_expo_factory(tl, hi=0.95, lo=0.6, n=20), {}),
    "lowvol60_K12_e95": (R.topk_factory(R.lowvol(60), k=12, exit_rank=20, expo=0.95), {}),
    "lowvol+trend50_K12": (R.topk_factory(R.composite([(1.0, R.lowvol(60)), (0.5, R.trend(50))]), k=12, exit_rank=20, expo=0.95), {}),
    "lowvol+mom120_K12": (R.topk_factory(R.composite([(1.0, R.lowvol(60)), (0.5, R.mom(120, 5))]), k=12, exit_rank=20, expo=0.95), {}),
    "lowvol120_K12": (R.topk_factory(R.lowvol(120), k=12, exit_rank=20, expo=0.95), {}),
    "comp_K12_rb5": (R.topk_factory(tl, k=12, exit_rank=20, expo=0.95, rebalance_every=5), {}),
}
W = int(sys.argv[1]) if len(sys.argv) > 1 else 20
first = sys.argv[2] if len(sys.argv) > 2 else "2024-04-01"
rows, rows_recent = [], []
for name, (fac, kw) in cands.items():
    t = time.time()
    df = bt.rolling(C, O, IDX, fac, W=W, first=first, step=1, **kw)
    rows.append(bt.summarize(df, name)); rows_recent.append(bt.summarize(df[df.start >= "2026-05-01"], name))
    print(f"{name:34s} done {time.time()-t:.1f}s", flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
fmt = {c: "{:.2f}" for c in ["excess_mean", "excess_med", "q10", "q90", "pdd", "bdd", "ret_mean", "expo", "rt"]}
fmt.update({c: "{:.0%}" for c in ["p_excess_pos", "pass_dd", "pass_expo", "ep_pos"]})
for title, rr in (("ALL windows", rows), ("windows starting since 2026-05-01", rows_recent)):
    d = pd.DataFrame(rr).sort_values("excess_mean", ascending=False)
    print(f"\n=== W={W} {title} (starts from {first})")
    print(d.to_string(index=False, formatters={k: v.format for k, v in fmt.items()}))

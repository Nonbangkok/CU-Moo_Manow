"""Round 2 search: a random sweep over the bet's schedule (how many names go into DELTA at entry, when and how far to
escalate if Total Return is still below a threshold, lock level, the live code's protections on or off).
Each configuration is scored on all paths; selection uses one half of the calendar and the other half checks it.
Usage: python research/win_search3.py [n_configs]"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w, win_search2 as s2
from win_search import chain
from win_search2 import bet, level, lock_open, add_names, Bench, LB, N

def make(p):
    rules = [bet(p["k0"]), lock_open(level(p["L"]))]
    k = p["k0"]
    for i, (d, t, kk) in enumerate(p["esc"]):
        if kk > k:
            rules.append(add_names(lambda kx, st, d=d, t=t: (kx == d) & (st["ret_c"] < t), LB[k:kk], name=f"e{i}"))
            k = kk
    return chain(*rules)

def label(p):
    s = f"k0={p['k0']} L={p['L']}"
    for d, t, kk in p["esc"]: s += f" | day{d + 1}: ret<{t} -> k={kk}"
    return s + (" | prot off" if not p["prot"] else "")

def sample(rng):
    k0 = int(rng.choice([2, 3, 4, 5, 6, 8, 10])); L = float(rng.choice([0.6, 0.8, 1.0, 1.2, 1.5, 2.0])); esc = []
    n = int(rng.choice([0, 1, 2], p=[0.25, 0.45, 0.30])); k = k0; days = sorted(rng.choice([1, 2, 3, 4], size=n, replace=False).tolist())
    for d in days:
        if k >= 10: break
        kk = int(rng.choice([x for x in (3, 4, 5, 6, 8, 10) if x > k])); t = float(rng.choice([-2.0, -1.0, -0.5, 0.0, 0.5, 99.0]))
        esc.append((d, t, kk)); k = kk
    return dict(k0=k0, L=L, esc=esc, prot=bool(rng.random() < 0.5))

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    B = Bench(); P = B.paths[0].shape[0]
    starts = [i for i, d in enumerate(w.C.index) if d >= pd.Timestamp("2024-01-15") and i + N <= len(w.C)]
    dates = w.C.index[starts]; half_a = np.array(dates < pd.Timestamp("2025-06-15")); half_b = ~half_a
    rng = np.random.default_rng(42); seen = set(); rows = []; t0 = time.time()
    fixed = [dict(k0=k, L=1.0, esc=[], prot=True) for k in (2, 3, 4, 5, 6, 8, 10)] + [dict(k0=k, L=1.0, esc=[], prot=False) for k in (3, 4, 5, 6, 8, 10)]
    cands = fixed + [sample(rng) for _ in range(n)]
    for p in cands:
        key = label(p)
        if key in seen: continue
        seen.add(key)
        e = B.ev(make(p), None, key, auto_cut=p["prot"], guard=p["prot"])
        fp = e.pop("_fp"); tp = e.pop("_tp")
        e.update(first_a=float(fp[half_a].mean()), first_b=float(fp[half_b].mean()), top3_a=float(tp[half_a].mean()), top3_b=float(tp[half_b].mean()), k0=p["k0"], L=p["L"], nesc=len(p["esc"]),
                 kmax=max([p["k0"]] + [x[2] for x in p["esc"]]), prot=p["prot"], cfg=json.dumps(p))
        rows.append(e)
    d = pd.DataFrame(rows); d.to_csv("research/data/win_search3.csv", index=False)
    hold_a = float(B.hold["_fp"][half_a].mean()); hold_b = float(B.hold["_fp"][half_b].mean())
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    print(f"{len(d)} configurations in {time.time() - t0:.0f}s | hold: all {B.hold['first']:.3f}  half A ({half_a.sum()} paths, to mid-2025) {hold_a:.3f}  half B ({half_b.sum()}) {hold_b:.3f}")
    cols = ["policy", "first", "first_a", "first_b", "top3", "mdd_fail", "ret_p10", "locked", "prize_k"]
    print("\n=== fixed references"); print(d.iloc[:len(fixed)][cols].round(3).to_string(index=False))
    print("\n=== top 15 by half A, with their half B score"); print(d.sort_values("first_a", ascending=False).head(15)[cols].round(3).to_string(index=False))
    print("\n=== top 15 by half B, with their half A score"); print(d.sort_values("first_b", ascending=False).head(15)[cols].round(3).to_string(index=False))
    d["rank_a"] = d.first_a.rank(ascending=False); d["rank_b"] = d.first_b.rank(ascending=False); d["worst_rank"] = d[["rank_a", "rank_b"]].max(axis=1)
    print("\n=== top 20 by the worse of the two half ranks (robust picks)"); print(d.sort_values("worst_rank").head(20)[cols + ["worst_rank"]].round(3).to_string(index=False))
    print("\nrank correlation between halves: %.2f" % d.first_a.corr(d.first_b, method="spearman"))
    print("\nmean P(first) by setting:")
    for c in ("k0", "kmax", "L", "nesc", "prot"):
        print(" ", c, d.groupby(c)["first"].agg(["mean", "max", "count"]).round(3).T.to_dict())

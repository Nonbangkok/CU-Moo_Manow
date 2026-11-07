"""Fourth scan: new single signals, alone and blended into tlb2 (the scan3 winner).

Signals (score_fn(C, IDX) -> DataFrame, higher = better):
  volsurge     21d mean turnover (Close*Volume) / its 200d mean      (+ negvolsurge = -volsurge)
  hi52         Close / rolling 250d max of Close (52-week-high proximity)
  resmom60/120 n-day stock return minus beta(60) x n-day SET50 return (residual momentum)
  ivol         -std of 60d regression residuals (stock minus beta(60) x index) = -sqrt(var_r - beta^2 var_m)
  divy         static dividend yield (set50_composition divYield), broadcast over dates; BANPU (no value) -> median
  negmaxret20  -(max daily return over the last 20 days), i.e. avoid lottery names
Long windows use min_periods=100: the price history starts 2023-09-21 (130 rows before the first
scan window 2024-04-01), so a strict 200d/250d window would hold nothing until mid/late 2024.
Each signal is run alone (k=10, exit 18, expo 0.9) and as an extra composite part of tlb2
with weight 0.5 and 1.0. References: tlb2 at expo 0.9, expo 1.0 and k=8/exit 15.
Usage: python research/scan4.py [W=20] [first=2024-04-01]
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
import bt, rules as R

C, O, H, L, V, IDX = bt.load()
comp = pd.read_csv(os.path.join(bt.ROOT, "research/data/set50_composition_2026-11-06.csv")).set_index("symbol")
ff = pd.read_csv(os.path.join(bt.ROOT, "research/data/set50_ff_beta_xd.csv")).set_index("symbol")
DIVY = comp.divYield.reindex(C.columns)
missing_divy = list(DIVY[DIVY.isna()].index)
DIVY = DIVY.fillna(DIVY.median())


def cached(fn):
    """Scores depend only on the fixed (C, IDX); compute them once instead of once per window."""
    memo = {}
    def f(C, IDX):
        key = (id(C), id(IDX))
        if key not in memo:
            memo[key] = fn(C, IDX)
        return memo[key]
    return f


def neg(fn):
    return lambda C, IDX: -fn(C, IDX)


def volsurge(short=21, long=200, min_periods=100):
    def f(C, IDX):
        val = C * V.reindex(C.index)
        return val.rolling(short).mean() / val.rolling(long, min_periods=min_periods).mean()
    return f


def hi52(n=250, min_periods=100):
    return lambda C, IDX: C / C.rolling(n, min_periods=min_periods).max()


def resmom(n=60, nb=60):
    def f(C, IDX):
        B = R.beta(nb)(C, IDX)
        return (C / C.shift(n) - 1) - B.mul(IDX / IDX.shift(n) - 1, axis=0)
    return f


def ivol(n=60):
    def f(C, IDX):
        r = C.pct_change(fill_method=None); m = IDX.pct_change()
        B = R.beta(n)(C, IDX)
        resid_var = r.rolling(n).var() - (B ** 2).mul(m.rolling(n).var(), axis=0)
        return -np.sqrt(resid_var.clip(lower=0))
    return f


def divy():
    def f(C, IDX):
        S = pd.DataFrame(np.tile(DIVY.values, (len(C), 1)), index=C.index, columns=C.columns)
        return S.where(C.notna())  # only listed names
    return f


def maxret(n=20):
    return lambda C, IDX: C.pct_change(fill_method=None).rolling(n).max()


lb = cached(lambda C, I: -R.beta(60)(C, I))
tlb2_parts = [(0.5, cached(R.trend(100))), (1.0, cached(R.lowvol(60))), (1.0, lb)]
tlb2 = cached(R.composite(tlb2_parts))
SIGS = {
    "volsurge": cached(volsurge()), "negvolsurge": cached(neg(volsurge())), "hi52": cached(hi52()),
    "resmom60": cached(resmom(60)), "resmom120": cached(resmom(120)), "ivol": cached(ivol(60)),
    "divy": cached(divy()), "negmaxret20": cached(neg(maxret(20))),
}


def topk(fn, k=10, ex=18, e=0.9):
    return R.topk_factory(fn, k=k, exit_rank=ex, expo=e)


def blend(w, fn):
    return cached(R.composite(tlb2_parts + [(w, fn)]))


scores = {"tlb2": tlb2}
cands = {
    "tlb2_K10_ex18 (ref)": topk(tlb2),
    "tlb2_K10_ex18_e100": topk(tlb2, e=1.0),
    "tlb2_K8_ex15": topk(tlb2, k=8, ex=15),
}
for nm, fn in SIGS.items():
    scores[nm] = fn
    cands[f"{nm}_K10_ex18"] = topk(fn)
    for w in (0.5, 1.0):
        scores[f"tlb2+{w}{nm}"] = blend(w, fn)
        cands[f"tlb2+{w}{nm}_K10_ex18"] = topk(scores[f"tlb2+{w}{nm}"])

W = int(sys.argv[1]) if len(sys.argv) > 1 else 20
first = sys.argv[2] if len(sys.argv) > 2 else "2024-04-01"
print(f"scan4: W={W} first={first} data {C.index[0].date()}..{C.index[-1].date()} ({len(C)} rows, {C.shape[1]} symbols); "
      f"divYield missing for {missing_divy} -> filled with median {DIVY.median():.2f}", flush=True)
rows, rows_recent = [], []
for name, fac in cands.items():
    t = time.time()
    df = bt.rolling(C, O, IDX, fac, W=W, first=first, step=1)
    rows.append(bt.summarize(df, name)); rows_recent.append(bt.summarize(df[df.start >= "2026-05-01"], name))
    print(f"{name:34s} done {time.time() - t:.1f}s", flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
fmt = {c: "{:.2f}" for c in ["excess_mean", "excess_med", "q10", "q90", "pdd", "bdd", "ret_mean", "expo", "rt"]}
fmt.update({c: "{:.0%}" for c in ["p_excess_pos", "pass_dd", "pass_expo", "ep_pos"]})
for title, rr in (("ALL", rows), ("since 2026-05-01", rows_recent)):
    d = pd.DataFrame(rr).sort_values("excess_mean", ascending=False)
    print(f"\n=== W={W} {title} (starts from {first})")
    print(d.to_string(index=False, formatters={k: v.format for k, v in fmt.items()}))
# Monday targets of every score vs current holdings
CUR = {"MINT", "ADVANC", "CPN", "BBL", "KBANK", "SCB", "EGCO", "BH", "TISCO", "GULF"}
print(f"\n=== Monday {(C.index[-1] + pd.offsets.BDay(1)).date()} targets from scores at {C.index[-1].date()}")
for name, fn in scores.items():
    s = fn(C, IDX).iloc[-1].dropna().sort_values(ascending=False)
    top = list(s.index[:14]); rank = {x: i + 1 for i, x in enumerate(s.index)}
    print(f"\n{name}: top14 {top}\n   current holdings ranks: {sorted((rank.get(x, 99), x) for x in CUR)}")

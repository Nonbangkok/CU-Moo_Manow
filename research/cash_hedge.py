"""Should the idle cash (~318k, 3% of NAV) go into the index names the basket is short of?
Replay from the live portfolio (research/endgame.py machinery, 13 days left after 2026-11-10) with
the cash spent at the 10 Nov close plus one price step and fees. Stocks' own drift relative to
SET50 is removed for the names being added and for the hedge names (no view on them)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import endgame as eg
C, R, M, N = eg.C, eg.R.copy(), eg.M, eg.N
PXALL = {s: float(C[s].dropna().iloc[-1]) for s in C.columns}
lb = pd.read_csv("research/data/cu_board_2026-11-10.csv")
pct = lambda s: pd.to_numeric(s.astype(str).str.rstrip("%"), errors="coerce")
lb = pd.DataFrame({"team": lb.Team, "ret": pct(lb.PortReturn), "mdd": pct(lb.PortMaxdrawdown), "rt": lb.TotalRoundTrip, "expo": pct(lb.AvgPortExposure) / 100,
                   "ep": lb.ExpectedPayoff, "n": lb.StocksTraded}).dropna(subset=["ret"])
lb = lb[lb.team != "Moo_Manow"]
NEUTRAL = ["DELTA", "PTT", "AOT", "CPALL", "BDMS", "PTTEP", "SCC"]
since = R.index >= pd.Timestamp("2024-01-15")
for s in NEUTRAL:
    R[s] = R[s] - (R.loc[since, s].mean() - M[since].mean())
eg.R = R
syms = [s for s in C.columns if C[s].notna().sum() > 400]
starts = [i for i, d in enumerate(C.index) if d >= pd.Timestamp("2024-01-15") and i + N <= len(C) and d <= pd.Timestamp("2026-10-23")]
rng = np.random.default_rng(5)
# competitors: the board is as of 10 Nov already, so no extra day is applied
def competitors(i):
    out = []
    mpath = M.iloc[i:i + N].fillna(0)
    bench = eg.BENCH0 + list(eg.BENCH0[-1] * (1 + mpath).cumprod()); bm = eg.mdd(bench); b_end = (bench[-1] / bench[0] - 1) * 100
    for _, t in lb.iterrows():
        e = float(t.expo)
        if e < 0.45: continue
        if t.rt < 5 and rng.random() < 0.5: continue
        if t.ep <= 0 and rng.random() < (0.5 if t.rt == 0 else 0.85): continue
        names = rng.choice(syms, size=min(max(int(t.n), 3), len(syms)), replace=False)
        path = (1 + eg.R[names].iloc[i:i + N].fillna(0).mean(axis=1)).cumprod()
        ret = float(t.ret) + e * (path.iloc[-1] - 1) * 100
        dd = max(float(t.mdd), eg.mdd([1.0] + list(path)) * e)
        if ret < 0 or ret - b_end < 0 or dd >= 1.5 * bm: continue
        out.append(ret - b_end)
    return out
comp = {i: [competitors(i) for _ in range(3)] for i in starts}
BASE_POS, BASE_PX, BASE_CASH = dict(eg.POS), dict(eg.PX10), eg.CASH0
def setup(add):
    eg.POS, eg.PX10, eg.CASH0 = dict(BASE_POS), dict(BASE_PX), BASE_CASH
    for s, thb in add.items():
        p = PXALL[s] if s not in BASE_PX else BASE_PX[s]
        unit = (p + eg.step(p, 0)) * (1 + eg.FEE); sh = int(thb / unit) // 100 * 100
        eg.POS[s] = eg.POS.get(s, 0) + sh; eg.PX10[s] = p; eg.CASH0 -= sh * unit
    eg.NAV10 = eg.CASH0 + sum(eg.POS[s] * eg.PX10[s] for s in eg.POS)
variants = [("as is (cash 318k)", {}), ("DELTA +300k", {"DELTA": 300_000}), ("PTT +300k", {"PTT": 300_000}), ("DELTA +150k PTT +150k", {"DELTA": 150_000, "PTT": 150_000}),
            ("AOT/CPALL/BDMS +100k each", {"AOT": 100_000, "CPALL": 100_000, "BDMS": 100_000}), ("DELTA 150k + AOT 75k + CPALL 75k", {"DELTA": 150_000, "AOT": 75_000, "CPALL": 75_000})]
rows = []
for name, add in variants:
    setup(add)
    for label, ss in (("all", starts), ("since 2026-05", starts[-115:])):
        rs = [eg.ours(i) for i in ss]; d = pd.DataFrame(rs); t1 = t3 = tot = 0
        for i, r in zip(ss, rs):
            for draw in comp[i]:
                tot += 1
                if r["elig"]:
                    b = sum(1 for x in draw if x > r["excess"]); t1 += b == 0; t3 += b <= 2
        rows.append(dict(variant=name, paths=label, n=len(d), elig=d.elig.mean(), top1=t1 / tot, top3=t3 / tot, ret_ge0=(d.ret >= 0).mean(),
                         excess=d.excess.mean(), ex_std=d.excess.std(), ex_q10=d.excess.quantile(.1), ret=d.ret.mean(), ret_std=d.ret.std(), mdd_ok=(d.pmdd < 1.5 * d.bmdd).mean()))
pd.set_option("display.width", 250)
out = pd.DataFrame(rows)
fmt = {c: "{:.1%}".format for c in ["elig", "top1", "top3", "ret_ge0", "mdd_ok"]}; fmt.update({c: "{:.2f}".format for c in ["excess", "ex_std", "ex_q10", "ret", "ret_std"]})
for label in ("all", "since 2026-05"):
    print(f"\n=== paths: {label}"); print(out[out.paths == label].drop(columns="paths").to_string(index=False, formatters=fmt))

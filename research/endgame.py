"""End-game barrier stop. Best Alpha needs Portfolio Total Return >= 0; once the 20-day Average
Exposure is already safe (sum of daily exposure >= thr * 20) the portfolio may go to cash for the
remaining days. Policy tested: each morning, from yesterday's closes, estimate what the portfolio
would be worth fully sold (one price step and fees off every position). If that is still above
10M but no more than `band` above it, sell everything at the open and stay in cash to the end
(Return locked >= 0, Expected Payoff = (NAV - 10M) / round-trips > 0, exposure and drawdown rules
already met). `band = inf` is an unconditional lock on the first allowed morning.

Replay: the live portfolio (holdings.csv, prices moved to the 2026-11-10 closes) through every
historical 13-day path (overnight gap and close-to-close moves per stock, SET50 closes).
Competitors: research/data/cu_board_2026-11-09.csv, each keeping its exposure in a random
equal-weight basket (same rough model as rank_odds.py)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import bt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
C, O, H, L, V, IDX = bt.load()
FEE = 0.00157 * 1.07
T_OLD = ((2, 0.01), (5, 0.02), (10, 0.05), (25, 0.10), (100, 0.25), (200, 0.50), (400, 1.00), (1e12, 2.00))
T_NEW = ((2, 0.01), (10, 0.02), (25, 0.05), (50, 0.10), (100, 0.25), (200, 0.50), (400, 1.00), (1e12, 2.00))
DATES = ["2026-11-11", "2026-11-12", "2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20",
         "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
N = len(DATES)
def step(p, k): return next(t for b, t in (T_NEW if DATES[k] >= "2026-11-16" else T_OLD) if p < b)

h = pd.read_csv("holdings.csv"); h = h[h["Daily Ticks Time"] == h["Daily Ticks Time"].max()]
PX10 = {"ADVANC": 338.0, "CPN": 67.5, "BBL": 181.5, "KBANK": 243.0, "SCB": 151.0, "MINT": 21.7, "EGCO": 135.0, "BH": 197.5,
        "TISCO": 125.0, "GULF": 63.25, "PTT": 38.0, "DELTA": 193.0}   # closes 2026-11-10 (Yahoo)
POS = {x.Symbol: int(x["Actual Volume"]) for _, x in h.iterrows()}
res = pd.read_csv("results.csv").iloc[-1]
CASH0 = float(res["Cash Balance"]); PEAK0 = float(res["Max NAV"]); MDD0 = float(res["Portfolio Maximum Drawdown (%)"])
BENCH0 = [1024.01, 1015.17, 1020.49, 1018.87, 997.86, 1003.04, 1014.83]
NAV10 = CASH0 + sum(POS[s] * PX10[s] for s in POS)
EXPO_SUM0 = float(res["Average Portfolio Exposure"]) * 6 + (NAV10 - CASH0) / NAV10
R = C.pct_change(fill_method=None); G = O / C.shift(1) - 1; M = IDX.pct_change()

def mdd(xs):
    pk = tr = None; d = 0.0
    for x in xs:
        if pk is None or x > pk: pk = tr = x
        elif x < tr: tr = x
        d = max(d, (pk - tr) / pk * 100)
    return d

def ours(i, band=None, thr=0.51, eps=0.0003, slip=0.0015, steps=1.0):
    """band None = hold. Returns dict of end-of-league numbers for the path starting at row i."""
    sh = dict(POS); px = dict(PX10); cash = CASH0; peak = max(PEAK0, NAV10); pmdd = max(MDD0, (peak - NAV10) / peak * 100)
    bench = list(BENCH0); expo_sum = EXPO_SUM0; sold_day = None
    for k in range(N):
        t = i + k
        if band is not None and sh and expo_sum >= thr * 20:
            liq = cash + sum(n * (px[s] - step(px[s], k)) * (1 - FEE) for s, n in sh.items())
            if 1e7 * (1 + eps) <= liq <= 1e7 * (1 + band):
                for s, n in sh.items():
                    g = G[s].iloc[t]; po = px[s] * (1 + (0.0 if np.isnan(g) else g))
                    cash += n * (po - steps * step(po, k)) * (1 - FEE) * (1 - slip)
                sh = {}; sold_day = k
        for s in sh:
            r = R[s].iloc[t]; px[s] *= 1 + (0.0 if np.isnan(r) else r)
        m = M.iloc[t]; bench.append(bench[-1] * (1 + (0.0 if np.isnan(m) else m)))
        nav = cash + sum(n * px[s] for s, n in sh.items())
        expo_sum += (nav - cash) / nav
        if nav > peak: peak = nav
        pmdd = max(pmdd, (peak - nav) / peak * 100)
    ret = (nav / 1e7 - 1) * 100; b = (bench[-1] / bench[0] - 1) * 100; bm = mdd(bench)
    common = pmdd < 1.5 * bm and expo_sum / 20 >= 0.5 and (nav > 1e7 if not sh else True)
    return dict(ret=ret, bench=b, excess=ret - b, pmdd=pmdd, bmdd=bm, expo=expo_sum / 20, sold=sold_day,
                common=common, elig=common and ret >= 0 and ret - b >= 0)

def competitors(i, rng, lb, syms):
    """Excess of every competitor that ends Best-Alpha eligible on this path (one random draw)."""
    out = []
    m_now = BENCH0[-1] / BENCH0[-2] - 1
    mpath = M.iloc[i:i + N].fillna(0); m_tot = (1 + mpath).prod() - 1
    bench = BENCH0 + list(BENCH0[-1] * (1 + mpath).cumprod()); bm = mdd(bench); b_end = (bench[-1] / bench[0] - 1) * 100
    for _, t in lb.iterrows():
        e = float(t.expo)
        if e < 0.5: continue
        if t.rt < 5 and rng.random() < 0.5: continue
        if t.ep <= 0 and rng.random() < (0.5 if t.rt == 0 else 0.85): continue
        names = rng.choice(syms, size=min(max(int(t.n), 3), len(syms)), replace=False)
        rr = R[names].iloc[i:i + N].fillna(0)
        path = (1 + rr.mean(axis=1)).cumprod()
        ret = float(t.ret) + e * m_now * 100 + e * (path.iloc[-1] - 1) * 100
        dd = max(float(t.mdd), mdd([1.0] + list(path)) * e)
        if ret < 0 or ret - b_end < 0 or dd >= 1.5 * bm: continue
        out.append(ret - b_end)
    return out

if __name__ == "__main__":
    lb = pd.read_csv("research/data/cu_board_2026-11-09.csv")
    print("board columns:", list(lb.columns))
    pct = lambda s: pd.to_numeric(s.astype(str).str.rstrip("%"), errors="coerce")
    cols = {c.lower().replace(" ", "").replace("(%)", ""): c for c in lb.columns}
    pick = lambda *ks: next(cols[k] for k in ks if k in cols)
    lb = pd.DataFrame({"team": lb[pick("team")], "ret": pct(lb[pick("portreturn")]), "mdd": pct(lb[pick("portmaxdrawdown")]),
                       "rt": pd.to_numeric(lb[pick("totalround-trip", "totalroundtrip")], errors="coerce"),
                       "expo": pct(lb[pick("avgportexposure")]), "ep": pd.to_numeric(lb[pick("expectedpayoff")], errors="coerce"),
                       "n": pd.to_numeric(lb[pick("stockstraded")], errors="coerce")}).dropna(subset=["ret"])
    if lb.ret.abs().max() < 0.5: lb[["ret", "mdd"]] *= 100
    if lb.expo.max() > 1.5: lb["expo"] /= 100
    lb = lb[lb.team != "Moo_Manow"]
    print(f"state 2026-11-10 (est): NAV {NAV10:,.0f} cash {CASH0:,.0f} peak {PEAK0:,.0f} expo sum {EXPO_SUM0:.2f}/7d  bench {BENCH0[-1]}  "
          f"excess now {(NAV10/1e7-1)*100-(BENCH0[-1]/BENCH0[0]-1)*100:+.2f}  competitors {len(lb)} (expo>=0.5: {(lb.expo>=0.5).sum()})")
    syms = [s for s in C.columns if C[s].notna().sum() > 400]
    starts = [i for i, d in enumerate(C.index) if d >= pd.Timestamp("2024-01-15") and i + N <= len(C)]
    rng = np.random.default_rng(11)
    comp = {i: [competitors(i, rng, lb, syms) for _ in range(3)] for i in starts}
    policies = [("hold", dict(band=None))]
    for thr in (0.51, 0.53):
        for band in (0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, np.inf):
            policies.append((f"stop band {band*100:.2f}% thr {thr}", dict(band=band, thr=thr)))
    rows = []
    for name, kw in policies:
        for label, ss in (("all", starts), ("since 2026-05", starts[-125:])):
            rs = [ours(i, **kw) for i in ss]
            d = pd.DataFrame(rs)
            top1 = top3 = 0; tot = 0
            for i, r in zip(ss, rs):
                for draw in comp[i]:
                    tot += 1
                    if r["elig"]:
                        better = sum(1 for x in draw if x > r["excess"])
                        top1 += better == 0; top3 += better <= 2
            rows.append(dict(policy=name, paths=label, n=len(d), elig=d.elig.mean(), top1=top1 / tot, top3=top3 / tot,
                             ret_ge0=(d.ret >= 0).mean(), common=d.common.mean(), excess=d.excess.mean(), ex_q10=d.excess.quantile(.1),
                             ret=d.ret.mean(), sold=d.sold.notna().mean(), sold_fail=((d.sold.notna()) & (d.ret < 0)).mean()))
    pd.set_option("display.width", 250)
    out = pd.DataFrame(rows)
    fmt = {c: "{:.1%}".format for c in ["elig", "top1", "top3", "ret_ge0", "common", "sold", "sold_fail"]}
    fmt.update({c: "{:.2f}".format for c in ["excess", "ex_q10", "ret"]})
    for label in ("all", "since 2026-05"):
        print(f"\n=== paths: {label}"); print(out[out.paths == label].drop(columns="paths").to_string(index=False, formatters=fmt))

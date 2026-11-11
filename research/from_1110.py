"""Replay from the official 2026-11-10 portfolio with the 2026-11-10 CU board, to decide whether to
change anything for the last 13 trading days (11-27 Nov).

Our side: holdings.csv / results.csv (10 Nov closes) pushed through every historical 13-day path
(close-to-close moves per stock, SET50 closes). A policy acts once, at the open of day `act`
(1 = 12 Nov, the first day a push can reach; 3 = 16 Nov, the new tick table), paying one price
step plus fees per side; otherwise the book is held (take-profit is off above the 10k cushion and
EXIT_RANK 30 makes swaps rare, so 'hold' is what the live code does on almost every path).

Rivals: research/data/cu_board_2026-11-10.csv. Each keeps today's end-of-day exposure (backed out
of the two boards' Average Exposure) in an equal-weight basket of its StocksTraded names drawn at
random. Average exposure is projected over the 20 days. A team short of 5 round-trips qualifies
with probability Q_RT (Set50_Insider gets its own Q_INSIDER, it also needs a 5th stock); a team
with Expected Payoff <= 0 recovers with 15% probability (50% if it has no round-trip yet).
Outputs: P(we are Best-Alpha eligible), P(first / top-3 by Excess among eligible teams),
P(first by Calmar among teams passing the common criteria), and who beats us when we lose.
Usage: python research/from_1110.py [q_insider]"""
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
DAYS_DONE = 7
def step(p, k): return next(t for b, t in (T_NEW if DATES[k] >= "2026-11-16" else T_OLD) if p < b)

h = pd.read_csv("holdings.csv"); h = h[h["Daily Ticks Time"] == h["Daily Ticks Time"].max()]
POS = {x.Symbol: int(x["Actual Volume"]) for _, x in h.iterrows()}
PX0 = {x.Symbol: float(x["Market Price"]) for _, x in h.iterrows()}
COST = {x.Symbol: float(x["Average Cost"]) for _, x in h.iterrows()}
res = pd.read_csv("results.csv").iloc[-1]
CASH0 = float(res["Cash Balance"]); PEAK0 = float(res["Max NAV"]); MDD0 = float(res["Portfolio Maximum Drawdown (%)"])
EXPO_SUM0 = float(res["Average Portfolio Exposure"]) * DAYS_DONE
BENCH0 = [1024.01, 1015.17, 1020.49, 1018.87, 997.86, 1003.04, 1014.83]
NAV0 = CASH0 + sum(POS[s] * PX0[s] for s in POS)
INDEX_W = {"DELTA": 0.0893, "PTT": 0.0878, "KBANK": 0.0717, "SCB": 0.0646, "ADVANC": 0.0590, "BBL": 0.0573, "GULF": 0.0495,
           "BDMS": 0.0446, "CPALL": 0.0433, "AOT": 0.0432, "CPN": 0.0338, "PTTEP": 0.0332, "SCC": 0.0316, "TRUE": 0.0191,
           "CRC": 0.0183, "BH": 0.0190, "TTB": 0.0156, "PTTGC": 0.0158, "CPF": 0.0132, "KKP": 0.0125, "TISCO": 0.0141, "MINT": 0.0114}
HEDGE = ("DELTA", "PTT")
R = C.pct_change(fill_method=None); G = O / C.shift(1) - 1; M = IDX.pct_change()


def mdd(xs):
    pk = None; d = 0.0
    for x in xs:
        pk = x if pk is None or x > pk else pk
        d = max(d, (pk - x) / pk * 100)
    return d


def targets(policy, nav, sh, px):
    """Share targets for the one-off rebalance (None = hold)."""
    val = {s: n * px[s] for s, n in sh.items()}
    basket = [s for s in sh if s not in HEDGE]
    if policy == "hold":
        return None
    if policy == "cash_in":           # spend the idle cash on the basket, keep 0.5% cash
        free = (nav - sum(val.values())) - 0.005 * nav
        add = free / len(basket)
        return {**sh, **{s: sh[s] + int(add / px[s] / 100) * 100 for s in basket}}
    if policy in ("hedge_full", "hedge_full_cash"):   # DELTA and PTT at their full index weight
        tgt = dict(sh)
        need = sum(max(0.0, INDEX_W[s] * nav - val[s]) for s in HEDGE)
        free = (nav - sum(val.values())) - 0.005 * nav
        trim = max(0.0, need - free) if policy == "hedge_full" else 0.0
        winners = [s for s in basket if px[s] * (1 - FEE) - step(px[s], 0) > COST[s]]
        for s in winners:           # fund from winners only: every closed lot is a winning round-trip
            cut = trim * val[s] / sum(val[w] for w in winners)
            tgt[s] = sh[s] - int(cut / px[s] / 100 + 0.999) * 100
        scale = 1.0 if policy == "hedge_full" else min(1.0, free / need) if need > 0 else 0.0
        for s in HEDGE:
            tgt[s] = sh[s] + int(max(0.0, INDEX_W[s] * nav - val[s]) * scale / px[s] / 100) * 100
        return tgt
    if policy == "no_hedge":
        return {**sh, "DELTA": 0, "PTT": 0}
    if policy.startswith("expo"):     # cut the basket to a lower share of NAV, pro rata
        f = float(policy[4:]) / 100
        bval = sum(val[s] for s in basket); want = f * nav - sum(val[s] for s in HEDGE)
        k = max(0.0, min(1.0, want / bval))
        return {**sh, **{s: int(sh[s] * k / 100) * 100 for s in basket}}
    if policy == "index_like":        # swap the basket for the index's top names at index weight (TE minimum)
        names = [s for s in INDEX_W if s in C.columns and s != "TRUE"]
        wsum = sum(INDEX_W[s] for s in names)
        p = {**px}
        return {s: int(0.965 * nav * INDEX_W[s] / wsum / p[s] / 100) * 100 for s in names}
    raise ValueError(policy)


def ours(i, policy="hold", act=1):
    sh = dict(POS); px = {s: PX0.get(s, np.nan) for s in set(POS) | set(INDEX_W)}
    cash = CASH0; peak = max(PEAK0, NAV0); pmdd = MDD0
    bench = list(BENCH0); expo_sum = EXPO_SUM0; traded = 0.0; rts = 0
    # last close for names we may buy
    last = C.iloc[i - 1] if i > 0 else C.iloc[0]
    for s in px:
        if np.isnan(px[s]) and s in C.columns: px[s] = float(last[s]) if not np.isnan(last[s]) else np.nan
    for k in range(N):
        t = i + k
        if k == act:
            po = {s: px[s] * (1 + (0.0 if np.isnan(G[s].iloc[t]) else G[s].iloc[t])) for s in px if s in G.columns and not np.isnan(px[s])}
            nav_o = cash + sum(n * po[s] for s, n in sh.items())
            tgt = targets(policy, nav_o, sh, po)
            if tgt is not None:
                for s in sorted(set(sh) | set(tgt), key=lambda s: tgt.get(s, 0) - sh.get(s, 0)):   # sells first
                    d = tgt.get(s, 0) - sh.get(s, 0)
                    if d == 0: continue
                    if d < 0:
                        cash += -d * (po[s] - step(po[s], k)) * (1 - FEE); rts += 1
                    else:
                        cash -= d * (po[s] + step(po[s], k)) * (1 + FEE)
                    traded += abs(d) * po[s]
                    sh[s] = sh.get(s, 0) + d
                sh = {s: n for s, n in sh.items() if n > 0}
        # every name moves close to close (names we do not hold too, so a later buy sees the right level)
        for s in px:
            if s in R.columns:
                r = R[s].iloc[t]; px[s] *= 1 + (0.0 if np.isnan(r) else r)
        m = M.iloc[t]; bench.append(bench[-1] * (1 + (0.0 if np.isnan(m) else m)))
        nav = cash + sum(n * px[s] for s, n in sh.items())
        expo_sum += (nav - cash) / nav
        peak = max(peak, nav); pmdd = max(pmdd, (peak - nav) / peak * 100)
    ret = (nav / 1e7 - 1) * 100; b = (bench[-1] / bench[0] - 1) * 100; bm = mdd(bench)
    common = pmdd < 1.5 * bm and expo_sum / 20 >= 0.5
    return dict(ret=ret, excess=ret - b, pmdd=pmdd, bmdd=bm, calmar=ret / pmdd, common=common,
                elig=common and ret >= 0 and ret - b >= 0, cost=traded / 1e7 * 100, rts=rts)


def load_board():
    def rd(p):
        d = pd.read_csv(p)
        for c in ["ExcessReturn", "PortReturn", "PortMaxdrawdown", "AvgPortExposure"]:
            d[c] = d[c].astype(str).str.rstrip("%").astype(float)
        return d.set_index("Team")
    b10, b9 = rd("research/data/cu_board_2026-11-10.csv"), rd("research/data/cu_board_2026-11-09.csv")
    days = {"2026-11-02": 7, "2026-11-03": 6, "2026-11-04": 5, "2026-11-09": 2, "2026-11-10": 1}
    out = []
    for t, r in b10.iterrows():
        if t == "Moo_Manow": continue
        n = days[r.FirstRun]
        e_day = r.AvgPortExposure if n == 1 else r.AvgPortExposure * n - b9.loc[t, "AvgPortExposure"] * (n - 1)
        out.append(dict(team=t, ret=r.PortReturn, mdd=r.PortMaxdrawdown, rt=r.TotalRoundTrip, ep=r.ExpectedPayoff,
                        n=int(r.StocksTraded), days=n, expo_avg=r.AvgPortExposure / 100, expo_day=min(1.0, max(0.0, e_day / 100))))
    return pd.DataFrame(out)


def rivals(i, rng, lb, syms, q_rt=0.5, q_insider=0.5):
    mpath = M.iloc[i:i + N].fillna(0)
    bench = BENCH0 + list(BENCH0[-1] * (1 + mpath).cumprod()); bm = mdd(bench); b_end = (bench[-1] / bench[0] - 1) * 100
    out = []
    for _, t in lb.iterrows():
        e = t.expo_day
        # avg exposure over the team's 20-day window (late joiners: their own days)
        if (t.expo_avg * t.days + e * N) / (t.days + N) < 0.5: continue
        if t.team == "Set50_Insider":
            if rng.random() >= q_insider: continue
        elif t.rt < 5 and rng.random() >= q_rt: continue
        if t.ep <= 0 and t.team != "Set50_Insider" and rng.random() >= (0.5 if t.rt == 0 else 0.15): continue
        if e < 0.05: continue
        names = rng.choice(syms, size=min(max(int(t.n), 3), len(syms)), replace=False)
        path = (1 + R[names].iloc[i:i + N].fillna(0).mean(axis=1)).cumprod()
        nav = (1 + t.ret / 100) * (1 + e * (path - 1))
        ret = float((nav.iloc[-1] - 1) * 100)
        peak = max(1.0, 1 + t.ret / 100)
        dd = max(t.mdd, mdd([peak] + list(nav)))
        if dd >= 1.5 * bm: continue
        out.append(dict(team=t.team, excess=ret - b_end, ret=ret, calmar=ret / dd if dd > 0 else 0.0, alpha=ret >= 0 and ret - b_end >= 0))
    return out


if __name__ == "__main__":
    q_ins = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    lb = load_board()
    print(f"state 2026-11-10: NAV {NAV0:,.0f} cash {CASH0:,.0f} ({CASH0/NAV0:.1%}) peak {PEAK0:,.0f} MDD {MDD0}  expo sum {EXPO_SUM0:.2f}/{DAYS_DONE}d  "
          f"excess {(NAV0/1e7-1)*100-(BENCH0[-1]/BENCH0[0]-1)*100:+.2f}  rivals {len(lb)}  q_insider {q_ins}")
    syms = [s for s in C.columns if C[s].notna().sum() > 400]
    starts = [i for i, d in enumerate(C.index) if d >= pd.Timestamp("2024-01-15") and i + N <= len(C)]
    rng = np.random.default_rng(1110)
    DRAWS = 4
    comp = {i: [rivals(i, rng, lb, syms, q_insider=q_ins) for _ in range(DRAWS)] for i in starts}
    policies = [("hold", "hold", 1), ("cash_in", "cash_in", 1), ("hedge_full 12 Nov", "hedge_full", 1), ("hedge_full 16 Nov", "hedge_full", 3),
                ("hedge_full_cash 16 Nov", "hedge_full_cash", 3), ("no_hedge", "no_hedge", 1), ("expo 80", "expo80", 1), ("expo 70", "expo70", 1),
                ("index_like 16 Nov", "index_like", 3)]
    rows = []; beaten = {}
    for name, pol, act in policies:
        for label, ss in (("all", starts), ("since 2026-05", starts[-125:])):
            rs = [ours(i, pol, act) for i in ss]
            d = pd.DataFrame(rs)
            top1 = top3 = cal1 = tot = 0
            who = {}
            for i, r in zip(ss, rs):
                for draw in comp[i]:
                    tot += 1
                    if r["elig"]:
                        better = [x for x in draw if x["alpha"] and x["excess"] > r["excess"]]
                        top1 += not better; top3 += len(better) <= 2
                        if better:
                            w = max(better, key=lambda x: x["excess"])["team"]; who[w] = who.get(w, 0) + 1
                    if r["common"] and r["ret"] > 0:
                        cal1 += all(x["calmar"] <= r["calmar"] for x in draw)
            if label == "all": beaten[name] = who
            rows.append(dict(policy=name, paths=label, n=len(d), elig=d.elig.mean(), top1=top1 / tot, top3=top3 / tot, calmar1=cal1 / tot,
                             ret_ge0=(d.ret >= 0).mean(), excess=d.excess.mean(), ex_sd=d.excess.std(), ex_q10=d.excess.quantile(.1),
                             ret=d.ret.mean(), turnover=d.cost.mean(), sells=d.rts.mean()))
    pd.set_option("display.width", 250)
    out = pd.DataFrame(rows)
    fmt = {c: "{:.1%}".format for c in ["elig", "top1", "top3", "calmar1", "ret_ge0"]}
    fmt.update({c: "{:.2f}".format for c in ["excess", "ex_sd", "ex_q10", "ret", "turnover", "sells"]})
    print("turnover = traded value as % of 10M; sells = positions sold (each closes one or more FIFO lots)")
    for label in ("all", "since 2026-05"):
        print(f"\n=== paths: {label}"); print(out[out.paths == label].drop(columns="paths").to_string(index=False, formatters=fmt))
    tot = len(starts) * DRAWS
    print("\nwho takes first place from us (share of all path-draws):")
    for name in ("hold", "hedge_full 16 Nov", "index_like 16 Nov"):
        w = sorted(beaten[name].items(), key=lambda x: -x[1])[:6]
        print(f"  {name:22s} " + "  ".join(f"{t} {c/tot:.1%}" for t, c in w))

    # how 'hold' moves with the market over the 13 days (SET50 change in points of the 2 Nov base)
    hold = [ours(i, "hold", 1) for i in starts]
    bchg = np.array([((1 + M.iloc[i:i + N].fillna(0)).prod() - 1) * 100 * BENCH0[-1] / BENCH0[0] for i in starts])
    ret0 = (NAV0 / 1e7 - 1) * 100; ex0 = ret0 - (BENCH0[-1] / BENCH0[0] - 1) * 100
    br = np.polyfit(bchg, [r["ret"] - ret0 for r in hold], 1); be = np.polyfit(bchg, [r["excess"] - ex0 for r in hold], 1)
    x0 = -ret0 / br[0]
    print(f"\nhold vs market: return change = {br[0]:.2f} x SET50 change {br[1]:+.2f}; excess change = {be[0]:+.2f} x SET50 change {be[1]:+.2f}")
    print(f"return reaches 0 near SET50 {BENCH0[-1] + x0 / 100 * BENCH0[0]:.0f} ({x0 * BENCH0[0] / BENCH0[-1]:+.1f}% from {BENCH0[-1]})")
    # Expected-Payoff freeze: a sale at a loss is refused once realized round-trip P&L would drop under EP_MARGIN
    cush = float(res["Expected Payoff"]) * int(res["Total Round-Trip"]); margin = 500.0
    print(f"\nrealized round-trip cushion {cush:,.0f} THB (EP_MARGIN {margin:.0f}): selling a whole position is refused below")
    for s in POS:
        n, c, p = POS[s], COST[s], PX0[s]
        freeze = (c * n - (cush - margin)) / (n * (1 - FEE)) + step(p, 0)
        pnl_now = n * ((p - step(p, 0)) * (1 - FEE) - c)
        print(f"  {s:7s} {n * p / NAV0:5.1%} of NAV  close {p:7.2f}  avg cost {c:7.2f}  sell-all P&L now {pnl_now:+9,.0f}  "
              f"frozen below {freeze:7.2f} ({(freeze / p - 1) * 100:+.1f}%)")

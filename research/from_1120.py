"""Endgame replay from the official 19 Nov state (from_1119.py moved on: 6 days left, 20-27 Nov).
Our book: official 19 Nov holdings and results row, at the 19 Nov closes (research/data/set50_last_2026-11-19.csv).
Rivals: start from the official 19 Nov board (Coracias now passes EP).
Original docstring follows.


Our side: the official 16 Nov book (holdings.csv / results.csv) marked at the 17 Nov closes read from set.or.th
(research/data/set50_last_2026-11-19.csv; no order on 17 Nov assumed), then pushed through every historical
8-day path (18-27 Nov). Policies decide at each day's open from what our own code can see (own NAV, own
return/excess, the index), pay one price step plus fees per side, and track realized round-trip P&L (EP > 0 is a
qualification rule) and closed lots (Most Active). Lots per position: 76 open lots (101 buy orders - 25 closed),
spread 7 per basket name and 3 per hedge name; a partial sale closes the matching share of a position's lots.

Rivals: research/data/cu_board_2026-11-16.csv (as in from_1116.py), with 17 Nov applied from the actual 17 Nov
stock moves on each rival's random basket, then the same 8 historical days as ours. If
research/data/cu_board_2026-11-17.csv exists (official board ~07:40 on 18 Nov), rivals start from it instead.
Our own side stays on the marked 17 Nov book until results.csv / holdings.csv carry the 17 Nov row.

Scenarios transform the 8 future days of every path (same transform for us and for rivals):
  mkt-5 / mkt-8 / mkt+4 : every day shifted so SET50 ends at that cumulative move; each stock gets beta x shift
  delta+10 / delta-10   : DELTA jumps on 19 Nov (NVIDIA earnings), the index moves by DELTA's weight x jump
  coracias_ep           : Coracias's Expected Payoff turns positive (passes the rules for sure)
  insider_best / maxus_best / both_best : the team repeats its best day so far (+0.96pp / +0.81pp) on 19 Nov
Usage: python research/from_1117.py [scenario ...]   (default: all)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import bt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
C, O, H, L, V, IDX = bt.load()
FEE = 0.00157 * 1.07
T_NEW = ((2, 0.01), (10, 0.02), (25, 0.05), (50, 0.10), (100, 0.25), (200, 0.50), (400, 1.00), (1e12, 2.00))
DATES = ["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
N = len(DATES)
def step(p): return next(t for b, t in T_NEW if p < b)

SYMS = list(C.columns); SI = {s: j for j, s in enumerate(SYMS)}
R = C.pct_change(fill_method=None).fillna(0.0).values; G = (O / C.shift(1) - 1).fillna(0.0).values
M = IDX.pct_change().fillna(0.0).values
sel = C.index >= pd.Timestamp("2024-01-01")
BETA = np.array([np.cov(R[sel, j], M[sel])[0, 1] / M[sel].var() for j in range(len(SYMS))])

# ---- state at the 17 Nov close
h = pd.read_csv("holdings.csv"); h = h[h["Daily Ticks Time"] == h["Daily Ticks Time"].max()]
last17 = pd.read_csv("research/data/set50_last_2026-11-19.csv").set_index("sym")
R17 = np.zeros(len(SYMS))
for s, x in last17.iterrows():
    if s in SI: R17[SI[s]] = x.c1117 / (x.c1117 - x.chg) - 1
POS = {x.Symbol: int(x["Actual Volume"]) for _, x in h.iterrows()}
COST = {x.Symbol: float(x["Average Cost"]) for _, x in h.iterrows()}
PX0 = {s: float(last17.loc[s, "c1117"]) for s in last17.index}
HEDGE = ("DELTA", "PTT")
LOTS0 = {s: (3 if s in HEDGE else 7) for s in POS}
res = pd.read_csv("results.csv").iloc[-1]
CASH0 = float(res["Cash Balance"]); PEAK0 = float(res["Max NAV"]); MDD_PREV = float(res["Portfolio Maximum Drawdown (%)"])
CUSH0 = float(res["Expected Payoff"]) * int(res["Total Round-Trip"]); RT0 = int(res["Total Round-Trip"])
NAV0 = CASH0 + sum(POS[s] * PX0[s] for s in POS)
MDD0 = max(MDD_PREV, (PEAK0 - NAV0) / PEAK0 * 100)
EXPO_SUM0 = float(res["Average Portfolio Exposure"]) * 14   # results.csv carries the 19 Nov row
DAYS_DONE = 14
BENCH0 = [1024.01, 1015.17, 1020.49, 1018.87, 997.86, 1003.04, 1014.83, 1019.46, 1019.31, 1024.99, 1025.21, 1008.47, 1005.65, 1004.16]
INDEX_W = {"DELTA": 0.0893, "PTT": 0.0878, "KBANK": 0.0717, "SCB": 0.0646, "ADVANC": 0.0590, "BBL": 0.0573, "GULF": 0.0495,
           "BDMS": 0.0446, "CPALL": 0.0433, "AOT": 0.0432, "CPN": 0.0338, "PTTEP": 0.0332, "SCC": 0.0316, "TRUE": 0.0191,
           "CRC": 0.0183, "BH": 0.0190, "TTB": 0.0156, "PTTGC": 0.0158, "CPF": 0.0132, "KKP": 0.0125, "TISCO": 0.0141, "MINT": 0.0114}
MIN_SUM = 0.53 * 20     # the live code's exposure margin (rule is 0.50)
EP_MARGIN = 500.0


def mdd(xs):
    pk = None; d = 0.0
    for x in xs:
        pk = x if pk is None or x > pk else pk
        d = max(d, (pk - x) / pk * 100)
    return d


# ---------------------------------------------------------------- scenarios
def scenario(name, i):
    """8x(S) stock returns, 8 index returns, 8x(S) open gaps for path i, plus rival tweaks."""
    Rp, Mp, Gp = R[i:i + N].copy(), M[i:i + N].copy(), G[i:i + N].copy()
    tweak = {}
    if name.startswith("mkt"):
        tgt = float(name[3:]) / 100
        d = (np.log1p(tgt) - np.log1p(Mp).sum()) / N
        Mn = np.expm1(np.log1p(Mp) + d)
        Rp = Rp + np.outer(Mn - Mp, BETA); Mp = Mn
    elif name.startswith("delta"):
        J = float(name[5:]) / 100; j = SI["DELTA"]
        Rp[1, j] = (1 + Rp[1, j]) * (1 + J) - 1; Mp[1] += INDEX_W["DELTA"] * J
    elif name == "coracias_ep":
        tweak["force"] = {"Coracias"}
    elif name == "insider_best":
        tweak["bump"] = {"Set50_Insider": 0.0096}
    elif name == "maxus_best":
        tweak["bump"] = {"maxus_claudius_fablus": 0.0081}
    elif name == "both_best":
        tweak["bump"] = {"Set50_Insider": 0.0096, "maxus_claudius_fablus": 0.0081}
    return Rp, Mp, Gp, tweak


# ---------------------------------------------------------------- policies
# A policy is (name, fn). fn(k, st) is called at the open of day k and returns share targets or None.
def _basket(sh): return [s for s in sh if s not in HEDGE]


def once(kind, act=0):
    def fn(k, st):
        if k != act: return None
        return static_targets(kind, st)
    return fn


def static_targets(kind, st):
    sh, px, nav = st["sh"], st["po"], st["nav_o"]
    val = {s: n * px[s] for s, n in sh.items()}
    basket = _basket(sh)
    if kind == "cash_in":
        free = st["cash"] - 0.005 * nav; add = free / len(basket)
        return {**sh, **{s: sh[s] + int(add / px[s] / 100) * 100 for s in basket}}
    if kind in ("hedge_full", "hedge_full_cash"):
        tgt = dict(sh)
        need = sum(max(0.0, INDEX_W[s] * nav - val.get(s, 0)) for s in HEDGE)
        free = st["cash"] - 0.005 * nav
        trim = max(0.0, need - free) if kind == "hedge_full" else 0.0
        winners = [s for s in basket if (px[s] - step(px[s])) * (1 - FEE) > COST[s]]
        for s in winners:
            cut = trim * val[s] / sum(val[w] for w in winners)
            tgt[s] = sh[s] - int(cut / px[s] / 100 + 0.999) * 100
        scale = 1.0 if kind == "hedge_full" else (min(1.0, free / need) if need > 0 else 0.0)
        for s in HEDGE:
            tgt[s] = sh.get(s, 0) + int(max(0.0, INDEX_W[s] * nav - val.get(s, 0)) * scale / px[s] / 100) * 100
        return tgt
    if kind == "no_hedge":
        return {**sh, "DELTA": 0, "PTT": 0}
    if kind.startswith("expo"):
        f = float(kind[4:]) / 100
        bval = sum(val[s] for s in basket); want = f * nav - sum(val.get(s, 0) for s in HEDGE)
        kk = max(0.0, min(1.0, want / bval))
        return {**sh, **{s: int(sh[s] * kk / 100) * 100 for s in basket}}
    if kind == "index_like":
        names = [s for s in INDEX_W if s in SI and s != "TRUE"]
        wsum = sum(INDEX_W[s] for s in names)
        return {s: int(0.965 * nav * INDEX_W[s] / wsum / px[s] / 100) * 100 for s in names}
    if kind.startswith("churn"):   # Most Active: sell `frac` of every winning lot stack and buy the same shares back (pays both sides)
        frac = 1.0 if kind == "churn_full" else 1 / 3
        st["rebuy"] = {s: int(n * frac / 100) * 100 for s, n in sh.items() if (px[s] - step(px[s])) * (1 - FEE) > COST[s]}
        return {s: n - st["rebuy"].get(s, 0) for s, n in sh.items()}
    if kind == "cashout":       # keep only what the 53% average-exposure margin still needs: losers first, then winners pro rata
        days_left = N - st["k"]
        keep = max(0.0, MIN_SUM - st["expo_sum"]) / days_left * 1.15 * nav
        loss = {s: sh[s] * ((px[s] - step(px[s])) * (1 - FEE) - COST[s]) for s in sh}
        losers = sorted([s for s in sh if loss[s] <= 0], key=lambda s: loss[s])   # deepest loss kept first
        tgt = {}; left = keep
        for s in losers:
            n = min(sh[s], int(max(0.0, left) / px[s] / 100) * 100)
            tgt[s] = n; left -= n * px[s]
        winners = [s for s in sh if s not in losers]
        wv = sum(val[s] for s in winners)
        kk = max(0.0, min(1.0, left / wv)) if wv > 0 else 0.0
        tgt.update({s: int(sh[s] * kk / 100) * 100 for s in winners})
        return tgt
    raise ValueError(kind)


def floor_trigger(level, kind="cashout"):
    """At the open after a close with Total Return below `level` %, cut to the exposure the rules still need."""
    def fn(k, st):
        if st.get("fired"): return None
        if st["ret_close"] < level:
            st["fired"] = True; return static_targets(kind, st)
        return None
    return fn


def lock_trigger(excess_level, kind="cashout", from_k=0):
    """At the open after a close with our Excess at or above `excess_level` %, lock it in."""
    def fn(k, st):
        if st.get("fired") or k < from_k: return None
        if st["excess_close"] >= excess_level and st["ret_close"] > 0.3:
            st["fired"] = True; return static_targets(kind, st)
        return None
    return fn


def rally_trigger(level, kind="hedge_full"):
    """At the open after SET50 closes `level` % or more above its 17 Nov close, apply `kind` once."""
    def fn(k, st):
        if st.get("fired"): return None
        if st["idx_cum"] >= level:
            st["fired"] = True; return static_targets(kind, st)
        return None
    return fn


def late_floor(level, from_k, kind="cashout"):
    def fn(k, st):
        if st.get("fired") or k < from_k: return None
        if st["ret_close"] < level:
            st["fired"] = True; return static_targets(kind, st)
        return None
    return fn


def ours(Rp, Mp, Gp, fn):
    sh = dict(POS); lots = dict(LOTS0); px = dict(PX0)
    cash = CASH0; peak = max(PEAK0, NAV0); pmdd = MDD0; cush = CUSH0; rts = RT0
    bench = list(BENCH0); expo_sum = EXPO_SUM0; traded = 0.0
    st = {"idx_cum": 0.0, "ret_close": (NAV0 / 1e7 - 1) * 100, "excess_close": (NAV0 / 1e7 - 1) * 100 - (bench[-1] / bench[0] - 1) * 100}
    for k in range(N):
        po = {s: px[s] * (1 + Gp[k, SI[s]]) for s in px if s in SI}
        nav_o = cash + sum(n * po[s] for s, n in sh.items())
        st.update(k=k, sh=sh, po=po, nav_o=nav_o, cash=cash, expo_sum=expo_sum)
        tgt = fn(k, st) if fn else None
        if tgt is not None:
            for s in sorted(set(sh) | set(tgt), key=lambda s: tgt.get(s, 0) - sh.get(s, 0)):   # sells first
                d = tgt.get(s, 0) - sh.get(s, 0)
                if d == 0: continue
                p = po[s]
                if d < 0:
                    net = (p - step(p)) * (1 - FEE)
                    if net < COST[s] and cush + -d * (net - COST[s]) < EP_MARGIN:
                        continue        # the live code's EP guard: a sale that would leave realized RT P&L < 500 is refused
                    cash += -d * net; cush += -d * (net - COST[s])
                    closed = lots[s] if -d >= sh[s] else int(lots[s] * (-d) / sh[s])
                    rts += closed; lots[s] -= closed
                else:
                    cost_in = (p + step(p)) * (1 + FEE)
                    cash -= d * cost_in
                    lots[s] = lots.get(s, 0) + 1
                traded += abs(d) * p
                sh[s] = sh.get(s, 0) + d
            for s, n in st.pop("rebuy", {}).items():
                p = po[s]; cash -= n * (p + step(p)) * (1 + FEE); traded += n * p
                sh[s] = sh.get(s, 0) + n; lots[s] = lots.get(s, 0) + 1
            sh = {s: n for s, n in sh.items() if n > 0}
        for s in px:
            if s in SI: px[s] *= 1 + Rp[k, SI[s]]
        bench.append(bench[-1] * (1 + Mp[k]))
        nav = cash + sum(n * px[s] for s, n in sh.items())
        expo_sum += (nav - cash) / nav
        peak = max(peak, nav); pmdd = max(pmdd, (peak - nav) / peak * 100)
        st["idx_cum"] = (bench[-1] / BENCH0[-1] - 1) * 100
        st["ret_close"] = (nav / 1e7 - 1) * 100; st["excess_close"] = st["ret_close"] - (bench[-1] / bench[0] - 1) * 100
    ret = (nav / 1e7 - 1) * 100; b = (bench[-1] / bench[0] - 1) * 100; bm = mdd(bench)
    common = pmdd < 1.5 * bm and expo_sum / 20 >= 0.5 and cush > 0
    return dict(ret=ret, excess=ret - b, pmdd=pmdd, calmar=ret / pmdd, common=common,
                elig=common and ret >= 0 and ret - b >= 0, cost=traded / 1e7 * 100, rts=rts, ep=cush / rts, expo=expo_sum / 20)


B17 = True   # rivals start from the latest official board (19 Nov)   # once the official 17 Nov board is out, rivals start from it


def load_board():
    def rd(p):
        d = pd.read_csv(p)
        for c in ["ExcessReturn", "PortReturn", "PortMaxdrawdown", "AvgPortExposure"]:
            d[c] = d[c].astype(str).str.rstrip("%").astype(float)
        return d.set_index("Team")
    if B17:
        b10, b9 = rd("research/data/cu_board_2026-11-19.csv"), rd("research/data/cu_board_2026-11-18.csv")
        days = {"2026-11-02": 14, "2026-11-03": 13, "2026-11-04": 12, "2026-11-09": 9, "2026-11-10": 8, "2026-11-11": 7}
    else:
        b10, b9 = rd("research/data/cu_board_2026-11-18.csv"), rd("research/data/cu_board_2026-11-17.csv")
        days = {"2026-11-02": 13, "2026-11-03": 12, "2026-11-04": 11, "2026-11-09": 8, "2026-11-10": 7, "2026-11-11": 6}
    out = []
    for t, r in b10.iterrows():
        if t == "Moo_Manow": continue
        n = days[r.FirstRun]
        e_day = r.AvgPortExposure if (n == 1 or t not in b9.index) else r.AvgPortExposure * n - b9.loc[t, "AvgPortExposure"] * (n - 1)
        out.append(dict(team=t, ret=r.PortReturn, mdd=r.PortMaxdrawdown, rt=r.TotalRoundTrip, ep=r.ExpectedPayoff,
                        n=int(r.StocksTraded), days=n, expo_avg=r.AvgPortExposure / 100, expo_day=min(1.0, max(0.0, e_day / 100))))
    return pd.DataFrame(out)


def rivals(Rp, Mp, tweak, rng, lb, syms_idx, q_rt=0.5):
    if B17:
        Rf, Mf, bench = Rp, Mp, BENCH0 + list(BENCH0[-1] * np.cumprod(1 + Mp)); d19 = 1
    else:
        Rf = np.vstack([R17, Rp]); Mf = np.concatenate([[BENCH0[-1] / BENCH0[-2] - 1], Mp])
        bench = BENCH0[:-1] + list(BENCH0[-2] * np.cumprod(1 + Mf)); d19 = 2
    bm = mdd(bench); b_end = (bench[-1] / bench[0] - 1) * 100
    force = tweak.get("force", set()); bump = tweak.get("bump", {})
    out = []
    for t in lb.itertuples():
        e = t.expo_day
        nleft = N if B17 else N + 1
        if (t.expo_avg * t.days + e * nleft) / (t.days + nleft) < 0.5: continue
        if t.team not in force:
            if t.rt < 5 and rng.random() >= q_rt: continue
            if t.ep <= 0 and rng.random() >= (0.5 if t.rt == 0 else 0.15): continue
        if e < 0.05: continue
        names = rng.choice(syms_idx, size=min(max(int(t.n), 3), len(syms_idx)), replace=False)
        path = np.cumprod(1 + Rf[:, names].mean(axis=1))
        nav = (1 + t.ret / 100) * (1 + e * (path - 1))
        if t.team in bump: nav[d19:] *= 1 + bump[t.team]     # from 19 Nov
        ret = float((nav[-1] - 1) * 100)
        dd = max(t.mdd, mdd([max(1.0, 1 + t.ret / 100)] + list(nav)))
        if dd >= 1.5 * bm: continue
        out.append((t.team, ret - b_end, ret, ret / dd if dd > 0 else 0.0, ret >= 0 and ret - b_end >= 0))
    return out


POLICIES = [
    ("hold", None),
    ("cash_in 18", once("cash_in")),
    ("hedge_full_cash 18", once("hedge_full_cash")),
    ("hedge_full 18", once("hedge_full")),
    ("no_hedge 18", once("no_hedge")),
    ("expo80 18", once("expo80")),
    ("index_like 18", once("index_like")),
    ("cashout 18", once("cashout", 0)),
    ("cashout 20", once("cashout", 2)),
    ("cashout 24", once("cashout", 4)),
    ("cashout 26", once("cashout", 6)),
    ("index_like 24", once("index_like", 4)),
    ("floor 1.5 -> cashout", floor_trigger(1.5)),
    ("floor 1.0 -> cashout", floor_trigger(1.0)),
    ("floor 0.5 -> cashout", floor_trigger(0.5)),
    ("floor 0.0 -> cashout", floor_trigger(0.0)),
    ("floor -0.3 -> cashout", floor_trigger(-0.3)),
    ("expo60 18", once("expo60")),
    ("floor 0.0 -> expo60", floor_trigger(0.0, "expo60")),
    ("floor 1.0 -> index_like", floor_trigger(1.0, "index_like")),
    ("floor 1.0 from 24", late_floor(1.0, 4)),
    ("floor 1.5 from 24", late_floor(1.5, 4)),
    ("hedge_full 20", once("hedge_full", 1 + 1)),
    ("hedge_full_cash 20", once("hedge_full_cash", 2)),
    ("rally 1.5 -> hedge_full", rally_trigger(1.5)),
    ("rally 2.5 -> hedge_full", rally_trigger(2.5)),
    ("lock ex>=4.0", lock_trigger(4.0)),
    ("lock ex>=4.5", lock_trigger(4.5)),
    ("churn_third 18", once("churn_third")),
    ("churn_full 18", once("churn_full")),
]
SCENARIOS = ["base", "mkt-3", "mkt-5", "mkt-8", "mkt+4", "delta+10", "delta-10", "coracias_ep", "insider_best", "maxus_best", "both_best"]


def evaluate(scen, policies, starts, lb, syms_idx, draws=4, seed=1117):
    rng = np.random.default_rng(seed)
    comp = {}; paths = {}
    for i in starts:
        Rp, Mp, Gp, tw = scenario(scen, i)
        paths[i] = (Rp, Mp, Gp)
        comp[i] = [rivals(Rp, Mp, tw, rng, lb, syms_idx) for _ in range(draws)]
    rows = []; beaten = {}
    for name, fn in policies:
        res_all = {i: ours(*paths[i], fn) for i in starts}
        for label, ss in (("all", starts), ("since 2026-05", starts[-125:])):
            top1 = top3 = cal1 = tot = 0; who = {}
            for i in ss:
                r = res_all[i]
                for draw in comp[i]:
                    tot += 1
                    if r["elig"]:
                        better = [x for x in draw if x[4] and x[1] > r["excess"]]
                        top1 += not better; top3 += len(better) <= 2
                        if better:
                            w = max(better, key=lambda x: x[1])[0]; who[w] = who.get(w, 0) + 1
                    if r["common"] and r["ret"] > 0:
                        cal1 += all(x[3] <= r["calmar"] for x in draw)
            d = pd.DataFrame([res_all[i] for i in ss])
            if label == "all": beaten[name] = {k: v / tot for k, v in who.items()}
            rows.append(dict(scenario=scen, policy=name, paths=label, n=len(d), elig=d.elig.mean(), top1=top1 / tot, top3=top3 / tot,
                             calmar1=cal1 / tot, ret_ge0=(d.ret >= 0).mean(), excess=d.excess.mean(), ex_sd=d.excess.std(),
                             ret=d.ret.mean(), turnover=d.cost.mean(), rts=d.rts.mean(), ep_min=d.ep.min(), expo_min=d.expo.min()))
    return pd.DataFrame(rows), beaten


if __name__ == "__main__":
    scens = sys.argv[1:] or SCENARIOS
    lb = load_board()
    b = (BENCH0[-1] / BENCH0[0] - 1) * 100; ret0 = (NAV0 / 1e7 - 1) * 100
    print(f"rivals from the {'17' if B17 else '16 Nov board + actual 17 Nov moves'} board")
    print(f"state 2026-11-17 close (marked): NAV {NAV0:,.0f} cash {CASH0:,.0f} ({CASH0/NAV0:.1%}) peak {PEAK0:,.0f} MDD {MDD0:.2f} "
          f"return {ret0:+.2f} SET50 {b:+.2f} excess {ret0 - b:+.2f}  expo sum {EXPO_SUM0:.2f}/{DAYS_DONE}d  RT {RT0} cushion {CUSH0:,.0f}  "
          f"bench MDD {mdd(BENCH0):.2f} -> limit {1.5 * mdd(BENCH0):.2f}")
    syms_idx = np.array([SI[s] for s in SYMS if C[s].notna().sum() > 400])
    starts = [i for i, d in enumerate(C.index) if d >= pd.Timestamp("2024-01-15") and i + N <= len(C)]
    pd.set_option("display.width", 250)
    fmt = {c: "{:.1%}".format for c in ["elig", "top1", "top3", "calmar1", "ret_ge0", "expo_min"]}
    fmt.update({c: "{:.2f}".format for c in ["excess", "ex_sd", "ret", "turnover"]})
    fmt.update({"rts": "{:.0f}".format, "ep_min": "{:.0f}".format})
    allrows = []
    for sc in scens:
        pols = POLICIES if sc == "base" else [p for p in POLICIES if p[0] in (
            "hold", "hedge_full_cash 18", "hedge_full 18", "no_hedge 18", "expo80 18", "index_like 18", "cashout 18", "cashout 20",
            "floor 1.5 -> cashout", "floor 1.0 -> cashout", "floor 0.5 -> cashout", "floor 0.0 -> cashout", "floor -0.3 -> cashout", "expo60 18", "floor 0.0 -> expo60", "floor 1.0 -> index_like", "lock ex>=4.0",
            "floor 1.0 from 24", "floor 1.5 from 24", "hedge_full 20", "hedge_full_cash 20", "rally 1.5 -> hedge_full", "rally 2.5 -> hedge_full")]
        out, beaten = evaluate(sc, pols, starts, lb, syms_idx)
        allrows.append(out)
        for label in ("all", "since 2026-05"):
            print(f"\n=== scenario {sc} | paths: {label}")
            print(out[out.paths == label].drop(columns=["paths", "scenario"]).to_string(index=False, formatters=fmt))
        w = sorted(beaten["hold"].items(), key=lambda x: -x[1])[:6]
        print("  who takes first from 'hold': " + "  ".join(f"{t} {c:.1%}" for t, c in w))
        sys.stdout.flush()
    pd.concat(allrows).to_csv("research/data/from_1120_" + ("all" if not sys.argv[1:] else "_".join(scens)) + ".csv", index=False)


def after_down_days(thr=-1.2, policies_names=("hold", "hedge_full_cash 18", "hedge_full 18", "expo80 18", "cashout 18",
                                              "floor 1.5 -> cashout", "floor 1.0 -> cashout", "lock ex>=4.0")):
    """Q4: condition the base replay on paths that start the day after a SET50 close-to-close fall of thr % or worse
    (17 Nov was -1.63%): forward 8-day SET50 move, and the policy ranking on that subset."""
    lb = load_board()
    syms_idx = np.array([SI[s] for s in SYMS if C[s].notna().sum() > 400])
    first = int(np.argmax(C.index >= pd.Timestamp("2023-10-01")))
    allst = [i for i in range(first, len(C) - N + 1)]
    fwd = np.array([(np.prod(1 + M[i:i + N]) - 1) * 100 for i in allst])
    prev = np.array([M[i - 1] * 100 for i in allst])
    cond = prev <= thr
    print(f"\nQ4: SET50 8-day forward move after a day <= {thr}% (paths from {C.index[first].date()}):")
    print(f"  after down day: n {cond.sum()}  mean {fwd[cond].mean():+.2f}%  median {np.median(fwd[cond]):+.2f}%  "
          f"P(<= -2.6%) {(fwd[cond] <= -2.6).mean():.1%}  P(<= -5%) {(fwd[cond] <= -5).mean():.1%}")
    print(f"  all other days: n {(~cond).sum()}  mean {fwd[~cond].mean():+.2f}%  median {np.median(fwd[~cond]):+.2f}%  "
          f"P(<= -2.6%) {(fwd[~cond] <= -2.6).mean():.1%}  P(<= -5%) {(fwd[~cond] <= -5).mean():.1%}")
    # 2-day-later subsets too (we act on 18 Nov, the day after the drop): forward move from the day after
    starts = [i for i, c in zip(allst, cond) if c]
    pols = [p for p in POLICIES if p[0] in policies_names]
    out, _ = evaluate("base", pols, starts, lb, syms_idx, seed=4)
    out = out[out.paths == "all"]
    print(out[["policy", "n", "elig", "top1", "top3", "calmar1", "ret_ge0", "excess", "ex_sd"]].to_string(index=False))
    return out

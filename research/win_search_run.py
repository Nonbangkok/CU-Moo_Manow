"""Runs the strategy families of win_search.py and prints/saves the tables.
Usage: python research/win_search_run.py [families ...]   families: base cash derisk swap1 multi random dynamic grid"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w
from win_search import rule, chain, simulate, score, vec, SI, SYMS, S, N

pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500)
COLS = ["policy", "first", "d_first", "se", "top3", "d_top3", "prize_k", "elig", "ret_ge0", "calmar1", "ret", "ret_sd", "ret_p10", "ret_p90", "mdd_fail", "ep_fail", "turnover"]
PATHS = w.hist_paths()
RIV = w.Rivals().run(PATHS, daily=True)
HALF_A = np.arange(PATHS[0].shape[0]) % 2 == 0          # alternate windows: two interleaved halves for a sanity split
BUYABLE = [s for s in SYMS if w.step(w.PXV[SI[s]]) / w.PXV[SI[s]] <= 0.005 and s not in ("LH", "OSP", "TIDLOR", "MRDIYT")]
SELLABLE = [s for s in w.HELD if s not in ("BH", "DELTA")]      # BH and DELTA cannot be sold without breaking EP > 0


HOLD = score(simulate(None, PATHS), RIV, "hold")


def ev(policy, label, **kw):
    r = score(simulate(policy, PATHS, **kw), RIV, label)
    d = r["_fp"] - HOLD["_fp"]                      # paired on the same paths and rival draws
    r["d_first"] = d.mean(); r["se"] = d.std() / np.sqrt(len(d) / 5)      # overlapping 5-day windows: 1/5 as many independent ones
    r["d_top3"] = (r["_tp"] - HOLD["_tp"]).mean()
    return r


def show(rows, title, sort="first", top=None):
    d = pd.DataFrame(rows)[COLS].sort_values(sort, ascending=False)
    if top: d = d.head(top)
    print(f"\n=== {title}"); print(d.round(3).to_string(index=False)); sys.stdout.flush()
    return d


def fam_base():
    rows = [ev(None, "hold (live code)"), ev(None, "hold, no morning cut", auto_cut=False), ev(None, "hold, no guard", guard=False),
            ev(None, "hold, no cut, no guard", auto_cut=False, guard=False)]
    return show(rows, "baseline")


def fam_cash():
    rows = [ev(None, "hold")]
    for s in BUYABLE:
        rows.append(ev(rule(0, buy={s: 1}), f"cash -> {s}"))
    grp = {"DELTA+PTT": {"DELTA": 1, "PTT": 1}, "basket pro rata": {s: 1 for s in SELLABLE},
           "top5 beta": {SYMS[j]: 1 for j in np.argsort(-w.BETA) if SYMS[j] in BUYABLE and j < S}}
    hb = [SYMS[j] for j in np.argsort(-w.BETA) if SYMS[j] in BUYABLE][:5]
    lo = w.RECRET.iloc[-4:].add(1).prod() - 1
    os5 = [s for s in lo.sort_values().index if s in BUYABLE][:5]
    rows.append(ev(rule(0, buy={"DELTA": 1, "PTT": 1}), "cash -> DELTA+PTT"))
    rows.append(ev(rule(0, buy={s: 1 for s in hb}), "cash -> top5 beta " + "/".join(hb)))
    rows.append(ev(rule(0, buy={s: 1 for s in os5}), "cash -> 5 worst since 16 Nov " + "/".join(os5)))
    return show(rows, "deploy the 3% cash (no sale)", top=25)


def lockfn(level):
    return lambda k, st: st["ret_c"] >= level


def floorfn(level):
    return lambda k, st: st["ret_c"] < level


def fam_derisk():
    rows = [ev(None, "hold")]
    for k in range(N):
        rows.append(ev(rule(k, sell="all"), f"cash out at open day {k + 1}"))
    for f in (0.25, 0.5, 0.75):
        rows.append(ev(rule(0, sell={s: f for s in w.HELD}), f"sell {int(f * 100)}% of everything day 1"))
    rows.append(ev(rule(0, sell={s: 1.0 for s in ("MINT", "EGCO", "KBANK", "TISCO")}), "sell the 4 winners day 1"))
    for lv in (-1.5, -1.0, -0.7):
        rows.append(ev(rule(floorfn(lv), sell="all"), f"floor: cash out when return < {lv}"))
    for lv in (0.3, 0.5, 0.75, 1.0, 1.5, 2.0):
        rows.append(ev(rule(lockfn(lv), sell="all"), f"lock: cash out when return >= {lv}"))
        rows.append(ev(rule(lockfn(lv), sell={s: 0.5 for s in w.HELD}), f"lock half when return >= {lv}"))
    return show(rows, "de-risking and lock-in on the current book")


def fam_swap1(spend_cash=True):
    rows = [ev(None, "hold")]
    for a in SELLABLE:
        for b in BUYABLE:
            if a == b: continue
            rows.append(ev(rule(0, sell={a: 1.0}, buy={b: 1}), f"{a} -> {b}"))
    d = pd.DataFrame(rows)
    d.to_csv("research/data/win_swap1.csv", index=False)
    show(rows, "single swap: sell one holding in full, buy one name (plus the idle cash)", top=30)
    x = d[d.policy.str.contains("->")].copy()
    x["sell"] = x.policy.str.split(" -> ").str[0]; x["buy"] = x.policy.str.split(" -> ").str[1]
    print("\nmean P(first) by name bought:"); print(x.groupby("buy")["first"].mean().sort_values(ascending=False).round(3).head(15).to_string())
    print("\nmean P(first) by name sold:"); print(x.groupby("sell")["first"].mean().sort_values(ascending=False).round(3).to_string())
    return d


LOWBETA_ORDER = ["TISCO", "BBL", "KBANK", "SCB", "PTT", "ADVANC", "EGCO", "MINT", "GULF", "CPN"]


def fam_multi():
    rows = [ev(None, "hold")]
    buys = {"DELTA": {"DELTA": 1}, "DELTA+CCET": {"DELTA": 1, "CCET": 1}, "DELTA+CCET+SCGP": {"DELTA": 1, "CCET": 1, "SCGP": 1},
            "DELTA+GPSC+PTTGC": {"DELTA": 1, "GPSC": 1, "PTTGC": 1}, "DELTA 2:AOT 1:CPALL 1": {"DELTA": 2, "AOT": 1, "CPALL": 1},
            "5 high beta (DELTA CCET SCGP GPSC WHA)": {s: 1 for s in ("DELTA", "CCET", "SCGP", "GPSC", "WHA")},
            "8 high beta": {s: 1 for s in ("DELTA", "CCET", "SCGP", "GPSC", "WHA", "CRC", "PTTGC", "AOT")},
            "index gaps (AOT CPALL BDMS PTTEP SCC DELTA)": {"AOT": 4.3, "CPALL": 4.3, "BDMS": 4.5, "PTTEP": 3.3, "SCC": 3.2, "DELTA": 4.8}}
    for bn, b in buys.items():
        for k in (1, 2, 3, 4, 5, 6, 8, 10):
            rows.append(ev(rule(0, sell={s: 1.0 for s in LOWBETA_ORDER[:k]}, buy=b), f"sell {k} lowest-beta -> {bn}"))
    d = show(rows, "multi swap: sell the k lowest-beta sellable names, buy a list (plus idle cash)", top=45)
    pd.DataFrame(rows).drop(columns=["_fp", "_tp"]).to_csv("research/data/win_multi.csv", index=False)
    x = pd.DataFrame(rows); x = x[x.policy.str.contains("-> DELTA$")]
    print("\nDELTA-only frontier:"); print(x[COLS].round(3).to_string(index=False))
    return d


def fam_random(n=5000, seed=5):
    rng = np.random.default_rng(seed); rows = [ev(None, "hold")]; meta = []
    for i in range(n):
        k = rng.integers(1, len(SELLABLE) + 1)
        ss = rng.choice(SELLABLE, size=k, replace=False); fr = rng.choice([0.5, 1.0], size=k)
        m = rng.integers(1, 5); bb = rng.choice(BUYABLE, size=m, replace=False); bw = rng.dirichlet(np.ones(m))
        sell = dict(zip(ss, fr)); buy = dict(zip(bb, bw))
        r = ev(rule(0, sell=sell, buy=buy), f"R{i}")
        sold_w = sum(w.SH0[SI[a]] * w.PXV[SI[a]] * f for a, f in sell.items()) / w.NAV0 + w.CASH0 / w.NAV0
        newb = sum(bw[j] * w.BETA[SI[b]] for j, b in enumerate(bb)); oldb = sum(w.SH0[SI[a]] * w.PXV[SI[a]] * f * w.BETA[SI[a]] for a, f in sell.items()) / w.NAV0
        r.update(sold_w=sold_w, buy_beta=newb, dbeta=sold_w * newb - oldb, buy_idio=float(np.sqrt(sum((bw[j] * w.IDIO[SI[b]]) ** 2 for j, b in enumerate(bb)))),
                 w_delta=float(buy.get("DELTA", 0.0)) * sold_w, desc="sell " + ",".join(f"{a}:{f:g}" for a, f in sell.items()) + " buy " + ",".join(f"{b}:{x:.2f}" for b, x in buy.items()))
        rows.append(r)
    d = pd.DataFrame(rows).drop(columns=["_fp", "_tp"]); d.to_csv("research/data/win_random.csv", index=False)
    x = d[d.policy != "hold"]
    print("\n=== random search:", len(x), "books;  hold first", round(HOLD["first"], 3))
    print(x.sort_values("first", ascending=False).head(25)[["first", "d_first", "se", "top3", "prize_k", "elig", "mdd_fail", "turnover", "dbeta", "w_delta", "desc"]].round(3).to_string(index=False))
    print("\ncorrelation of P(first) with features:"); print(x[["first", "top3", "prize_k", "sold_w", "buy_beta", "dbeta", "buy_idio", "w_delta", "turnover"]].corr().round(2).to_string())
    x = x.assign(bin=pd.cut(x.w_delta, [-0.01, 0.001, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]))
    print("\nby DELTA weight added:"); print(x.groupby("bin", observed=True)[["first", "top3", "prize_k", "elig", "mdd_fail"]].agg(["mean", "max"]).round(3).to_string())
    x = x.assign(tb=pd.cut(x.turnover, [0, 10, 20, 40, 60, 100]))
    print("\nby turnover (% NAV):"); print(x.groupby("tb", observed=True)[["first", "top3", "prize_k", "elig"]].agg(["mean", "max", "count"]).round(3).to_string())
    return d


def bet(k, buy=None, day=0):
    return rule(day, sell={s: 1.0 for s in LOWBETA_ORDER[:k]}, buy=buy or {"DELTA": 1}, name=f"bet{k}{day}")


def fam_dynamic():
    rows = [ev(None, "hold")]
    for k in (1, 2, 3, 4, 6):
        rows.append(ev(bet(k), f"bet{k} (sell {k} lowest-beta -> DELTA)"))
        for L in (0.3, 0.6, 1.0, 1.5, 2.0, 3.0):
            rows.append(ev(chain(bet(k), rule(lockfn(L), sell={"DELTA": 1.0}, name="lk")), f"bet{k} + sell DELTA when return >= {L}"))
            rows.append(ev(chain(bet(k), rule(lockfn(L), sell="all", name="lk")), f"bet{k} + cash out when return >= {L}"))
        for F in (-2.0, -3.0):
            rows.append(ev(chain(bet(k), rule(floorfn(F), sell={"DELTA": 1.0}, name="fl")), f"bet{k} + sell DELTA when return < {F}"))
    for k in (2, 4):
        for d in (1, 2):
            rows.append(ev(bet(k, day=d), f"bet{k} on day {d + 1} instead of day 1"))
        rows.append(ev(bet(k), f"bet{k}, no guard, no morning cut", auto_cut=False, guard=False))
        rows.append(ev(bet(k), f"bet{k}, no guard", guard=False))
        rows.append(ev(bet(k), f"bet{k}, no morning cut", auto_cut=False))
    d = show(rows, "bet on DELTA with lock / stop rules, timing and the live code's protections", top=80)
    pd.DataFrame(rows).drop(columns=["_fp", "_tp"]).to_csv("research/data/win_dynamic.csv", index=False)
    return d


if __name__ == "__main__":
    fams = sys.argv[1:] or ["base", "cash", "derisk", "swap1"]
    w.describe()
    print("buyable:", len(BUYABLE), "sellable:", SELLABLE)
    t0 = time.time()
    for f in fams:
        globals()["fam_" + f]()
        print(f"[{f} done, {time.time() - t0:.0f}s]")

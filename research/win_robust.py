"""Robustness of the shortlisted endgame policies: other path sets, rival assumptions, market scenarios, DELTA views.
Usage: python research/win_robust.py [vehicles|settings|grid|delta|levels ...]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w
from win_search import rule, chain, simulate, score, SI, SYMS, S, N

pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500)
LOWBETA_ORDER = ["TISCO", "BBL", "KBANK", "SCB", "PTT", "ADVANC", "EGCO", "MINT", "GULF", "CPN"]
def lockfn(level): return lambda k, st: st["ret_c"] >= level
def bet(k, buy=None, day=0): return rule(day, sell={s: 1.0 for s in LOWBETA_ORDER[:k]}, buy=buy or {"DELTA": 1}, name=f"bet{k}{day}")
def betlock(k, L, buy=None, what=None):
    buy = buy or {"DELTA": 1}
    return chain(bet(k, buy), rule(lockfn(L), sell={s: 1.0 for s in (what or buy)}, name="lk"))

SHORT = {
    "hold": None,
    "cash -> DELTA": rule(0, buy={"DELTA": 1}),
    "bet1": bet(1), "bet2": bet(2), "bet3": bet(3), "bet4": bet(4),
    "bet2 + lock 0.6": betlock(2, 0.6), "bet3 + lock 0.6": betlock(3, 0.6), "bet3 + lock 1.0": betlock(3, 1.0),
    "bet4 + lock 1.0": betlock(4, 1.0), "bet6 + lock 1.0": betlock(6, 1.0),
    "cash out day 1": rule(0, sell="all"),
}


def table(paths, riv, pols=SHORT, **kw):
    hold = score(simulate(None, paths), riv, "hold"); rows = []
    for name, p in pols.items():
        r = score(simulate(p, paths, **kw), riv, name)
        d = r["_fp"] - hold["_fp"]
        rows.append(dict(policy=name, first=r["first"], d_first=d.mean(), se=d.std() / np.sqrt(max(len(d) / 5, 1)), top3=r["top3"], prize_k=r["prize_k"],
                         elig=r["elig"], ret_ge0=r["ret_ge0"], mdd_fail=r["mdd_fail"], ret_p10=r["ret_p10"], ret=r["ret"]))
    return pd.DataFrame(rows)


def run_vehicles():
    paths = w.hist_paths(); riv = w.Rivals().run(paths)
    veh = {"DELTA": {"DELTA": 1}, "PTTGC": {"PTTGC": 1}, "CCET": {"CCET": 1}, "GPSC": {"GPSC": 1}, "SCGP": {"SCGP": 1}, "AOT": {"AOT": 1}, "GULF": {"GULF": 1},
           "DELTA+PTTGC": {"DELTA": 1, "PTTGC": 1}, "DELTA 2:PTTGC 1": {"DELTA": 2, "PTTGC": 1}, "DELTA+GPSC+PTTGC": {"DELTA": 1, "GPSC": 1, "PTTGC": 1},
           "DELTA+AOT+CPALL": {"DELTA": 1, "AOT": 1, "CPALL": 1}, "5 high beta": {s: 1 for s in ("DELTA", "CCET", "SCGP", "GPSC", "WHA")},
           "8 high beta": {s: 1 for s in ("DELTA", "CCET", "SCGP", "GPSC", "WHA", "CRC", "PTTGC", "AOT")},
           "index gaps": {"AOT": 4.3, "CPALL": 4.3, "BDMS": 4.5, "PTTEP": 3.3, "SCC": 3.2, "DELTA": 4.8}}
    pols = {"hold": None}
    for k in (2, 4):
        for vn, v in veh.items():
            pols[f"bet{k} -> {vn}"] = bet(k, v)
            pols[f"bet{k} -> {vn} + lock 1.0"] = betlock(k, 1.0, v)
    d = table(paths, riv, pols)
    print("\n=== vehicle of the bet (k lowest-beta names sold; lock = sell the bought names when return >= 1.0)")
    print(d.sort_values("first", ascending=False).round(3).to_string(index=False))


def run_levels():
    paths = w.hist_paths(); riv = w.Rivals().run(paths)
    pols = {"hold": None}
    for k in (2, 3, 4, 5):
        for L in (0.4, 0.6, 0.8, 1.0, 1.2, 1.5):
            pols[f"bet{k} + lock {L}"] = betlock(k, L)
    # two-step locks and time-varying levels
    def two(k, L1, L2):
        return chain(bet(k), rule(lockfn(L2), sell={"DELTA": 1.0}, name="lk2"), rule(lockfn(L1), sell={"DELTA": 0.5}, name="lk1"))
    for k in (3, 4):
        pols[f"bet{k} + half at 0.6, rest at 1.5"] = two(k, 0.6, 1.5)
        pols[f"bet{k} + half at 0.4, rest at 1.0"] = two(k, 0.4, 1.0)
    def fall(k, L0, slope):          # level falls each day: L0 on day 2, L0 - slope on day 3, ...
        return chain(bet(k), rule(lambda kk, st: st["ret_c"] >= L0 - slope * max(kk - 1, 0), sell={"DELTA": 1.0}, name="lkf"))
    for k in (3, 4):
        pols[f"bet{k} + lock 1.2 falling 0.2/day"] = fall(k, 1.2, 0.2)
        pols[f"bet{k} + lock 1.5 falling 0.3/day"] = fall(k, 1.5, 0.3)
        pols[f"bet{k} + lock 0.6 rising 0.2/day"] = fall(k, 0.6, -0.2)
    d = table(paths, riv, pols, auto_cut=True, guard=True)
    print("\n=== lock level and shape (bet k -> DELTA)"); print(d.sort_values("first", ascending=False).round(3).to_string(index=False))
    d2 = table(paths, riv, {k_: v for k_, v in pols.items() if "lock 1.0" in k_ or "lock 0.6" in k_ or k_ == "hold"}, auto_cut=False, guard=False)
    print("\n=== same, with the live code's guard and morning cut switched off"); print(d2.sort_values("first", ascending=False).round(3).to_string(index=False))


def run_settings():
    out = []
    base = w.hist_paths()
    sets = {
        "base: windows since 2024, alpha-neutral": (base, {}),
        "windows since 2025-11 (last year), drift-neutral inside": (w.hist_paths(start="2025-11-01", recenter=True), {}),
        "windows since 2026-05 (last half year), drift-neutral inside": (w.hist_paths(start="2026-05-01", recenter=True), {}),
        "windows 2024-01..2025-10, drift-neutral inside": (w.hist_paths(end="2025-11-01", recenter=True), {}),
        "windows since 2026-05, DELTA's own drift of that period kept (-2.3% per 5 days)": (w.hist_paths(start="2026-05-01"), {}),
        "iid days bootstrap, 3000 paths": (w.boot_paths(3000), {}),
        "Coracias always passes the rules": (base, dict(p_coracias_ep=1.0, coracias_expo=(0.25, 0.50))),
        "Coracias never passes": (base, dict(p_coracias_ep=0.0)),
        "Coracias exposure 0.5-0.8": (base, dict(coracias_expo=(0.5, 0.8))),
        "more teams qualify (q_rt 0.8)": (base, dict(q_rt=0.8)),
        "other rival seed": (base, dict(seed=99)),
    }
    only = os.environ.get("WIN_ONLY")
    for name, (paths, kw) in sets.items():
        if only and only not in name: continue
        riv = w.Rivals(**kw).run(paths)
        d = table(paths, riv); d.insert(0, "setting", name); out.append(d)
        print(f"\n=== {name}  (paths {paths[0].shape[0]}, P(some rival eligible) {riv.any.mean():.2f})")
        print(d.drop(columns="setting").round(3).to_string(index=False)); sys.stdout.flush()
    pd.concat(out).to_csv("research/data/win_robust_settings.csv", index=False)


def run_grid():
    base = w.hist_paths(); out = []
    for x in (-4, -3, -2, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 5):
        paths = w.shift(base, x); riv = w.Rivals().run(paths)
        d = table(paths, riv); d.insert(0, "mkt", x); out.append(d)
        ti = riv.teams.index("Coracias")
        print(f"mkt {x:+.1f}%: " + "  ".join(f"{r.policy} {r['first']:.2f}/{r.top3:.2f}" for _, r in d.iterrows() if r.policy in ("hold", "bet2", "bet4", "bet3 + lock 0.6", "bet4 + lock 1.0"))
              + f"   [Coracias eligible {riv.el[:, ti, :].mean():.2f}, nobody else {1 - riv.any.mean():.2f}]"); sys.stdout.flush()
    g = pd.concat(out); g.to_csv("research/data/win_grid.csv", index=False)
    print("\nP(first) by SET50 5-day move:"); print(g.pivot(index="policy", columns="mkt", values="first").round(2).to_string())
    print("\nP(top 3):"); print(g.pivot(index="policy", columns="mkt", values="top3").round(2).to_string())
    print("\nP(return >= 0):"); print(g.pivot(index="policy", columns="mkt", values="ret_ge0").round(2).to_string())


def run_delta():
    """DELTA views: shift its 5-day drift, scale its own (non-index) moves."""
    base = w.hist_paths(); j = SI["DELTA"]; out = []
    for name, drift, scale in (("no view", 0.0, 1.0), ("DELTA drifts -2% over the week", -2.0, 1.0), ("DELTA drifts -1%", -1.0, 1.0), ("DELTA drifts +1%", 1.0, 1.0),
                               ("DELTA drifts +2%", 2.0, 1.0), ("DELTA own moves x0.7", 0.0, 0.7), ("DELTA own moves x1.3", 0.0, 1.3)):
        Rp, Mp, Gp = (a.copy() for a in base)
        own = Rp[:, :, j] - w.BETA[j] * Mp
        newj = w.BETA[j] * Mp + own * scale + drift / 100 / N
        Mp = Mp + 0.0893 * (newj - Rp[:, :, j]); Rp[:, :, j] = newj
        Gp[:, :, j] = Gp[:, :, j] * scale
        paths = (Rp, Mp, Gp); riv = w.Rivals().run(paths)
        d = table(paths, riv); d.insert(0, "view", name); out.append(d)
        print(f"\n=== {name}"); print(d.drop(columns="view").round(3).to_string(index=False)); sys.stdout.flush()
    pd.concat(out).to_csv("research/data/win_delta_views.csv", index=False)


if __name__ == "__main__":
    w.describe()
    for f in (sys.argv[1:] or ["vehicles", "levels"]):
        t0 = time.time(); globals()["run_" + f](); print(f"[{f} done, {time.time() - t0:.0f}s]")

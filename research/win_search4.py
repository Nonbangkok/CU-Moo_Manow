"""Round 3: optimise a full day-by-day feedback rule for the DELTA bet, to see whether anything beats the two-stage pick.

Rule class: Monday size k0 (how many of TISCO, BBL, KBANK, SCB, ADVANC, EGCO, MINT, GULF, CPN go into DELTA); then on each
of the four later mornings a lock level L_t (sell DELTA back to its hedge weight if yesterday's Total Return >= L_t) and an
escalation (E_t, K_t): if not locked and Total Return < E_t, raise the bet to K_t names. 13 parameters; guard and morning cut off.
Random search, then hill climbing on one half of the calendar; the other half scores the result (and the reverse).
Usage: python research/win_search4.py [n_random]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w, win_search2 as s2
from win_search2 import Bench, N, J, _sleeve
NAMES = ["TISCO", "BBL", "KBANK", "SCB", "ADVANC", "EGCO", "MINT", "GULF", "CPN"]
IDX = np.array([w.SI[s] for s in NAMES]); BW = w.vec({"DELTA": 1.0})
E_SET = [-99.0, -2.0, -1.0, -0.5, 0.0, 0.5, 99.0]; L_SET = [0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 99.0]; K_SET = [2, 3, 4, 5, 6, 7, 9]

def policy(p):
    k0, E, K, L = p["k0"], p["E"], p["K"], p["L"]
    def fn(k, st):
        P = st["P"]; mem = st["mem"]
        size = mem.setdefault("size", np.zeros(P, int)); lk = mem.setdefault("lk", np.zeros(P, bool))
        sell_to = st["sh"].copy(); bw = np.zeros((P, w.S)); spend = np.zeros(P)
        if k == 0:
            if k0 == 0: return None
            size[:] = k0; sell_to[:, IDX[:k0]] = 0.0
            return dict(mask=np.ones(P, bool), sell_to=sell_to, buy_w=BW, spend=1.0)
        keep = _sleeve(st, st["po"]); r = st["ret_c"]
        m_lock = ~lk & (r >= L[k - 1]) & (st["sh"][:, J] > 1.5 * keep)
        m_esc = ~lk & ~m_lock & (r < E[k - 1]) & (size < K[k - 1])
        if not (m_lock.any() or m_esc.any()): return None
        lk |= m_lock
        sell_to[m_lock, J] = keep[m_lock]
        if m_esc.any():
            kk = K[k - 1]; cols = IDX[:kk]
            sub = sell_to[:, cols]; sub[m_esc] = 0.0; sell_to[:, cols] = sub
            size[m_esc] = kk; bw[m_esc] = BW; spend[m_esc] = 1.0
        return dict(mask=m_lock | m_esc, sell_to=sell_to, buy_w=bw, spend=spend)
    return fn

def sample(rng):
    k0 = int(rng.choice([0, 2, 3, 4, 5, 6, 7, 9])); E, K, L = [], [], []; cur = k0
    for t in range(4):
        E.append(float(rng.choice(E_SET))); K.append(int(rng.choice([x for x in K_SET if x >= max(cur, 2)]))); L.append(float(rng.choice(L_SET)))
        if E[-1] > -90: cur = max(cur, K[-1]) if rng.random() < 0.5 else cur
    return dict(k0=k0, E=E, K=K, L=L)

def neighbours(p, rng):
    out = []
    for _ in range(40):
        q = json.loads(json.dumps(p)); which = rng.integers(0, 4)
        if which == 0: q["k0"] = int(rng.choice([0, 2, 3, 4, 5, 6, 7, 9]))
        else:
            t = int(rng.integers(0, 4))
            if which == 1: q["E"][t] = float(rng.choice(E_SET))
            elif which == 2: q["K"][t] = int(rng.choice(K_SET))
            else: q["L"][t] = float(rng.choice(L_SET))
        out.append(q)
    return out

def label(p):
    days = ["Tue", "Wed", "Thu", "Fri"]
    s = f"Mon {p['k0']}"
    for t in range(4):
        e = "" if p["E"][t] < -90 else (f" esc->{p['K'][t]} if r<{p['E'][t]:g}" if p["E"][t] < 90 else f" esc->{p['K'][t]}")
        l = "no lock" if p["L"][t] > 90 else f"lock>={p['L'][t]:g}"
        s += f" | {days[t]} {l}{e}"
    return s

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    B = Bench(); t0 = time.time()
    starts = [i for i, d in enumerate(w.C.index) if d >= pd.Timestamp("2024-01-15") and i + N <= len(w.C)]
    dates = w.C.index[starts]; A = np.array(dates < pd.Timestamp("2025-06-15")); Bh = ~A
    cache = {}
    def ev(p):
        key = json.dumps(p)
        if key not in cache:
            res = s2.simulate(policy(p), None, B.paths, auto_cut=False, guard=False); r = w.score(res, B.riv, "")
            cache[key] = dict(all=float(r["first"]), a=float(r["_fp"][A].mean()), b=float(r["_fp"][Bh].mean()), top3=float(r["top3"]), mdd=float(r["mdd_fail"]), p10=float(r["ret_p10"]),
                              ge0=float(r["ret_ge0"]), lt5=float((res["ret"] < -5).mean()))
        return cache[key]
    rng = np.random.default_rng(4)
    pick = dict(k0=4, E=[-99.0, -0.5, -99.0, -99.0], K=[4, 9, 9, 9], L=[1.0, 1.0, 1.0, 1.0])
    e = ev(pick); print(f"two-stage pick in this rule class: all {e['all']:.3f}  half A {e['a']:.3f}  half B {e['b']:.3f}  top3 {e['top3']:.3f}  mdd fail {e['mdd']:.3f}")
    rand = [sample(rng) for _ in range(n)]
    for p in rand: ev(p)
    df = pd.DataFrame([dict(cfg=k, **v) for k, v in cache.items()])
    print(f"{len(df)} random rules in {time.time() - t0:.0f}s: best on all paths {df['all'].max():.3f}; share above the pick {(df['all'] > e['all']).mean():.3f}; best half A {df.a.max():.3f}, best half B {df.b.max():.3f}")
    def climb(start, key):
        cur = start; best = ev(cur)[key]
        for it in range(60):
            improved = False
            for q in neighbours(cur, rng):
                v = ev(q)[key]
                if v > best + 1e-9: cur, best, improved = q, v, True
            if not improved: break
        return cur
    out = []
    for key, other in (("a", "b"), ("b", "a")):
        tops = [json.loads(c) for c in df.sort_values(key, ascending=False).cfg.head(8)]
        for s in tops + [pick]:
            c = climb(s, key); v = ev(c); out.append(dict(fit_on=key.upper(), fit=v[key], check=v[other], all=v["all"], top3=v["top3"], mdd=v["mdd"], p10=v["p10"], lt5=v["lt5"], rule=label(c), cfg=json.dumps(c)))
    o = pd.DataFrame(out).drop_duplicates("cfg").sort_values("check", ascending=False)
    pd.set_option("display.width", 320); pd.set_option("display.max_colwidth", 200)
    print(f"\nhill climbing from the 8 best random rules and from the pick, each half in turn ({len(cache)} rules scored in total, {time.time() - t0:.0f}s)")
    print(o.drop(columns="cfg").round(3).to_string(index=False))
    print(f"\nfitted-half score: mean {o.fit.mean():.3f} max {o.fit.max():.3f} | other-half score of the same rules: mean {o.check.mean():.3f} max {o.check.max():.3f} | pick on the same halves: A {e['a']:.3f} B {e['b']:.3f}")
    alls = pd.DataFrame([dict(cfg=k, **v) for k, v in cache.items()])
    alls["worst"] = alls[["a", "b"]].min(axis=1)
    top = alls.sort_values("worst", ascending=False).head(10)
    print("\nbest by the worse of the two halves, among every rule scored:")
    for _, r_ in top.iterrows(): print(f"  A {r_.a:.3f} B {r_.b:.3f} all {r_['all']:.3f} top3 {r_.top3:.3f} mdd {r_.mdd:.3f} p10 {r_.p10:+.1f} | {label(json.loads(r_.cfg))}")
    alls.to_csv("research/data/win_search4.csv", index=False)
    json.dump(dict(n=len(cache), pick=e, best_all=float(alls['all'].max()), best_worst=float(alls.worst.max()), climb_fit_mean=float(o.fit.mean()), climb_check_mean=float(o.check.mean()), climb_check_max=float(o.check.max()),
                   share_above_pick=float((alls['all'] > e['all']).mean())), open("research/data/win_search4.json", "w"))

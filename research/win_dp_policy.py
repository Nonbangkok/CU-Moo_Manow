"""The best way to switch between the rule's own positions, from dynamic programming, tested out of sample.

Positions (DELTA weight, weight of the rest of the book): 0 start (0, 0.9) - 1 stage 1 (0.4, 0.6) - 2 stage 2 (0.9, 0.1)
- 3 locked after stage 1 (0, 0.6) - 4 locked after stage 2 (0, 0.1). Moves the live code can make: 0 -> 1 or 2, 1 -> 2 or 3,
2 -> 4; a lock is final. The programme of win_bound2 finds, for every morning, Total Return and index move since
20 Nov, the move with the highest chance of finishing first. That table is then run in the full simulator (real costs,
Expected-Payoff checks, trades at the next open) on windows it was not fitted on: fitted on the days before
2025-06-15 and scored on the windows after, and the other way round.   Usage: python research/win_dp_policy.py"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w, win_search2 as s2, win_bound as b1, win_bound2 as b2

B = b1.B; R_GRID = b1.R_GRID; nr = len(R_GRID); M_GRID = b2.M_GRID; nm = len(M_GRID); S = w.S; J = s2.J
POS = [(0.0, 0.9), (0.4, 0.6), (0.9, 0.1), (0.0, 0.6), (0.0, 0.1)]
ALLOWED = {0: (0, 1, 2), 1: (1, 2, 3), 2: (2, 4), 3: (3,), 4: (4,)}
SPLIT = pd.Timestamp("2025-06-15")
DATES = w.C.index; SEL = np.array(DATES >= pd.Timestamp("2024-01-15"))
STARTS = np.array([i for i, d in enumerate(DATES) if d >= pd.Timestamp("2024-01-15") and i + w.N <= len(DATES)])
HALF_A = np.array(DATES[STARTS] < SPLIT); HALF_B = ~HALF_A
NOPTT = [x for x in s2.LB if x != "PTT"]

def prize(path_mask, by_index=True):
    idx5 = (np.prod(1 + B.paths[1], axis=1) - 1) * 100; top = B.riv.top[:, 0, :]
    ids = np.where(path_mask)[0]; Wm = np.zeros((nm, nr))
    for i, m in enumerate(M_GRID):
        near = ids[np.argsort(np.abs(idx5[ids] - m))[:60]] if by_index else ids
        if by_index and np.abs(idx5[near] - m).max() > 3: near = near[:25]
        t = top[:, near].ravel(); Wm[i] = (t[None, :] < R_GRID[:, None]).mean(1) * (R_GRID >= 0)
    return Wm

def solve(day_mask, path_mask, cd=0.46, cb=0.39, by_index=True, allowed=ALLOWED, pos=POS):
    """Returns (V0, pols) with pols[t][p] = target position for every (index move, Total Return) on morning t."""
    x = w.R[day_mask, J]; z = w.R[day_mask] @ b2.wb; y = w.M[day_mask]; n = len(x); na = len(pos)
    V = np.repeat(prize(path_mask, by_index)[:, None, :], na, 1)
    m_next = np.clip(M_GRID[:, None] + y[None, :] * 100, M_GRID[0], M_GRID[-1]); mi = np.rint((m_next - M_GRID[0]) / 0.5).astype(int)
    lim = b1.limit(np.minimum(M_GRID[mi], 0.0)); g0 = 1 + R_GRID / 100; pols = [None] * 5
    for t in range(4, -1, -1):
        Q = np.zeros((na, nm, nr))
        for a, (f, g) in enumerate(pos):
            acc = np.zeros((nm, nr)); pr = f * x + g * z
            for j in range(n):
                r1 = (g0 * (1 + pr[j]) - 1) * 100
                p_ = np.clip((r1 - R_GRID[0]) / 0.1, 0, nr - 1.0001); i0 = p_.astype(int); wt = p_ - i0
                Vn = V[mi[:, j], a, :]; val = Vn[:, i0] * (1 - wt) + Vn[:, i0 + 1] * wt
                acc += val * (b1.dd(r1)[None, :] < lim[:, j][:, None])
            Q[a] = acc / n
        Vnew = np.zeros((nm, na, nr)); pol = np.zeros((na, nm, nr), int)
        for p_i, (fp, gp) in enumerate(pos):
            best = np.full((nm, nr), -1.0)
            for a in allowed[p_i]:
                f, g = pos[a]; c = cd * abs(f - fp) + cb * abs(g - gp)
                q_ = np.clip((R_GRID - c - R_GRID[0]) / 0.1, 0, nr - 1.0001); i0 = q_.astype(int); wt = q_ - i0
                q = Q[a][:, i0] * (1 - wt) + Q[a][:, i0 + 1] * wt
                upd = q > best + 1e-9; pol[p_i][upd] = a; best = np.maximum(best, q)   # ties keep the earlier (less active) move
            Vnew[:, p_i, :] = best
        V = Vnew; pols[t] = pol
    ir = int(round((b1.R0 - R_GRID[0]) / 0.1)); im = int(round((0 - M_GRID[0]) / 0.5))
    return float(V[im, 0, ir]), pols

def dp_rule(pols):
    sf1 = w.vec({s: 1.0 for s in s2.LB[:4]}); sf2 = w.vec({s: 1.0 for s in NOPTT}); bw = w.vec({"DELTA": 1.0})
    def fn(k, st):
        P = st["P"]; pos = st["mem"].setdefault("pos", np.zeros(P, int)); lk = st["mem"].setdefault("lk", np.zeros(P, bool))
        ir = np.clip(np.rint((st["ret_c"] - R_GRID[0]) / 0.1), 0, nr - 1).astype(int)
        im = np.clip(np.rint((st["idx_cum"] - M_GRID[0]) / 0.5), 0, nm - 1).astype(int)
        tgt = pos.copy()
        for p in range(len(POS)):
            mk = pos == p
            if mk.any(): tgt[mk] = pols[k][p][im[mk], ir[mk]]
        chg = tgt != pos
        if not chg.any(): return None
        sh = st["sh"]; sell_to = sh.copy(); bwP = np.zeros((P, S)); spend = np.zeros(P)
        a = chg & (tgt == 1); b = chg & (tgt == 2); c = chg & (tgt >= 3)
        if a.any(): sell_to[a] = np.floor(sh[a] * (1 - sf1)[None, :] / 100) * 100; bwP[a] = bw; spend[a] = 1.0
        if b.any(): sell_to[b] = np.floor(sh[b] * (1 - sf2)[None, :] / 100) * 100; bwP[b] = bw; spend[b] = 1.0
        if c.any():
            keep = s2._sleeve(st, st["po"]); sell_to[c, J] = np.minimum(sell_to[c, J], keep[c]); lk |= c
        pos[chg] = tgt[chg]
        return dict(mask=chg, sell_to=sell_to, buy_w=bwP, spend=spend)
    return fn

def run(policy):
    res = s2.simulate(policy, None, B.paths, auto_cut=False, guard=False, full=True); r = w.score(res, B.riv, "")
    return dict(all=float(r["first"]), a=float(r["_fp"][HALF_A].mean()), b=float(r["_fp"][HALF_B].mean()), top3=float(r["top3"]), top3_a=float(r["_tp"][HALF_A].mean()),
                top3_b=float(r["_tp"][HALF_B].mean()), mdd=float(r["mdd_fail"]), p10=float(r["ret_p10"]), ge0=float(r["ret_ge0"]), lt5=float((res["ret"] < -5).mean()), locked=float(res["locked"].mean()))

def describe(pols, label):
    print(f"\n{label}: thresholds on Total Return (%) by morning and by SET50 move since 20 Nov")
    for t in range(5):
        row = []
        for m in (-4.0, -2.0, 0.0, 2.0, 4.0):
            im = int(round((m - M_GRID[0]) / 0.5)); band = (R_GRID >= -6) & (R_GRID <= 6)
            if t == 0:
                a0 = pols[0][0][im]; row.append(f"m{m:+.0f}: start->" + "/".join(f"{['wait', 's1', 's2'][v]}@{R_GRID[band][np.argmax(a0[band] == v)]:+.1f}" for v in np.unique(a0[band])))
                continue
            a1 = pols[t][1][im]; a2 = pols[t][2][im]
            esc = R_GRID[band][a1[band] == 2]; lock1 = R_GRID[band][a1[band] == 3]; lock2 = R_GRID[band][a2[band] == 4]
            row.append(f"m{m:+.0f}: add<{esc.max():+.1f}" if len(esc) else f"m{m:+.0f}: add never")
            row[-1] += (f" lock1>={lock1.min():+.1f}" if len(lock1) else " lock1 never") + (f" lock2>={lock2.min():+.1f}" if len(lock2) else " lock2 never")
        print(f"  {['Mon', 'Tue', 'Wed', 'Thu', 'Fri'][t]}  " + " | ".join(row))

if __name__ == "__main__":
    t0 = time.time(); out = {}
    dA = SEL & np.array(DATES < SPLIT); dB = SEL & np.array(DATES >= SPLIT)
    pick = w.chain(s2.bet(4), s2.lock_open(s2.level(1.0)), s2.add_names(lambda k, st: (k == 2) & (st["ret_c"] < -0.5), NOPTT, name="e1"))
    out["pick"] = run(pick); print("two-stage rule (the pick):", {k: round(v, 3) for k, v in out["pick"].items()}); sys.stdout.flush()
    for tag, by_index in (("index-aware", True), ("return and day only", False)):
        vA, pA = solve(dA, HALF_A, by_index=by_index); vB, pB = solve(dB, HALF_B, by_index=by_index); vT, pT = solve(SEL, HALF_A | HALF_B, by_index=by_index)
        rA = run(dp_rule(pA)); rB = run(dp_rule(pB)); rT = run(dp_rule(pT))
        out[tag] = dict(model_value=dict(fit_a=vA, fit_b=vB, fit_all=vT), fit_a=rA, fit_b=rB, fit_all=rT,
                        out_of_sample=(rA["b"] + rB["a"]) / 2, in_sample=(rA["a"] + rB["b"]) / 2, top3_out=(rA["top3_b"] + rB["top3_a"]) / 2)
        print(f"\nDP switching table, {tag}: value in its own model  A {vA:.3f}  B {vB:.3f}  all {vT:.3f}")
        print(f"  full simulator: fitted on A -> A {rA['a']:.3f} (in sample)  B {rA['b']:.3f} (out of sample) | fitted on B -> B {rB['b']:.3f} (in)  A {rB['a']:.3f} (out) | fitted on all -> all {rT['all']:.3f}  top3 {rT['top3']:.3f}  mdd fail {rT['mdd']:.3f}  p10 {rT['p10']:+.1f}")
        print(f"  out of sample, mean of the two halves: {out[tag]['out_of_sample']:.3f}   pick on the same halves: {(out['pick']['a'] + out['pick']['b']) / 2:.3f}   (top 3: {out[tag]['top3_out']:.3f} vs {(out['pick']['top3_a'] + out['pick']['top3_b']) / 2:.3f})")
        if by_index: describe(pT, "table fitted on all days, index-aware")
        else: describe(pT, "table fitted on all days, return and day only")
        sys.stdout.flush()
    json.dump(out, open("research/data/win_dp_policy.json", "w"), indent=1)
    print(f"[{time.time() - t0:.0f}s]")

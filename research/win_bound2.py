"""A wider ceiling for P(first): every feedback strategy that mixes DELTA, the current book and cash.

Same dynamic programme as win_bound.solve_market, with two risky assets instead of one:
  x = DELTA's daily return (own drift removed), z = the daily return of the other eleven holdings at today's weights,
  y = the index; the three are drawn together from the same historical day.
Each morning the strategy picks the DELTA weight f and the book weight g (steps of 10%, f <= 90%, f + g <= 100%, the
rest is cash) as a function of the day, our Total Return and the index's move since 20 Nov. It trades at the previous
close, may sell any holding (no Expected-Payoff freeze), and knows the whole distribution of paths: every one of these
favours us. Costs are charged on the weight moved: cd per unit of DELTA bought or sold, cb per unit of the book.
The prize is P(no eligible rival ends above our Total Return | SET50's 5-day move), zero below a Total Return of 0, and
the drawdown rule is applied at every close.   Usage: python research/win_bound2.py   -> research/data/win_bound2.json"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w, win_search2 as s2
import win_bound as b1

B = b1.B; R_GRID = b1.R_GRID; nr = len(R_GRID)
sel = np.array(w.C.index >= pd.Timestamp("2024-01-15"))
wb = w.SH0 * w.PXV; wb[s2.J] = 0.0; wb = wb / wb.sum()                    # the book without DELTA, today's weights
x_all = w.R[sel, s2.J]; z_all = w.R[sel] @ wb; y_all = w.M[sel]
M_GRID = np.arange(-12.0, 12.0001, 0.5); nm = len(M_GRID)

def prize():
    idx5 = (np.prod(1 + B.paths[1], axis=1) - 1) * 100; top = B.riv.top[:, 0, :]
    Wm = np.zeros((nm, nr))
    for i, m in enumerate(M_GRID):
        near = np.argsort(np.abs(idx5 - m))[:60]
        if np.abs(idx5[near] - m).max() > 3: near = near[:25]
        t = top[:, near].ravel(); Wm[i] = (t[None, :] < R_GRID[:, None]).mean(1) * (R_GRID >= 0)
    return Wm
WM = prize()

def solve2(actions, cdi=0.46, cdo=0.46, cbi=0.39, cbo=0.39, step=2, mdd=True, scale=1.0, start=(0.0, 0.9), label=""):
    """actions: list of (f, g). Costs in % of NAV per unit of weight: DELTA in/out, book in/out. Returns (V0, best first action)."""
    t0 = time.time(); A = list(actions); na = len(A); costly = bool(cdi or cdo or cbi or cbo)
    x = x_all[::step] * scale; z = z_all[::step]; y = y_all[::step]; n = len(x)
    V = np.repeat(WM[:, None, :], na if costly else 1, 1)                                    # [nm, previous action, nr]
    m_next = np.clip(M_GRID[:, None] + y[None, :] * 100, M_GRID[0], M_GRID[-1]); mi = np.rint((m_next - M_GRID[0]) / 0.5).astype(int)
    lim = b1.limit(np.minimum(M_GRID[mi], 0.0)); g0 = 1 + R_GRID / 100
    for t in range(4, -1, -1):
        Q = np.zeros((na, nm, nr))
        for a, (f, g) in enumerate(A):
            acc = np.zeros((nm, nr)); pr = f * x + g * z
            for j in range(n):
                r1 = (g0 * (1 + pr[j]) - 1) * 100
                pos = np.clip((r1 - R_GRID[0]) / 0.1, 0, nr - 1.0001); i0 = pos.astype(int); wt = pos - i0
                Vn = V[mi[:, j], a if costly else 0, :]
                val = Vn[:, i0] * (1 - wt) + Vn[:, i0 + 1] * wt
                if mdd: val = val * (b1.dd(r1)[None, :] < lim[:, j][:, None])
                acc += val
            Q[a] = acc / n
        if not costly:
            pol = Q.argmax(0)[None]; V = Q.max(0)[:, None, :]
        else:
            Vnew = np.zeros((nm, na, nr)); pol = np.zeros((na, nm, nr), int)
            for p_, (fp, gp) in enumerate(A):
                best = np.full((nm, nr), -1.0)
                for a, (f, g) in enumerate(A):
                    c = cdi * max(f - fp, 0) + cdo * max(fp - f, 0) + cbi * max(g - gp, 0) + cbo * max(gp - g, 0)
                    pos = np.clip((R_GRID - c - R_GRID[0]) / 0.1, 0, nr - 1.0001); i0 = pos.astype(int); wt = pos - i0
                    q = Q[a][:, i0] * (1 - wt) + Q[a][:, i0 + 1] * wt
                    upd = q > best + 1e-12; pol[p_][upd] = a; best = np.maximum(best, q)
                Vnew[:, p_, :] = best
            V = Vnew
    ir = int(round((b1.R0 - R_GRID[0]) / 0.1)); im = int(round((0 - M_GRID[0]) / 0.5))
    p0 = min(range(na), key=lambda i: abs(A[i][0] - start[0]) + abs(A[i][1] - start[1])) if costly else 0
    v0 = float(V[im, p0, ir]); a0 = A[int(pol[p0 if costly else 0][im, ir])]
    print(f"{label:78s} V0 = {v0:.3f}   Monday: DELTA {a0[0]:.0%}, book {a0[1]:.0%}, cash {1 - a0[0] - a0[1]:.0%}   [{time.time() - t0:.0f}s]"); sys.stdout.flush()
    return dict(v0=v0, f0=a0[0], g0=a0[1])

def evaluate(A, policy, start, cd=0.46, cb=0.39, step=2, mdd=True, scale=1.0, label=""):
    """Value of a fixed rule in the same model. A: list of (f, g) the rule can hold; policy(t, p) -> for previous
    action index p on morning t (0 = Monday), the action index chosen at each Total Return on R_GRID (seen at the previous close)."""
    na = len(A); x = x_all[::step] * scale; z = z_all[::step]; y = y_all[::step]; n = len(x)
    V = np.repeat(WM[:, None, :], na, 1)
    m_next = np.clip(M_GRID[:, None] + y[None, :] * 100, M_GRID[0], M_GRID[-1]); mi = np.rint((m_next - M_GRID[0]) / 0.5).astype(int)
    lim = b1.limit(np.minimum(M_GRID[mi], 0.0)); g0 = 1 + R_GRID / 100
    for t in range(4, -1, -1):
        Q = np.zeros((na, nm, nr))
        for a, (f, g) in enumerate(A):
            acc = np.zeros((nm, nr)); pr = f * x + g * z
            for j in range(n):
                r1 = (g0 * (1 + pr[j]) - 1) * 100
                pos = np.clip((r1 - R_GRID[0]) / 0.1, 0, nr - 1.0001); i0 = pos.astype(int); wt = pos - i0
                Vn = V[mi[:, j], a, :]; val = Vn[:, i0] * (1 - wt) + Vn[:, i0 + 1] * wt
                if mdd: val = val * (b1.dd(r1)[None, :] < lim[:, j][:, None])
                acc += val
            Q[a] = acc / n
        Vnew = np.zeros((nm, na, nr))
        for p_, (fp, gp) in enumerate(A):
            act = policy(t, p_)
            for a, (f, g) in enumerate(A):
                m_ = act == a
                if not m_.any(): continue
                c = cd * abs(f - fp) + cb * abs(g - gp)
                pos = np.clip((R_GRID - c - R_GRID[0]) / 0.1, 0, nr - 1.0001); i0 = pos.astype(int); wt = pos - i0
                q = Q[a][:, i0] * (1 - wt) + Q[a][:, i0 + 1] * wt
                Vnew[:, p_, m_] = q[:, m_]
        V = Vnew
    ir = int(round((b1.R0 - R_GRID[0]) / 0.1)); im = int(round((0 - M_GRID[0]) / 0.5))
    v0 = float(V[im, start, ir]); print(f"{label:78s} V0 = {v0:.3f}"); sys.stdout.flush()
    return dict(v0=v0)

def rules():
    """The rules of the search, written for this model: 0 start (book 90%, cash 10%), 1 hold (book 100%), 2 stage 1 (DELTA 40%, book 60%),
    3 stage 2 (DELTA 90%, book 10%), 4 locked after stage 1 (book 60%), 5 locked after stage 2 (book 10%)."""
    A = [(0.0, 0.9), (0.0, 1.0), (0.4, 0.6), (0.9, 0.1), (0.0, 0.6), (0.0, 0.1)]; r = R_GRID
    def const(i): return np.full(nr, i)
    def hold(t, p): return const(p)
    def staged(k0, lock, esc_day, esc_thr):
        def pol(t, p):
            if t == 0: return const(k0)                                   # Monday: build the first stage
            if p == 2:                                                    # stage 1 on
                a = np.where(r >= lock, 4, 2)
                if esc_day is not None and t == esc_day: a = np.where((r < esc_thr) & (r < lock), 3, a)
                return a
            if p == 3: return np.where(r >= lock, 5, 3)                   # stage 2 on
            return const(p)                                               # locked: nothing more
        return pol
    return A, dict(hold=hold, r1=staged(2, 1.0, None, None), pick=staged(2, 1.0, 2, -0.5), allin=staged(3, 1.0, None, None))

if __name__ == "__main__":
    F = np.round(np.arange(0.0, 0.9001, 0.1), 2); G = np.round(np.arange(0.0, 1.0001, 0.1), 2)
    ONE = [(f, 0.0) for f in F]                                            # DELTA + cash only (win_bound's class)
    TWO = [(f, g) for f in F for g in G if f + g <= 1.0 + 1e-9]            # DELTA + book + cash
    print(f"book (ex DELTA) daily vol {z_all.std() * 100:.2f}%, DELTA {x_all.std() * 100:.2f}%, corr {np.corrcoef(x_all, z_all)[0, 1]:.2f}; {len(TWO)} actions")
    out = {}
    out["check_one"] = solve2(ONE, cdi=0.85, cdo=0.46, cbi=0, cbo=0, start=(0.0, 0.0), label="check: DELTA + cash, 0.85% in / 0.46% out (win_bound gave 0.411)")
    out["two_cost"] = solve2(TWO, label="DELTA + book + cash, real costs (DELTA 0.46%, book 0.39% per side)")
    out["two_free"] = solve2(TWO, cdi=0, cdo=0, cbi=0, cbo=0, label="DELTA + book + cash, no costs")
    out["two_cost_nomdd"] = solve2(TWO, mdd=False, label="DELTA + book + cash, real costs, no drawdown rule")
    out["two_cost_vol07"] = solve2(TWO, scale=0.7, label="DELTA + book + cash, real costs, DELTA moves x0.7")
    out["hold_only"] = solve2([(0.0, g) for g in G], label="book + cash only (no DELTA), real costs")
    A, R = rules()
    out["m_hold"] = evaluate(A, R["hold"], 1, label="in the same model: hold the book (100%)")
    out["m_r1"] = evaluate(A, R["r1"], 0, label="in the same model: stage 1 only (DELTA 40%) + lock at +1%")
    out["m_pick"] = evaluate(A, R["pick"], 0, label="in the same model: the two-stage rule (40%, then 90% on Wednesday if < -0.5%) + lock")
    out["m_allin"] = evaluate(A, R["allin"], 0, label="in the same model: DELTA 90% on Monday + lock")
    json.dump(out, open("research/data/win_bound2.json", "w"), indent=1)

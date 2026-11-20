"""A ceiling for P(first) from dynamic programming on a deliberately generous model.

Model (every simplification favours us, except where noted):
  - one risky asset with DELTA's daily returns (own drift removed), bought and sold at the previous close; the rest is cash;
  - each morning the DELTA weight f in {0, 0.1, ..., 1.0} is chosen as a function of the day, our Total Return and how far
    the index has fallen (full state feedback), with no trading cost in the "free" run and realistic costs in the other;
  - the drawdown rule is applied each day; the limit is allowed to widen with every down day of the index, never to narrow;
  - the prize: with final Total Return r >= 0 we are first with probability W(r) = P(no eligible rival ends above r),
    taken from the rival simulation and treated as independent of our own bet (generous: in a rally the rivals rise too).
V0 = the best achievable probability of finishing first in that model.
Usage: python research/win_bound.py"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w, win_search2 as s2

B = s2.Bench(); top1 = B.riv.top[:, 0, :].ravel()
def W(r): return (top1[None, :] < np.asarray(r)[:, None]).mean(1)
sel = np.array(w.C.index >= pd.Timestamp("2024-01-15"))
x_all = w.R[sel, s2.J]; y_all = w.M[sel]                       # DELTA (drift-neutral) and index daily returns, joint
R_GRID = np.arange(-30.0, 30.0001, 0.1); S_GRID = np.arange(-12.0, 0.0001, 0.5); F = np.round(np.arange(0.0, 1.0001, 0.1), 2)
PEAK = w.PEAK0 / 1e7; R0 = (w.NAV0 / 1e7 - 1) * 100
def limit(s_pct): return 1.5 * (1 - (w.BENCH[-1] / w.BPEAK0) * (1 + s_pct / 100)) * 100       # 1.5 x benchmark MDD when the index is s% below today's close
def dd(r_pct): return np.maximum(0.0, (PEAK - (1 + r_pct / 100)) / PEAK * 100)

def solve(cost_in=0.0, cost_out=0.0, fmax=1.0, step=1, mdd=True, label=""):
    """cost_in / cost_out: % of NAV per unit of weight moved into / out of DELTA. Returns V0 at f_prev = current DELTA weight."""
    x = x_all[::step]; y = y_all[::step]; n = len(x); Fs = F[F <= fmax + 1e-9]; nf = len(Fs)
    term = W(R_GRID) * (R_GRID >= 0)                                               # [nr]
    V = np.repeat(np.repeat(term[None, None, :], len(S_GRID), 0), nf, 1) if (cost_in or cost_out) else np.repeat(term[None, :], len(S_GRID), 0)[:, None, :]
    # V shape [ns, nfprev (1 if free), nr]
    s_next = np.clip(S_GRID[:, None] + np.minimum(0.0, y[None, :] * 100), S_GRID[0], 0.0)      # [ns, n]
    si = np.rint((s_next - S_GRID[0]) / 0.5).astype(int)                                       # nearest s index (rounding up the limit slightly at times)
    lim = limit(S_GRID[si])                                                                     # [ns, n]
    policy = None
    for t in range(4, -1, -1):
        Q = np.zeros((len(Fs), len(S_GRID), len(R_GRID)))                                        # value of choosing f today (before cost), per (s, r)
        for a, f in enumerate(Fs):
            acc = np.zeros((len(S_GRID), len(R_GRID)))
            for j in range(n):
                r1 = ((1 + R_GRID / 100) * (1 + f * x[j]) - 1) * 100                             # [nr]
                pos = np.clip((r1 - R_GRID[0]) / 0.1, 0, len(R_GRID) - 1.0001); i0 = pos.astype(int); wt = pos - i0
                Vn = V[si[:, j], a if V.shape[1] > 1 else 0, :]                                  # [ns, nr] next value given f carried as f_prev
                val = Vn[:, i0] * (1 - wt) + Vn[:, i0 + 1] * wt
                if mdd: val = val * (dd(r1)[None, :] < lim[:, j][:, None])
                acc += val
            Q[a] = acc / n
        if V.shape[1] == 1:
            policy = Fs[Q.argmax(0)]; V = Q.max(0)[:, None, :]
        else:
            # paying the cost shifts today's return before the bet: r -> r - c(f_prev, f)
            Vnew = np.zeros((len(S_GRID), len(Fs), len(R_GRID))); pol = np.zeros((len(Fs), len(S_GRID), len(R_GRID)))
            for p_, fp in enumerate(Fs):
                best = np.full((len(S_GRID), len(R_GRID)), -1.0)
                for a, f in enumerate(Fs):
                    c = cost_in * max(f - fp, 0) + cost_out * max(fp - f, 0)
                    pos = np.clip((R_GRID - c - R_GRID[0]) / 0.1, 0, len(R_GRID) - 1.0001); i0 = pos.astype(int); wt = pos - i0
                    q = Q[a][:, i0] * (1 - wt) + Q[a][:, i0 + 1] * wt
                    upd = q > best; pol[p_][upd] = f; best = np.maximum(best, q)
                Vnew[:, p_, :] = best
            V = Vnew; policy = pol
    ir = int(round((R0 - R_GRID[0]) / 0.1)); i_s = len(S_GRID) - 1
    if V.shape[1] == 1: v0 = float(V[i_s, 0, ir]); pol0 = float(policy[i_s, ir]); prof = {f"{r:+.1f}": float(policy[i_s, int(round((r - R_GRID[0]) / 0.1))]) for r in (-1.5, -1.0, -0.5, -0.26, 0.0, 0.3, 0.6, 1.0, 1.5, 2.0)}
    else:
        p0 = int(np.argmin(np.abs(Fs - 0.0))); v0 = float(V[i_s, p0, ir]); pol0 = float(policy[p0, i_s, ir]); prof = {}
    print(f"{label:62s} V0 = {v0:.3f}   Monday weight {pol0:.1f}" + (f"   Monday rule by return: {prof}" if prof else "")); sys.stdout.flush()
    return v0, pol0

if __name__ == "__main__":
    t0 = time.time()
    print(f"start: Total Return {R0:+.2f}%, drawdown {dd(np.array([R0]))[0]:.2f}% of limit {limit(0.0):.2f}% | W(r): " + "  ".join(f"r={r:g}: {W([r])[0]:.2f}" for r in (0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)))
    out = {}
    out["free"] = solve(label="no costs, DELTA weight up to 100%")
    out["free_nomdd"] = solve(mdd=False, label="no costs and no drawdown rule")
    out["free90"] = solve(fmax=0.9, label="no costs, DELTA weight up to 90%")
    out["cost"] = solve(cost_in=0.85, cost_out=0.46, fmax=0.9, step=2, label="costs: 0.85% of the amount moved in, 0.46% out; weight up to 90%")
    out["cost_low"] = solve(cost_in=0.60, cost_out=0.46, fmax=0.9, step=2, label="costs: 0.60% in (with the side-timing saving), 0.46% out")
    json.dump({k: dict(v0=v[0], f0=v[1]) for k, v in out.items()}, open("research/data/win_bound.json", "w"))
    print(f"done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------------------------
# Second model: the same control problem, but the prize depends on where the index ends, as the rivals' results do.
# W(r | m) = P(no eligible rival ends above r | SET50 5-day move = m), from the rival simulation; DELTA and the index
# are drawn together, so a DELTA rally arrives with a market rally and with stronger rivals. State: day, our Total
# Return, the index's cumulative move. The drawdown limit uses the index level of the day (it narrows again if the
# index recovers, which is slightly harsh), so the run without the drawdown rule is the generous end of the range.
def solve_market(cost_in=0.0, cost_out=0.0, fmax=0.9, step=1, mdd=True, label="", scale=1.0):
    M_GRID = np.arange(-12.0, 12.0001, 0.5); nm, nr = len(M_GRID), len(R_GRID)
    idx5 = (np.prod(1 + B.paths[1], axis=1) - 1) * 100; top = B.riv.top[:, 0, :]             # [D, P]
    Wm = np.zeros((nm, nr))
    for i, m in enumerate(M_GRID):
        near = np.argsort(np.abs(idx5 - m))[:60]                                               # the 60 paths whose index move is closest to m
        if np.abs(idx5[near]).size and np.abs(idx5[near] - m).max() > 3: near = near[:25]
        t = top[:, near].ravel(); Wm[i] = (t[None, :] < R_GRID[:, None]).mean(1) * (R_GRID >= 0)
    x = x_all[::step] * scale; y = y_all[::step]; n = len(x); Fs = F[F <= fmax + 1e-9]; nf = len(Fs)
    costly = bool(cost_in or cost_out)
    V = np.repeat(Wm[:, None, :], nf if costly else 1, 1)                                       # [nm, nfprev, nr]
    m_next = np.clip(M_GRID[:, None] + y[None, :] * 100, M_GRID[0], M_GRID[-1]); mi = np.rint((m_next - M_GRID[0]) / 0.5).astype(int)
    lim = limit(np.minimum(M_GRID[mi], 0.0))
    for t in range(4, -1, -1):
        Q = np.zeros((nf, nm, nr))
        for a, f in enumerate(Fs):
            acc = np.zeros((nm, nr))
            for j in range(n):
                r1 = ((1 + R_GRID / 100) * (1 + f * x[j]) - 1) * 100
                pos = np.clip((r1 - R_GRID[0]) / 0.1, 0, nr - 1.0001); i0 = pos.astype(int); wt = pos - i0
                Vn = V[mi[:, j], a if costly else 0, :]
                val = Vn[:, i0] * (1 - wt) + Vn[:, i0 + 1] * wt
                if mdd: val = val * (dd(r1)[None, :] < lim[:, j][:, None])
                acc += val
            Q[a] = acc / n
        if not costly:
            pol = Fs[Q.argmax(0)]; V = Q.max(0)[:, None, :]
        else:
            Vnew = np.zeros((nm, nf, nr)); pol = np.zeros((nf, nm, nr))
            for p_, fp in enumerate(Fs):
                best = np.full((nm, nr), -1.0)
                for a, f in enumerate(Fs):
                    c = cost_in * max(f - fp, 0) + cost_out * max(fp - f, 0)
                    pos = np.clip((R_GRID - c - R_GRID[0]) / 0.1, 0, nr - 1.0001); i0 = pos.astype(int); wt = pos - i0
                    q = Q[a][:, i0] * (1 - wt) + Q[a][:, i0 + 1] * wt
                    upd = q > best; pol[p_][upd] = f; best = np.maximum(best, q)
                Vnew[:, p_, :] = best
            V = Vnew
    ir = int(round((R0 - R_GRID[0]) / 0.1)); im = int(round((0 - M_GRID[0]) / 0.5))
    v0 = float(V[im, 0, ir]); f0 = float(pol[im, ir]) if not costly else float(pol[0, im, ir])
    print(f"{label:74s} V0 = {v0:.3f}   Monday weight {f0:.1f}"); sys.stdout.flush()
    return v0, f0

if __name__ == "__main__":
    print("\nprize conditional on the index move (rivals rise with the market):")
    out2 = {}
    out2["m_free"] = solve_market(label="no costs, weight up to 90%")
    out2["m_free_nomdd"] = solve_market(mdd=False, label="no costs, no drawdown rule")
    out2["m_cost"] = solve_market(cost_in=0.85, cost_out=0.46, step=2, label="costs 0.85% in / 0.46% out")
    out2["m_cost_low"] = solve_market(cost_in=0.60, cost_out=0.46, step=2, label="costs 0.60% in / 0.46% out")
    out2["m_cost_nomdd"] = solve_market(cost_in=0.85, cost_out=0.46, step=2, mdd=False, label="costs 0.85% in / 0.46% out, no drawdown rule")
    out2["m_cost_vol07"] = solve_market(cost_in=0.85, cost_out=0.46, step=2, scale=0.7, label="costs, DELTA moves scaled x0.7")
    d = json.load(open("research/data/win_bound.json")); d.update({k: dict(v0=v[0], f0=v[1]) for k, v in out2.items()})
    json.dump(d, open("research/data/win_bound.json", "w"))

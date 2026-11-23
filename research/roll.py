"""Rolling check for the days that are left: every rule that can still be changed, from the latest close.

Set the start before running (the simulator reads these at import):
  WIN_TODAY=<date of the last close>  WIN_N=<trading days left>  WIN_K0=0
  WIN_STATE=research/data/state_est_<date>.json   only while the official holdings/results do not cover that day
  WIN_RIVAL_LAST=<date of the latest official board>   (the rivals are moved from there to WIN_TODAY with the real closes)
Needs research/data/set50_last_<date>.csv (sym, close) and set50_idx_<date>.txt for every day after 20 Nov.
Usage: WIN_TODAY=2026-11-23 WIN_N=4 WIN_K0=0 python research/roll.py [tag] [Coracias EP survival, default 0.6]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w, win_search2 as s2

N = w.N; J = s2.J; NOPTT = [x for x in s2.LB if x != "PTT"]
TD = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
REM = [d for d in TD if d > w.TODAY]; KD = {d: i for i, d in enumerate(REM)}; DN = {"2026-11-24": "Tue", "2026-11-25": "Wed", "2026-11-26": "Thu", "2026-11-27": "Fri"}
assert len(REM) == N, f"WIN_N={N} but {len(REM)} trading days are left after {w.TODAY}"
BET_ON = w.SH0[J] * w.PXV[J] > 1.5 * s2.SLEEVE * w.NAV0
STAGE2_DONE = all(w.SH0[w.SI[s]] == 0 for s in ("ADVANC", "EGCO", "MINT", "GULF", "CPN"))

lock = lambda L, last=None: s2.lock_open(s2.level(L, last=last))
def lock_all(L): return s2.lock_open2(s2.level(L), cash_if=lambda k, st: np.ones(st["P"], bool))
def esc(day, t): return s2.add_names(lambda k, st, d=KD[day], t=t: (k == d) & (st["ret_c"] < t), NOPTT, name="e1")
def rule(L=1.0, day="2026-11-25", t=-0.5, all_=False, last=None):
    parts = [lock_all(L) if all_ else lock(L, last)]
    if day in KD and not STAGE2_DONE: parts.append(esc(day, t))
    return w.chain(*parts)

def candidates():
    C = [("as coded: lock 1.0" + ("" if STAGE2_DONE or "2026-11-25" not in KD else ", Wed add if < -0.5"), rule())]
    C += [(f"lock {L}", rule(L=L)) for L in (0.2, 0.4, 0.6, 0.8, 1.2, 1.5, 2.0, 3.0)]
    C += [("no lock", rule(L=99.0)), ("sell DELTA back at the next open whatever the close", rule(L=-99.0))]
    C += [(f"lock {L}, and the lock sells everything", rule(L=L, all_=True)) for L in (0.4, 0.6, 0.8, 1.0, 1.5)]
    C += [(f"lock 1.0, but {x} on the last morning", rule(last=x)) for x in (0.2, 0.5)]
    if not STAGE2_DONE:
        C.append(("no second stage", rule(day="none")))
        for d in REM[:-1] if "2026-11-25" in KD else REM:
            for t in (-1.0, -0.5, 0.0, 0.5, 1.0):
                if not (d == "2026-11-25" and t == -0.5): C.append((f"second stage {DN[d]} if < {t:+.1f}", rule(day=d, t=t)))
    return C

if __name__ == "__main__":
    t0 = time.time(); tag = sys.argv[1] if len(sys.argv) > 1 else w.TODAY; p_ep = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
    RIV = dict(coracias_expo=(0.28, 0.45), p_coracias_ep=p_ep)
    ret0 = (w.NAV0 / 1e7 - 1) * 100; dw = w.SH0[J] * w.PXV[J] / w.NAV0
    print(f"start {w.TODAY} close, {N} days left ({', '.join(DN[d] for d in REM)}) | book from {'estimate ' + w.STATE if w.STATE else 'official files of ' + w.RES_DAY} | rivals from the {w.RIVAL_LAST} board")
    print(f"NAV {w.NAV0:,.0f}  Total Return {ret0:+.2f}%  SET50 {w.BENCH[-1]:.2f} ({(w.BENCH[-1] / w.BENCH[-2] - 1) * 100:+.2f}% on the day)  DELTA {dw:.1%} of NAV  cash {w.CASH0 / w.NAV0:.1%}  "
          f"realized RT P&L {w.CUSH0:,.0f}  drawdown {w.MDD0:.2f}% of limit {1.5 * w.BMDD0:.2f}%  bet {'on' if BET_ON else 'off'}{', second stage done' if STAGE2_DONE else ''}")
    paths = s2.hist_paths(); B = s2.Bench(paths, RIV)
    starts = [i for i, d in enumerate(w.C.index) if d >= pd.Timestamp("2024-01-15") and i + N <= len(w.C)]
    A = np.array(w.C.index[starts] < pd.Timestamp("2025-06-15")); Bh = ~A
    riv = w.Rivals(**RIV); now = {}
    for c in riv.cfg:
        if c["ok"]: now.setdefault(c["team"], []).append((c["nav20"] - 1) * 100)
    rv = sorted(((t, float(np.mean(v)), float(np.std(v))) for t, v in now.items()), key=lambda x: -x[1])[:8]
    print("rivals at this close (estimate unless the board is of this date): " + "  ".join(f"{t} {m:+.2f}±{sd:.2f}" for t, m, sd in rv))
    out = dict(today=w.TODAY, n=N, state="estimate" if w.STATE else "official", rival_board=w.RIVAL_LAST, ret=ret0, nav=w.NAV0, delta_w=dw, cushion=w.CUSH0, mdd=w.MDD0, limit=1.5 * w.BMDD0,
               set50=w.BENCH[-1], rivals=rv, rows=[])
    print(f"\n{'rule for the days left':58s} first  vs coded      halves A/B     top3  ret>=0 mddfail p10    locked")
    ref = None
    for name, pol in candidates():
        e = B.ev(pol, None, name, auto_cut=False, guard=False)
        if ref is None: ref = e
        d = e["_fp"] - ref["_fp"]; r = dict(policy=name, first=float(e["first"]), d=float(d.mean()), se=float(d.std() / np.sqrt(len(d) / 5)), da=float(d[A].mean()), db=float(d[Bh].mean()),
                                            top3=float(e["top3"]), ge0=float(e["ret_ge0"]), mdd=float(e["mdd_fail"]), p10=float(e["ret_p10"]), locked=float(e["locked"]))
        out["rows"].append(r)
        print(f"{name:58s} {r['first']:.3f}  {r['d']:+.3f}±{r['se']:.3f}  {r['da']:+.3f}/{r['db']:+.3f}  {r['top3']:.3f} {r['ge0']:.3f}  {r['mdd']:.3f}  {r['p10']:+.2f}  {r['locked']:.3f}")
    json.dump(out, open(f"research/data/roll_{tag}.json", "w"), indent=1, ensure_ascii=False)
    print(f"[{time.time() - t0:.0f}s]")

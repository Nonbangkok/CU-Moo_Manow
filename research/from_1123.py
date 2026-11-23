"""23 Nov check: the official 20 Nov board for the rivals, and Monday as it is actually trading.

Every 5-day path of the library gets its first day replaced by today's market: each name's move from the 20 Nov close
to the snapshot (as if the snapshot were the close), the index move, and for the names the live code trades this
morning the price around the minute it trades them (banks from 10:00, DELTA from 10:10). Days 2-5 stay historical.
Stage 1 has run by then, so what is compared are the rules for Tuesday to Friday: the lock level, what a lock sells,
and when the second stage fires.   Usage: python research/from_1123.py <snapshot csv> <SET50 level> [tag]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w, win_search2 as s2

SNAP = sys.argv[1]; IDX_NOW = float(sys.argv[2]); TAG = sys.argv[3] if len(sys.argv) > 3 else "snap"
# price around the minute the live code traded each name this morning (set.or.th minute chart, 23 Nov)
EXEC = {"DELTA": 172.0, "BBL": 180.0, "KBANK": 250.0, "SCB": 152.5, "TISCO": 126.5}
NOPTT = [x for x in s2.LB if x != "PTT"]

live = pd.read_csv(SNAP).set_index("sym").reindex(w.SYMS)
r0 = (live["last"] / live["prior"] - 1).values; g0 = (live["open"] / live["prior"] - 1).values
for s, px in EXEC.items(): g0[w.SI[s]] = px / live.loc[s, "prior"] - 1
m0 = IDX_NOW / w.BENCH[-1] - 1

def conditioned(base):
    Rp, Mp, Gp, Hp, Lp = [a.copy() for a in base]
    Rp[:, 0, :] = r0[None, :]; Mp[:, 0] = m0; Gp[:, 0, :] = g0[None, :]
    Hp[:, 0, :] = np.maximum(r0, g0)[None, :]; Lp[:, 0, :] = np.minimum(r0, g0)[None, :]
    return Rp, Mp, Gp, Hp, Lp

lock = lambda L: s2.lock_open(s2.level(L))
def lock_all(L):            # a lock that also sells every other holding the Expected-Payoff rule lets go
    return s2.lock_open2(s2.level(L), cash_if=lambda k, st: np.ones(st["P"], bool))
def esc(d, t): return s2.add_names(lambda k, st, d=d, t=t: (k == d) & (st["ret_c"] < t), NOPTT, name="e1")
def rule(L=1.0, d=2, t=-0.5, all_=False):
    parts = [s2.bet(4), lock_all(L) if all_ else lock(L)]
    if d is not None: parts.append(esc(d, t))
    return w.chain(*parts)

def table(B, rows, title):
    out = []
    print(f"\n{title}\n{'rule':66s} first  vs coded   top3  ret>=0 mddfail p10    locked")
    ref = None
    for name, pol, prot in rows:
        e = B.ev(pol, None, name, auto_cut=prot, guard=prot)
        if ref is None and name.startswith("as coded"): ref = e
        d = (e["_fp"] - ref["_fp"]) if ref is not None else None
        e["d_ref"] = float(d.mean()) if d is not None else float("nan"); e["se_ref"] = float(d.std() / np.sqrt(len(d) / 5)) if d is not None else float("nan")
        out.append({k: (float(v) if not isinstance(v, str) else v) for k, v in e.items() if not k.startswith("_")})
        print(f"{name:66s} {e['first']:.3f}  {e['d_ref']:+.3f}±{e['se_ref']:.3f} {e['top3']:.3f} {e['ret_ge0']:.3f}  {e['mdd_fail']:.3f}  {e['ret_p10']:+.2f}  {e['locked']:.3f}")
    return out

if __name__ == "__main__":
    t0 = time.time(); OUT = dict(snapshot=os.path.basename(SNAP), idx=IDX_NOW, m0=m0 * 100, exec=EXEC)
    base = s2.hist_paths(); cond = conditioned(base)
    RIV = dict(coracias_expo=(0.28, 0.45), p_coracias_ep=0.6)
    # --- the week as seen from the 20 Nov close, rivals from the official board
    B0 = s2.Bench(base, RIV)
    OUT["from_close"] = table(B0, [("as coded: two-stage, lock 1.0", rule(), False), ("hold (had nothing been changed)", None, True),
                                    ("stage 1 only, lock 1.0", rule(d=None), False)], "From the 20 Nov close, official 20 Nov board")
    # --- Monday as it trades
    B = s2.Bench(cond, RIV)
    res = s2.simulate(rule(), None, cond, auto_cut=False, guard=False, full=True)
    hold = s2.simulate(None, None, cond, full=True)
    OUT["monday"] = dict(ret_bet=float((res["navs"][0, 0] / 1e7 - 1) * 100), ret_hold=float((hold["navs"][0, 0] / 1e7 - 1) * 100))
    riv = w.Rivals(**RIV); mon = {}
    for c in riv.cfg:
        if c["ok"]: mon.setdefault(c["team"], []).append((c["nav20"] * (1 + c["e"] * r0[c["basket"]].mean()) - 1) * 100)
    OUT["rivals_monday"] = {t: [float(np.mean(v)), float(np.std(v))] for t, v in mon.items() if np.mean(v) > -1.6}
    print(f"\nMonday if it closed at the snapshot (SET50 {IDX_NOW:.2f}, {m0 * 100:+.2f}%): our Total Return {OUT['monday']['ret_bet']:+.2f}% with the bet, {OUT['monday']['ret_hold']:+.2f}% had we held")
    print("rivals, estimated from their fitted baskets:", "  ".join(f"{t} {v[0]:+.2f}±{v[1]:.2f}" for t, v in sorted(OUT["rivals_monday"].items(), key=lambda kv: -kv[1][0])[:8]))
    rows = [("as coded: lock 1.0, Wed all-in if < -0.5", rule(), False), ("hold (had nothing been changed)", None, True)]
    rows += [(f"lock {L}", rule(L=L), False) for L in (0.4, 0.6, 0.8, 1.2, 1.5, 2.0)] + [("no lock", rule(L=99.0), False), ("sell DELTA back tomorrow whatever the close", rule(L=-99.0), False)]
    rows += [(f"lock {L}, and the lock sells everything", rule(L=L, all_=True), False) for L in (0.6, 0.8, 1.0, 1.5)]
    rows += [("no second stage", rule(d=None), False)] + [(f"second stage {['Tue', 'Wed', 'Thu', 'Fri'][d - 1]} if < {t:+.1f}", rule(d=d, t=t), False)
                                                           for d in (1, 2, 3) for t in (-1.0, -0.5, 0.0, 0.5) if not (d == 2 and t == -0.5)]
    OUT["cond"] = table(B, rows, f"Monday as it trades ({os.path.basename(SNAP)}), official board, Coracias EP survives 60%")
    for p in (0.3, 0.9):
        Bp = s2.Bench(cond, dict(coracias_expo=(0.28, 0.45), p_coracias_ep=p))
        OUT[f"cond_ep{int(p * 100)}"] = table(Bp, [("as coded: lock 1.0, Wed all-in if < -0.5", rule(), False), ("hold (had nothing been changed)", None, True)] +
                                              [(f"lock {L}", rule(L=L), False) for L in (0.6, 0.8, 1.5)] + [("no second stage", rule(d=None), False)],
                                              f"Same, Coracias EP survives {p:.0%}")
    json.dump(OUT, open(f"research/data/from_1123_{TAG}.json", "w"), indent=1, ensure_ascii=False)
    print(f"[{time.time() - t0:.0f}s]")

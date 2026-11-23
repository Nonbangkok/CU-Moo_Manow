"""Round 5 (23 Nov): locks and second stages that look at the rivals instead of only at our own Total Return.

With the official 20 Nov board the nearest rivals are market followers: maxus (-0.46%, 97% invested) and Newton
(-0.41%, 66%). Their Total Return today is about board return + exposure x SET50 move since 20 Nov, which the live
code can compute every morning. A lock at a fixed +1% leaves us with little market exposure, so in a rally they
overtake. Tested here: lock levels that rise with the index, locks that demand a lead over that rival proxy, and a
second stage that also fires when we trail the proxy.
Paths: (a) the 5-day library from the 20 Nov close, split in two halves by date; (b) the same with day 1 replaced by
today's market at two snapshots.   Usage: python research/win_rival_lock.py"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w, win_search2 as s2

N = w.N; NOPTT = [x for x in s2.LB if x != "PTT"]
PROXY = (("maxus", -0.46, 0.97), ("Newton", -0.41, 0.66), ("Coracias", 0.04, 0.35), ("All-in", -0.90, 0.56))
def proxy(m, who=("maxus", "Newton", "Coracias", "All-in")):          # best market-following rival's Total Return, from the board and the index
    return np.max([r0 + e * m for n, r0, e in PROXY if n in who], axis=0)

def lev_fixed(L): return lambda k, st: np.full(st["P"], L)
def lev_slope(L0, slope, knee): return lambda k, st: L0 + slope * np.maximum(st["idx_cum"] - knee, 0.0)
def lev_lead(L0, g, root=True, who=("maxus", "Newton", "Coracias", "All-in")):
    """Lock only with Total Return >= L0 and a lead of g (x sqrt(days left) if root) over the rival proxy."""
    def fn(k, st):
        left = N - k                                           # trading days left, today included
        return np.maximum(L0, proxy(st["idx_cum"], who) + g * (np.sqrt(left) if root else 1.0))
    return fn
def esc(cond): return s2.add_names(cond, NOPTT, name="e1")
E_CODED = lambda k, st: (k == 2) & (st["ret_c"] < -0.5)
def e_trail(x, day=2): return lambda k, st: (k == day) & ((st["ret_c"] < -0.5) | (st["ret_c"] < proxy(st["idx_cum"]) - x))
def rule(lev, e=E_CODED): return w.chain(s2.bet(4), s2.lock_open(lev), esc(e))

CANDS = [("coded: lock 1.0, Wed add if < -0.5", rule(lev_fixed(1.0)))]
for L0 in (0.8, 1.0):
    for slope in (0.5, 1.0, 1.5):
        for knee in (-0.5, 0.0, 0.5, 1.0):
            CANDS.append((f"lock {L0} + {slope} x (SET50 move above {knee:+.1f})", rule(lev_slope(L0, slope, knee))))
for L0 in (0.6, 0.8, 1.0):
    for g in (0.3, 0.5, 0.7, 1.0):
        CANDS.append((f"lock {L0} with lead {g} x sqrt(days left)", rule(lev_lead(L0, g))))
    for g in (0.5, 1.0, 1.5):
        CANDS.append((f"lock {L0} with lead {g}", rule(lev_lead(L0, g, root=False))))
for x in (0.0, 0.5, 1.0):
    CANDS.append((f"coded lock; Wed add also if trailing the proxy by {x}", rule(lev_fixed(1.0), e_trail(x))))
    CANDS.append((f"lead 0.5 x sqrt lock; Wed add also if trailing by {x}", rule(lev_lead(1.0, 0.5), e_trail(x))))

def conditioned(base, snap, idx_now, exec_px):
    live = pd.read_csv(snap).set_index("sym").reindex(w.SYMS)
    r0 = (live["last"] / live["prior"] - 1).values; g0 = (live["open"] / live["prior"] - 1).values
    for s, px in exec_px.items(): g0[w.SI[s]] = px / live.loc[s, "prior"] - 1
    Rp, Mp, Gp, Hp, Lp = [a.copy() for a in base]
    Rp[:, 0, :] = r0[None, :]; Mp[:, 0] = idx_now / w.BENCH[-1] - 1; Gp[:, 0, :] = g0[None, :]
    Hp[:, 0, :] = np.maximum(r0, g0)[None, :]; Lp[:, 0, :] = np.minimum(r0, g0)[None, :]
    return Rp, Mp, Gp, Hp, Lp

if __name__ == "__main__":
    t0 = time.time(); EXEC = {"DELTA": 172.0, "BBL": 180.0, "KBANK": 250.0, "SCB": 152.5, "TISCO": 126.5}
    RIV = dict(coracias_expo=(0.28, 0.45), p_coracias_ep=0.6)
    base = s2.hist_paths()
    starts = [i for i, d in enumerate(w.C.index) if d >= pd.Timestamp("2024-01-15") and i + N <= len(w.C)]
    A = np.array(w.C.index[starts] < pd.Timestamp("2025-06-15")); Bh = ~A
    SETS = {"close": base, "1044": conditioned(base, "research/data/set50_live_2026-11-23_1044.csv", 995.48, EXEC),
            "1058": conditioned(base, "research/data/set50_live_2026-11-23_1058.csv", 994.52, EXEC)}
    rows = {}
    for tag, paths in SETS.items():
        B = s2.Bench(paths, RIV); ref = None
        for name, pol in CANDS:
            e = B.ev(pol, None, name, auto_cut=False, guard=False)
            if ref is None: ref = e
            d = e["_fp"] - ref["_fp"]
            rows.setdefault(name, {})[tag] = dict(first=float(e["first"]), d=float(d.mean()), se=float(d.std() / np.sqrt(len(d) / 5)), da=float(d[A].mean()), db=float(d[Bh].mean()),
                                                  top3=float(e["top3"]), mdd=float(e["mdd_fail"]), ge0=float(e["ret_ge0"]), locked=float(e["locked"]))
    out = [dict(policy=k, **{f"{t}_{f}": v[t][f] for t in v for f in v[t]}) for k, v in rows.items()]
    json.dump(out, open("research/data/win_rival_lock.json", "w"), indent=1)
    df = pd.DataFrame(out); df["score"] = df[["close_d", "1044_d", "1058_d"]].mean(axis=1)
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200); pd.set_option("display.max_colwidth", 60)
    cols = ["policy", "close_first", "close_d", "close_se", "close_da", "close_db", "1044_first", "1044_d", "1058_first", "1058_d", "1058_se", "close_top3", "1058_top3", "close_mdd", "score"]
    print(df.sort_values("score", ascending=False)[cols].round(3).to_string(index=False))
    print(f"[{time.time() - t0:.0f}s]")

"""Round 5b (23 Nov): what a lock sells, as a function of the market. In a falling week no rival is eligible in 50-80% of
paths, so a lock that goes all the way to cash could win by default; in a rising week the rest of the book is needed to
stay ahead of maxus and Newton. Also: partial locks, and selling the rest of the book later if the index turns down."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w, win_search2 as s2
import win_rival_lock as r5

N = w.N; J = s2.J; NOPTT = r5.NOPTT
def lock_part(lev, keep_frac, name="lk"):
    """A lock that keeps `keep_frac` of the DELTA above the hedge sleeve (0 = the coded full lock)."""
    def fn(k, st):
        if k < 1: return None
        P = st["P"]; done = st["mem"].setdefault(name, np.zeros(P, bool)); keep = s2._sleeve(st, st["po"])
        m = (st["ret_c"] >= lev(k, st)) & ~done & (st["sh"][:, J] > 1.5 * keep)
        if not m.any(): return None
        done |= m; sell_to = st["sh"].copy()
        sell_to[:, J] = np.floor((keep + keep_frac * np.maximum(st["sh"][:, J] - keep, 0)) / 100) * 100
        return dict(mask=m, sell_to=sell_to)
    return fn
def lock_cash_if(L, y): return s2.lock_open2(s2.level(L), cash_if=lambda k, st, y=y: st["idx_cum"] < y)
E = r5.esc(r5.E_CODED)
CANDS = [("coded: lock 1.0 sells DELTA only", w.chain(s2.bet(4), s2.lock_open(s2.level(1.0)), E))]
for L in (0.6, 0.8, 1.0):
    for y in (-1.0, -0.5, 0.0, 0.5, 99.0):
        CANDS.append((f"lock {L}; also sells the rest if SET50 since 20 Nov < {y:+.1f}%" if y < 50 else f"lock {L}; always sells the rest too", w.chain(s2.bet(4), lock_cash_if(L, y), E)))
for L in (0.8, 1.0):
    for kf in (0.25, 0.5):
        CANDS.append((f"lock {L} keeps {kf:.0%} of the bet", w.chain(s2.bet(4), lock_part(s2.level(L), kf), E)))
for y in (-1.5, -1.0, -0.5):
    CANDS.append((f"coded lock; later sells the rest if SET50 since 20 Nov < {y:+.1f}%", w.chain(s2.bet(4), s2.lock_open(s2.level(1.0)), s2.protect(lambda k, st, y=y: st["idx_cum"] < y), E)))

if __name__ == "__main__":
    t0 = time.time(); EXEC = {"DELTA": 172.0, "BBL": 180.0, "KBANK": 250.0, "SCB": 152.5, "TISCO": 126.5}
    RIV = dict(coracias_expo=(0.28, 0.45), p_coracias_ep=0.6); base = s2.hist_paths()
    starts = [i for i, d in enumerate(w.C.index) if d >= pd.Timestamp("2024-01-15") and i + N <= len(w.C)]
    A = np.array(w.C.index[starts] < pd.Timestamp("2025-06-15")); Bh = ~A
    SETS = {"close": base, "1044": r5.conditioned(base, "research/data/set50_live_2026-11-23_1044.csv", 995.48, EXEC),
            "1058": r5.conditioned(base, "research/data/set50_live_2026-11-23_1058.csv", 994.52, EXEC)}
    rows = {}
    for tag, paths in SETS.items():
        B = s2.Bench(paths, RIV); ref = None
        for name, pol in CANDS:
            e = B.ev(pol, None, name, auto_cut=False, guard=False)
            if ref is None: ref = e
            d = e["_fp"] - ref["_fp"]
            rows.setdefault(name, {})[tag] = dict(first=float(e["first"]), d=float(d.mean()), se=float(d.std() / np.sqrt(len(d) / 5)), da=float(d[A].mean()), db=float(d[Bh].mean()),
                                                  top3=float(e["top3"]), mdd=float(e["mdd_fail"]), ge0=float(e["ret_ge0"]))
    out = [dict(policy=k, **{f"{t}_{f}": v[t][f] for t in v for f in v[t]}) for k, v in rows.items()]
    json.dump(out, open("research/data/win_round5b.json", "w"), indent=1)
    df = pd.DataFrame(out); df["score"] = df[["close_d", "1044_d", "1058_d"]].mean(axis=1)
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200); pd.set_option("display.max_colwidth", 70)
    cols = ["policy", "close_first", "close_d", "close_se", "close_da", "close_db", "1044_first", "1044_d", "1058_first", "1058_d", "1058_se", "close_top3", "close_ge0", "1058_ge0", "score"]
    print(df.sort_values("score", ascending=False)[cols].round(3).to_string(index=False)); print(f"[{time.time() - t0:.0f}s]")

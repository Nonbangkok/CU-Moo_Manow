"""Barbell check: instead of keeping the other holdings beside the DELTA bet, sell them all on Monday and hold
DELTA plus cash. `spend` is the share of the cash that goes into DELTA on Monday; an optional second step puts the
rest in on Wednesday if Tuesday's close shows Total Return below -0.5%. Lock as in the chosen rule (close >= +1%).
Output: research/data/win_barbell.json.  Usage: python research/win_barbell.py"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import win_search as w, win_search2 as s2

NOPTT = [x for x in s2.LB if x != "PTT"]
BW = w.vec({"DELTA": 1.0})
lock = lambda: s2.lock_open(s2.level(1.0))
def monday(spend): return w.rule(0, sell={s: 1.0 for s in NOPTT}, buy={"DELTA": 1}, spend=spend, name="bet")
def top_up(day=2, thr=-0.5, name="top"):
    def fn(k, st):
        P = st["P"]; fired = st["mem"].setdefault(name, np.zeros(P, bool)); lk = st["mem"].get("lk", np.zeros(P, bool))
        m = ~fired & ~lk & (k == day) & (st["ret_c"] < thr)
        if not m.any(): return None
        fired |= m
        return dict(mask=m, sell_to=None, buy_w=BW, spend=1.0)
    return fn

if __name__ == "__main__":
    t0 = time.time(); B = s2.Bench(); out = []
    pick = w.chain(s2.bet(4), lock(), s2.add_names(lambda k, st: (k == 2) & (st["ret_c"] < -0.5), NOPTT, name="e1"))
    V = [("hold", None, True), ("pick: two-stage, other holdings kept", pick, False)]
    for sp in (0.3, 0.45, 0.6, 0.8, 1.0):
        V.append((f"barbell: Monday {sp:.0%} of cash into DELTA, rest cash", w.chain(monday(sp), lock()), False))
        if sp < 1.0: V.append((f"barbell: Monday {sp:.0%}, Wednesday the rest if < -0.5%", w.chain(monday(sp), lock(), top_up()), False))
    print(f"{'variant':60s} first  d_first  se    top3  ret>=0 mddfail p10    locked")
    for name, pol, prot in V:
        e = B.ev(pol, None, name, auto_cut=prot, guard=prot)
        out.append({k: (float(v) if not isinstance(v, str) else v) for k, v in e.items() if not k.startswith("_")})
        print(f"{name:60s} {e['first']:.3f}  {e['d_first']:+.3f}  {e['se']:.3f} {e['top3']:.3f} {e['ret_ge0']:.3f}  {e['mdd_fail']:.3f}  {e['ret_p10']:+.2f}  {e['locked']:.3f}")
    json.dump(out, open("research/data/win_barbell.json", "w"), indent=1, ensure_ascii=False)
    print(f"[{time.time() - t0:.0f}s]")

"""What a late start of the bet is worth: stage 1 on Tuesday / Wednesday / Thursday / Friday instead of Monday."""
import sys, time, json
import numpy as np
sys.path.insert(0, "research")
import win_search as w, win_search2 as s2
NOPTT = [x for x in s2.LB if x != "PTT"]
t0 = time.time(); B = s2.Bench()
lock = lambda: s2.lock_open(s2.level(1.0))
esc = lambda d, t=-0.5: s2.add_names(lambda k, st, d=d, t=t: (k == d) & (st["ret_c"] < t), NOPTT, name="e1")
allin = lambda d: w.rule(d, sell={s: 1.0 for s in NOPTT}, buy={"DELTA": 1}, name="bet")
V = [
    ("hold, protections on", None, True),
    ("hold, protections off (frozen hold)", None, False),
    ("pick: Mon 4 names, Wed all-in if <-0.5", w.chain(s2.bet(4), lock(), esc(2)), False),
    ("start Tue: 4 names, Wed all-in if <-0.5", w.chain(s2.bet(4, day=1), lock(), esc(2)), False),
    ("start Tue: 4 names, Wed all-in if <-0.5 (prot on)", w.chain(s2.bet(4, day=1), lock(), esc(2)), True),
    ("start Tue: 4 names, Thu all-in if <-0.5", w.chain(s2.bet(4, day=1), lock(), esc(3)), False),
    ("start Tue: 4 names only", w.chain(s2.bet(4, day=1), lock()), False),
    ("start Tue: all-in", w.chain(allin(1), lock()), False),
    ("start Wed: 4 names only", w.chain(s2.bet(4, day=2), lock()), False),
    ("start Wed: 4 names, Thu all-in if <-0.5", w.chain(s2.bet(4, day=2), lock(), esc(3)), False),
    ("start Wed: all-in", w.chain(allin(2), lock()), False),
    ("start Thu: 4 names only", w.chain(s2.bet(4, day=3), lock()), False),
    ("start Thu: all-in", w.chain(allin(3), lock()), False),
    ("start Fri: all-in", w.chain(allin(4), lock()), False),
]
out = []
print(f"{'variant':52s} first  d_first  se    top3  ret>=0 mddfail p10    locked")
for name, pol, prot in V:
    e = B.ev(pol, None, name, auto_cut=prot, guard=prot)
    out.append({k: (float(v) if not isinstance(v, str) else v) for k, v in e.items() if not k.startswith("_")})
    print(f"{name:52s} {e['first']:.3f}  {e['d_first']:+.3f}  {e['se']:.3f} {e['top3']:.3f} {e['ret_ge0']:.3f}  {e['mdd_fail']:.3f}  {e['ret_p10']:+.2f}  {e['locked']:.3f}")
json.dump(out, open("research/data/win_late_start.json", "w"), indent=1, ensure_ascii=False)
print(f"[{time.time() - t0:.0f}s]")

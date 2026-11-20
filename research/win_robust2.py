"""Round 2: stress tests of the schedules picked by win_search3.py, written to research/data/win_round2.json."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w, win_search2 as s2, win_search3 as s3
from win_search2 import Bench, N, J

NOPTT = [x for x in s2.LB if x != "PTT"]
def _pick():        # as coded in research/endgame_bet/bet_staged.patch
    return w.chain(s2.bet(4), s2.lock_open(s2.level(1.0)), s2.add_names(lambda k, st: (k == 2) & (st["ret_c"] < -0.5), NOPTT, name="e1"))
CANDS = {           # name -> (policy factory, live code's guard and morning cut on?)
    "hold": (lambda: None, True),
    "r1": (lambda: s3.make(dict(k0=4, L=1.0, esc=[])), True),          # round 1: 4 names, lock, protections on
    "r1_3": (lambda: s3.make(dict(k0=3, L=1.0, esc=[])), True),
    "pick": (_pick, False),                                             # 4 names Monday; Wednesday all-in if return < -0.5; lock 1.0; protections off
    "late": (lambda: s3.make(dict(k0=4, L=0.8, esc=[(3, 0.0, 10)])), False),
    "allin": (lambda: s3.make(dict(k0=10, L=1.0, esc=[])), False),
    "r1off": (lambda: s3.make(dict(k0=4, L=1.0, esc=[])), False),
}

def run(paths, riv_kw=None):
    B = Bench(paths, riv_kw); out = {}
    for name, (mk, prot) in CANDS.items():
        res = s2.simulate(mk(), None, paths, auto_cut=prot, guard=prot, full=True)
        r = w.score(res, B.riv, name); d = r["_fp"] - B.hold["_fp"]
        rd = (res["navs"] / 1e7 - 1) * 100
        out[name] = dict(first=float(r["first"]), top3=float(r["top3"]), second=float(r["second"]), elig=float(r["elig"]), ret_ge0=float(r["ret_ge0"]), mdd_fail=float(r["mdd_fail"]),
                         ep_fail=float(r["ep_fail"]), prize_k=float(r["prize_k"]), d_first=float(d.mean()), se=float(d.std() / np.sqrt(len(d) / 5)),
                         ret_p10=float(np.percentile(res["ret"], 10)), ret_p25=float(np.percentile(res["ret"], 25)), ret_p50=float(np.percentile(res["ret"], 50)),
                         ret_p75=float(np.percentile(res["ret"], 75)), ret_p90=float(np.percentile(res["ret"], 90)), ret_mean=float(res["ret"].mean()), ret_min=float(res["ret"].min()), ret_max=float(res["ret"].max()),
                         p_lt_m3=float((res["ret"] < -3).mean()), p_lt_m5=float((res["ret"] < -5).mean()), p_lt_m8=float((res["ret"] < -8).mean()), locked=float(res["locked"].mean()),
                         lock_tue=float((rd[:, 0] >= 1.0).mean()), esc_wed=float(((rd[:, 1] < -0.5) & ~(rd[:, 0] >= 1.0)).mean()), cush_min=float(res["cush"].min()))
    return out

def pad(p3):          # (R, M, G) -> 5-tuple; the candidates use no intraday rule, so highs and lows are placeholders
    return (p3[0], p3[1], p3[2], p3[0], p3[0])

if __name__ == "__main__":
    t0 = time.time(); OUT = {}; base = s2.hist_paths(); base3 = base[:3]
    def show(tag, o):
        print(f"{tag:46s} " + "  ".join(f"{k} {v['first']:.3f}/{v['top3']:.3f}" for k, v in o.items() if k in ("hold", "r1", "pick", "late", "allin")), f"[{time.time() - t0:.0f}s]"); sys.stdout.flush()
    OUT["base"] = run(base); show("base (first/top3)", OUT["base"])
    S = {}
    for name, paths, kw in (("เฉพาะ 12 เดือนล่าสุด", s2.hist_paths(start="2025-11-01", recenter=True), None), ("เฉพาะ 6 เดือนล่าสุด", s2.hist_paths(start="2026-05-01", recenter=True), None),
                            ("เฉพาะ ม.ค. 2024 – ต.ค. 2025", s2.hist_paths(end="2025-11-01", recenter=True), None), ("สุ่มวันอิสระ 3,000 เส้นทาง", s2.boot_paths(3000), None),
                            ("Coracias ผ่านเกณฑ์แน่นอน", base, dict(p_coracias_ep=1.0, coracias_expo=(0.25, 0.5))), ("Coracias ไม่ผ่านเกณฑ์", base, dict(p_coracias_ep=0.0)),
                            ("Coracias ปิด 20 พ.ย. ที่ +0.7%", base, dict(override={"Coracias": 0.7})), ("maxus −0.5%, Newton −0.2%", base, dict(override={"maxus_claudius_fablus": -0.5, "Newton": -0.2})),
                            ("คู่แข่งสุ่มอีกชุด", base, dict(seed=99))):
        S[name] = run(paths, kw); show(name, S[name])
    OUT["settings"] = S
    V = {}
    for name, drift, scale in (("DELTA ไหลลงต่อ −2% ในสัปดาห์", -2.0, 1.0), ("DELTA ไหลลง −1%", -1.0, 1.0), ("ไม่มีมุมมอง", 0.0, 1.0), ("DELTA เด้ง +1%", 1.0, 1.0), ("DELTA เด้ง +2%", 2.0, 1.0),
                               ("DELTA แกว่งน้อยลง 30% (ใกล้ระดับเดือนนี้)", 0.0, 0.7), ("DELTA แกว่งมากขึ้น 30%", 0.0, 1.3), ("drift แบบ 6 เดือนล่าสุด (−2.3%)", -2.34, 1.0)):
        Rp, Mp, Gp = (a.copy() for a in base3)
        own = Rp[:, :, J] - w.BETA[J] * Mp; newj = w.BETA[J] * Mp + own * scale + drift / 100 / N
        Mp = Mp + 0.0893 * (newj - Rp[:, :, J]); Rp[:, :, J] = newj; Gp[:, :, J] = Gp[:, :, J] * scale
        V[name] = run(pad((Rp, Mp, Gp))); show(name, V[name])
    OUT["delta_views"] = V
    G = []
    for x in (-4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 5):
        o = run(pad(w.shift(base3, x))); G.append(dict(x=x, pol=o)); show(f"SET50 {x:+.1f}%", o)
    OUT["grid"] = G
    json.dump(OUT, open("research/data/win_round2.json", "w"), ensure_ascii=False)
    print("saved research/data/win_round2.json")
    b = OUT["base"]
    print(pd.DataFrame(b).T[["first", "d_first", "se", "top3", "elig", "ret_ge0", "mdd_fail", "ep_fail", "prize_k", "ret_p10", "ret_p50", "ret_p90", "p_lt_m3", "p_lt_m5", "p_lt_m8", "locked"]].round(3).to_string())

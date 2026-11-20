"""Everything the endgame report shows, recomputed from the current state files, into research/data/win_report.json.
Usage: python research/win_report.py [quick]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import bt, win_search as w, win_robust as wr
from win_search import rule, chain, simulate, score, SI, SYMS, S, N

QUICK = "quick" in sys.argv
T0 = time.time()
def log(*a): print(f"[{time.time() - T0:5.0f}s]", *a); sys.stdout.flush()
OUT = {}
PATHS = w.hist_paths(); RIV = w.Rivals().run(PATHS, daily=True)
HOLD = score(simulate(None, PATHS), RIV, "hold")
LB = wr.LOWBETA_ORDER
KEEP = ["first", "second", "top3", "prize_k", "elig", "ret_ge0", "common", "calmar1", "ret", "ret_sd", "ret_p10", "ret_p90", "mdd_fail", "ep_fail", "turnover", "guard", "cut"]


def ev(policy, label, family, paths=PATHS, riv=RIV, hold=HOLD, **kw):
    res = simulate(policy, paths, **kw); r = score(res, riv, label)
    d = r["_fp"] - hold["_fp"]
    out = {k: float(r[k]) for k in KEEP}
    out.update(policy=label, family=family, d_first=float(d.mean()), se=float(d.std() / np.sqrt(len(d) / 5)), d_top3=float((r["_tp"] - hold["_tp"]).mean()),
               ret_p50=float(np.percentile(res["ret"], 50)), ret_p25=float(np.percentile(res["ret"], 25)), ret_p75=float(np.percentile(res["ret"], 75)),
               p_lt_m2=float((res["ret"] < -2).mean()), p_lt_m3=float((res["ret"] < -3).mean()))
    return out


# ---------------------------------------------------------------- state
b = (w.BENCH[-1] / w.BENCH[0] - 1) * 100; r0 = (w.NAV0 / 1e7 - 1) * 100
net = (w.PXV - w.step(w.PXV)) * (1 - w.FEE)
OUT["state"] = dict(date=w.TODAY, nav=w.NAV0, cash=w.CASH0, ret=r0, bench=b, excess=r0 - b, set50=w.BENCH[-1], set50_prev=w.BENCH[-2], peak=w.PEAK0, mdd=w.MDD0,
                    bmdd=w.BMDD0, limit=1.5 * w.BMDD0, used=w.MDD0 / (1.5 * w.BMDD0), cushion=w.CUSH0, expo_avg=w.EXPO_SUM / 15, expo_min_left=max(0.0, (10 - w.EXPO_SUM) / 5))
OUT["holdings"] = [dict(sym=s, sh=float(w.SH0[SI[s]]), px=float(w.PXV[SI[s]]), value=float(w.SH0[SI[s]] * w.PXV[SI[s]]), w=float(w.SH0[SI[s]] * w.PXV[SI[s]] / w.NAV0),
                        cost=float(w.COST0[SI[s]]), sale_pnl=float(w.SH0[SI[s]] * (net[SI[s]] - w.COST0[SI[s]])), beta=float(w.BETA[SI[s]]), vol=float(w.VOL[SI[s]]),
                        today=float(w.RECRET.loc[w.TODAY, s] * 100), d4=float((w.REC[s].iloc[-1] / w.REC[s].iloc[-5] - 1) * 100)) for s in w.HELD]
OUT["index"] = [dict(date=d, close=c) for d, c in zip(w.ALLD, w.BENCH)]
OUT["names"] = [dict(sym=s, beta=float(w.BETA[j]), vol=float(w.VOL[j]), idio=float(w.IDIO[j]), today=float(w.RECRET.loc[w.TODAY, s] * 100),
                     d4=float((w.REC[s].iloc[-1] / w.REC[s].iloc[-5] - 1) * 100), px=float(w.PXV[j])) for j, s in enumerate(SYMS)]
# rivals: estimated 20 Nov state
rows = []
for row in RIV.tab.itertuples():
    cs = [c for c in RIV.cfg if c["team"] == row.team]
    r20 = np.array([(c["nav20"] - 1) * 100 for c in cs]); ti = RIV.teams.index(row.team)
    rows.append(dict(team=row.team, ret19=row.ret, expo=row.expo_day, expo_avg=row.expo_avg, rt=row.rt, ep=row.ep, mdd=row.mdd, n=row.n, run=len(row.run),
                     ret20=float(r20.mean()), ret20_sd=float(r20.std()), ok=float(np.mean([c["ok"] for c in cs])), elig_end=float(RIV.el[:, ti, :].mean()),
                     best=float((RIV.who[RIV.any] == ti).mean()), ret_end=float(RIV.ret[:, ti, :].mean())))
OUT["rivals"] = sorted(rows, key=lambda x: -x["ret20"])
OUT["rivals_any"] = float(RIV.any.mean())
elh = HOLD  # noqa
res_h = simulate(None, PATHS)
OUT["nobody"] = float((~RIV.any & ~res_h["elig"][None, :]).mean())
log("state done; hold first", round(HOLD["first"], 3))

# ---------------------------------------------------------------- curated families
def lockfn(L): return lambda k, st: st["ret_c"] >= L
def floorfn(L): return lambda k, st: st["ret_c"] < L
F = []
F.append(ev(None, "ถือตามโค้ดปัจจุบัน (hold)", "hold"))
F.append(ev(None, "hold + ปิด guard และ morning cut", "hold", auto_cut=False, guard=False))
for k in range(N): F.append(ev(rule(k, sell="all"), f"ขายทั้งหมดเช้าวันที่ {k + 1}", "derisk"))
for f in (0.25, 0.5, 0.75): F.append(ev(rule(0, sell={s: f for s in w.HELD}), f"ขาย {int(f * 100)}% ของทุกตัว วันแรก", "derisk"))
F.append(ev(rule(0, sell={s: 1.0 for s in ("MINT", "EGCO", "KBANK", "TISCO")}), "ขายตัวกำไร 4 ตัว วันแรก", "derisk"))
for lv in (-1.5, -1.0, -0.7): F.append(ev(rule(floorfn(lv), sell="all"), f"floor: ขายทั้งหมดเมื่อ Return < {lv}%", "derisk"))
for lv in (0.3, 0.5, 1.0, 1.5, 2.0):
    F.append(ev(rule(lockfn(lv), sell="all"), f"lock: ขายทั้งหมดเมื่อ Return ≥ {lv}%", "lock"))
    F.append(ev(rule(lockfn(lv), sell={s: 0.5 for s in w.HELD}), f"lock: ขายครึ่งหนึ่งเมื่อ Return ≥ {lv}%", "lock"))
BUYABLE = [s for s in SYMS if w.step(w.PXV[SI[s]]) / w.PXV[SI[s]] <= 0.005 and s not in ("LH", "OSP", "TIDLOR", "MRDIYT")]
SELLABLE = [s for s in w.HELD if s not in ("BH", "DELTA")]
for s in BUYABLE: F.append(ev(rule(0, buy={s: 1}), f"เงินสด 3% → {s}", "cash"))
for a in SELLABLE:
    for b_ in (BUYABLE if not QUICK else ["DELTA", "CCET", "PTTGC", "AOT"]):
        if a != b_: F.append(ev(rule(0, sell={a: 1.0}, buy={b_: 1}), f"{a} → {b_}", "swap1"))
veh = {"DELTA": {"DELTA": 1}, "CCET": {"CCET": 1}, "PTTGC": {"PTTGC": 1}, "SCGP": {"SCGP": 1}, "GPSC": {"GPSC": 1}, "DELTA+PTTGC": {"DELTA": 1, "PTTGC": 1},
       "หุ้น beta สูง 5 ตัว": {s: 1 for s in ("DELTA", "CCET", "SCGP", "GPSC", "WHA")}, "หุ้น beta สูง 8 ตัว": {s: 1 for s in ("DELTA", "CCET", "SCGP", "GPSC", "WHA", "CRC", "PTTGC", "AOT")},
       "เติมหุ้นใหญ่ที่ขาด (AOT CPALL BDMS PTTEP SCC DELTA)": {"AOT": 4.3, "CPALL": 4.3, "BDMS": 4.5, "PTTEP": 3.3, "SCC": 3.2, "DELTA": 4.8}}
for vn, v in veh.items():
    for k in (1, 2, 3, 4, 6, 8, 10):
        F.append(ev(wr.bet(k, v), f"ขาย {k} ตัว beta ต่ำสุด → {vn}", "multi"))
for k in (1, 2, 3, 4, 5, 6):
    for L in (0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0):
        F.append(ev(wr.betlock(k, L), f"ขาย {k} ตัว → DELTA แล้วขาย DELTA เมื่อ Return ≥ {L}%", "betlock"))
    for L in (0.6, 1.0, 1.5):
        F.append(ev(chain(wr.bet(k), rule(lockfn(L), sell="all", name="lk")), f"ขาย {k} ตัว → DELTA แล้วขายทั้งหมดเมื่อ Return ≥ {L}%", "betlock_all"))
for k in (2, 3, 4):
    for d in (1, 2): F.append(ev(wr.bet(k, day=d), f"ขาย {k} ตัว → DELTA เริ่มวันที่ {d + 1} แทนวันแรก", "timing"))
    F.append(ev(wr.betlock(k, 1.0), f"ขาย {k} ตัว → DELTA + lock 1.0, ปิด guard และ morning cut", "toggles", auto_cut=False, guard=False))
    for vn in ("CCET", "PTTGC", "DELTA+PTTGC", "หุ้น beta สูง 5 ตัว"):
        F.append(ev(wr.betlock(k, 1.0, veh[vn]), f"ขาย {k} ตัว → {vn} + lock 1.0", "vehicle_lock"))
def _after(cond, sells, name):
    return rule(lambda k, st: (k >= 1) & cond(st), sell={s: 1.0 for s in sells}, buy={"DELTA": 1}, name=name)
_lk = lambda L: rule(lockfn(L), sell={"DELTA": 1.0}, name="lk")
F.append(ev(chain(wr.bet(2), _lk(1.0), _after(lambda st: st["ret_c"] < -0.6, LB[2:4], "add")), "ขั้นบันได: ย้าย 2 ตัว แล้วเพิ่มอีก 2 ถ้า Return < −0.6% + ล็อก", "staged"))
F.append(ev(chain(wr.bet(2), _lk(1.0), _after(lambda st: st["ret_c"] < -1.0, LB[2:4], "add")), "ขั้นบันได: ย้าย 2 ตัว แล้วเพิ่มอีก 2 ถ้า Return < −1.0% + ล็อก", "staged"))
F.append(ev(chain(wr.bet(3), _lk(1.0), _after(lambda st: st["ret_c"] < -1.0, LB[3:4], "add")), "ขั้นบันได: ย้าย 3 ตัว แล้วเพิ่มอีก 1 ถ้า Return < −1.0% + ล็อก", "staged"))
F.append(ev(chain(wr.bet(4), _lk(1.0), rule(lambda k, st: st["mem"].get("lk", np.zeros(st["P"], bool)) & (st["ret_c"] < 0.3), buy={"DELTA": 1}, name="re")), "ย้าย 4 ตัว + ล็อก แล้วซื้อ DELTA กลับถ้า Return < 0.3%", "staged"))
F.append(ev(chain(wr.bet(4), rule(lockfn(1.0), sell={"DELTA": 0.5}, name="lk")), "ย้าย 4 ตัว แล้วขาย DELTA ครึ่งเดียวเมื่อ Return ≥ 1.0%", "staged"))
OUT["families"] = F
log("families done:", len(F))

# ---------------------------------------------------------------- random search (cloud for the frontier chart)
rng = np.random.default_rng(5); cloud = []
for i in range(600 if QUICK else 3000):
    k = rng.integers(1, len(SELLABLE) + 1); ss = rng.choice(SELLABLE, size=k, replace=False); fr = rng.choice([0.5, 1.0], size=k)
    m = rng.integers(1, 5); bb = rng.choice(BUYABLE, size=m, replace=False); bw = rng.dirichlet(np.ones(m))
    e = ev(rule(0, sell=dict(zip(ss, fr)), buy=dict(zip(bb, bw))), f"R{i}", "random")
    sold_w = sum(w.SH0[SI[a]] * w.PXV[SI[a]] * f for a, f in zip(ss, fr)) / w.NAV0 + w.CASH0 / w.NAV0
    cloud.append([round(e["top3"], 4), round(e["first"], 4), round(float(dict(zip(bb, bw)).get("DELTA", 0.0)) * sold_w, 3), round(e["turnover"], 1), round(e["mdd_fail"], 3)])
OUT["cloud"] = cloud
log("random done")

# ---------------------------------------------------------------- shortlist under scenarios
SHORT = {"hold": None, "cash": rule(0, buy={"DELTA": 1}), "bet2": wr.bet(2), "bet3": wr.bet(3), "bet4": wr.bet(4),
         "bet2lock": wr.betlock(2, 1.0), "bet3lock": wr.betlock(3, 1.0), "bet4lock": wr.betlock(4, 1.0), "cashout": rule(0, sell="all")}
def short_table(paths, riv):
    hold = score(simulate(None, paths), riv, "hold"); out = {}
    for name, p in SHORT.items():
        e = ev(p, name, "short", paths=paths, riv=riv, hold=hold); out[name] = {k: e[k] for k in ("first", "top3", "second", "elig", "ret_ge0", "mdd_fail", "d_first", "se", "ret", "ret_p10", "ret_p90", "ret_p50", "prize_k")}
    return out
OUT["short_base"] = short_table(PATHS, RIV)
grid = []
for x in ((-3, -1, 0, 1, 2, 4) if QUICK else (-4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 5)):
    p = w.shift(PATHS, x); riv = w.Rivals().run(p); ti = riv.teams.index("Coracias")
    grid.append(dict(x=x, cor=float(riv.el[:, ti, :].mean()), any=float(riv.any.mean()), pol=short_table(p, riv)))
OUT["grid"] = grid
log("grid done")

settings = {
    "ฐาน: หน้าต่าง 5 วันทั้งหมดตั้งแต่ปี 2024": (PATHS, {}),
    "เฉพาะ 12 เดือนล่าสุด": (w.hist_paths(start="2025-11-01", recenter=True), {}),
    "เฉพาะ 6 เดือนล่าสุด": (w.hist_paths(start="2026-05-01", recenter=True), {}),
    "เฉพาะ ม.ค. 2024 – ต.ค. 2025": (w.hist_paths(end="2025-11-01", recenter=True), {}),
    "สุ่มวันอิสระ 3,000 เส้นทาง": (w.boot_paths(3000), {}),
    "Coracias ผ่านเกณฑ์แน่นอน": (PATHS, dict(p_coracias_ep=1.0, coracias_expo=(0.25, 0.50))),
    "Coracias ไม่ผ่านเกณฑ์": (PATHS, dict(p_coracias_ep=0.0)),
    "Coracias ปิด 20 พ.ย. ที่ +0.7%": (PATHS, dict(override={"Coracias": 0.7})),
    "maxus −0.5%, Newton −0.2% (ดีกว่าที่ fit)": (PATHS, dict(override={"maxus_claudius_fablus": -0.5, "Newton": -0.2})),
    "ทีมที่ยังไม่ครบ RT ผ่านเกณฑ์มากขึ้น": (PATHS, dict(q_rt=0.8)),
}
rob = []
for name, (p, kw) in settings.items():
    if QUICK and len(rob) >= 3: break
    riv = RIV if not kw and p is PATHS else w.Rivals(**kw).run(p)
    rob.append(dict(setting=name, n=int(p[0].shape[0]), pol=short_table(p, riv)))
OUT["robust"] = rob
log("robust done")

j = SI["DELTA"]; dv = []
for name, drift, scale in (("ไม่มีมุมมอง (drift 0)", 0.0, 1.0), ("DELTA ไหลลงต่อ −2% ในสัปดาห์", -2.0, 1.0), ("DELTA ไหลลง −1%", -1.0, 1.0), ("DELTA เด้ง +1%", 1.0, 1.0), ("DELTA เด้ง +2%", 2.0, 1.0),
                           ("DELTA แกว่งน้อยลง 30%", 0.0, 0.7), ("DELTA แกว่งมากขึ้น 30%", 0.0, 1.3), ("drift แบบ 6 เดือนล่าสุด (−2.3%)", -2.34, 1.0)):
    if QUICK and len(dv) >= 2: break
    Rp, Mp, Gp = (a.copy() for a in PATHS)
    own = Rp[:, :, j] - w.BETA[j] * Mp; newj = w.BETA[j] * Mp + own * scale + drift / 100 / N
    Mp = Mp + 0.0893 * (newj - Rp[:, :, j]); Rp[:, :, j] = newj; Gp[:, :, j] = Gp[:, :, j] * scale
    p = (Rp, Mp, Gp); riv = w.Rivals().run(p)
    dv.append(dict(view=name, pol=short_table(p, riv)))
OUT["delta_views"] = dv
log("delta views done")

# ---------------------------------------------------------------- SET50 outlook
C, O, H, L, V, IDX = bt.load()
idx = IDX.copy()
for d, v in zip(w.ALLD, w.BENCH): idx.loc[pd.Timestamp(d)] = v
idx = idx.sort_index()
c = pd.read_csv("research/data/yf_TDEX_BK.csv", index_col=0)["Close"]; c.index = pd.to_datetime(c.index.str[:10]); c = c[c > 0].dropna()
fwd = (c.shift(-5) / c - 1) * 100; r4 = c / c.shift(4) - 1; r1 = c.pct_change(); ma200 = c.rolling(200).mean(); lo20 = c <= c.rolling(20).min()
def st(mask, label, since=None):
    m = mask & (c.index >= pd.Timestamp(since)) if since else mask
    x = fwd[m].dropna(); pos = np.where(m.values)[0]
    ep = 1 + int((np.diff(pos) > 10).sum()) if len(pos) else 0
    return dict(label=label, n=int(len(x)), ep=ep, mean=float(x.mean()), med=float(x.median()), sd=float(x.std()), p_up=float((x > 0).mean()), p05=float((x >= 0.5).mean()),
                p1=float((x >= 1).mean()), p2=float((x >= 2).mean()), pm1=float((x <= -1).mean()), pm2=float((x <= -2).mean()))
allm = pd.Series(True, index=c.index)
OUT["outlook"] = [st(allm, "ทุกสัปดาห์ 2008–2026"), st(allm, "ทุกสัปดาห์ ตั้งแต่ 2021", "2021-01-01"),
                  st((r4 <= -0.03) & (r4 > -0.05), "หลังลง 3–5% ใน 4 วัน (เหมือนตอนนี้)"), st((r4 <= -0.03) & (r4 > -0.05), "หลังลง 3–5% ใน 4 วัน ตั้งแต่ 2021", "2021-01-01"),
                  st((r4 <= -0.03) & (c > ma200), "ลง ≥3% ขณะอยู่เหนือเส้น 200 วัน"), st((r4 <= -0.03) & (c < ma200), "ลง ≥3% ขณะอยู่ใต้เส้น 200 วัน (ตอนนี้)"),
                  st((r4 <= -0.03) & (r1 <= -0.008), "ลง ≥3% และวันสุดท้ายลง ≥0.8%"), st(lo20 & (r4 <= -0.025), "ปิดต่ำสุด 20 วัน และลง ≥2.5% ใน 4 วัน"),
                  st(r4 >= 0.03, "หลังขึ้น ≥3% ใน 4 วัน (เทียบ)")]
bins = np.arange(-8, 8.01, 1.0)
def hist(x): x = np.clip(x, -7.99, 7.99); h, _ = np.histogram(x, bins); return (h / h.sum()).round(4).tolist()
OUT["hist"] = dict(bins=bins.tolist(), all=hist(fwd.dropna().values), analog=hist(fwd[(r4 <= -0.03) & (r4 > -0.05)].dropna().values))
ma50i = idx.rolling(50).mean(); ma200i = idx.rolling(200).mean()
OUT["idx_long"] = [dict(date=str(d.date()), close=float(v), ma50=None if np.isnan(a) else float(a), ma200=None if np.isnan(b_) else float(b_)) for d, v, a, b_ in zip(idx.index[-260:], idx.values[-260:], ma50i.values[-260:], ma200i.values[-260:])]
OUT["idx_stats"] = dict(r4=float((idx.iloc[-1] / idx.iloc[-5] - 1) * 100), vs_ma50=float((idx.iloc[-1] / ma50i.iloc[-1] - 1) * 100), vs_ma200=float((idx.iloc[-1] / ma200i.iloc[-1] - 1) * 100),
                        high=float(idx.max()), high_date=str(idx.idxmax().date()), from_high=float((idx.iloc[-1] / idx.max() - 1) * 100), vol20=float(idx.pct_change().rolling(20).std().iloc[-1] * 100))
# views: integrate the grid over outlooks
f_eng = ((IDX.shift(-5) / IDX - 1) * 100).dropna(); f_eng = f_eng[f_eng.index >= "2024-01-15"].values
rngv = np.random.default_rng(1)
views = {"ประวัติ 2024–26 (ที่ตัวจำลองใช้)": f_eng, "หลังลง 3–5% ใน 4 วัน (ETF 2008–26)": fwd[(r4 <= -0.03) & (r4 > -0.05)].dropna().values,
         "หลังลง 3–5% ตั้งแต่ปี 2021": fwd[(r4 <= -0.03) & (r4 > -0.05) & (c.index >= pd.Timestamp("2021-01-01"))].dropna().values,
         "มุมมองลบ: เฉลี่ย −1%": rngv.normal(-1, 2.5, 20000), "ทรงตัว: เฉลี่ย 0%": rngv.normal(0, 2.2, 20000), "มุมมองบวก: เฉลี่ย +1%": rngv.normal(1, 2.5, 20000)}
xs = [g["x"] for g in grid]; vw = []
for vn, x in views.items():
    xc = np.clip(x, min(xs), max(xs)); row = dict(view=vn, mean=float(x.mean()), p_up=float((x > 0).mean()), p1=float((x >= 1).mean()), pm1=float((x <= -1).mean()), pol={})
    for pol in SHORT:
        row["pol"][pol] = dict(first=float(np.interp(xc, xs, [g["pol"][pol]["first"] for g in grid]).mean()), top3=float(np.interp(xc, xs, [g["pol"][pol]["top3"] for g in grid]).mean()))
    vw.append(row)
OUT["views"] = vw
# names event study
R_ = C.pct_change(fill_method=None); beta = pd.Series(w.BETA, index=SYMS)
c4 = C / C.shift(4) - 1; c20 = C / C.shift(20) - 1; c120 = C / C.shift(120) - 1; f5 = C.shift(-5) / C - 1; m5 = IDX.shift(-5) / IDX - 1
ex5 = f5 - np.outer(m5.values, beta.values)
def evn(mask, label):
    v = ex5.values[mask.values & ~np.isnan(ex5.values)] * 100; raw = f5.values[mask.values & ~np.isnan(f5.values)] * 100
    return dict(label=label, n=int(len(v)), ex_mean=float(v.mean()), ex_med=float(np.median(v)), p_pos=float((v > 0).mean()), raw_mean=float(raw.mean()), p3=float((raw >= 3).mean()), pm3=float((raw <= -3).mean()))
d = C["DELTA"]; fd = (d.shift(-5) / d - 1) * 100; mx = pd.concat([d.shift(-k) for k in range(1, 6)], axis=1).max(axis=1) / d - 1
def evd(m, label):
    x = fd[m].dropna(); return dict(label=label, n=int(len(x)), mean=float(x.mean()), med=float(x.median()), sd=float(x.std()), p3=float((x >= 3).mean()), p5=float((x >= 5).mean()), pm3=float((x <= -3).mean()), pm5=float((x <= -5).mean()))
OUT["event"] = dict(names=[evn(c4 <= -0.07, "ทุกหุ้น: ลง ≥7% ใน 4 วัน"), evn((c4 <= -0.05) & (c120 <= -0.30), "ทุกหุ้น: ลง ≥5% ใน 4 วัน และลง ≥30% ใน 6 เดือน (แบบ DELTA)"),
                           evn(R_ <= -0.04, "ทุกหุ้น: ลง ≥4% ในวันเดียว"), evn(c120 <= -0.30, "ทุกหุ้น: ลง ≥30% ใน 6 เดือน (วันใดก็ได้)")],
                    delta=[evd(d.pct_change().notna(), "DELTA ทุกวัน"), evd(d.pct_change() <= -0.04, "DELTA หลังวันที่ลง ≥4%"), evd((d / d.shift(4) - 1) <= -0.07, "DELTA หลังลง ≥7% ใน 4 วัน"),
                           evd(pd.Series(d.index >= d.index[-126], index=d.index), "DELTA 6 เดือนล่าสุด")],
                    touch=dict(p3=float((mx.dropna() >= 0.03).mean()), p4=float((mx.dropna() >= 0.04).mean()), p5=float((mx.dropna() >= 0.05).mean())),
                    delta_px=[dict(date=str(k.date()), close=float(v)) for k, v in d.dropna().iloc[-250:].items()] + [dict(date=k, close=float(v)) for k, v in w.REC["DELTA"].items() if k > "2026-11-06"])
if os.path.exists("research/data/win_global.json"): OUT["global"] = json.load(open("research/data/win_global.json"))
json.dump(OUT, open("research/data/win_report.json", "w"), ensure_ascii=False)
log("saved research/data/win_report.json", os.path.getsize("research/data/win_report.json"), "bytes")

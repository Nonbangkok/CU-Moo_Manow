"""Endgame search from the 20 Nov 2026 close: 5 trading days left (23-27 Nov).

One simulator, vectorised over paths, that carries what the live code does on its own (the EP guard on a
losing sale, the morning exposure cut when the drawdown budget is stretched, the end-of-day guard) and lets
a policy change the book at any open. Trades pay one price step plus commission and VAT per side.

Our book: official 19 Nov holdings.csv / results.csv marked at the 20 Nov closes
(research/data/set50_last_2026-11-20.csv, index close in set50_idx_2026-11-20.txt; no order on 20 Nov assumed).

Rivals: every team on the 19 Nov board. Each draw gives a team an equal-weight basket sampled from the
baskets that reproduce its daily returns over its last run of days without a new round trip (approximate
Bayesian fit against the actual 10-20 Nov stock returns), moves it through 20 Nov with the actual returns and
then through the same 5-day path as us. Best Alpha ranks by Excess among teams with Return >= 0, and every
team has the same benchmark, so the rank is the rank by Total Return.

Paths: every historical 5-day window since 2024-01-15 (stocks, index, open gaps), optionally shifted so the
index ends at a chosen 5-day move (each stock gets beta x shift)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import bt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)

FEE = 0.00157 * 1.07
# The run can start from a later close: WIN_TODAY = that date, WIN_N = trading days left after it. The closes of every day
# after 19 Nov come from research/data/set50_last_<date>.csv (column close) and set50_idx_<date>.txt; the book comes from the
# official holdings.csv / results.csv, or from WIN_STATE (a JSON estimate) while the official files do not cover that day yet.
N = int(os.environ.get("WIN_N", "5"))
TODAY = os.environ.get("WIN_TODAY", "2026-11-20")
BOUNDS = np.array([2, 10, 25, 50, 100, 200, 400.0]); STEPS = np.array([0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00, 2.00])
def step(p): return STEPS[np.searchsorted(BOUNDS, p, side="right")]

C, O, H, L, V, IDX = bt.load()
SYMS = list(C.columns); SI = {s: j for j, s in enumerate(SYMS)}; S = len(SYMS)
M = IDX.pct_change().fillna(0.0).values
_sel = C.index >= pd.Timestamp("2024-01-01")
ALPHA_NEUTRAL = os.environ.get("WIN_RAW", "") == ""
# Daily returns per name. Two corrections to the raw history, both needed for a fair comparison of books:
#  - BANPU, GULF, MRDIYT, THAI and TIDLOR have short histories (GULF is one of our holdings); the days before their
#    listing get beta x index plus one of the name's own residuals instead of a flat zero.
#  - each name's own drift over and above beta x index is removed (ALPHA_NEUTRAL), so a book cannot look better
#    just because it holds what happened to rise most in 2024-26 (DELTA +0.56% and CCET +1.04% per 5 days).
_Rraw = C.pct_change(fill_method=None).values
_Graw = (O / C.shift(1) - 1).values
_rng0 = np.random.default_rng(2026)
R = np.zeros_like(_Rraw); G = np.zeros_like(_Graw); BETA = np.zeros(S); ALPHA = np.zeros(S); VOL = np.zeros(S); IDIO = np.zeros(S)
for _j in range(S):
    _v = ~np.isnan(_Rraw[:, _j]); _e = _v & _sel
    _x = M[_e]; _y = _Rraw[_e, _j]
    _b = np.cov(_y, _x)[0, 1] / _x.var(); _r = _y - _b * _x; _a = _r.mean()
    BETA[_j], ALPHA[_j], VOL[_j], IDIO[_j] = _b, _a, _y.std() * 100, _r.std() * 100
    _col = _Rraw[:, _j].copy()
    _col[~_v] = _b * M[~_v] + _rng0.choice(_r - _a, size=int((~_v).sum())) + (0.0 if ALPHA_NEUTRAL else _a)
    if ALPHA_NEUTRAL: _col[_v] -= _a
    R[:, _j] = _col
    _g = _Graw[:, _j].copy(); _gv = ~np.isnan(_g)
    _g[~_gv] = _rng0.choice(_g[_gv & _sel], size=int((~_gv).sum()))
    G[:, _j] = _g

# ---- closes 30 Oct - 20 Nov (set.or.th), daily returns of the 48 tradable names
_rc = pd.read_csv("research/data/set50_closes_2026-11-19.csv").set_index("sym")
_cols = [c for c in _rc.columns if c.startswith("c1")]
REC = _rc[_cols].T; REC.index = ["2026-" + c[1:3] + "-" + c[3:] for c in _cols]
for _d in sorted(f[11:21] for f in os.listdir("research/data") if f.startswith("set50_last_") and f.endswith(".csv") and len(f) == 25):
    if "2026-11-19" < _d <= TODAY:
        _l = pd.read_csv(f"research/data/set50_last_{_d}.csv").set_index("sym")
        REC.loc[_d] = _l["close"] if "close" in _l.columns else _l["c1117"]
REC = REC.sort_index()[SYMS].astype(float)
RECRET = REC.pct_change().dropna()                      # index = date, columns = SYMS
ALLD = ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06", "2026-11-09", "2026-11-10", "2026-11-11",
        "2026-11-12", "2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19"]
BENCH = [1024.01, 1015.17, 1020.49, 1018.87, 997.86, 1003.04, 1014.83, 1019.46, 1019.31, 1024.99, 1025.21, 1008.47, 1005.65, 1004.16]
for _d in sorted(f[10:20] for f in os.listdir("research/data") if f.startswith("set50_idx_") and f.endswith(".txt") and len(f) == 24):
    if _d <= TODAY: ALLD.append(_d); BENCH.append(float(open(f"research/data/set50_idx_{_d}.txt").read().split()[0]))
assert ALLD[-1] == TODAY and TODAY in REC.index, f"closes or index level missing for {TODAY}"

def mdd(xs):
    pk = None; d = 0.0
    for x in xs:
        pk = x if pk is None or x > pk else pk
        d = max(d, (pk - x) / pk * 100)
    return d
BPEAK0 = max(BENCH); BMDD0 = mdd(BENCH)

# ---- our book at the 20 Nov close
SH0 = np.zeros(S); COST0 = np.zeros(S)
PXV = REC.loc[TODAY].values.astype(float)
_res = pd.read_csv("results.csv").iloc[-1]; RES_DAY = str(_res["Daily Ticks Time"])[:10]
PEAK0 = float(_res["Max NAV"]); MDD_PREV = float(_res["Portfolio Maximum Drawdown (%)"])
STATE = os.environ.get("WIN_STATE", "")
if STATE:                                  # estimated book at the TODAY close: {"book": {sym: [shares, average cost]}, "cash": .., "cushion": ..}
    _j = json.load(open(STATE))
    for _s, (_q, _c) in _j["book"].items(): SH0[SI[_s]] = float(_q); COST0[SI[_s]] = float(_c)
    CASH0 = float(_j["cash"]); CUSH0 = float(_j["cushion"])
else:
    _h = pd.read_csv("holdings.csv"); _h = _h[_h["Daily Ticks Time"] == _h["Daily Ticks Time"].max()]
    for _, _x in _h.iterrows():
        SH0[SI[_x.Symbol]] = float(_x["Actual Volume"]); COST0[SI[_x.Symbol]] = float(_x["Average Cost"])
    CASH0 = float(_res["Cash Balance"]); CUSH0 = float(_res["Expected Payoff"]) * int(_res["Total Round-Trip"])
    if RES_DAY < TODAY: print(f"[win_search] official files end {RES_DAY}: the {TODAY} book assumes no orders since (set WIN_STATE for an estimate)")
NAV0 = CASH0 + float((SH0 * PXV).sum())
MDD0 = max(MDD_PREV, (PEAK0 - NAV0) / PEAK0 * 100)
_n_res = sum(1 for _d in ALLD if _d <= RES_DAY)              # days the official average exposure covers
EXPO_SUM = float(_res["Average Portfolio Exposure"]) * _n_res + (len(ALLD) - _n_res) * (NAV0 - CASH0) / NAV0
EP_MARGIN = 500.0
HEDGE = ("DELTA", "PTT")
NONHEDGE = np.array([s not in HEDGE for s in SYMS])
HELD = [s for s in SYMS if SH0[SI[s]] > 0]


def vec(d, fill=0.0):
    v = np.full(S, fill, float)
    for s, x in d.items(): v[SI[s]] = x
    return v


# ---------------------------------------------------------------- paths
def hist_paths(start="2024-01-15", end=None, recenter=False):
    """Every 5-day window starting in [start, end). recenter: remove each name's drift over and above beta x index
    within these days too (a sub-period then tests its volatility and correlations, not what its winners were)."""
    st = [i for i, d in enumerate(C.index) if d >= pd.Timestamp(start) and i + N <= len(C) and (end is None or d < pd.Timestamp(end))]
    idx = np.array(st)[:, None] + np.arange(N)[None, :]
    Rp, Mp, Gp = R[idx], M[idx], G[idx]
    if recenter:
        days = np.unique(idx)
        Rp = Rp - (R[days] - np.outer(M[days], BETA)).mean(0)[None, None, :]
    return Rp, Mp, Gp


def boot_paths(P, seed=7, start="2024-01-15"):
    rng = np.random.default_rng(seed)
    pool = np.array([i for i, d in enumerate(C.index) if d >= pd.Timestamp(start)])
    idx = rng.choice(pool, size=(P, N))
    return R[idx], M[idx], G[idx]


def shift(paths, target_pct):
    """Same paths, every day shifted so the index ends target_pct % from today's close; a stock gets beta x shift."""
    Rp, Mp, Gp = paths
    d = (np.log1p(target_pct / 100) - np.log1p(Mp).sum(1)) / N
    Mn = np.expm1(np.log1p(Mp) + d[:, None])
    return Rp + (Mn - Mp)[:, :, None] * BETA[None, None, :], Mn, Gp


# ---------------------------------------------------------------- our side
def _execute(mask, sell_to, buy_w, spend, sh, cost, cash, cush, po, traded, order_small_first=True):
    """Sell down to sell_to where it is below the holding (winners first, then losers smallest loss first while the
    realized round-trip P&L stays >= EP_MARGIN: the live code's guard), then spend `spend` of the free cash on buy_w."""
    P = sh.shape[0]
    st_po = step(po)
    net = (po - st_po) * (1 - FEE)
    qty = np.where(mask[:, None], np.maximum(sh - sell_to, 0.0), 0.0)
    pnl = qty * (net - cost)
    win = pnl >= 0
    cush_w = cush + (pnl * win).sum(1)
    loss = np.where(win, 0.0, -pnl)
    order = np.argsort(loss, axis=1)
    cum = np.cumsum(np.take_along_axis(loss, order, 1), axis=1)
    ok_sorted = cum <= (cush_w - EP_MARGIN)[:, None]
    ok = np.zeros_like(win); np.put_along_axis(ok, order, ok_sorted, 1)
    ok = ok | win
    qty = qty * ok
    cash = cash + (qty * net).sum(1); cush = cush + (qty * (net - cost)).sum(1)
    traded = traded + (qty * po).sum(1)
    sh = sh - qty
    if buy_w is not None:
        cin = (po + st_po) * (1 + FEE)
        nav_o = cash + (sh * po).sum(1)
        free = np.where(mask, np.maximum(cash - 0.002 * nav_o, 0.0) * spend, 0.0)
        bw = np.broadcast_to(buy_w, (P, S))
        q = np.floor(free[:, None] * bw / cin / 100) * 100
        spent = (q * cin).sum(1)
        tot = sh + q
        cost = np.where(q > 0, (cost * sh + q * cin) / np.maximum(tot, 1), cost)
        sh = tot; cash = cash - spent; traded = traded + (q * po).sum(1)
    return sh, cost, cash, cush, traded


def simulate(policy=None, paths=None, auto_cut=True, guard=True, riv_best=None, full=False):
    """policy(k, st) -> None or dict(mask, sell_to [P,S] or None, buy_w [S]/[P,S] or None, spend scalar/[P]).
    riv_best [P, N+1]: best eligible rival Total Return (%) known at each open (previous close), for board-aware rules."""
    Rp, Mp, Gp = paths; P = Rp.shape[0]
    sh = np.tile(SH0, (P, 1)); cost = np.tile(COST0, (P, 1)); px = np.tile(PXV, (P, 1))
    cash = np.full(P, CASH0); cush = np.full(P, CUSH0); traded = np.zeros(P)
    peak = np.full(P, max(PEAK0, NAV0)); pmdd = np.full(P, MDD0)
    bench = np.full(P, BENCH[-1]); bpk = np.full(P, BPEAK0); bmdd = np.full(P, BMDD0)
    expo_sum = np.full(P, EXPO_SUM); nav = np.full(P, NAV0)
    mem = {}; guarded = np.zeros(P, bool); cuts = np.zeros(P, bool)
    navs = np.zeros((P, N))
    for k in range(N):
        po = px * (1 + Gp[:, k]); nav_o = cash + (sh * po).sum(1)
        if auto_cut:
            used = pmdd / np.maximum(1.5 * bmdd, 1e-9)
            expo_t = np.where(used > 0.90, 0.55, np.where(used > 0.75, 0.70, 0.82))
            cutm = (expo_t < 0.77) & ~guarded
            if cutm.any():
                tgt = np.floor((nav * expo_t / 10)[:, None] / po / 100) * 100
                net = (po - step(po)) * (1 - FEE)
                trim = NONHEDGE[None, :] & (sh > tgt * 1.1) & (net > cost)
                sh, cost, cash, cush, traded = _execute(cutm, np.where(trim, tgt, sh), None, 0.0, sh, cost, cash, cush, po, traded)
                cuts |= cutm
        if policy is not None:
            st = dict(k=k, P=P, sh=sh, po=po, px=px, nav_o=nav_o, cash=cash, cush=cush, cost=cost, nav_c=nav,
                      ret_c=(nav / 1e7 - 1) * 100, bench=bench, bmdd=bmdd, pmdd=pmdd, peak=peak,
                      idx_cum=(bench / BENCH[-1] - 1) * 100, mem=mem, riv=None if riv_best is None else riv_best[:, k], guarded=guarded)
            out = policy(k, st)
            if out is not None:
                m = out["mask"] & ~guarded
                sell_to = out.get("sell_to"); sell_to = sh if sell_to is None else sell_to
                sh, cost, cash, cush, traded = _execute(m, sell_to, out.get("buy_w"), out.get("spend", 1.0), sh, cost, cash, cush, po, traded)
        px = px * (1 + Rp[:, k]); bench = bench * (1 + Mp[:, k])
        bpk = np.maximum(bpk, bench); bmdd = np.maximum(bmdd, (bpk - bench) / bpk * 100)
        nav_new = cash + (sh * px).sum(1)
        if guard:
            dd_now = (peak - nav_new) / peak * 100
            day_loss = (nav - nav_new) / nav * 100
            trig = (dd_now > 0.90 * 1.5 * bmdd) & (day_loss > 0.30) & ~guarded
            if trig.any():
                sh, cost, cash, cush, traded = _execute(trig, np.zeros_like(sh), None, 0.0, sh, cost, cash, cush, px, traded)
                guarded |= trig
                nav_new = cash + (sh * px).sum(1)
        nav = nav_new
        expo_sum = expo_sum + (nav - cash) / nav
        peak = np.maximum(peak, nav); pmdd = np.maximum(pmdd, (peak - nav) / peak * 100)
        navs[:, k] = nav
    ret = (nav / 1e7 - 1) * 100; b = (bench / BENCH[0] - 1) * 100
    common = (pmdd < 1.5 * bmdd) & (expo_sum / 20 >= 0.5) & (cush > 0)
    out = dict(ret=ret, excess=ret - b, bench=b, pmdd=pmdd, bmdd=bmdd, common=common, elig=common & (ret >= 0) & (ret - b >= 0),
               cush=cush, expo=expo_sum / 20, turnover=traded / 1e7 * 100, guarded=guarded, cuts=cuts)
    if full: out["navs"] = navs
    return out


# ---------------------------------------------------------------- policies
def rule(when, sell=None, buy=None, spend=1.0, once=True, name=None):
    """when: int day, or fn(k, st) -> mask. sell: dict sym -> fraction sold, 'all', or fn(st) -> sell_to [P,S].
    buy: dict sym -> weight (normalised) or None."""
    bw = None
    if buy:
        bw = vec(buy); bw = bw / bw.sum()
    key = name or id(when)
    def fn(k, st):
        P = st["P"]
        m = np.full(P, k == when) if isinstance(when, int) else when(k, st)
        if once:
            done = st["mem"].setdefault(key, np.zeros(P, bool))
            m = m & ~done; done |= m
        if not m.any(): return None
        if sell is None: sell_to = None
        elif isinstance(sell, str): sell_to = np.zeros_like(st["sh"])
        elif callable(sell): sell_to = sell(st)
        else: sell_to = np.floor(st["sh"] * (1 - vec(sell))[None, :] / 100) * 100
        return dict(mask=m, sell_to=sell_to, buy_w=bw, spend=spend)
    return fn


def chain(*rules):
    """Apply rules in order each morning; the first one that fires on a path wins that morning."""
    def fn(k, st):
        outs = [r(k, st) for r in rules]
        outs = [o for o in outs if o is not None]
        if not outs: return None
        if len(outs) == 1: return outs[0]
        P = st["P"]; mask = np.zeros(P, bool); sell_to = st["sh"].copy(); bw = np.zeros((P, S)); spend = np.zeros(P)
        for o in outs:
            m = o["mask"] & ~mask
            if o.get("sell_to") is not None: sell_to[m] = o["sell_to"][m]
            if o.get("buy_w") is not None: bw[m] = o["buy_w"]; spend[m] = o.get("spend", 1.0)
            mask |= m
        return dict(mask=mask, sell_to=sell_to, buy_w=bw, spend=spend)
    return fn


# ---------------------------------------------------------------- rivals
def boards():
    out = {}
    for d in ALLD:
        p = f"research/data/cu_board_{d}.csv"
        if not os.path.exists(p): continue
        b = pd.read_csv(p)
        for c in ["ExcessReturn", "PortReturn", "PortMaxdrawdown", "AvgPortExposure", "WinRate"]:
            b[c] = b[c].astype(str).str.rstrip("%").astype(float)
        out[d] = b.set_index("Team")
    return out


RIVAL_LAST = os.environ.get("WIN_RIVAL_LAST", "2026-11-20")     # the last official board (20 Nov since 23 Nov; "2026-11-19" reproduces the 20 Nov evening runs)


def rival_table(last=None):
    last = last or RIVAL_LAST
    """One row per rival as of the last board: state, running NAV peak, EOD exposure, and the run of recent days with
    no new round trip and a steady exposure (the days a fixed basket can be fitted on)."""
    B = boards(); ds = sorted(B); rows = []
    for t, r in B[last].iterrows():
        if t == "Moo_Manow": continue
        hist = []
        for d in ds:
            if t in B[d].index:
                x = B[d].loc[t]; n = sum(1 for a in ALLD if x.FirstRun <= a <= d)
                hist.append((d, x.PortReturn if d != "2026-11-06" else x.PortReturn * 100, x.AvgPortExposure * n if d != "2026-11-06" else x.AvgPortExposure * 100 * n, x.TotalRoundTrip, n))
        peak = max([1.0] + [1 + h[1] / 100 for h in hist])
        eod = {}
        for a, b in zip(hist[:-1], hist[1:]):
            if ALLD.index(b[0]) - ALLD.index(a[0]) == 1: eod[b[0]] = min(100.0, max(0.0, b[2] - a[2])) / 100
        e_last = eod.get(last, r.AvgPortExposure / 100)
        obs = []        # (date, team daily return %, exposure carried into that day)
        for a, b in zip(hist[:-1], hist[1:]):
            if ALLD.index(b[0]) - ALLD.index(a[0]) != 1 or a[0] not in eod: continue
            steady = b[3] == a[3] and abs(eod.get(b[0], -9) - eod[a[0]]) < 0.03
            dret = ((1 + b[1] / 100) / (1 + a[1] / 100) - 1) * 100
            obs.append((b[0], dret, eod[a[0]], steady))
        run = []
        for o in reversed(obs):
            if not o[3]: break
            run.append(o[:3])
        days = sum(1 for a in ALLD if r.FirstRun <= a <= last)
        rows.append(dict(team=t, ret=r.PortReturn, mdd=r.PortMaxdrawdown, rt=int(r.TotalRoundTrip), ep=r.ExpectedPayoff, n=int(r.StocksTraded),
                         days=days, expo_avg=r.AvgPortExposure / 100, expo_day=e_last, peak=peak, run=run[::-1]))
    return pd.DataFrame(rows)


def fit_baskets(row, D, rng, K=30000, sigma=0.12, ess_min=25.0):
    """D equal-weight baskets for a team, sampled from K random ones in proportion to how well each reproduces the
    team's daily returns over its steady run (no run: plain random baskets). The likelihood is widened until at
    least ess_min candidates carry the weight, so a short run cannot collapse the posterior onto one basket."""
    hi = int(min(max(row.n, 3), 14)) if row.n < 40 else 40
    lo = 3 if row.n < 40 else 12
    sizes = rng.integers(lo, hi + 1, size=K)
    cand = [rng.choice(S, size=m, replace=False) for m in sizes]
    if not row.run:
        pick = rng.choice(K, size=D, replace=False); return [cand[i] for i in pick], None
    dts = [o[0] for o in row.run]; y = np.array([o[1] for o in row.run]); e = np.array([o[2] for o in row.run])
    X = RECRET.loc[dts].values * 100
    pred = np.array([X[:, c].mean(axis=1) for c in cand]) * e[None, :]
    sse = ((pred - y[None, :]) ** 2).sum(1)
    sg = sigma
    while True:
        w = np.exp(-(sse - sse.min()) / (2 * sg ** 2)); w /= w.sum()
        if 1.0 / (w ** 2).sum() >= ess_min: break
        sg *= 1.2
    pick = rng.choice(K, size=D, replace=True, p=w)
    return [cand[i] for i in pick], float(np.sqrt(sse[pick].mean() / len(y)))


class Rivals:
    """D rival configurations (basket, exposure, rule luck) x P paths -> top-3 eligible Total Returns per (draw, path)."""
    def __init__(self, D=40, seed=11, p_coracias_ep=0.8, coracias_expo=(0.20, 0.50), q_rt=0.4, verbose=False, override=None):
        rng = np.random.default_rng(seed)
        self.tab = rival_table(); self.D = D; self.cfg = []
        r20 = RECRET.loc[TODAY].values; override = override or {}
        official = RIVAL_LAST >= TODAY          # the board already shows the TODAY close: no estimate of the last day needed
        rem = N if official else N + 1          # trading days left after the board's date
        for row in self.tab.itertuples():
            baskets, rmse = fit_baskets(row, D, rng)
            for d in range(D):
                e = row.expo_day
                if row.team == "Coracias": e = rng.uniform(*coracias_expo)
                ok = True
                if (row.expo_avg * row.days + e * rem) / (row.days + rem) < 0.5: ok = False
                if row.rt < 5 and rng.random() >= q_rt: ok = False
                if row.team == "Coracias":
                    if rng.random() >= p_coracias_ep: ok = False
                elif row.ep <= 0 and rng.random() >= (0.4 if row.rt == 0 else 0.15): ok = False
                if e < 0.05: ok = False
                b = baskets[d]
                nav20 = (1 + row.ret / 100) * (1.0 if official else 1 + e * r20[b].mean())
                if row.team in override: nav20 = 1 + override[row.team] / 100      # official 20 Nov return once the board is out
                self.cfg.append(dict(team=row.team, d=d, basket=b, e=e, ok=ok, nav20=nav20, peak=max(row.peak, nav20),
                                     mdd=max(row.mdd, (max(row.peak, nav20) - nav20) / max(row.peak, nav20) * 100), rmse=rmse))
        if verbose:
            for row in self.tab.itertuples():
                cs = [c for c in self.cfg if c["team"] == row.team]
                print(f"{row.team:24s} ret19 {row.ret:6.2f} e {row.expo_day:4.2f} run {len(row.run)} rmse {cs[0]['rmse'] if cs[0]['rmse'] is not None else float('nan'):5.2f} "
                      f"ret20 est {np.mean([(c['nav20'] - 1) * 100 for c in cs]):6.2f} +- {np.std([(c['nav20'] - 1) * 100 for c in cs]):4.2f}  ok {np.mean([c['ok'] for c in cs]):.2f}")

    def run(self, paths, daily=False):
        Rp, Mp, Gp = paths; P = Rp.shape[0]; D = self.D
        bench = BENCH[-1] * np.cumprod(1 + Mp, axis=1)
        bpk = np.maximum(BPEAK0, np.maximum.accumulate(bench, axis=1))
        bm = np.maximum(BMDD0, ((bpk - bench) / bpk * 100).max(1))
        teams = list(self.tab.team); T = len(teams)
        ret = np.full((D, T, P), -99.0); el = np.zeros((D, T, P), bool); cal = np.full((D, T, P), -99.0)
        dayret = np.full((D, T, P, N + 1), -99.0) if daily else None
        for c in self.cfg:
            ti = teams.index(c["team"])
            cum = np.cumprod(1 + Rp[:, :, c["basket"]].mean(axis=2), axis=1)
            nav = c["nav20"] * (1 + c["e"] * (cum - 1))
            pk = np.maximum(c["peak"], np.maximum.accumulate(nav, axis=1))
            dd = np.maximum(c["mdd"], ((pk - nav) / pk * 100).max(1))
            r = (nav[:, -1] - 1) * 100
            ret[c["d"], ti] = r
            el[c["d"], ti] = c["ok"] & (dd < 1.5 * bm) & (r >= 0)
            cal[c["d"], ti] = np.where(c["ok"] & (dd < 1.5 * bm) & (r > 0), r / np.maximum(dd, 1e-9), -99.0)
            if daily:
                rr = np.concatenate([np.full((P, 1), (c["nav20"] - 1) * 100), (nav - 1) * 100], axis=1)
                dayret[c["d"], ti] = np.where((c["ok"] & (rr >= 0)), rr, -99.0)
        self.teams = teams; self.ret = ret; self.el = el
        er = np.where(el, ret, -99.0)
        srt = np.sort(er, axis=1)[:, ::-1, :]
        self.top = srt[:, :3, :]                           # [D, 3, P]
        self.who = np.argmax(er, axis=1)                   # [D, P] index of the best eligible rival
        self.any = el.any(axis=1); self.cal_best = cal.max(axis=1)
        if daily: self.best_daily = dayret.max(axis=1)     # [D, P, N+1]
        return self


def score(res, riv, label=""):
    """Probabilities over (draw, path): first, top-3, eligible, plus averages."""
    el = res["elig"][None, :]; r = res["ret"][None, :]
    first = el & (r > riv.top[:, 0, :]); top3 = el & (r > riv.top[:, 2, :])
    second = el & ~first & (r > riv.top[:, 1, :])
    calmar = np.where(res["common"] & (res["ret"] > 0), res["ret"] / np.maximum(res["pmdd"], 1e-9), -100.0)[None, :]
    prize = 40 * first + 30 * second + 20 * (top3 & ~first & ~second)
    fp = first.mean(axis=0)
    return dict(_fp=fp, _tp=top3.mean(axis=0), policy=label, first=first.mean(), top3=top3.mean(), second=second.mean(), calmar1=(calmar > riv.cal_best).mean(), prize_k=prize.mean(), elig=res["elig"].mean(), ret_ge0=(res["ret"] >= 0).mean(),
                common=res["common"].mean(), ret=res["ret"].mean(), ret_sd=res["ret"].std(), ret_p10=np.percentile(res["ret"], 10),
                ret_p90=np.percentile(res["ret"], 90), mdd_fail=(res["pmdd"] >= 1.5 * res["bmdd"]).mean(), ep_fail=(res["cush"] <= 0).mean(),
                turnover=res["turnover"].mean(), guard=res["guarded"].mean(), cut=res["cuts"].mean())


def describe():
    b = (BENCH[-1] / BENCH[0] - 1) * 100; r = (NAV0 / 1e7 - 1) * 100
    print(f"state {TODAY} close: NAV {NAV0:,.0f} cash {CASH0:,.0f} ({CASH0 / NAV0:.1%}) peak {PEAK0:,.0f} MDD {MDD0:.2f}% "
          f"return {r:+.2f}% SET50 {BENCH[-1]:.2f} ({b:+.2f}%) excess {r - b:+.2f}%  bench MDD {BMDD0:.2f}% -> limit {1.5 * BMDD0:.2f}% "
          f"(used {MDD0 / (1.5 * BMDD0):.0%})  expo sum {EXPO_SUM:.2f}/15d  cushion {CUSH0:,.0f}")
    net = (PXV - step(PXV)) * (1 - FEE)
    for s in HELD:
        j = SI[s]
        print(f"  {s:7s} {SH0[j]:7.0f} x {PXV[j]:7.2f} = {SH0[j] * PXV[j]:9,.0f} ({SH0[j] * PXV[j] / NAV0:5.1%})  cost {COST0[j]:7.2f}  "
              f"sale P&L {SH0[j] * (net[j] - COST0[j]):9,.0f}  beta {BETA[j]:4.2f}  vol {VOL[j]:4.2f}  today {RECRET.loc[TODAY, s] * 100:+5.2f}%")


if __name__ == "__main__":
    describe()
    paths = hist_paths()
    riv = Rivals(D=24, verbose=True).run(paths)
    rows = [score(simulate(None, paths), riv, "hold (live code)"),
            score(simulate(None, paths, auto_cut=False), riv, "hold, no morning cut"),
            score(simulate(None, paths, guard=False), riv, "hold, no guard"),
            score(simulate(None, paths, auto_cut=False, guard=False), riv, "hold, no cut no guard")]
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    w = pd.Series(np.array(riv.teams)[riv.who[riv.any]]).value_counts(normalize=True).head(6)
    print("best eligible rival when there is one:", dict(w.round(3)), " P(some rival eligible)", round(riv.any.mean(), 3))

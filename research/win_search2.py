"""Endgame search, second round: rules that act inside the day.

Adds each name's daily high and low (relative to the previous close) to the path library of win_search.py, so a
rule can sell as soon as the day's range reaches a trigger instead of waiting for the next morning. The lock rule
solves for the DELTA price at which our Total Return equals the lock level (the other holdings taken at the middle
of their open and close), fires if DELTA's high clears that price by a buffer, and sells at that price less one
price step. Everything else (costs, EP guard, morning exposure cut, end-of-day guard, rivals) is win_search.py's."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import win_search as w
from win_search import N, S, SI, SYMS, FEE, step, _execute, rule, chain, vec

J = SI["DELTA"]
K0 = int(os.environ.get("WIN_K0", "1"))     # first morning a lock or an addition may act: 1 when the bet is built on morning 0, 0 when it is already on
_T = w.R.shape[0]
_Hraw = (w.H / w.C.shift(1) - 1).values; _Lraw = (w.L / w.C.shift(1) - 1).values
_rng = np.random.default_rng(2027)
HI = np.zeros_like(w.R); LO = np.zeros_like(w.R)
for _j in range(S):
    _v = ~np.isnan(_Hraw[:, _j]) & ~np.isnan(w._Rraw[:, _j]) & ~np.isnan(w._Graw[:, _j])
    _up = _Hraw[_v, _j] - np.maximum(w._Graw[_v, _j], w._Rraw[_v, _j])        # how far the high sits above max(open, close)
    _dn = np.minimum(w._Graw[_v, _j], w._Rraw[_v, _j]) - _Lraw[_v, _j]
    _a = w.ALPHA[_j] if w.ALPHA_NEUTRAL else 0.0
    _top = np.maximum(w.G[:, _j], w.R[:, _j]); _bot = np.minimum(w.G[:, _j], w.R[:, _j])
    _hi = np.where(_v, np.nan_to_num(_Hraw[:, _j]) - _a, 0.0); _lo = np.where(_v, np.nan_to_num(_Lraw[:, _j]) - _a, 0.0)
    _m = ~_v
    _hi[_m] = _top[_m] + _rng.choice(_up, size=int(_m.sum())); _lo[_m] = _bot[_m] - _rng.choice(_dn, size=int(_m.sum()))
    HI[:, _j] = np.maximum(_hi, _top); LO[:, _j] = np.minimum(_lo, _bot)


def hist_paths(start="2024-01-15", end=None, recenter=False):
    st = [i for i, d in enumerate(w.C.index) if d >= pd.Timestamp(start) and i + N <= len(w.C) and (end is None or d < pd.Timestamp(end))]
    idx = np.array(st)[:, None] + np.arange(N)[None, :]
    Rp, Mp, Gp, Hp, Lp = w.R[idx], w.M[idx], w.G[idx], HI[idx], LO[idx]
    if recenter:
        days = np.unique(idx); a = (w.R[days] - np.outer(w.M[days], w.BETA)).mean(0)[None, None, :]
        Rp, Hp, Lp = Rp - a, Hp - a, Lp - a
    return Rp, Mp, Gp, Hp, Lp


def boot_paths(P, seed=7, start="2024-01-15"):
    rng = np.random.default_rng(seed)
    pool = np.array([i for i, d in enumerate(w.C.index) if d >= pd.Timestamp(start)])
    idx = rng.choice(pool, size=(P, N))
    return w.R[idx], w.M[idx], w.G[idx], HI[idx], LO[idx]


def shift(paths, target_pct):
    Rp, Mp, Gp, Hp, Lp = paths
    d = (np.log1p(target_pct / 100) - np.log1p(Mp).sum(1)) / N
    Mn = np.expm1(np.log1p(Mp) + d[:, None]); add = (Mn - Mp)[:, :, None] * w.BETA[None, None, :]
    Rn = Rp + add
    return Rn, Mn, Gp, np.maximum(Hp + add, np.maximum(Gp, Rn)), np.minimum(Lp + add, np.minimum(Gp, Rn))


def simulate(policy=None, intraday=None, paths=None, auto_cut=True, guard=True, riv_best=None, full=False):
    """win_search.simulate plus an intraday hook: intraday(k, st) -> None or dict(mask, sell_to [P,S], price [P,S])."""
    Rp, Mp, Gp, Hp, Lp = paths; P = Rp.shape[0]
    sh = np.tile(w.SH0, (P, 1)); cost = np.tile(w.COST0, (P, 1)); px = np.tile(w.PXV, (P, 1))
    cash = np.full(P, w.CASH0); cush = np.full(P, w.CUSH0); traded = np.zeros(P)
    peak = np.full(P, max(w.PEAK0, w.NAV0)); pmdd = np.full(P, w.MDD0)
    bench = np.full(P, w.BENCH[-1]); bpk = np.full(P, w.BPEAK0); bmdd = np.full(P, w.BMDD0)
    expo_sum = np.full(P, w.EXPO_SUM); nav = np.full(P, w.NAV0)
    mem = {}; guarded = np.zeros(P, bool); cuts = np.zeros(P, bool); navs = np.zeros((P, N))
    for k in range(N):
        po = px * (1 + Gp[:, k]); nav_o = cash + (sh * po).sum(1)
        if auto_cut:
            used = pmdd / np.maximum(1.5 * bmdd, 1e-9)
            expo_t = np.where(used > 0.90, 0.55, np.where(used > 0.75, 0.70, 0.82))
            cutm = (expo_t < 0.77) & ~guarded
            if cutm.any():
                tgt = np.floor((nav * expo_t / 10)[:, None] / po / 100) * 100
                net = (po - step(po)) * (1 - FEE)
                trim = w.NONHEDGE[None, :] & (sh > tgt * 1.1) & (net > cost)
                sh, cost, cash, cush, traded = _execute(cutm, np.where(trim, tgt, sh), None, 0.0, sh, cost, cash, cush, po, traded)
                cuts |= cutm
        base = dict(k=k, P=P, px=px, nav_c=nav, ret_c=(nav / 1e7 - 1) * 100, bench=bench, bmdd=bmdd, pmdd=pmdd, peak=peak,
                    idx_cum=(bench / w.BENCH[-1] - 1) * 100, mem=mem, riv=None if riv_best is None else riv_best[:, k], guarded=guarded)
        if policy is not None:
            st = dict(base, sh=sh, po=po, nav_o=nav_o, cash=cash, cush=cush, cost=cost)
            out = policy(k, st)
            if out is not None:
                m = out["mask"] & ~guarded
                sell_to = out.get("sell_to"); sell_to = sh if sell_to is None else sell_to
                sh, cost, cash, cush, traded = _execute(m, sell_to, out.get("buy_w"), out.get("spend", 1.0), sh, cost, cash, cush, po, traded)
        pc = px * (1 + Rp[:, k])
        if intraday is not None:
            st = dict(base, sh=sh, po=po, ph=px * (1 + Hp[:, k]), pl=px * (1 + Lp[:, k]), pc=pc, cash=cash, cush=cush, cost=cost,
                      idx_day=Mp[:, k] * 100)
            out = intraday(k, st)
            if out is not None:
                m = out["mask"] & ~guarded
                sh, cost, cash, cush, traded = _execute(m, out["sell_to"], out.get("buy_w"), out.get("spend", 1.0), sh, cost, cash, cush, out["price"], traded)
        px = pc; bench = bench * (1 + Mp[:, k])
        bpk = np.maximum(bpk, bench); bmdd = np.maximum(bmdd, (bpk - bench) / bpk * 100)
        nav_new = cash + (sh * px).sum(1)
        if guard:
            dd_now = (peak - nav_new) / peak * 100; day_loss = (nav - nav_new) / nav * 100
            trig = (dd_now > 0.90 * 1.5 * bmdd) & (day_loss > 0.30) & ~guarded
            if trig.any():
                sh, cost, cash, cush, traded = _execute(trig, np.zeros_like(sh), None, 0.0, sh, cost, cash, cush, px, traded)
                guarded |= trig; nav_new = cash + (sh * px).sum(1)
        nav = nav_new
        expo_sum = expo_sum + (nav - cash) / nav
        peak = np.maximum(peak, nav); pmdd = np.maximum(pmdd, (peak - nav) / peak * 100)
        navs[:, k] = nav
    ret = (nav / 1e7 - 1) * 100; b = (bench / w.BENCH[0] - 1) * 100
    common = (pmdd < 1.5 * bmdd) & (expo_sum / 20 >= 0.5) & (cush > 0)
    out = dict(ret=ret, excess=ret - b, bench=b, pmdd=pmdd, bmdd=bmdd, common=common, elig=common & (ret >= 0) & (ret - b >= 0),
               cush=cush, expo=expo_sum / 20, turnover=traded / 1e7 * 100, guarded=guarded, cuts=cuts, locked=mem.get("lk", np.zeros(P, bool)).copy())
    if full: out["navs"] = navs
    return out


# ---------------------------------------------------------------- rules
LB = ["TISCO", "BBL", "KBANK", "SCB", "PTT", "ADVANC", "EGCO", "MINT", "GULF", "CPN"]
SLEEVE = 0.045


def bet(k, day=0, name="bet"):
    return rule(day, sell={s: 1.0 for s in LB[:k]}, buy={"DELTA": 1}, name=name)


def _sleeve(st, price):
    nav = st["cash"] + (st["sh"] * price).sum(1)
    return np.floor(nav * SLEEVE / price[:, J] / 100) * 100


def level(L0, slope=0.0, knee=0.0, last=None):
    """Lock level in % Total Return: L0, raised by slope x (SET50 move since 20 Nov above knee); `last` replaces it on the final day."""
    def fn(k, st):
        lev = L0 + slope * np.maximum(st["idx_cum"] - knee, 0.0)
        if last is not None and k == N - 1: lev = np.minimum(lev, last)
        return lev
    return fn


def lock_open(lev, name="lk"):
    """Morning rule: yesterday's close showed Total Return >= level -> sell DELTA back to its hedge weight."""
    def fn(k, st):
        P = st["P"]; done = st["mem"].setdefault(name, np.zeros(P, bool))
        keep = _sleeve(st, st["po"])
        m = (st["ret_c"] >= lev(k, st)) & ~done & (st["sh"][:, J] > 1.5 * keep) & (k >= K0)
        if not m.any(): return None
        done |= m
        sell_to = st["sh"].copy(); sell_to[:, J] = np.minimum(sell_to[:, J], keep)
        return dict(mask=m, sell_to=sell_to)
    return fn


def lock_intraday(lev, buf=0.003, others="mid", name="lk", from_day=0, frac=1.0):
    """Intraday rule: sell DELTA back to its hedge weight once the day's range carries Total Return to the level."""
    def fn(k, st):
        if k < from_day: return None
        P = st["P"]; done = st["mem"].setdefault(name, np.zeros(P, bool))
        sh = st["sh"]; pm = (st["po"] + st["pc"]) / 2 if others == "mid" else (st["po"] if others == "open" else st["pc"])
        other = st["cash"] + (sh * pm).sum(1) - sh[:, J] * pm[:, J]
        keep = _sleeve(st, st["po"])
        p_star = (1e7 * (1 + lev(k, st) / 100) - other) / np.maximum(sh[:, J], 1.0)
        m = ~done & (sh[:, J] > 1.5 * keep) & (st["ph"][:, J] >= p_star * (1 + buf))
        if not m.any(): return None
        done |= m
        price = st["po"].copy(); price[:, J] = np.maximum(p_star, st["po"][:, J])
        sell_to = sh.copy(); sell_to[:, J] = np.where(m, np.maximum(keep, np.floor(sh[:, J] * (1 - frac) / 100) * 100), sh[:, J])
        return dict(mask=m, sell_to=sell_to, price=price)
    return fn


def rebet(cond, name="rb", lock_name="lk"):
    """After a lock: put the cash back into DELTA when cond(k, st) holds (once), and let the lock fire again."""
    bw = vec({"DELTA": 1.0})
    def fn(k, st):
        lk = st["mem"].get(lock_name)
        if lk is None: return None
        P = st["P"]; fired = st["mem"].setdefault(name, np.zeros(P, bool))
        m = lk & ~fired & cond(k, st)
        if not m.any(): return None
        fired |= m; lk[m] = False
        return dict(mask=m, sell_to=None, buy_w=bw, spend=1.0)
    return fn


def add_names(cond, names, name="add"):
    """Escalate: sell more holdings into DELTA when cond holds at a close (once)."""
    bw = vec({"DELTA": 1.0}); sf = vec({s: 1.0 for s in names})
    def fn(k, st):
        if k < K0: return None
        P = st["P"]; fired = st["mem"].setdefault(name, np.zeros(P, bool))
        lk = st["mem"].get("lk", np.zeros(P, bool))
        m = ~fired & ~lk & cond(k, st)
        if not m.any(): return None
        fired |= m
        return dict(mask=m, sell_to=np.floor(st["sh"] * (1 - sf)[None, :] / 100) * 100, buy_w=bw, spend=1.0)
    return fn


class Bench:
    """Paths, rivals and the hold baseline in one place; ev() returns the paired comparison with hold."""
    def __init__(self, paths=None, riv_kw=None, daily=False):
        self.paths = hist_paths() if paths is None else paths
        self.riv = w.Rivals(**(riv_kw or {})).run(self.paths[:3], daily=daily)
        self.hold = w.score(simulate(None, None, self.paths), self.riv, "hold")

    def ev(self, policy, intraday=None, label="", **kw):
        res = simulate(policy, intraday, self.paths, **kw); r = w.score(res, self.riv, label)
        d = r["_fp"] - self.hold["_fp"]
        return dict(policy=label, first=r["first"], d_first=d.mean(), se=d.std() / np.sqrt(len(d) / 5), top3=r["top3"], elig=r["elig"], ret_ge0=r["ret_ge0"],
                    mdd_fail=r["mdd_fail"], prize_k=r["prize_k"], ret_p10=r["ret_p10"], ret=r["ret"], locked=float(res["locked"].mean()), turnover=r["turnover"], _fp=r["_fp"], _tp=r["_tp"])


COLS = ["policy", "first", "d_first", "se", "top3", "elig", "ret_ge0", "locked", "mdd_fail", "prize_k", "ret_p10", "ret"]
if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    B = Bench()
    rows = [B.ev(None, None, "hold")]
    for k in (3, 4):
        rows.append(B.ev(chain(bet(k), lock_open(level(1.0))), None, f"bet{k} + morning lock 1.0 (round 1 rule)"))
        for L0 in (0.6, 0.8, 1.0, 1.2, 1.5, 2.0):
            rows.append(B.ev(chain(bet(k), lock_open(level(L0))), lock_intraday(level(L0)), f"bet{k} + intraday lock {L0}"))
        for buf in (0.0, 0.006, 0.01):
            rows.append(B.ev(chain(bet(k), lock_open(level(1.0))), lock_intraday(level(1.0), buf=buf), f"bet{k} + intraday lock 1.0, buffer {buf:.1%}"))
        rows.append(B.ev(chain(bet(k), lock_open(level(1.0))), lock_intraday(level(1.0), others="open"), f"bet{k} + intraday lock 1.0, others at open"))
        rows.append(B.ev(chain(bet(k), lock_open(level(1.0))), lock_intraday(level(1.0), others="close"), f"bet{k} + intraday lock 1.0, others at close"))
        rows.append(B.ev(chain(bet(k), lock_open(level(1.0))), lock_intraday(level(1.0), from_day=1), f"bet{k} + intraday lock 1.0, not on the entry day"))
    print(pd.DataFrame(rows)[COLS].round(3).to_string(index=False))


def lock_close(lev, name="lk", from_day=0):
    """End-of-day rule: Total Return at today's close prices >= level -> sell DELTA back to its hedge weight before the close."""
    def fn(k, st):
        if k < from_day: return None
        P = st["P"]; done = st["mem"].setdefault(name, np.zeros(P, bool))
        sh = st["sh"]; keep = _sleeve(st, st["pc"])
        ret_now = ((st["cash"] + (sh * st["pc"]).sum(1)) / 1e7 - 1) * 100
        m = ~done & (sh[:, J] > 1.5 * keep) & (ret_now >= lev(k, st))
        if not m.any(): return None
        done |= m
        sell_to = sh.copy(); sell_to[:, J] = np.where(m, keep, sh[:, J])
        return dict(mask=m, sell_to=sell_to, price=st["pc"])
    return fn


def both(*fns):
    """Intraday rules tried in order; the first that fires on a path wins that day."""
    def fn(k, st):
        outs = [o for o in (f(k, st) for f in fns) if o is not None]
        if not outs: return None
        if len(outs) == 1: return outs[0]
        P = st["P"]; mask = np.zeros(P, bool); sell_to = st["sh"].copy(); price = st["po"].copy()
        for o in outs:
            m = o["mask"] & ~mask
            sell_to[m] = o["sell_to"][m]; price[m] = o["price"][m]; mask |= m
        return dict(mask=mask, sell_to=sell_to, price=price)
    return fn


def lock_open2(lev, cash_if=None, skip_if=None, name="lk"):
    """Morning lock with two index-aware switches: skip_if(k, st) -> do not lock on those paths (ride the bet);
    cash_if(k, st) -> on those paths sell everything the EP rule allows, not just DELTA."""
    def fn(k, st):
        if k < K0: return None
        P = st["P"]; done = st["mem"].setdefault(name, np.zeros(P, bool))
        keep = _sleeve(st, st["po"])
        m = (st["ret_c"] >= lev(k, st)) & ~done & (st["sh"][:, J] > 1.5 * keep)
        if skip_if is not None: m &= ~skip_if(k, st)
        if not m.any(): return None
        done |= m
        sell_to = st["sh"].copy(); sell_to[:, J] = np.minimum(sell_to[:, J], keep)
        if cash_if is not None:
            c = m & cash_if(k, st); sell_to[c] = 0.0
            st["mem"].setdefault(name + "_cash", np.zeros(P, bool))[c] = True
        return dict(mask=m, sell_to=sell_to)
    return fn


def protect(cond, name="prot", lock_name="lk"):
    """After a lock: sell everything the EP rule allows when cond(k, st) holds at a later open (once)."""
    def fn(k, st):
        lk = st["mem"].get(lock_name)
        if lk is None: return None
        P = st["P"]; fired = st["mem"].setdefault(name, np.zeros(P, bool))
        m = lk & ~fired & cond(k, st)
        if not m.any(): return None
        fired |= m
        return dict(mask=m, sell_to=np.zeros_like(st["sh"]))
    return fn

"""Daily backtester that scores a rule the way the competition does.

Rules give target weights for day t from data up to t-1. Trades execute at day t's open
(or close) one tick against us plus 0.157% commission + 7% VAT, in lots of 100 shares.
Each buy is one FIFO lot; a lot sold to zero is one Round-Trip (P&L after fees).
End-of-day NAV drives exposure, max drawdown (engine style: peak/trough on EOD NAV, the
first day's NAV is the first peak) and the benchmark comparison (index start = first day's
close, like the engine). Windows of W days are evaluated on a rolling basis.
"""
import os, glob, math
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEE = 0.00157 * 1.07
TICKS_OLD = ((2, 0.01), (5, 0.02), (10, 0.05), (25, 0.10), (100, 0.25), (200, 0.50), (400, 1.00), (1e18, 2.00))
TICKS_NEW = ((2, 0.01), (10, 0.02), (25, 0.05), (50, 0.10), (100, 0.25), (200, 0.50), (400, 1.00), (1e18, 2.00))
NEW_FROM = "2026-11-16"


def tick(price, date, force=None):
    table = TICKS_NEW if (force == "new" or (force is None and str(date) >= NEW_FROM)) else TICKS_OLD
    if force == "old":
        table = TICKS_OLD
    return next(t for below, t in table if price < below)


def load(exclude=("SET50",)):
    d = {}
    for f in glob.glob(os.path.join(ROOT, "marketInfo/daily_history/*.csv")):
        s = os.path.basename(f)[:-4]
        d[s] = pd.read_csv(f, parse_dates=["Date"]).set_index("Date")
    idx = d.pop("SET50")["Close"]
    syms = sorted(k for k in d if k not in exclude)
    C = pd.DataFrame({s: d[s]["Close"] for s in syms}).sort_index()
    O = pd.DataFrame({s: d[s]["Open"] for s in syms}).reindex(C.index)
    H = pd.DataFrame({s: d[s]["High"] for s in syms}).reindex(C.index)
    L = pd.DataFrame({s: d[s]["Low"] for s in syms}).reindex(C.index)
    V = pd.DataFrame({s: d[s]["Volume"] for s in syms}).reindex(C.index)
    return C, O, H, L, V, idx.reindex(C.index)


class Sim:
    """One path. `rule(i)` -> dict symbol -> weight using data up to row i-1."""

    def __init__(self, C, O, IDX, rule, exec_at="open", expo_cap=1.0, tick_force=None, guard=None,
                 min_trade_frac=0.10, seed=None, log=False):
        self.C, self.O, self.IDX, self.rule = C, O, IDX, rule
        self.Cv = C.ffill()  # valuation uses the last traded close
        self.exec_at, self.tick_force, self.guard, self.min_trade_frac = exec_at, tick_force, guard, min_trade_frac
        self.expo_cap = expo_cap
        self.log = log
        self.cash = 10_000_000.0
        self.lots = []        # [sym, shares, unit_cost, realized]
        self.rts = []         # realized P&L per closed lot
        self.navs, self.expos, self.bench = [], [], []
        self.peak = self.trough = None
        self.maxdd = 0.0
        self.guard_days = 0
        if seed:
            self.cash = seed["cash"]
            self.lots = [[s, sh, uc, 0.0] for s, sh, uc in seed["lots"]]
            self.rts = list(seed["rts"])
            self.navs = list(seed["navs"]); self.expos = list(seed["expos"]); self.bench = list(seed["bench"])
            self.peak, self.trough, self.maxdd = seed["peak"], seed["trough"], seed["maxdd"]

    def holdings(self):
        h = {}
        for s, sh, uc, _ in self.lots:
            h[s] = h.get(s, 0) + sh
        return h

    def px(self, i, s, side, at=None):
        at = at or self.exec_at
        p = (self.O if at == "open" else self.C).iat[i, self.C.columns.get_loc(s)]
        if not (p > 0) or np.isnan(p):
            return None
        d = self.C.index[i]
        t = tick(p, d, self.tick_force)
        return p + t if side == "buy" else p - t

    def buy(self, i, s, shares, at=None):
        p = self.px(i, s, "buy", at)
        if p is None or shares < 100:
            return
        uc = p * (1 + FEE)
        shares = min(shares, int(self.cash / uc) // 100 * 100)
        if shares < 100:
            return
        self.cash -= uc * shares
        self.lots.append([s, shares, uc, 0.0])

    def sell(self, i, s, shares, at=None):
        p = self.px(i, s, "sell", at)
        if p is None:
            return
        uv = p * (1 - FEE)
        rem = shares
        for lot in list(self.lots):
            if rem <= 0:
                break
            if lot[0] != s:
                continue
            q = min(lot[1], rem)
            lot[3] += (uv - lot[2]) * q
            lot[1] -= q
            rem -= q
            self.cash += uv * q
            if lot[1] == 0:
                self.rts.append(lot[3]); self.lots.remove(lot)

    def nav_at(self, i, at="close"):
        P = self.Cv if at == "close" else self.O.fillna(self.Cv)
        return self.cash + sum(sh * P.iat[i, self.C.columns.get_loc(s)] for s, sh, _, _ in self.lots)

    def step(self, i, bench_start_i):
        w = self.rule(i) or {}
        tot = sum(w.values())
        if tot > self.expo_cap:
            w = {s: v * self.expo_cap / tot for s, v in w.items()}
        nav0 = self.nav_at(i - 1) if i > 0 else self.cash
        held = self.holdings()
        prev = self.Cv.iloc[i - 1]
        # sells first (frees cash), then buys
        orders = []
        for s in set(held) | set(w):
            price = prev.get(s)
            if not (price and price > 0) or np.isnan(price):
                continue
            target = int(w.get(s, 0.0) * nav0 / price) // 100 * 100
            delta = target - held.get(s, 0)
            slot = max(w.get(s, 0.0) * nav0, 1.0)
            if abs(delta) * price < self.min_trade_frac * slot and target > 0:
                continue
            orders.append((s, delta))
        for s, delta in orders:
            if delta < 0:
                self.sell(i, s, -delta)
        for s, delta in sorted(orders, key=lambda x: -x[1]):
            if delta > 0:
                self.buy(i, s, delta)
        # end of day
        nav = self.nav_at(i)
        inv = nav - self.cash
        # guard: emulate a late-day de-risk when drawdown (vs EOD peak) nears the limit
        if self.guard and self.peak:
            closes = self.IDX.iloc[bench_start_i:i + 1]
            bdd = self._mdd(closes.values)
            limit = 1.5 * bdd
            dd = (self.peak - nav) / self.peak * 100
            if limit > 0 and dd > self.guard["frac"] * limit and inv > 0:
                for s, sh in self.holdings().items():
                    q = int(sh * self.guard["sell"]) // 100 * 100
                    if q >= 100:
                        self.sell(i, s, q, at="close")
                nav = self.nav_at(i); inv = nav - self.cash
                self.guard_days += 1
        self.navs.append(nav); self.expos.append(inv / nav if nav else 0.0)
        if self.peak is None or nav > self.peak:
            self.peak = self.trough = nav
        elif nav < self.trough:
            self.trough = nav
        self.maxdd = max(self.maxdd, (self.peak - self.trough) / self.peak * 100)
        self.bench.append(self.IDX.iloc[i])

    @staticmethod
    def _mdd(closes):
        mx = mn = None; dd = 0.0
        for c in closes:
            if mx is None or c > mx:
                mx = mn = c
            elif c < mn:
                mn = c
            dd = max(dd, (mx - mn) / mx * 100)
        return dd

    def result(self, start_nav=10_000_000.0):
        ret = (self.navs[-1] / start_nav - 1) * 100
        bret = (self.bench[-1] / self.bench[0] - 1) * 100
        bdd = self._mdd(self.bench)
        counted = [r for r in self.rts if r != 0]
        ep = (sum(counted) / len(counted)) if counted else 0.0
        wins = sum(1 for r in counted if r > 0)
        return dict(ret=ret, bench=bret, excess=ret - bret, pdd=self.maxdd, bdd=bdd,
                    pass_dd=self.maxdd < 1.5 * bdd, expo=float(np.mean(self.expos)), rt=len(self.rts),
                    ep=ep, winrate=(wins / len(counted) * 100) if counted else 0.0,
                    guard_days=self.guard_days, final_nav=self.navs[-1])


def run_window(C, O, IDX, rule_factory, start_i, W, **kw):
    rule = rule_factory(C, O, IDX)
    sim = Sim(C, O, IDX, rule, **kw)
    for i in range(start_i, start_i + W):
        sim.step(i, start_i)
    return sim.result()


def rolling(C, O, IDX, rule_factory, W=20, first="2024-04-01", step=1, **kw):
    starts = [i for i, d in enumerate(C.index) if d >= pd.Timestamp(first) and i + W <= len(C)]
    rows = []
    for i in starts[::step]:
        r = run_window(C, O, IDX, rule_factory, i, W, **kw)
        r["start"] = C.index[i]
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(df, name):
    q = df.excess.quantile
    return dict(rule=name, n=len(df), excess_mean=df.excess.mean(), excess_med=df.excess.median(),
                p_excess_pos=(df.excess > 0).mean(), q10=q(0.10), q90=q(0.90),
                pass_dd=df.pass_dd.mean(), pass_expo=(df.expo >= 0.5).mean(), expo=df.expo.mean(),
                rt=df.rt.mean(), ep_pos=(df.ep > 0).mean(), pdd=df.pdd.median(), bdd=df.bdd.median(),
                ret_mean=df.ret.mean())

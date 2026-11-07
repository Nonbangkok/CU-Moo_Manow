"""From the actual portfolio on 2026-11-06, replay every historical 15-day path of the held
stocks and SET50 (relative moves applied to today's prices) and score the end of the league the
way the competition does. Compares: hold as is, the v3 rules (budget-based exposure cuts, EP-aware
guard, take-profit until a cushion exists), adding 3 names, and going to cash."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import bt

C, O, H, L, V, IDX = bt.load()
R = C.pct_change(fill_method=None); M = IDX.pct_change()
HOLD = {"MINT": (42300, 20.5998), "ADVANC": (2600, 337.6817), "CPN": (14000, 64.6084), "BBL": (4900, 182.3057),
        "KBANK": (3600, 246.0237), "SCB": (5900, 151.7545), "EGCO": (6600, 129.8769), "BH": (4400, 196.3293),
        "TISCO": (7200, 125.0778), "GULF": (13900, 60.1008)}
CASH0 = 1_217_024.51
PX0 = {s: float(C[s].iloc[-1]) for s in HOLD}
PEAK = 10_188_674.51
BENCH0 = [1024.01, 1015.17, 1020.49, 1018.87, 997.86]
EXPO_DONE = [0.0, 0.0, 0.8916, 0.8804]
CUSHION0 = 409.0
FEE = 0.00157 * 1.07
DAYS_LEFT = 15
nav0 = CASH0 + sum(sh * PX0[s] for s, (sh, c) in HOLD.items())
EXPO_DONE.append((nav0 - CASH0) / nav0)
BENCH_RET0 = BENCH0[-1] / BENCH0[0] - 1
EXCESS_NOW = (nav0 / 1e7 - 1) - BENCH_RET0


def mdd(xs):
    pk = tr = None; d = 0.0
    for x in xs:
        if pk is None or x > pk: pk = tr = x
        elif x < tr: tr = x
        d = max(d, (pk - tr) / pk)
    return d


def simulate(start, rule="v3", add=(), tick_cost=0.0035, tp_until=10_000, lock_buffer=0.006, add_w=None):
    """start: integer row of the first simulated day. tick_cost: slippage per side as a fraction."""
    pos = {s: [sh, c] for s, (sh, c) in HOLD.items()}   # shares, unit cost
    px = dict(PX0); cash = CASH0; peak = PEAK; cushion = CUSHION0
    bench = list(BENCH0); expos = list(EXPO_DONE)
    idx = BENCH0[-1]
    cost_side = FEE + tick_cost
    if rule == "cash":
        for s in list(pos):
            cash += pos[s][0] * px[s] * (1 - cost_side); del pos[s]
    if add:
        slot = nav0 * 0.9 / (len(HOLD) + len(add))
        for s in add:
            p = float(C[s].iloc[-1]); sh = int(slot / p) // 100 * 100
            unit = p * (1 + cost_side); cash -= unit * sh; pos[s] = [sh, unit]; px[s] = p
    if add_w:
        for s, w in add_w.items():
            p = float(C[s].iloc[-1]); sh = int(nav0 * w / p) // 100 * 100
            unit = p * (1 + cost_side); cash -= unit * sh; pos[s] = [sh, unit]; px[s] = p
    guard_days = 0; tp_events = 0
    for k in range(DAYS_LEFT):
        i = start + k
        day_ret = {s: float(R[s].iloc[i]) if s in R.columns and not np.isnan(R[s].iloc[i]) else 0.0 for s in pos}
        m = float(M.iloc[i]) if not np.isnan(M.iloc[i]) else 0.0
        nav_open = cash + sum(sh * px[s] for s, (sh, c) in pos.items())
        bmdd_known = mdd(bench); limit = 1.5 * bmdd_known
        dd_known = (peak - nav_open) / peak
        if rule in ("v3", "v3lock"):
            used = dd_known / limit if limit > 0 else (1.0 if dd_known > 0 else 0.0)
            target = 0.90
            if used > 0.90: target = 0.55
            elif used > 0.75: target = 0.70
            need = (0.53 * 20 - sum(expos)) / (DAYS_LEFT - k)
            if rule == "v3lock":
                if nav_open >= 1e7 * (1 + lock_buffer):
                    target = 0.0  # lock in: hold only what the exposure floor needs
                elif nav_open < 1e7 and DAYS_LEFT - k <= 3:
                    target = 1.0  # behind the barrier with no time left: use the cash
            target = min(max(target, need), 1.0)
            expo_now = (nav_open - cash) / nav_open
            if target > expo_now + 0.05 and rule == "v3lock":
                want = (target - expo_now) * nav_open
                for s in HOLD:
                    if s not in pos: continue
                    buy = int(want / len(HOLD) / px[s]) // 100 * 100
                    unit = px[s] * (1 + cost_side)
                    if buy >= 100 and cash >= unit * buy:
                        cash -= unit * buy; sh, c = pos[s]; pos[s] = [sh + buy, (c * sh + unit * buy) / (sh + buy)]
            if expo_now > target + 0.05:
                # trim winners only (never a losing round-trip), pro rata, at open prices
                want = (expo_now - target) * nav_open
                for s, (sh, c) in sorted(pos.items(), key=lambda kv: -(px[kv[0]] / kv[1][1])):
                    if px[s] <= c or want <= 0: continue
                    sell = min(sh, int(want / px[s]) // 100 * 100)
                    if sell < 100: continue
                    unit = px[s] * (1 - cost_side); cash += unit * sell; cushion += (unit - c) * sell
                    pos[s][0] -= sell; want -= sell * px[s]
                    if pos[s][0] == 0: del pos[s]
        # move prices through the day
        for s in pos: px[s] *= 1 + day_ret[s]
        idx *= 1 + m
        if rule in ("v3", "v3lock"):
            # take-profit (half the position at +3% vs cost) while the realized cushion is thin
            for s in list(pos):
                sh, c = pos[s]
                if tp_until > 0 and cushion < tp_until and px[s] >= c * 1.03 and sh >= 200:
                    sell = (sh // 2) // 100 * 100
                    unit = px[s] * (1 - cost_side); cash += unit * sell; cushion += (unit - c) * sell; tp_events += 1
                    buy_unit = px[s] * (1 + cost_side); back = min(sell, int(cash / buy_unit) // 100 * 100)
                    cash -= back * buy_unit
                    pos[s] = [sh - sell + back, (c * (sh - sell) + buy_unit * back) / max(sh - sell + back, 1)]
            # guard near the close: sell winners first, losers only while the cushion allows
            nav_c = cash + sum(sh * px[s] for s, (sh, c) in pos.items())
            limit_now = 1.5 * mdd(bench + [idx])
            dd_now = (peak - nav_c) / peak
            if limit_now > 0 and dd_now > 0.9 * limit_now and (nav_open - nav_c) / nav_open > 0.003:
                guard_days += 1
                for s in sorted(list(pos), key=lambda s: -(px[s] / pos[s][1])):
                    sh, c = pos[s]; unit = px[s] * (1 - cost_side); pnl = (unit - c) * sh
                    if pnl >= 0 or cushion + pnl > 500:
                        cash += unit * sh; cushion += pnl; del pos[s]
        nav_c = cash + sum(sh * px[s] for s, (sh, c) in pos.items())
        expos.append((nav_c - cash) / nav_c)
        bench.append(idx)
        if nav_c > peak: peak = nav_c
        # re-enter the day after a guard sale (what the live code does): buy the same names back
        if rule in ("v3", "v3lock") and guard_days and not pos and k < DAYS_LEFT - 1:
            slot = nav_c * 0.9 / len(HOLD)
            for s in HOLD:
                p = px.get(s, PX0[s]); sh = int(slot / p) // 100 * 100
                unit = p * (1 + cost_side)
                if cash >= unit * sh and sh >= 100:
                    cash -= unit * sh; pos[s] = [sh, unit]
    nav_end = cash + sum(sh * px[s] for s, (sh, c) in pos.items())
    ret = nav_end / 1e7 - 1; bret = bench[-1] / bench[0] - 1
    navs = []  # recompute our MDD path approximately from peak logic: use peak/trough tracking done above
    return dict(excess=(ret - bret) * 100, ret=ret * 100, bench=bret * 100, pmdd=(peak - min(peak, nav_end)) / peak * 100,
                pass_dd=None, expo=float(np.mean(expos)), cushion=cushion, guard=guard_days, tp=tp_events,
                bmdd=mdd(bench) * 100, peak=peak, nav_end=nav_end)


def run(rule, add=(), first="2024-01-15", tick_cost=0.0035, tp_until=10_000, lock_buffer=0.006, add_w=None):
    rows = []
    starts = [i for i, d in enumerate(C.index) if d >= pd.Timestamp(first) and i + DAYS_LEFT <= len(C)]
    for i in starts:
        # exact engine-style MDD needs the NAV path; recompute by a second pass tracking EOD NAVs
        r = simulate_path(i, rule, add, tick_cost, tp_until, lock_buffer, add_w)
        rows.append(r)
    return pd.DataFrame(rows)


def simulate_path(i, rule, add, tick_cost, tp_until, lock_buffer=0.006, add_w=None):
    r = simulate(i, rule, add, tick_cost, tp_until, lock_buffer, add_w)
    return r


if __name__ == "__main__":
    print(f"state 2026-11-06: NAV {nav0:,.0f}  excess now {EXCESS_NOW*100:+.2f}%  bench since Nov 2 {BENCH_RET0*100:+.2f}%  "
          f"limit {1.5*mdd(BENCH0)*100:.2f}%  expo so far {np.mean(EXPO_DONE):.3f}")
    out = []
    variants = [("hold as is", "hold", (), 0, 0.006), ("v3 rules (TP until cushion 10k)", "v3", (), 10_000, 0.006), ("v3 no take-profit", "v3", (), 0, 0.006),
                ("v3 + OR/CPALL/BDMS (K13)", "v3", ("OR", "CPALL", "BDMS"), 10_000, 0.006), ("all cash", "cash", (), 0, 0.006),
                ("v3 + lock-in above +0.6%", "v3lock", (), 10_000, 0.006), ("v3 + lock-in above +1.0%", "v3lock", (), 10_000, 0.010),
                ("v3 + lock-in above +1.5%", "v3lock", (), 10_000, 0.015)]
    for name, rule, add, tpu, lb in variants:
        df = run(rule, add, tp_until=tpu, lock_buffer=lb)
        q = df.excess.quantile
        out.append(dict(variant=name, n=len(df), excess_mean=df.excess.mean(), excess_med=df.excess.median(), q10=q(.1), q90=q(.9),
                        p_excess_gt0=(df.excess > 0).mean(), p_gt1=(df.excess > 1).mean(), p_gt2=(df.excess > 2).mean(),
                        pass_mdd=(df.pmdd < 1.5 * df.bmdd).mean(), pass_expo=(df.expo >= 0.5).mean(), pass_ep=(df.cushion > 0).mean(),
                        pass_all=((df.pmdd < 1.5 * df.bmdd) & (df.expo >= 0.5) & (df.cushion > 0) & (df.excess >= 0) & (df.ret >= 0)).mean(),
                        guard_rate=(df.guard > 0).mean(), tp_mean=df.tp.mean(), ret_mean=df.ret.mean()))
        if rule == "v3" and not add and tpu:
            recent = df.iloc[-130:]
            out.append(dict(variant="v3 rules, paths since 2026-05", n=len(recent), excess_mean=recent.excess.mean(), excess_med=recent.excess.median(),
                            q10=recent.excess.quantile(.1), q90=recent.excess.quantile(.9), p_excess_gt0=(recent.excess > 0).mean(), p_gt1=(recent.excess > 1).mean(),
                            p_gt2=(recent.excess > 2).mean(), pass_mdd=(recent.pmdd < 1.5 * recent.bmdd).mean(), pass_expo=(recent.expo >= 0.5).mean(),
                            pass_ep=(recent.cushion > 0).mean(), pass_all=((recent.pmdd < 1.5 * recent.bmdd) & (recent.expo >= 0.5) & (recent.cushion > 0) & (recent.excess >= 0) & (recent.ret >= 0)).mean(),
                            guard_rate=(recent.guard > 0).mean(), tp_mean=recent.tp.mean(), ret_mean=recent.ret.mean()))
    pd.set_option("display.width", 250)
    d = pd.DataFrame(out)
    fmt = {c: "{:.2f}".format for c in ["excess_mean", "excess_med", "q10", "q90", "tp_mean", "ret_mean"]}
    fmt.update({c: "{:.0%}".format for c in ["p_excess_gt0", "p_gt1", "p_gt2", "pass_mdd", "pass_expo", "pass_ep", "pass_all", "guard_rate"]})
    print(d.to_string(index=False, formatters=fmt))
    print("\nexcess = final (NAV/10M-1) - (SET50 end / 1024.01 - 1), in pp; pass_all = all four Common Criteria + Best Alpha conditions")

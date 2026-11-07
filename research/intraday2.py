"""Intraday study #2: momentum/reversal within the day, overnight-gap continuation, lead-lag from the
heavy names, execution buckets vs day VWAP, tick-level volume profile, day-of-week.
Data: marketInfo/intraday_history/{5m,15m,30m,60m}/<SYM>.csv (bar timestamp = bar START; the first bar
of each session holds the opening auction, the last bar of the day holds the closing auction),
marketInfo/ticks/<date>.csv (Flag Buy/Sell = continuous, OPEN1_E/OPEN2_E/ATC = auction prints),
marketInfo/daily_history/<SYM>.csv. Output: research/data/intraday2.txt (also printed).
Session times seen in the ticks: morning auction ~09:55-10:00 random, continuous until 12:30, afternoon
auction ~13:58 (the afternoon session opens ~14:00 here, not 14:30), continuous until 16:29:59, ATC ~16:35-16:40.
Equal weight across stocks everywhere; 'market' = equal-weight mean of the 48 names (SET50 bars shown alongside).
"""
import os, glob
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
OUT = "research/data/intraday2.txt"
SYMS = sorted(os.path.basename(f)[:-4] for f in glob.glob("marketInfo/daily_history/*.csv") if "SET50" not in f)
LEADERS = ["DELTA", "PTT", "KBANK", "ADVANC", "SCB"]
FOLLOWERS = [s for s in SYMS if s not in LEADERS]
INTERVALS = ["5m", "15m", "30m", "60m"]
ANCH_TIMES = ["10:00", "10:05", "10:10", "10:15", "10:30", "10:35", "10:45", "11:00", "11:05", "11:15", "11:30", "12:00",
              "14:00", "14:30", "15:00", "16:00"]
BP = 1e4
MIN_CS = 30  # minimum stocks in a day's cross-section
TICKS_OLD = ((2, 0.01), (5, 0.02), (10, 0.05), (25, 0.10), (100, 0.25), (200, 0.50), (400, 1.00), (1e12, 2.00))

_buf = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); _buf.append(s)
def H(title):
    say(""); say("=" * 100); say(title); say("=" * 100)
def f1(x): return "   nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:6.1f}"
def f2(x): return "  nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:5.2f}"

# ------------------------------------------------------------------ statistics helpers
def t_of_mean(x):
    x = pd.Series(x, dtype=float).dropna().values; n = len(x)
    if n < 3: return np.nan, np.nan, n
    sd = x.std(ddof=1)
    return x.mean(), (x.mean() / (sd / np.sqrt(n)) if sd > 0 else np.nan), n

def cl_mean(x, g):
    """Mean of x with the standard error clustered by g (day). -> mean, t, n_obs, n_clusters"""
    df = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(g)}).dropna()
    n = len(df)
    if n < 3: return np.nan, np.nan, n, 0
    m = df.x.mean(); s = (df.x - m).groupby(df.g).sum()
    se = np.sqrt((s ** 2).sum()) / n
    return m, (m / se if se > 0 else np.nan), n, len(s)

def cl_slope(y, x, g):
    """Pooled OLS slope of y on x with intercept, SE clustered by g. -> slope, t, n_obs, n_clusters"""
    df = pd.DataFrame({"y": np.asarray(y, float), "x": np.asarray(x, float), "g": np.asarray(g)}).dropna()
    n = len(df)
    if n < 3: return np.nan, np.nan, n, 0
    xc = df.x - df.x.mean(); yc = df.y - df.y.mean(); sxx = (xc ** 2).sum()
    if sxx == 0: return np.nan, np.nan, n, 0
    b = (xc * yc).sum() / sxx; e = yc - b * xc
    s = (xc * e).groupby(df.g).sum(); se = np.sqrt((s ** 2).sum()) / sxx
    return b, (b / se if se > 0 else np.nan), n, df.g.nunique()

def ols(y, X):
    """Time-series OLS with intercept, classic SEs. X: DataFrame. -> coef(array), t(array), r2, n"""
    df = pd.concat([pd.Series(y, name="y"), X], axis=1).dropna()
    n = len(df); yv = df.y.values; Xv = np.column_stack([np.ones(n), df.drop(columns="y").values]); k = Xv.shape[1]
    if n <= k + 1: return np.full(k, np.nan), np.full(k, np.nan), np.nan, n
    beta, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
    e = yv - Xv @ beta; s2 = e @ e / (n - k)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(Xv.T @ Xv)))
    tss = ((yv - yv.mean()) ** 2).sum(); r2 = 1 - e @ e / tss if tss > 0 else np.nan
    return beta, beta / se, r2, n

def welch(a, b):
    a = pd.Series(a, dtype=float).dropna(); b = pd.Series(b, dtype=float).dropna()
    if len(a) < 2 or len(b) < 2: return np.nan
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return (a.mean() - b.mean()) / se if se > 0 else np.nan

def fm_slope(Y, X):
    """Fama-MacBeth: daily cross-sectional slope of Y on X -> mean slope, t, n_days"""
    sl = []
    for d in Y.index.intersection(X.index):
        y = Y.loc[d]; x = X.loc[d]; m = y.notna() & x.notna()
        if m.sum() < MIN_CS: continue
        xv = x[m].values; yv = y[m].values; xc = xv - xv.mean(); sxx = (xc ** 2).sum()
        if sxx == 0: continue
        sl.append((xc * (yv - yv.mean())).sum() / sxx)
    return t_of_mean(sl)

def sort_legs(Y, X, k=10):
    """Per day: mean Y of the k lowest-X and k highest-X stocks (bp)."""
    rows = []
    for d in Y.index.intersection(X.index):
        y = Y.loc[d]; x = X.loc[d]; m = y.notna() & x.notna()
        if m.sum() < MIN_CS: continue
        xs = x[m].sort_values()
        rows.append((d, y[xs.index[:k]].mean() * BP, y[xs.index[-k:]].mean() * BP))
    return pd.DataFrame(rows, columns=["date", "lo", "hi"]).set_index("date")

def sign_legs(Y, X):
    rows = []
    for d in Y.index.intersection(X.index):
        y = Y.loc[d]; x = X.loc[d]; m = y.notna() & x.notna()
        neg = y[m & (x < 0)]; pos = y[m & (x > 0)]
        if len(neg) < 3 or len(pos) < 3: continue
        rows.append((d, neg.mean() * BP, pos.mean() * BP))
    return pd.DataFrame(rows, columns=["date", "neg", "pos"]).set_index("date")

def pooled_corr(Y, X):
    a = Y.stack(); b = X.stack(); j = pd.concat([a, b], axis=1).dropna()
    return j.iloc[:, 0].corr(j.iloc[:, 1]), len(j)

# ------------------------------------------------------------------ bars -> anchor prices
def load_interval(iv):
    bars = {}
    for s in SYMS + ["SET50"]:
        p = f"marketInfo/intraday_history/{iv}/{s}.csv"
        if not os.path.exists(p): continue
        d = pd.read_csv(p, parse_dates=["Timestamp"]).sort_values("Timestamp")
        d = d[~d.Timestamp.duplicated(keep="last")].reset_index(drop=True)
        d["date"] = d.Timestamp.dt.normalize(); d["t"] = d.Timestamp.dt.strftime("%H:%M")
        bars[s] = d
    return bars

def anchors(d):
    g = d.groupby("date")
    A = pd.DataFrame({"ato": g.Open.first(), "close": g.Close.last()})
    am = d[d.Timestamp.dt.hour < 13]; pm = d[d.Timestamp.dt.hour >= 13]
    A["am_close"] = am.groupby("date").Close.last()      # last print before 12:30
    A["pm_open"] = pm.groupby("date").Open.first()       # afternoon auction price (~13:58)
    A["cont_close"] = d[d.t < "16:30"].groupby("date").Close.last()  # last continuous print (60m: incl. ATC)
    for t in ANCH_TIMES:
        x = d[d.t == t]
        if len(x): A["o" + t] = x.set_index("date").Open   # first print at/after t
    return A

def build_panels(bars):
    A = {s: anchors(d) for s, d in bars.items()}
    keys = sorted(set().union(*[set(a.columns) for a in A.values()]))
    return {k: pd.DataFrame({s: A[s][k] for s in A if k in A[s].columns}) for k in keys}

def ret(P, a, b, cols):
    cols = [c for c in cols if c in P[a].columns and c in P[b].columns]
    return P[b][cols] / P[a][cols] - 1

def ew(R):
    return R.mean(axis=1).where(R.count(axis=1) >= min(MIN_CS, R.shape[1]))

def madj(R):
    return R.sub(ew(R), axis=0)

BARS = {iv: load_interval(iv) for iv in INTERVALS}
PAN = {iv: build_panels(BARS[iv]) for iv in INTERVALS}
DAILY = {s: pd.read_csv(f"marketInfo/daily_history/{s}.csv", parse_dates=["Date"]).set_index("Date").sort_index() for s in SYMS}
D_OPEN = pd.DataFrame({s: DAILY[s].Open for s in SYMS}); D_CLOSE = pd.DataFrame({s: DAILY[s].Close for s in SYMS})
_val = (D_CLOSE * pd.DataFrame({s: DAILY[s].Volume for s in SYMS})).loc["2026-07-01":"2026-10-21"].mean()
HEAVY16 = list(_val.sort_values(ascending=False).index[:16])  # most traded names Jul-Oct (daily value), for a stale-price check

def header():
    H("DATA")
    for iv in INTERVALS:
        P = PAN[iv]; d = P["close"].index
        say(f"{iv:>4}: {len(d)} days {d.min().date()} -> {d.max().date()}, {len([c for c in P['close'].columns if c != 'SET50'])} stocks"
            f" (+SET50: {'yes' if 'SET50' in P['close'].columns else 'no'}), anchors: {', '.join(k for k in P if k.startswith('o'))}")
    # sanity: intraday first-bar open / last-bar close vs the daily file
    for iv in ["5m", "60m"]:
        P = PAN[iv]; o = P["ato"][SYMS]; c = P["close"][SYMS]
        do = D_OPEN.reindex(o.index); dc = D_CLOSE.reindex(c.index)
        say(f"{iv:>4}: first-bar Open == daily Open on {np.isclose(o, do).mean() * 100:.1f}% of stock-days; "
            f"last-bar Close == daily Close on {np.isclose(c, dc).mean() * 100:.1f}%")
    say("Definitions: P(T) = Open of the bar starting at T (first print at/after T); ATO = day's first bar Open;"
        " 12:30 = last morning bar Close; PM-open = first afternoon bar Open (auction ~13:58); close = last bar Close (ATC).")
    say("Stock-level tests use market-adjusted returns (minus the equal-weight cross-sectional mean of the same day).")
    say("t-stats: Fama-MacBeth / per-day series -> t over days; pooled stock-day means -> SE clustered by day.")

# ------------------------------------------------------------------ Q1
def q1():
    H("Q1. INTRADAY MOMENTUM / REVERSAL: does the first part of the day predict the rest?")
    tests = [("first30: 10:00->10:30 | 10:30->close", "o10:00", "o10:30", "o10:30", "close"),
             ("first30: ATO->10:30   | 10:30->close", "ato", "o10:30", "o10:30", "close"),
             ("first60: 10:00->11:00 | 11:00->close", "o10:00", "o11:00", "o11:00", "close"),
             ("first60: ATO->11:00   | 11:00->close", "ato", "o11:00", "o11:00", "close"),
             ("morning: 10:00->12:30 | PMopen->close", "o10:00", "am_close", "pm_open", "close"),
             ("morning: ATO->12:30   | PMopen->close", "ato", "am_close", "pm_open", "close")]
    # 'skip' variants: the target starts one bar after the signal ends, so signal and target do not share a price
    # (a stock whose 10:30 print sat at the ask shows a high signal AND a low target mechanically: bid-ask bounce)
    SKIP = {"5m": [("skip5m  10:00->10:30 | 10:35->close", "o10:00", "o10:30", "o10:35", "close"), ("skip5m  10:00->11:00 | 11:05->close", "o10:00", "o11:00", "o11:05", "close")],
            "15m": [("skip15m 10:00->10:30 | 10:45->close", "o10:00", "o10:30", "o10:45", "close"), ("skip15m 10:00->11:00 | 11:15->close", "o10:00", "o11:00", "o11:15", "close")],
            "30m": [("skip30m 10:00->10:30 | 11:00->close", "o10:00", "o10:30", "o11:00", "close"), ("skip30m 10:00->11:00 | 11:30->close", "o10:00", "o11:00", "o11:30", "close")],
            "60m": [("skip60m 10:00->11:00 | 12:00->close", "o10:00", "o11:00", "o12:00", "close")]}
    for iv in INTERVALS:
        P = PAN[iv]
        say(f"\n--- {iv} bars ({len(P['close'])} days) --- stock level, market-adjusted; L-S = top10 minus bottom10 by signal, "
            f"bp of rest-of-day return; pos-neg = mean target of stocks with signal>0 minus signal<0")
        say(f"{'signal | target':<40} {'Ndays':>5} {'FM slope':>9} {'t':>6} {'corr':>6} {'L-S bp':>7} {'t':>6} {'bot10':>6} {'top10':>6} {'pos-neg':>8} {'t':>6}")
        for lab, a, b, c, d in tests + SKIP.get(iv, []):
            if a not in P or b not in P or c not in P: continue
            X = madj(ret(P, a, b, SYMS)); Y = madj(ret(P, c, d, SYMS))
            sl, slt, nd = fm_slope(Y, X); corr, _ = pooled_corr(Y, X)
            L = sort_legs(Y, X); ls = L.hi - L.lo; lsm, lst, _ = t_of_mean(ls)
            S = sign_legs(Y, X); pn = S.pos - S.neg; pnm, pnt, _ = t_of_mean(pn)
            say(f"{lab:<40} {nd:>5} {f2(sl):>9} {f2(slt):>6} {f2(corr):>6} {f1(lsm):>7} {f2(lst):>6} {f1(L.lo.mean()):>6} {f1(L.hi.mean()):>6} {f1(pnm):>8} {f2(pnt):>6}")
        say(f"\n--- {iv} bars --- index level: EW mean of the 48, EW of the 16 most-traded names (EWhv16), SET50 index bars; y = target, x = signal")
        say(f"{'signal | target':<40} {'idx':<6} {'N':>3} {'corr':>6} {'slope':>6} {'t':>6} {'y|x>0 bp':>9} {'N+':>3} {'y|x<0 bp':>9} {'N-':>3} {'diff':>6} {'t':>6}")
        for lab, a, b, c, d in tests:
            if a not in P or b not in P or c not in P: continue
            for idx in ["EW", "EWhv16", "SET50"]:
                if idx == "EW":
                    x = ew(ret(P, a, b, SYMS)); y = ew(ret(P, c, d, SYMS))
                elif idx == "EWhv16":
                    x = ew(ret(P, a, b, HEAVY16)); y = ew(ret(P, c, d, HEAVY16))
                else:
                    if "SET50" not in P[a].columns or "SET50" not in P[b].columns or "SET50" not in P[c].columns: continue
                    x = ret(P, a, b, ["SET50"]).iloc[:, 0]; y = ret(P, c, d, ["SET50"]).iloc[:, 0]
                j = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
                beta, tt, r2, n = ols(j.y, j[["x"]])
                pos = j.y[j.x > 0] * BP; neg = j.y[j.x < 0] * BP
                say(f"{lab:<40} {idx:<6} {n:>3} {f2(j.x.corr(j.y)):>6} {f2(beta[1]):>6} {f2(tt[1]):>6} {f1(pos.mean()):>9} {len(pos):>3} "
                    f"{f1(neg.mean()):>9} {len(neg):>3} {f1(pos.mean() - neg.mean()):>6} {f2(welch(pos, neg)):>6}")

# ------------------------------------------------------------------ Q2
def q2():
    H("Q2. OVERNIGHT GAP (open vs prior close) -> open->close return: continuation or reversal?")
    gap = D_OPEN / D_CLOSE.shift(1) - 1; intra = D_CLOSE / D_OPEN - 1
    ok = gap.count(axis=1) >= MIN_CS
    gap = gap[ok]; intra = intra[ok]
    gap_m = gap.mean(axis=1); intra_m = intra.mean(axis=1)
    gap_a = gap.sub(gap_m, axis=0); intra_a = intra.sub(intra_m, axis=0)
    bins = [(-np.inf, -0.02), (-0.02, -0.01), (-0.01, -0.005), (-0.005, 0.005), (0.005, 0.01), (0.01, 0.02), (0.02, np.inf)]
    def table(G, lab, start):
        g = G[G.index >= start].stack().rename("g"); ia = intra_a[intra_a.index >= start].stack().rename("ia")
        ir = intra[intra.index >= start].stack().rename("ir")
        j = pd.concat([g, ia, ir], axis=1).dropna(); j["day"] = j.index.get_level_values(0)
        say(f"\n{lab}, daily bars since {start} ({j.day.nunique()} days, {len(j)} stock-days). Columns: mean open->close raw bp, "
            f"market-adjusted bp, t (clustered by day)")
        say(f"{'gap bin':<16} {'N':>6} {'raw bp':>8} {'adj bp':>8} {'t_adj':>6} {'t_raw':>6} {'P(adj>0)':>9}")
        for lo, hi in bins:
            m = (j.g >= lo) & (j.g < hi)
            if m.sum() < 20: continue
            ma, ta, n, _ = cl_mean(j.ia[m], j.day[m]); mr, tr, _, _ = cl_mean(j.ir[m], j.day[m])
            say(f"[{lo * 100:>5.1f},{hi * 100:>5.1f})% {n:>6} {f1(mr * BP):>8} {f1(ma * BP):>8} {f2(ta):>6} {f2(tr):>6} {(j.ia[m] > 0).mean():>9.2f}")
        b, t, n, nd = cl_slope(j.ia, j.g, j.day)
        say(f"pooled slope of market-adjusted open->close on gap: {b:.3f} (t={t:.2f}, N={n}, {nd} days); "
            f"i.e. a 1% gap -> {b * 100:+.1f} bp on the day (negative = reversal)")
    for start in ["2023-09-01", "2026-05-01"]:
        table(gap, "bins on RAW gap", start)
        table(gap_a, "bins on MARKET-ADJUSTED gap (gap minus EW gap of the day)", start)
    say("\nindex level (EW): EW gap -> EW open->close")
    for start in ["2023-09-01", "2026-05-01"]:
        j = pd.concat([gap_m.rename("g"), intra_m.rename("y")], axis=1).dropna(); j = j[j.index >= start]
        beta, tt, r2, n = ols(j.y, j[["g"]])
        say(f"since {start}: N={n} days, slope {beta[1]:.3f} (t={tt[1]:.2f}, R2={r2:.3f}); "
            + "; ".join(f"gap{lab}: y={f1(j.y[m].mean() * BP).strip()} bp (t={f2(t_of_mean(j.y[m])[1]).strip()}, N={m.sum()})"
                        for lab, m in [("<-1%", j.g < -0.01), (" -1..-0.5%", (j.g >= -0.01) & (j.g < -0.005)), (" +0.5..1%", (j.g >= 0.005) & (j.g < 0.01)), (">+1%", j.g >= 0.01)]))
    # when during the day does the gap revert?  intraday bars, market-adjusted legs by gap bin
    say("\nWhere in the day does the gap play out?  Market-adjusted mean return of each leg (bp) by RAW gap bin, t clustered by day")
    for iv, legs in [("60m", [("ATO->10:00", "ato", "o10:00"), ("10:00->11:00", "o10:00", "o11:00"), ("11:00->12:30", "o11:00", "am_close"),
                              ("12:30->PMopen", "am_close", "pm_open"), ("PMopen->close", "pm_open", "close"), ("10:00->close", "o10:00", "close")]),
                     ("5m", [("ATO->10:00", "ato", "o10:00"), ("10:00->10:10", "o10:00", "o10:10"), ("10:10->11:00", "o10:10", "o11:00"),
                             ("11:00->12:30", "o11:00", "am_close"), ("PMopen->close", "pm_open", "close"), ("10:10->close", "o10:10", "close")])]:
        P = PAN[iv]; prev = D_CLOSE.reindex(P["ato"].index).shift(1)
        # prior close from the daily file (aligned by calendar date; shift over the intraday calendar)
        prev = D_CLOSE.shift(1).reindex(P["ato"].index)
        g = (P["ato"][SYMS] / prev[SYMS] - 1); g = g[g.count(axis=1) >= MIN_CS]
        say(f"  {iv} bars, {len(g)} days:")
        say(f"  {'gap bin':<16} {'N':>5} " + " ".join(f"{l:>14}" for l, _, _ in legs))
        for lo, hi in [(-np.inf, -0.01), (-0.01, -0.005), (-0.005, 0.005), (0.005, 0.01), (0.01, np.inf)]:
            cells = []; n = 0
            for l, a, b in legs:
                R = madj(ret(P, a, b, SYMS)).reindex(g.index); gs = g.stack(); rs = R.stack()
                j = pd.concat([gs.rename("g"), rs.rename("r")], axis=1).dropna(); j["day"] = j.index.get_level_values(0)
                m = (j.g >= lo) & (j.g < hi); mu, t, n, _ = cl_mean(j.r[m], j.day[m])
                cells.append(f"{f1(mu * BP)} ({f2(t).strip()})")
            say(f"  [{lo * 100:>5.1f},{hi * 100:>5.1f})% {n:>5} " + " ".join(f"{c:>14}" for c in cells))

# ------------------------------------------------------------------ Q3
def q3():
    H("Q3. LEAD-LAG: leaders' (DELTA, PTT, KBANK, ADVANC, SCB) first-hour return -> other 43 names' afternoon return")
    say("Time-series regressions over days; afternoon = PM-open(~13:58 auction)->close; rest = 11:00->close; all EW within group, raw returns.")
    for iv in INTERVALS:
        P = PAN[iv]
        for sa, sb, slab in [("o10:00", "o11:00", "10:00->11:00"), ("ato", "o11:00", "ATO->11:00")]:
            xL = ew(ret(P, sa, sb, LEADERS)); xF = ew(ret(P, sa, sb, FOLLOWERS))
            yF = ew(ret(P, "pm_open", "close", FOLLOWERS)); yR = ew(ret(P, "o11:00", "close", FOLLOWERS)); yL = ew(ret(P, "pm_open", "close", LEADERS))
            J = pd.concat([xL.rename("xL"), xF.rename("xF"), yF.rename("yF"), yR.rename("yR"), yL.rename("yL")], axis=1).dropna()
            J["dLF"] = J.xL - J.xF
            say(f"\n--- {iv} bars, leaders' first hour = {slab}, N={len(J)} days ---")
            say(f"{'regression':<52} {'slope(xL)':>9} {'t':>6} {'slope(xF)':>9} {'t':>6} {'R2':>6}")
            for lab, y, xs in [("followers PM ~ leaders 1h", "yF", ["xL"]), ("followers PM ~ followers own 1h", "yF", ["xF"]),
                               ("followers PM ~ leaders 1h + followers 1h", "yF", ["xL", "xF"]), ("followers PM ~ (leaders - followers) 1h", "yF", ["dLF"]),
                               ("followers 11:00->close ~ leaders 1h", "yR", ["xL"]), ("followers 11:00->close ~ leaders + followers 1h", "yR", ["xL", "xF"]),
                               ("placebo: leaders PM ~ followers 1h", "yL", ["xF"]), ("leaders PM ~ leaders own 1h", "yL", ["xL"])]:
                beta, tt, r2, n = ols(J[y], J[xs])
                c2 = f"{f2(beta[2]):>9} {f2(tt[2]):>6}" if len(xs) == 2 else f"{'':>9} {'':>6}"
                say(f"{lab:<52} {f2(beta[1]):>9} {f2(tt[1]):>6} {c2} {f2(r2):>6}")
            pos = J.yF[J.xL > 0] * BP; neg = J.yF[J.xL < 0] * BP
            say(f"followers' afternoon when leaders' 1h > 0: {f1(pos.mean()).strip()} bp (N={len(pos)}); < 0: {f1(neg.mean()).strip()} bp (N={len(neg)}); "
                f"diff {f1(pos.mean() - neg.mean()).strip()} bp (Welch t={f2(welch(pos, neg)).strip()})")
            big = J.xL.abs() > 0.005
            if big.sum() >= 5:
                pos = J.yF[(J.xL > 0.005)] * BP; neg = J.yF[(J.xL < -0.005)] * BP
                say(f"  |leaders 1h| > 0.5%: afternoon after up {f1(pos.mean()).strip()} bp (N={len(pos)}), after down {f1(neg.mean()).strip()} bp (N={len(neg)}), "
                    f"diff t={f2(welch(pos, neg)).strip()}")
    # stock level: each follower's afternoon on the leaders' first hour, pooled with day clusters (60m & 5m)
    say("\nStock level (pooled follower stock-days, SE clustered by day): follower afternoon ~ leaders' 10:00->11:00")
    for iv in ["60m", "5m"]:
        P = PAN[iv]; xL = ew(ret(P, "o10:00", "o11:00", LEADERS)); Y = ret(P, "pm_open", "close", FOLLOWERS)
        ys = Y.stack(); xs = xL.reindex(ys.index.get_level_values(0)).values
        b, t, n, nd = cl_slope(ys.values, xs, ys.index.get_level_values(0))
        say(f"  {iv}: slope {b:.3f} (t={t:.2f}), N={n} stock-days, {nd} days")

# ------------------------------------------------------------------ Q4
def q4():
    H("Q4. EXECUTION: 5-minute buckets vs the day's VWAP (5m bars, Sep 21 - Oct 21), EW; plus the 10:00 / 11:00 rule on the 60m sample")
    rows = []
    for s in SYMS:
        d = BARS["5m"][s].copy()
        d["px"] = (d.Open + d.High + d.Low + d.Close) / 4
        d["pv"] = d.px * d.Volume
        g = d.groupby("date")
        vwap = g.pv.sum() / g.Volume.sum()
        d["rel"] = (d.px / d.date.map(vwap) - 1) * BP
        d["relc"] = (d.Close / d.date.map(vwap) - 1) * BP
        d["volshare"] = d.Volume / d.date.map(g.Volume.sum())
        d["sym"] = s
        rows.append(d[["sym", "date", "t", "rel", "relc", "volshare"]])
    R = pd.concat(rows)
    tab = []
    for t, grp in R.groupby("t"):
        m, tt, n, nd = cl_mean(grp.rel, grp.date); mc, tc, _, _ = cl_mean(grp.relc, grp.date)
        tab.append((t, m, tt, grp.rel.std(), mc, grp.volshare.mean() * 100, n, nd))
    T = pd.DataFrame(tab, columns=["bucket", "mean_bp", "t", "sd_bp", "close_bp", "vol%", "N", "days"]).set_index("bucket")
    say("bucket price = (O+H+L+C)/4 of the 5m bar (09:55 bar = opening auction + first prints, 16:35 bar = ATC); rel = price/dayVWAP-1 in bp;"
        " close_bp = bar Close vs VWAP; vol% = share of the day's volume in the bucket")
    say(f"{'bucket':<7} {'mean_bp':>8} {'t':>6} {'sd_bp':>6} {'close_bp':>9} {'vol%':>5} {'N':>5} {'days':>4}")
    for b, r in T.iterrows():
        say(f"{b:<7} {r.mean_bp:>8.1f} {r.t:>6.2f} {r.sd_bp:>6.0f} {r.close_bp:>9.1f} {r['vol%']:>5.1f} {int(r.N):>5} {int(r.days):>4}")
    say("\nCheapest buckets to BUY (lowest price vs VWAP):")
    for b, r in T.sort_values("mean_bp").head(8).iterrows(): say(f"  {b}  {r.mean_bp:+.1f} bp (t={r.t:.2f})")
    say("Best buckets to SELL (highest price vs VWAP):")
    for b, r in T.sort_values("mean_bp", ascending=False).head(8).iterrows(): say(f"  {b}  {r.mean_bp:+.1f} bp (t={r.t:.2f})")
    hour = T.groupby(T.index.str[:2]).mean_bp.mean()
    say("By hour (mean of buckets): " + ", ".join(f"{h}h {v:+.1f}" for h, v in hour.items()))
    # one-tick cost
    px = pd.Series({s: BARS["5m"][s].Close.mean() for s in SYMS})
    tick = px.apply(lambda p: next(t for lim, t in TICKS_OLD if p < lim))
    cost = tick / px * BP
    say(f"\n1 tick (current tick table) at Sep-Oct price levels: EW mean {cost.mean():.0f} bp, median {cost.median():.0f} bp, "
        f"min {cost.min():.0f} ({cost.idxmin()}), max {cost.max():.0f} ({cost.idxmax()}); {int((cost <= 30).sum())} of 48 names <= 30 bp per tick")
    # --- the 'sell at 10:00, buy at 11:00' rule on the 60m sample
    say("\n'Sell at 10:00, buy at 11:00' rule: P(11:00)/P(10:00)-1 (Open of the 11:00 bar vs Open of the 10:00 bar), EW per day")
    for iv in ["60m", "30m", "15m", "5m"]:
        P = PAN[iv]
        legs = [("ATO->10:00", "ato", "o10:00"), ("10:00->11:00", "o10:00", "o11:00"), ("ATO->11:00", "ato", "o11:00"), ("11:00->close", "o11:00", "close")]
        if iv == "5m": legs += [("10:00->10:10", "o10:00", "o10:10"), ("10:10->11:00", "o10:10", "o11:00"), ("ATO->10:10", "ato", "o10:10")]
        say(f"  --- {iv} bars ---")
        for lab, a, b in legs:
            R = ret(P, a, b, SYMS); e = ew(R).dropna() * BP
            m, t, n = t_of_mean(e)
            rs = R.stack(); pm, pt, pn, pnd = cl_mean(rs.values * BP, rs.index.get_level_values(0))
            extra = ""
            if "SET50" in P[a].columns and "SET50" in P[b].columns:
                i = (ret(P, a, b, ["SET50"]).iloc[:, 0].dropna() * BP); im, it, inn = t_of_mean(i)
                extra = f" | SET50 index: {im:+.1f} bp (t={it:.2f}, N={inn})"
            say(f"  {lab:<13} EW: {m:+6.1f} bp/day (t={t:5.2f}, N={n} days, median {e.median():+.1f}, {(e < 0).mean() * 100:.0f}% of days <0)"
                f" | pooled stock-days: {pm:+.1f} bp (t={pt:.2f}, N={pn}){extra}")
        if iv == "60m":
            for lab, a, b in [("ATO->10:00", "ato", "o10:00"), ("10:00->11:00", "o10:00", "o11:00")]:
                e = ew(ret(P, a, b, SYMS)).dropna() * BP; h = len(e) // 2
                say(f"  {lab} EW by month: " + "; ".join(f"{k}: {v.mean():+.1f} bp (t={t_of_mean(v)[1]:.2f}, N={len(v)})" for k, v in e.groupby(e.index.strftime('%Y-%m')))
                    + f" | first half (N={h}): {e.iloc[:h].mean():+.1f} bp (t={t_of_mean(e.iloc[:h])[1]:.2f}); second half (N={len(e) - h}): "
                      f"{e.iloc[h:].mean():+.1f} bp (t={t_of_mean(e.iloc[h:])[1]:.2f})")
            R = ret(P, "o10:00", "o11:00", SYMS)
            # by stock: how many names individually negative
            per = (R * BP).mean(); say(f"  per-stock mean 10:00->11:00: {int((per < 0).sum())}/{len(per)} names negative; "
                                      f"leaders {', '.join(f'{s} {per[s]:+.0f}' for s in LEADERS)}")
            # by market direction of the first hour: is it just drift in a falling sample?
            say(f"  sample context: EW ATO->close mean {ew(ret(P, 'ato', 'close', SYMS)).mean() * BP:+.1f} bp/day, EW prev-close->ATO (overnight) "
                f"{(ew(P['ato'][SYMS] / D_CLOSE.shift(1).reindex(P['ato'].index)[SYMS] - 1)).mean() * BP:+.1f} bp/day")

# ------------------------------------------------------------------ Q5
def q5():
    H("Q5. TICK FILES (16 days, Sep 9-30): cumulative share of continuous volume by time of day, auction shares, by liquidity bucket")
    recs = []
    for f in sorted(glob.glob("marketInfo/ticks/*.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig", usecols=["ShareCode", "TradeDateTime", "LastPrice", "Volume", "Value", "Flag"])
        d["ts"] = pd.to_datetime(d.TradeDateTime); day = d.ts.dt.normalize().iloc[0]
        cont = d.Flag.isin(["Buy", "Sell"])
        for s, g in d.groupby("ShareCode"):
            c = g[cont[g.index]].sort_values("ts", kind="stable"); tot = g.Volume.sum(); cv = c.Volume.sum()
            tt = c.ts.dt.strftime("%H:%M:%S")
            def px_at(t):  # first continuous print at/after clock t
                k = c.ts.searchsorted(pd.Timestamp(f"{day.date()} {t}"))
                return c.LastPrice.iloc[k] if k < len(c) else np.nan
            pre10 = c.LastPrice[tt < "10:00:00"]
            recs.append(dict(sym=s, date=day, value=g.Value.sum(), ticks=len(g), cont_vol=cv, tot_vol=tot,
                             ato_px=g.LastPrice[g.Flag == "OPEN1_E"].iloc[0] if (g.Flag == "OPEN1_E").any() else np.nan,
                             atc_px=g.LastPrice[g.Flag == "ATC"].iloc[0] if (g.Flag == "ATC").any() else np.nan,
                             p_first=c.LastPrice.iloc[0], p_pre10=pre10.iloc[-1] if len(pre10) else np.nan, p_10=px_at("10:00:00"),
                             p_1005=px_at("10:05:00"), p_1010=px_at("10:10:00"), p_1100=px_at("11:00:00"),
                             by1015=c.Volume[tt <= "10:15:00"].sum() / cv, by1100=c.Volume[tt <= "11:00:00"].sum() / cv,
                             by1230=c.Volume[tt <= "12:30:00"].sum() / cv, by1530=c.Volume[tt <= "15:30:00"].sum() / cv,
                             ato=g.Volume[g.Flag == "OPEN1_E"].sum() / tot, ato2=g.Volume[g.Flag == "OPEN2_E"].sum() / tot,
                             atc=g.Volume[g.Flag == "ATC"].sum() / tot, cont_share=cv / tot,
                             first5=c.Volume[tt <= "10:00:00"].sum() / cv, last15=c.Volume[tt > "16:15:00"].sum() / cv,
                             pm1430=c.Volume[(tt >= "13:00:00") & (tt < "14:30:00")].sum() / cv))
    R = pd.DataFrame(recs)
    val = R.groupby("sym").value.mean().sort_values(ascending=False)
    n = len(val); cut = [val.index[:n // 3], val.index[n // 3:2 * n // 3], val.index[2 * n // 3:]]
    bucket = {s: b for b, syms in zip(["heavy", "medium", "light"], cut) for s in syms}
    R["bucket"] = R.sym.map(bucket)
    say("Buckets = terciles of mean daily traded value (all prints) over the 16 days:")
    for b, syms in zip(["heavy", "medium", "light"], cut):
        say(f"  {b:<6} ({val[syms].mean() / 1e6:6.0f} M THB/day avg): {', '.join(syms)}")
    say(f"Leaders' rank by traded value: " + ", ".join(f"{s} #{list(val.index).index(s) + 1}" for s in LEADERS))
    cols = ["first5", "by1015", "by1100", "by1230", "pm1430", "by1530", "last15", "ato", "ato2", "atc", "cont_share"]
    say("\nShares (mean over stock-days). first5/by.../last15 = share of the day's CONTINUOUS volume (first5 = before 10:00:00, "
        "pm1430 = 13:55-14:30, last15 = after 16:15); ato/ato2/atc/cont = share of TOTAL day volume by print type")
    say(f"{'bucket':<8} {'N':>4} " + " ".join(f"{c:>7}" for c in cols) + f" {'ticks/day':>9}")
    for b in ["heavy", "medium", "light", "all"]:
        g = R if b == "all" else R[R.bucket == b]
        say(f"{b:<8} {len(g):>4} " + " ".join(f"{g[c].mean() * 100:>6.1f}%" for c in cols) + f" {g.ticks.mean():>9.0f}")
    say("Medians:")
    for b in ["heavy", "medium", "light", "all"]:
        g = R if b == "all" else R[R.bucket == b]
        say(f"{b:<8} {len(g):>4} " + " ".join(f"{g[c].median() * 100:>6.1f}%" for c in cols))
    say("\nPer-stock ATC share of total volume (top 8 / bottom 4):")
    a = R.groupby("sym").atc.mean().sort_values(ascending=False) * 100
    say("  " + ", ".join(f"{s} {v:.0f}%" for s, v in a.head(8).items()) + " | ... | " + ", ".join(f"{s} {v:.0f}%" for s, v in a.tail(4).items()))
    say("Per-stock share of continuous volume done by 11:00 (top 5 / bottom 5):")
    a = R.groupby("sym").by1100.mean().sort_values(ascending=False) * 100
    say("  " + ", ".join(f"{s} {v:.0f}%" for s, v in a.head(5).items()) + " | ... | " + ", ".join(f"{s} {v:.0f}%" for s, v in a.tail(5).items()))
    say("\nTick check of the opening pop (prices from the prints themselves, EW over stock-days, t clustered by day):")
    for lab, a, b in [("ATO auction -> first continuous print", "ato_px", "p_first"), ("ATO -> last print before 10:00:00", "ato_px", "p_pre10"),
                      ("ATO -> first print at/after 10:00:00", "ato_px", "p_10"), ("10:00 -> 10:05", "p_10", "p_1005"), ("10:00 -> 10:10", "p_10", "p_1010"),
                      ("10:10 -> 11:00", "p_1010", "p_1100"), ("11:00 -> ATC", "p_1100", "atc_px"), ("ATO -> ATC", "ato_px", "atc_px")]:
        r = (R[b] / R[a] - 1) * BP; m, t, n, nd = cl_mean(r, R.date)
        say(f"  {lab:<40} {m:+6.1f} bp (t={t:5.2f}, N={n} stock-days, {nd} days)")
    return bucket

# ------------------------------------------------------------------ Q6
def q6():
    H("Q6. DAY-OF-WEEK: open->close return (EW), 60m sample Jul 1 - Oct 21 (small sample) and the daily file for context")
    P = PAN["60m"]
    oc = ew(ret(P, "ato", "close", SYMS)).dropna() * BP
    on = ew(P["ato"][SYMS] / D_CLOSE.shift(1).reindex(P["ato"].index)[SYMS] - 1).dropna() * BP
    idx = ret(P, "ato", "close", ["SET50"]).iloc[:, 0].dropna() * BP
    say(f"{'weekday':<4} {'N':>3} {'EW open->close bp':>18} {'t':>6} {'SET50 open->close':>18} {'t':>6} {'EW overnight bp':>16} {'t':>6}")
    for wd, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"]):
        e = oc[oc.index.weekday == wd]; i = idx[idx.index.weekday == wd]; o = on[on.index.weekday == wd]
        say(f"{name:<4} {len(e):>3} {f1(e.mean()):>18} {f2(t_of_mean(e)[1]):>6} {f1(i.mean()):>18} {f2(t_of_mean(i)[1]):>6} {f1(o.mean()):>16} {f2(t_of_mean(o)[1]):>6}")
    say(f"all  {len(oc):>3} {f1(oc.mean()):>18} {f2(t_of_mean(oc)[1]):>6} {f1(idx.mean()):>18} {f2(t_of_mean(idx)[1]):>6} {f1(on.mean()):>16} {f2(t_of_mean(on)[1]):>6}")
    say("\nDaily file, EW open->close by weekday (bp): since 2023-09 | since 2025-11")
    intra = (D_CLOSE / D_OPEN - 1); intra = intra[intra.count(axis=1) >= MIN_CS].mean(axis=1) * BP
    for wd, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"]):
        a = intra[(intra.index.weekday == wd)]; b = a[a.index >= "2025-11-01"]
        say(f"  {name}: {a.mean():+6.1f} bp (t={t_of_mean(a)[1]:5.2f}, N={len(a)}) | {b.mean():+6.1f} bp (t={t_of_mean(b)[1]:5.2f}, N={len(b)})")

VERDICT = """
VERDICT (threshold: >= 20 bp per event with t >= 2, against a ~1% round-trip cost)
1. Nothing here is a trade on its own. The one effect that passes the bar at face value - first-hour losers beating first-hour
   winners by 25-35 bp over the rest of the day (t 2.4-3.8) - collapses to 2-14 bp (t < 1.5) once the target starts one bar
   after the signal ends: it is bid-ask bounce (1 tick = 26-90 bp, mean 56 bp), i.e. the spread itself, not a return.
2. Overnight gaps: mild reversal on the 3-year daily sample (-5 bp per 1% of gap, t -2.9; gaps below -2% revert +27 bp, t 2.8)
   but it is absent since May 2026 and most of the reversal happens in the auction->10:00 window, before a 10:00 trader can act.
   Treat only as support for the existing 'do not sell into a slump' deferral; do not trade it.
3. Lead-lag from DELTA/PTT/KBANK/ADVANC/SCB to the other 43 names: none (slopes 0.05-0.15, t <= 1.5, and the leaders' coefficient
   goes to zero once the followers' own first-hour return is in the regression). EW-index first-hour 'momentum' (t 2.6 on 60m)
   shrinks to t 1.5-1.7 in the 16 most-traded names / SET50, consistent with stale prices in thin names.
4. Execution timing: the only robust intraday price pattern is the opening pop - the first continuous prints sit 6-12 bp above
   the opening-auction price (t 2.4-4.8 in every sample, positive in Aug/Sep/Oct). Sell at 10:00 in the continuous market, never
   in the ATO; buy from 10:10 as the strategy already does. The 10:00->11:00 drift (-7 bp/day over Jul-Oct, t -1.4) is a
   September artefact (Jul +8, Aug -6, Sep -26 (t -2.7), Oct -4), so 'buy at 11:00' is not supported. Mid-day 5-minute buckets
   are all within +/-4 bp of the day VWAP (t < 1.2): irrelevant next to a 56 bp tick.
5. Volume: 16% of continuous volume prints by 10:15, 38% by 11:00, 60% by 12:30, 83% by 15:30; the ATC takes 12% of the day
   (14% in the light names), the opening auction 2%, and 10% of continuous volume trades 13:55-14:30 - the afternoon session
   opens at ~14:00 in this data (auction ~13:58), so a 14:32 afternoon start skips a tradeable half hour. Day-of-week: Fri +29 bp
   (t 2.2) / Wed -38 bp on 76 days, with the opposite signs on the 3-year daily file: noise.
"""

if __name__ == "__main__":
    header(); q1(); q2(); q3(); q4(); q5(); q6()
    H("VERDICT"); say(VERDICT.strip())
    with open(OUT, "w") as f:
        f.write("\n".join(_buf) + "\n")
    print(f"\nwritten to {OUT}")

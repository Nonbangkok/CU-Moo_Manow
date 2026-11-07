"""Post-earnings-announcement drift (PEAD) event study on the SET50 daily files.

Event = per stock per reporting window, the day with the largest |market-adjusted return|
(close-to-close return minus the SET50 return) inside the window, kept only if that day's
volume is >= VOL_MULT x the stock's mean volume over the 20 trading days before the window.
Windows (user spec): general 02-15..03-05, 05-01..05-17, 08-01..08-17, 11-01..11-17;
banks (KBANK SCB BBL KTB TTB KKP TISCO TCAP) 01-15..01-25, 04-15..04-25, 07-15..07-25,
10-15..10-25; years 2024-2026 (the in-progress 2026-11 window is listed, not used in stats).
Drift = market-adjusted return from the event close over the next 1/3/5/10/15 trading days,
plus the tradeable version from the next day's open (buy/sell "the next morning").
Placebo = the same selection applied to 12-trading-day blocks outside widened reporting
periods, compared bucket by bucket on |reaction|.

Run from the repo root with the venv active:  python research/earnings_drift.py
Output: research/data/earnings_drift.txt (also printed to stdout).
"""
import os, glob, math
from types import SimpleNamespace
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "marketInfo/daily_history")
OUT = os.path.join(ROOT, "research/data/earnings_drift.txt")

BANKS = ["KBANK", "SCB", "BBL", "KTB", "TTB", "KKP", "TISCO", "TCAP"]
EXCLUDE = {"SET50", "BANPU"}
YEARS = [2024, 2025, 2026]
H = [1, 3, 5, 10, 15]
VOL_MULT = 1.5
COST_RT = 0.01           # round-trip cost assumed by the question
COST_ONE_WAY = 0.005
SPEC = {  # (start mm-dd, end mm-dd, season label) -- the user's windows
    "general": [("02-15", "03-05", "Q4"), ("05-01", "05-17", "Q1"), ("08-01", "08-17", "Q2"), ("11-01", "11-17", "Q3")],
    "bank": [("01-15", "01-25", "Q4"), ("04-15", "04-25", "Q1"), ("07-15", "07-25", "Q2"), ("10-15", "10-25", "Q3")],
}
WIDE = {  # robustness: start ~8 days earlier, end ~5 days later (catches AOT/ADVANC/PTT on Feb 13-14, SCC/PTTEP/DELTA at month-end)
    "general": [("02-05", "03-10", "Q4"), ("04-24", "05-22", "Q1"), ("07-24", "08-22", "Q2"), ("10-24", "11-22", "Q3")],
    "bank": [("01-12", "01-28", "Q4"), ("04-12", "04-28", "Q1"), ("07-12", "07-28", "Q2"), ("10-12", "10-28", "Q3")],
}
PLACEBO_EXCL = [("01-10", "03-12"), ("04-10", "05-24"), ("07-10", "08-24"), ("10-10", "11-24")]
PLACEBO_LEN = 12
BUCKETS = [("<2%", 0.0, 0.02), ("2-4%", 0.02, 0.04), ("4-7%", 0.04, 0.07), (">7%", 0.07, 9.0)]
SEASONS = ["Q4", "Q1", "Q2", "Q3"]
SEASON_LABEL = {"Q4": "Q4 results (Jan-Mar)", "Q1": "Q1 results (Apr-May)",
                "Q2": "Q2 results (Jul-Aug)", "Q3": "Q3 results (Oct-Nov)"}


# ----------------------------------------------------------------------------- data
def load():
    d = {}
    for f in sorted(glob.glob(os.path.join(DATA, "*.csv"))):
        s = os.path.basename(f)[:-4]
        d[s] = pd.read_csv(f, parse_dates=["Date"]).set_index("Date").sort_index()
    idx = d.pop("SET50")
    syms = [s for s in d if s not in EXCLUDE]
    C = pd.DataFrame({s: d[s]["Close"] for s in syms}).sort_index()
    md = SimpleNamespace(syms=syms, dates=C.index, C=C)
    md.O = pd.DataFrame({s: d[s]["Open"] for s in syms}).reindex(C.index)
    md.V = pd.DataFrame({s: d[s]["Volume"] for s in syms}).reindex(C.index).astype(float)
    md.I = idx["Close"].reindex(C.index)
    md.IO = idx["Open"].reindex(C.index)
    md.R = C.pct_change(fill_method=None)
    md.M = md.I.pct_change(fill_method=None)
    md.AR = md.R.sub(md.M, axis=0)
    return md


def current_holdings():
    f = os.path.join(ROOT, "holdings.csv")
    if not os.path.exists(f):
        return set()
    h = pd.read_csv(f)
    last = h["Daily Ticks Time"].max()
    return set(h[h["Daily Ticks Time"] == last]["Symbol"])


# ----------------------------------------------------------------------------- events
def record(s, p, md):
    """Event-day returns, forward drifts (from close and from next open), pre-event trend."""
    c, o, i, io = md.C[s].values, md.O[s].values, md.I.values, md.IO.values
    n = len(c)
    rec = dict(symbol=s, date=md.dates[p], ar=md.AR[s].values[p], r=md.R[s].values[p])
    for h in H:
        q = p + h
        ok = q < n and not np.isnan(c[q])
        rec[f"d{h}"] = ((c[q] / c[p] - 1) - (i[q] / i[p] - 1)) if ok else np.nan
        rec[f"draw{h}"] = (c[q] / c[p] - 1) if ok else np.nan
        rec[f"m{h}"] = (i[q] / i[p] - 1) if ok else np.nan
    if p + 1 < n and not np.isnan(o[p + 1]) and o[p + 1] > 0:
        o1, io1 = o[p + 1], io[p + 1]
        rec["gap"] = (o1 / c[p] - 1) - (io1 / i[p] - 1)   # overnight gap to the next open, market-adjusted
        rec["gap_raw"] = o1 / c[p] - 1
        for h in H:
            q = p + h
            ok = q < n and not np.isnan(c[q])
            rec[f"o{h}"] = ((c[q] / o1 - 1) - (i[q] / io1 - 1)) if ok else np.nan
            rec[f"oraw{h}"] = (c[q] / o1 - 1) if ok else np.nan
    else:
        rec["gap"] = rec["gap_raw"] = np.nan
        for h in H:
            rec[f"o{h}"] = rec[f"oraw{h}"] = np.nan
    if p >= 21 and not np.isnan(c[p - 21]) and not np.isnan(c[p - 1]):
        rec["pre20"] = c[p - 1] / c[p - 21] - 1
        rec["pre20_adj"] = rec["pre20"] - (i[p - 1] / i[p - 21] - 1)
    else:
        rec["pre20"] = rec["pre20_adj"] = np.nan
    return rec


def pick(s, wpos, md):
    """Largest |AR| day of stock s among positions wpos -> (pos, volume ratio vs the 20 days before the window)."""
    a = md.AR[s].values[wpos]
    if np.all(np.isnan(a)):
        return None
    p = int(wpos[int(np.nanargmax(np.abs(a)))])
    pre = md.V[s].values[max(0, wpos[0] - 20):wpos[0]]
    pre = pre[~np.isnan(pre)]
    vavg = pre.mean() if len(pre) >= 10 else np.nan
    vr = md.V[s].values[p] / vavg if (vavg and vavg > 0) else np.nan
    return p, vr


def earnings_events(md, spec, last_date):
    rows = []
    for y in YEARS:
        for kind, wins in spec.items():
            syms = [s for s in md.syms if (s in BANKS) == (kind == "bank")]
            for a, b, q in wins:
                start, end = pd.Timestamp(f"{y}-{a}"), pd.Timestamp(f"{y}-{b}")
                if start > last_date:
                    continue
                wpos = np.where((md.dates >= start) & (md.dates <= end))[0]
                if len(wpos) == 0:
                    continue
                for s in syms:
                    r = pick(s, wpos, md)
                    if r is None:
                        continue
                    p, vr = r
                    rec = record(s, p, md)
                    rec.update(wid=f"{kind[0].upper()}{y}{q}", kind=kind, season=q, year=y, in_progress=bool(end > last_date),
                               vol_ratio=vr, passed=bool(vr >= VOL_MULT), wstart=start, wend=end, wdays=len(wpos))
                    rows.append(rec)
    return finish(pd.DataFrame(rows))


def placebo_events(md):
    dates = md.dates
    excl = np.zeros(len(dates), bool)
    for y in range(dates[0].year, dates[-1].year + 1):
        for a, b in PLACEBO_EXCL:
            excl |= (dates >= pd.Timestamp(f"{y}-{a}")) & (dates <= pd.Timestamp(f"{y}-{b}"))
    rows, i, n = [], 0, len(dates)
    while i < n:
        if excl[i]:
            i += 1
            continue
        j = i
        while j < n and not excl[j]:
            j += 1
        seg = np.arange(i, j)
        for k in range(0, len(seg), PLACEBO_LEN):
            ch = seg[k:k + PLACEBO_LEN]
            if len(ch) < 6 or ch[0] < 20:
                continue
            for s in md.syms:
                r = pick(s, ch, md)
                if r is None:
                    continue
                p, vr = r
                rec = record(s, p, md)
                rec.update(wid="P" + dates[ch[0]].strftime("%Y-%m-%d"), kind="placebo", season="-", year=dates[p].year,
                           in_progress=False, vol_ratio=vr, passed=bool(vr >= VOL_MULT), wstart=dates[ch[0]], wend=dates[ch[-1]], wdays=len(ch))
                rows.append(rec)
        i = j
    return finish(pd.DataFrame(rows))


def known_xd():
    f = os.path.join(ROOT, "research/data/set50_ff_beta_xd.csv")
    if not os.path.exists(f):
        return {}
    x = pd.read_csv(f).dropna(subset=["lastXD"])
    return {r.symbol: pd.Timestamp(r.lastXD) for r in x.itertuples()}


XD = known_xd()


def finish(df):
    df["abs_ar"] = df["ar"].abs()
    df["known_xd"] = [XD.get(s) == d for s, d in zip(df["symbol"], df["date"])]
    df["suspect_xd"] = df["known_xd"] | ((df["kind"] == "bank") & (df["season"] == "Q1") & (df["ar"] < 0))
    df["sign"] = np.where(df["ar"] >= 0, "POS", "NEG")
    df["bucket"] = pd.cut(df["abs_ar"], bins=[b[1] for b in BUCKETS] + [BUCKETS[-1][2]], labels=[b[0] for b in BUCKETS], right=False)
    df["trend"] = np.where(df["pre20"] > 0, "up", np.where(df["pre20"] <= 0, "down", "n/a"))
    df["trend_adj"] = np.where(df["pre20_adj"] > 0, "up", np.where(df["pre20_adj"] <= 0, "down", "n/a"))
    return df


# ----------------------------------------------------------------------------- stats & formatting
def stats(x, clusters):
    x = np.asarray(x, float)
    m = ~np.isnan(x)
    x, cl = x[m], np.asarray(clusters)[m]
    n = len(x)
    if n == 0:
        return dict(n=0, mean=np.nan, med=np.nan, t=np.nan, tcl=np.nan, hit=np.nan, sd=np.nan)
    mu, med, hit = x.mean(), float(np.median(x)), (x > 0).mean()
    sd = x.std(ddof=1) if n > 1 else np.nan
    t = mu / (sd / math.sqrt(n)) if n > 1 and sd > 0 else np.nan
    g = pd.Series(x - mu).groupby(cl).sum()
    G = len(g)
    ss = float((g ** 2).sum())
    tcl = mu / (math.sqrt(ss) / n * math.sqrt(G / (G - 1))) if G > 1 and ss > 0 else np.nan
    return dict(n=n, mean=mu, med=med, t=t, tcl=tcl, hit=hit, sd=sd)


def fmt(v, f):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)


STAT_ROWS = [("mean %", "mean", "{:+.2f}", 100), ("median %", "med", "{:+.2f}", 100), ("t-stat", "t", "{:+.2f}", 1),
             ("t (clustered)", "tcl", "{:+.2f}", 1), ("hit % (>0)", "hit", "{:.0f}", 100), ("n", "n", "{:d}", 1)]


def block(df, label, prefix="d", note=None):
    cols = [f"{prefix}{h}" for h in H]
    st = {c: stats(df[c].values, df["wid"].values) for c in cols}
    out = [f"  {label}" + (f"   [{note}]" if note else ""), "    " + " " * 14 + "".join(f"{'h=' + str(h):>9s}" for h in H)]
    for name, key, f, scale in STAT_ROWS:
        out.append(f"    {name:<14s}" + "".join(f"{fmt(st[c][key] * scale if key != 'n' else st[c][key], f):>9s}" for c in cols))
    return out


def qstats(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return None
    return dict(n=len(x), mean=x.mean(), med=float(np.median(x)), hit=(x > 0).mean(), p10=np.percentile(x, 10), p25=np.percentile(x, 25),
                p75=np.percentile(x, 75), p90=np.percentile(x, 90), t=(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 and x.std(ddof=1) > 0 else np.nan))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    d = a.mean() - b.mean()
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, (d / se if se > 0 else np.nan)


# ----------------------------------------------------------------------------- report
def main():
    md = load()
    last = md.dates[-1]
    holdings = current_holdings()
    EV_ALL = earnings_events(md, SPEC, last)
    EV = EV_ALL[EV_ALL.passed & ~EV_ALL.in_progress].copy()
    PL_ALL = placebo_events(md)
    PL = PL_ALL[PL_ALL.passed].copy()
    EW_ALL = earnings_events(md, WIDE, last)
    EW = EW_ALL[EW_ALL.passed & ~EW_ALL.in_progress].copy()
    E2, P2 = EV[EV.abs_ar >= 0.02], PL[PL.abs_ar >= 0.02]
    L = []
    say = L.extend

    say([
        "EARNINGS-REACTION DRIFT, SET50 NAMES (2024-01 .. %s)" % last.date(),
        "=" * 100,
        "Data: marketInfo/daily_history (daily OHLCV, unadjusted prices), SET50.csv as the market; BANPU excluded, KTB has no file.",
        f"Universe: {len(md.syms)} stocks ({len([s for s in md.syms if s in BANKS])} banks: {', '.join(s for s in md.syms if s in BANKS)}).",
        "Event day = largest |stock return - SET50 return| (close-to-close) inside each reporting window, kept only if its volume is",
        f"  >= {VOL_MULT}x the mean volume of the 20 trading days before the window. One event at most per stock per window.",
        "Windows: general 02-15..03-05 / 05-01..05-17 / 08-01..08-17 / 11-01..11-17; banks 01-15..01-25 / 04-15..04-25 / 07-15..07-25 / 10-15..10-25.",
        "Drift d{h} = market-adjusted return from the event close to the close h trading days later (stock minus SET50, simple difference).",
        "o{h} = the same measured from the NEXT day's open (what a portfolio can trade after seeing the reaction); 'raw' = not market-adjusted.",
        "Stats: mean, median, t-stat (naive), t clustered by calendar window (events in one window share market noise), hit% = share > 0, n.",
        "  For NEG groups a hit% above 50 means the stock bounced (reversal); for POS groups above 50 means continuation.",
        "Placebo = same selection on 12-trading-day blocks outside widened reporting periods (01-10..03-12, 04-10..05-24, 07-10..08-24, 10-10..11-24).",
        "Caveats: prices are not dividend-adjusted, so XD days (mostly late Feb-May, Aug-Sep; e.g. TISCO XD 2025-04-25 falls inside the April bank",
        "  window) can be picked as 'reactions' and bias negative-reaction drift toward zero. Some genuine reactions fall just outside the spec",
        "  windows (AOT -12.5% and ADVANC +6.8% on 2025-02-13/14, SCC/PTTEP/DELTA month-end reports); see the wide-window check in section 7.",
        "  Sample is small (~2.7 years, 3 years of Q4 and 2-3 of the others); t-stats above ~2 are suggestive, not proof.",
        "",
    ])

    # ---- 1. detection summary
    say(["1. EVENT DETECTION", "-" * 100])
    wins = EV_ALL.groupby(["wid", "kind", "wstart", "wend", "wdays", "in_progress"]).agg(cands=("symbol", "size"), passed=("passed", "sum")).reset_index().sort_values("wstart")
    say(["  window     kind     start       end        days  candidates  passed(vol>=%.1fx)" % VOL_MULT])
    for _, w in wins.iterrows():
        say([f"  {w.wid:<9s}  {w.kind:<8s} {w.wstart.date()}  {w.wend.date()}  {w.wdays:>4d}  {w.cands:>10d}  {int(w.passed):>6d}" + ("   (in progress, excluded)" if w.in_progress else "")])
    used = EV_ALL[~EV_ALL.in_progress]
    say([f"  Completed windows: {used.wid.nunique()}; candidate stock-windows {len(used)}; passed volume filter {int(used.passed.sum())} ({used.passed.mean():.0%}).",
         f"  Placebo: {PL_ALL.wid.nunique()} blocks of {PLACEBO_LEN} days, {len(PL_ALL)} candidates, {len(PL)} passed ({PL_ALL.passed.mean():.0%}).", ""])
    say(["  Reaction size of the kept events (|ar| = |market-adjusted event-day return|):",
         "              " + "".join(f"{b[0]:>8s}" for b in BUCKETS) + "     all   mean|ar|  share>=2%"])
    for name, d in (("earnings", EV), ("placebo", PL)):
        for sg in ("POS", "NEG"):
            x = d[d.sign == sg]
            say([f"  {name:<9s}{sg:<4s}" + "".join(f"{int((x.bucket == b[0]).sum()):>8d}" for b in BUCKETS) + f"{len(x):>8d}   {x.abs_ar.mean() * 100:6.2f}%   {(x.abs_ar >= 0.02).mean():5.0%}"])
    say([f"  Kept earnings events with |ar|>=2%: mean raw event-day return {E2[E2.sign == 'POS'].r.mean() * 100:+.2f}% (POS) / "
         f"{E2[E2.sign == 'NEG'].r.mean() * 100:+.2f}% (NEG); mean volume ratio {E2.vol_ratio.mean():.1f}x (median {E2.vol_ratio.median():.1f}x).", ""])

    # ---- 2. sign split
    say(["2. DRIFT BY REACTION SIGN (earnings events with |ar| >= 2%)", "-" * 100,
         "  Market-adjusted drift from the event CLOSE (d{h}):"])
    for sg, lab in (("POS", "POSITIVE reaction"), ("NEG", "NEGATIVE reaction")):
        say(block(E2[E2.sign == sg], f"{lab} (ar {'>= +2%' if sg == 'POS' else '<= -2%'})"))
        say([""])
    cont = E2.copy()
    for h in H:
        cont[f"c{h}"] = cont[f"d{h}"] * np.sign(cont["ar"])
    say(block(cont, "SIGNED drift (drift x sign of reaction; >0 = continuation, <0 = reversal), POS and NEG pooled", prefix="c"))
    say(["", "  Overnight gap to the next open (market-adjusted; what you miss by waiting for the next morning):"])
    for sg in ("POS", "NEG"):
        g = qstats(E2[E2.sign == sg].gap)
        say([f"    {sg}: mean {g['mean'] * 100:+.2f}%  median {g['med'] * 100:+.2f}%  share>0 {g['hit']:.0%}  n={g['n']}"])
    say(["", "  Market-adjusted drift from the NEXT OPEN (o{h}); h=1 is next-day open-to-close:"])
    for sg, lab in (("POS", "POSITIVE reaction"), ("NEG", "NEGATIVE reaction")):
        say(block(E2[E2.sign == sg], lab, prefix="o"))
        say([""])

    # ---- 3. size buckets
    say(["3. DRIFT BY REACTION SIZE BUCKET x SIGN (market-adjusted, from the event close)", "-" * 100])
    for b in BUCKETS:
        for sg in ("POS", "NEG"):
            d = EV[(EV.bucket == b[0]) & (EV.sign == sg)]
            if len(d) == 0:
                continue
            say(block(d, f"{sg} |ar| {b[0]}"))
            say([""])
    say(["  Same, from the next open (o{h}), buckets >= 2% only:"])
    for b in BUCKETS[1:]:
        for sg in ("POS", "NEG"):
            d = EV[(EV.bucket == b[0]) & (EV.sign == sg)]
            if len(d) == 0:
                continue
            say(block(d, f"{sg} |ar| {b[0]}", prefix="o"))
            say([""])

    # ---- 4. seasons / years
    say(["4. DRIFT BY REPORTING SEASON x SIGN (|ar| >= 2%, market-adjusted, from the event close)", "-" * 100])
    for q in SEASONS:
        for sg in ("POS", "NEG"):
            d = E2[(E2.season == q) & (E2.sign == sg)]
            if len(d) == 0:
                continue
            say(block(d, f"{SEASON_LABEL[q]}  {sg}", note=f"windows: {', '.join(sorted(d.wid.unique()))}"))
            say([""])
    say(["  By calendar year (|ar| >= 2%):"])
    for y in YEARS:
        for sg in ("POS", "NEG"):
            d = E2[(E2.year == y) & (E2.sign == sg)]
            if len(d) == 0:
                continue
            say(block(d, f"{y}  {sg}"))
            say([""])
    say(["  Banks vs non-banks (|ar| >= 2%):"])
    for kind in ("general", "bank"):
        for sg in ("POS", "NEG"):
            d = E2[(E2.kind == kind) & (E2.sign == sg)]
            if len(d) == 0:
                continue
            say(block(d, f"{kind}  {sg}"))
            say([""])

    # ---- 5. placebo
    say(["5. PLACEBO: LARGEST MOVES OUTSIDE THE REPORTING PERIODS (same volume filter), market-adjusted from the close", "-" * 100])
    for sg, lab in (("POS", "POSITIVE jump"), ("NEG", "NEGATIVE jump")):
        say(block(P2[P2.sign == sg], f"placebo {lab} (|ar| >= 2%)"))
        say([""])
    for b in BUCKETS[1:]:
        for sg in ("POS", "NEG"):
            d = PL[(PL.bucket == b[0]) & (PL.sign == sg)]
            if len(d) == 0:
                continue
            say(block(d, f"placebo {sg} |ar| {b[0]}"))
            say([""])
    say(["  Earnings minus placebo, mean market-adjusted drift from the close (Welch t on the difference):",
         "  group              h   earn mean%  n_e   plac mean%  n_p   diff%   t(diff)"])
    for b in BUCKETS[1:]:
        for sg in ("POS", "NEG"):
            e = EV[(EV.bucket == b[0]) & (EV.sign == sg)]
            p = PL[(PL.bucket == b[0]) & (PL.sign == sg)]
            for h in (1, 5, 10, 15):
                dd, t = welch(e[f"d{h}"], p[f"d{h}"])
                say([f"  {sg + ' ' + b[0]:<17s}{h:>3d}   {fmt(np.nanmean(e[f'd{h}']) * 100 if e[f'd{h}'].notna().any() else np.nan, '{:+7.2f}'):>9s}  {int(e[f'd{h}'].notna().sum()):>4d}   "
                      f"{fmt(np.nanmean(p[f'd{h}']) * 100 if p[f'd{h}'].notna().any() else np.nan, '{:+7.2f}'):>9s}  {int(p[f'd{h}'].notna().sum()):>4d}   {fmt(dd * 100 if not np.isnan(dd) else np.nan, '{:+6.2f}'):>6s}   {fmt(t, '{:+5.2f}'):>6s}"])
    say(["", "  Size-matched aggregate (placebo bucket means re-weighted to the earnings bucket mix), |ar| >= 2%:",
         "  sign   h   earn mean%   matched placebo mean%   diff%   t(diff)"])
    for sg in ("POS", "NEG"):
        for h in (1, 5, 10, 15):
            e = EV[(EV.sign == sg) & (EV.abs_ar >= 0.02)]
            ev = e[f"d{h}"].dropna()
            ws, pm, pv = [], [], []
            for b in BUCKETS[1:]:
                eb = e[(e.bucket == b[0])][f"d{h}"].dropna()
                pb = PL[(PL.bucket == b[0]) & (PL.sign == sg)][f"d{h}"].dropna()
                if len(eb) and len(pb) > 1:
                    ws.append(len(eb)); pm.append(pb.mean()); pv.append(pb.var(ddof=1) / len(pb))
            if not ws or len(ev) < 2:
                continue
            w = np.array(ws) / sum(ws)
            m_pl = float(np.dot(w, pm)); v_pl = float(np.dot(w ** 2, pv))
            diff = ev.mean() - m_pl
            t = diff / math.sqrt(ev.var(ddof=1) / len(ev) + v_pl)
            say([f"  {sg:<5s}{h:>3d}   {ev.mean() * 100:+8.2f}     {m_pl * 100:+8.2f}             {diff * 100:+6.2f}   {t:+5.2f}"])
    say([""])

    # ---- 6. portfolio questions
    say(["6. PORTFOLIO QUESTIONS (long-only, ~1% round-trip cost, 15 trading days left)", "-" * 100])
    neg4 = EV[(EV.ar <= -0.04)]
    pos4 = EV[(EV.ar >= 0.04)]
    pneg4 = PL[(PL.ar <= -0.04)]
    ppos4 = PL[(PL.ar >= 0.04)]

    def qline(d, col, label):
        q = qstats(d[col])
        if q is None:
            return f"    {label:<34s} n=0"
        return (f"    {label:<34s} n={q['n']:<4d} mean {q['mean'] * 100:+6.2f}%  median {q['med'] * 100:+6.2f}%  t {fmt(q['t'], '{:+.2f}'):>5s}  "
                f"share>0 {q['hit']:4.0%}  p10 {q['p10'] * 100:+6.2f}%  p25 {q['p25'] * 100:+6.2f}%  p75 {q['p75'] * 100:+6.2f}%  p90 {q['p90'] * 100:+6.2f}%")

    say(["", "  (1) After a NEGATIVE reaction worse than -4% (market-adjusted): sell next morning, or hold 10-15 days?",
         f"      Events: n={len(neg4)} (earnings), placebo n={len(pneg4)}. Mean event-day ar {neg4.ar.mean() * 100:+.2f}%, mean raw {neg4.r.mean() * 100:+.2f}%.",
         "      Holding = keep the stock from the next open; selling = exit at the next open and either sit in cash (one-way cost ~0.5%,",
         "      compare with the RAW drift) or redeploy into a market-like position (~1% round trip, compare with the MARKET-ADJUSTED drift)."])
    say([qline(neg4, "gap", "overnight gap (adj) close->next open")])
    for h in (5, 10, 15):
        say([qline(neg4, f"o{h}", f"adj drift next open -> close t+{h}"), qline(neg4, f"oraw{h}", f"raw drift next open -> close t+{h}")])
    say(["      Placebo (non-earnings jumps <= -4%), from the next open:"])
    for h in (10, 15):
        say([qline(pneg4, f"o{h}", f"adj drift next open -> close t+{h}"), qline(pneg4, f"oraw{h}", f"raw drift next open -> close t+{h}")])
    say(["      Decision arithmetic (earnings events):"])
    for h in (10, 15):
        a, rr = neg4[f"o{h}"].dropna(), neg4[f"oraw{h}"].dropna()
        say([f"        h={h:<3d} E[adj drift] {a.mean() * 100:+.2f}% vs redeploy cost -{COST_RT * 100:.1f}%  -> expected edge of selling+redeploying = {(-a.mean() - COST_RT) * 100:+.2f}% "
             f"(selling wins ex post in {(a < -COST_RT).mean():.0%} of cases)",
             f"              E[raw drift] {rr.mean() * 100:+.2f}% vs cash cost -{COST_ONE_WAY * 100:.1f}%     -> expected edge of selling to cash       = {(-rr.mean() - COST_ONE_WAY) * 100:+.2f}% "
             f"(selling wins ex post in {(rr < -COST_ONE_WAY).mean():.0%} of cases)"])
    say(["      By size:"])
    for lo, hi, lab in ((-0.07, -0.04, "-4% to -7%"), (-9, -0.07, "worse than -7%")):
        d = EV[(EV.ar > lo) & (EV.ar <= hi)]
        say([qline(d, "o10", f"{lab}: adj drift open->t+10"), qline(d, "o15", f"{lab}: adj drift open->t+15")])
    say(["      By pre-event 20-day trend:"])
    for tr in ("up", "down"):
        d = neg4[neg4.trend == tr]
        say([qline(d, "o10", f"20d {tr}trend before: adj open->t+10"), qline(d, "o15", f"20d {tr}trend before: adj open->t+15")])

    say(["", "  (2) After a POSITIVE reaction better than +4%: buy next morning, hold 10-15 days, net of 1% round trip?",
         f"      Events: n={len(pos4)} (earnings), placebo n={len(ppos4)}. Mean event-day ar {pos4.ar.mean() * 100:+.2f}%, mean raw {pos4.r.mean() * 100:+.2f}%."])
    say([qline(pos4, "gap", "overnight gap (adj) close->next open")])
    for h in (5, 10, 15):
        say([qline(pos4, f"o{h}", f"adj drift next open -> close t+{h}"), qline(pos4, f"oraw{h}", f"raw drift next open -> close t+{h}")])
    say(["      Placebo (non-earnings jumps >= +4%), from the next open:"])
    for h in (10, 15):
        say([qline(ppos4, f"o{h}", f"adj drift next open -> close t+{h}"), qline(ppos4, f"oraw{h}", f"raw drift next open -> close t+{h}")])
    say(["      Decision arithmetic (earnings events, buy at next open, sell at close t+h, 1% round trip):"])
    for h in (10, 15):
        rr, a = pos4[f"oraw{h}"].dropna(), pos4[f"o{h}"].dropna()
        say([f"        h={h:<3d} E[raw] {rr.mean() * 100:+.2f}% - 1.0% cost = {(rr.mean() - COST_RT) * 100:+.2f}% net; median net {(rr.median() - COST_RT) * 100:+.2f}%; "
             f"P(raw > +1%) = {(rr > COST_RT).mean():.0%}; E[adj] {a.mean() * 100:+.2f}% -> {(a.mean() - COST_RT) * 100:+.2f}% net vs holding the market"])
    say(["      By size:"])
    for lo, hi, lab in ((0.04, 0.07, "+4% to +7%"), (0.07, 9, "better than +7%")):
        d = EV[(EV.ar >= lo) & (EV.ar < hi)]
        say([qline(d, "oraw10", f"{lab}: raw open->t+10"), qline(d, "oraw15", f"{lab}: raw open->t+15")])
    say(["      By pre-event 20-day trend:"])
    for tr in ("up", "down"):
        d = pos4[pos4.trend == tr]
        say([qline(d, "oraw10", f"20d {tr}trend before: raw open->t+10"), qline(d, "oraw15", f"20d {tr}trend before: raw open->t+15")])

    say(["      Delayed entry (positive reactions pull back for ~3 days first): buy at the CLOSE of t+3 instead of the next open:"])
    for h in (10, 15):
        d = pos4.dropna(subset=[f"draw{h}", "draw3"]).copy()
        d["raw_late"] = (1 + d[f"draw{h}"]) / (1 + d["draw3"]) - 1
        d["adj_late"] = d["raw_late"] - ((1 + d[f"m{h}"]) / (1 + d["m3"]) - 1)
        say([qline(d, "raw_late", f"raw close t+3 -> close t+{h}"), qline(d, "adj_late", f"adj close t+3 -> close t+{h}")])
        say([f"        h={h:<3d} net of 1% cost: raw {(d.raw_late.mean() - COST_RT) * 100:+.2f}% (median {(d.raw_late.median() - COST_RT) * 100:+.2f}%), P(raw > +1%) = {(d.raw_late > COST_RT).mean():.0%}"])

    say(["", "  (3) Does a 20-day uptrend before the event change the drift?  (uptrend = close(t-1) > close(t-21), raw price)",
         "      Market-adjusted drift from the event close, |ar| >= 2%:"])
    for sg in ("POS", "NEG"):
        for tr in ("up", "down"):
            d = E2[(E2.sign == sg) & (E2.trend == tr)]
            say(block(d, f"{sg} reaction, prior 20d {tr}trend (mean pre20 {d.pre20.mean() * 100:+.1f}%)"))
            say([""])
    say(["      Same with |ar| >= 4%, from the next open (o{h}):"])
    for sg in ("POS", "NEG"):
        for tr in ("up", "down"):
            d = EV[(EV.sign == sg) & (EV.abs_ar >= 0.04) & (EV.trend == tr)]
            say(block(d, f"{sg} >=4%, prior 20d {tr}trend", prefix="o"))
            say([""])
    say(["      Alternative trend definition = 20-day return relative to SET50 (pre20_adj), |ar| >= 2%, mean drift from the close:",
         "      sign  trend   n    d1      d3      d5      d10     d15"])
    for sg in ("POS", "NEG"):
        for tr in ("up", "down"):
            d = E2[(E2.sign == sg) & (E2.trend_adj == tr)]
            say([f"      {sg:<5s} {tr:<6s} {len(d):>3d} " + " ".join(f"{d[f'd{h}'].mean() * 100:+7.2f}" for h in H)])
    say(["      Tercile of prior 20-day raw return (|ar| >= 2%), mean drift from the close:",
         "      sign  tercile        n    pre20   d5      d10     d15     hit10"])
    for sg in ("POS", "NEG"):
        d = E2[(E2.sign == sg) & E2.pre20.notna()].copy()
        if len(d) < 9:
            continue
        d["terc"] = pd.qcut(d.pre20.rank(method="first"), 3, labels=["weakest", "middle", "strongest"])
        for tname, g in d.groupby("terc", observed=True):
            say([f"      {sg:<5s} {str(tname):<12s} {len(g):>4d}  {g.pre20.mean() * 100:+6.1f}  " + " ".join(f"{g[f'd{h}'].mean() * 100:+7.2f}" for h in (5, 10, 15)) + f"   {(g.d10 > 0).mean():4.0%}"])
    say([""])

    # ---- 7. sensitivity
    say(["7. SENSITIVITY", "-" * 100, "  (a) Volume filter multiplier (events |ar| >= 2%, market-adjusted from the close):",
         "      mult  sign   n    d1      d5      d10     d15    t10   tcl10  hit10"])
    for mult in (1.0, 1.5, 2.0):
        d = EV_ALL[(EV_ALL.vol_ratio >= mult) & ~EV_ALL.in_progress & (EV_ALL.abs_ar >= 0.02)]
        for sg in ("POS", "NEG"):
            x = d[d.sign == sg]
            s10 = stats(x.d10.values, x.wid.values)
            say([f"      {mult:<5.1f} {sg:<5s} {len(x):>3d} " + " ".join(f"{x[f'd{h}'].mean() * 100:+7.2f}" for h in (1, 5, 10, 15)) + f"  {fmt(s10['t'], '{:+5.2f}')}  {fmt(s10['tcl'], '{:+5.2f}')}  {s10['hit']:4.0%}"])
    say(["", "  (b) Wide windows (general 02-05..03-10 / 04-24..05-22 / 07-24..08-22 / 10-24..11-22; banks 01-12..01-28 etc.), same filter:",
         f"      kept events {len(EW)} (vs {len(EV)} with the spec windows); |ar|>=2%: {int((EW.abs_ar >= 0.02).sum())} (vs {int((EV.abs_ar >= 0.02).sum())})."])
    EW2 = EW[EW.abs_ar >= 0.02]
    for sg in ("POS", "NEG"):
        say(block(EW2[EW2.sign == sg], f"wide windows, {sg} (|ar| >= 2%), from the close"))
        say([""])
    say(["      Wide windows, |ar| >= 4%, from the next open:"])
    for sg, d in (("NEG <= -4%", EW[EW.ar <= -0.04]), ("POS >= +4%", EW[EW.ar >= 0.04])):
        for h in (10, 15):
            say([qline(d, f"o{h}", f"{sg}: adj open->t+{h}"), qline(d, f"oraw{h}", f"{sg}: raw open->t+{h}")])
    say(["", "  (d) Dividend contamination: events on a known XD date (research/data/set50_ff_beta_xd.csv, last XD per stock) plus all NEGATIVE",
         "      events in the April bank window (SCB/TISCO/TTB/BBL/TCAP go XD in mid/late April) are treated as suspected XD days:"])
    sus = EV[EV.suspect_xd].sort_values("date")
    say(["      " + ", ".join(f"{e.symbol} {e.date.date()} ({e.ar * 100:+.1f}%{', known XD' if e.known_xd else ''})" for _, e in sus.iterrows())])
    EX = EV[~EV.suspect_xd]
    EX2 = EX[EX.abs_ar >= 0.02]
    say([f"      Excluding them ({len(sus)} events) -> NEG |ar|>=2% n={int((EX2.sign == 'NEG').sum())}:"])
    say(block(EX2[EX2.sign == "NEG"], "NEG (|ar| >= 2%) excluding suspected XD days, from the close"))
    say(["      NEG <= -4% excluding suspected XD days, from the next open:"])
    for lo, hi, lab in ((-9, -0.04, "all <= -4%"), (-0.07, -0.04, "-4% to -7%"), (-9, -0.07, "worse than -7%")):
        d = EX[(EX.ar > lo) & (EX.ar <= hi)]
        say([qline(d, "o10", f"{lab}: adj open->t+10"), qline(d, "o15", f"{lab}: adj open->t+15")])

    say(["", "  (e) Continuation rate: share of |ar|>=2% events whose 10-day drift has the SAME sign as the reaction:",
         "      earnings %.0f%% (n=%d) | placebo %.0f%% (n=%d) | wide-window earnings %.0f%% (n=%d)" % (
             (np.sign(E2.d10) == np.sign(E2.ar))[E2.d10.notna()].mean() * 100, int(E2.d10.notna().sum()),
             (np.sign(P2.d10) == np.sign(P2.ar))[P2.d10.notna()].mean() * 100, int(P2.d10.notna().sum()),
             (np.sign(EW2.d10) == np.sign(EW2.ar))[EW2.d10.notna()].mean() * 100, int(EW2.d10.notna().sum())), ""])

    # ---- 8. appendix
    say(["8. APPENDIX", "-" * 100, "  (a) Current season: Oct-2026 bank window (complete) and Nov-2026 general window (in progress, 11-02..11-06 only).",
         "      '*' = in holdings.csv on its last date. Drift columns = market-adjusted from the event close where data exist.",
         "      sym       date        ar%     raw%   vol x  kept   d1      d3      d5"])
    cur = EV_ALL[(EV_ALL.wstart >= pd.Timestamp("2026-10-01"))].sort_values(["wstart", "abs_ar"], ascending=[True, False])
    for _, e in cur.iterrows():
        say([f"      {('*' if e.symbol in holdings else ' ') + e.symbol:<9s} {e.date.date()}  {e.ar * 100:+6.2f}  {e.r * 100:+6.2f}  {fmt(e.vol_ratio, '{:5.1f}'):>5s}  {'yes' if e.passed else 'no ':<4s} "
              + " ".join(f"{fmt(e[f'd{h}'] * 100 if not np.isnan(e[f'd{h}']) else np.nan, '{:+6.2f}'):>7s}" for h in (1, 3, 5)) + ("   (provisional)" if e.in_progress else "")])
    say(["      Note: PTTGC/TOP/IVL/PTTEP/PTT all fell 2-8% on 2026-11-05 with GPSC +7% - a same-day energy/petchem cluster looks like a sector",
         "      shock on top of (or instead of) results; the per-stock drift statistics above assume stock-specific news.", ""])
    say(["  (b) Detected event per stock and window (spec windows): mm-dd(ar%, volume x); 'x' = failed the volume filter; '*' = current holding."])
    for s in md.syms:
        d = EV_ALL[EV_ALL.symbol == s].sort_values("wstart")
        parts = [f"{e.wid[1:]}:{e.date.strftime('%m-%d')}({e.ar * 100:+.1f},{fmt(e.vol_ratio, '{:.1f}') + 'x' if not np.isnan(e.vol_ratio) else 'n/a'}){'' if e.passed else 'x'}" for _, e in d.iterrows()]
        say([f"  {('*' if s in holdings else ' ') + s:<8s} " + " ".join(parts)])
    say([""])

    text = "\n".join(L)
    with open(OUT, "w") as f:
        f.write(text)
    print(text)
    print(f"\n[written {OUT}]")


if __name__ == "__main__":
    main()

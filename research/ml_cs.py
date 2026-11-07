"""Walk-forward cross-sectional ML feasibility test: LightGBM + ridge vs the tlb2 rule.

Target: each stock's next-10-trading-day close-to-close return minus the SET50 return.
Feature row t uses data up to and including the close of day t; the prediction stored at row t is
consumed by rule(i = t + 1), i.e. only rows <= i - 1, matching bt's convention (topk_factory reads
S.iloc[i - 1]). Models are refit every 20 trading days from 2025-01-02 on an expanding window whose
last training target is fully realised before the fit date (feature date t <= f - H - 1).
Output: research/data/ml_cs.txt
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import bt, rules as R
from scipy.stats import spearmanr
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ml_cs.txt")
H, REFIT, START = 10, 20, "2025-01-01"
GAP = H                      # training rows satisfy t + H <= f - 1  (target realised before the fit date)
K, EXPO = 10, 0.9
T0 = time.time()
lines = []


def emit(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); lines.append(s)


def nw_t(x, lags):
    """t-stat of the mean with Newey-West (Bartlett) variance, for overlapping-horizon series."""
    x = np.asarray(x, float); n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean(); s = e @ e / n
    for l in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[:-l] @ e[l:]) / n
    return x.mean() / np.sqrt(s / n) if s > 0 else np.nan


# ---------------------------------------------------------------- data + features
C, O, Hi, L, V, IDX = bt.load(exclude=("SET50", "BANPU"))
dates, syms = C.index, list(C.columns)
r = C.pct_change(fill_method=None)
val = C * V
raw = {}
for n in (1, 5, 10, 20, 60, 120):
    raw[f"ret_{n}"] = C / C.shift(n) - 1
raw["vol_20"] = r.rolling(20).std()
raw["vol_60"] = r.rolling(60).std()
raw["beta_60"] = R.beta(60)(C, IDX)
for n in (20, 50, 100, 200):
    raw[f"c_sma{n}"] = C / C.rolling(n).mean() - 1
raw["hi52"] = C / Hi.fillna(C).rolling(250).max() - 1
raw["vr_5_60"] = val.rolling(5).mean() / val.rolling(60).mean()
raw["vr_21_200"] = val.rolling(21).mean() / val.rolling(200).mean()
raw["maxret_20"] = r.rolling(20).max()
feats = dict(raw)
for k_, v_ in raw.items():
    feats[f"rk_{k_}"] = v_.rank(axis=1, pct=True)
feats["dom"] = pd.DataFrame(np.repeat(dates.day.values[:, None], len(syms), axis=1), index=dates, columns=syms)
feat_cols = list(feats)
F = pd.concat({k_: v_.stack(future_stack=True) for k_, v_ in feats.items()}, axis=1)[feat_cols]
Y10 = ((C.shift(-H) / C - 1).sub(IDX.shift(-H) / IDX - 1, axis=0)).stack(future_stack=True).reindex(F.index)
Y20 = ((C.shift(-20) / C - 1).sub(IDX.shift(-20) / IDX - 1, axis=0)).stack(future_stack=True).reindex(F.index)
X = F.to_numpy(float); y = Y10.to_numpy(float)
pos = dates.get_indexer(F.index.get_level_values(0)); sidx = pd.Index(syms).get_indexer(F.index.get_level_values(1))
valid = np.isfinite(X[:, feat_cols.index("ret_60")])      # need >= 60 days of history to be scored

lb = lambda C, I: -R.beta(60)(C, I)
tlb2 = R.composite([(0.5, R.trend(100)), (1.0, R.lowvol(60)), (1.0, lb)])

emit(f"ML cross-sectional feasibility test  ({pd.Timestamp.now():%Y-%m-%d %H:%M})")
emit(f"universe {len(syms)} stocks (BANPU excluded), {len(dates)} days {dates[0].date()} -> {dates[-1].date()}")
emit(f"target: {H}-day fwd close-to-close return minus SET50; {len(feat_cols)} features "
     f"({len(raw)} raw + {len(raw)} cross-sectional pct ranks + day-of-month)")
emit(f"walk-forward: refit every {REFIT} trading days from {START}, expanding window, training rows t <= f-{GAP}-1 "
     f"(last target ends before fit date f); predictions for rows f..f+{REFIT-1}; row t feeds rule(t+1)")
emit("LightGBM: 200 trees, max_depth 4, num_leaves 15, lr 0.05, min_child_samples 50, subsample/colsample 0.8, "
     "L2 on target clipped at train 1st/99th pct.  Ridge: NaN -> train median, StandardScaler, alpha 10.")

# ---------------------------------------------------------------- walk-forward fits
fit0 = next(i for i, d in enumerate(dates) if d >= pd.Timestamp(START))
fits = list(range(fit0, len(dates), REFIT))
P = {m: np.full(C.shape, np.nan) for m in ("lgbm", "ridge")}
imp_gain, coefs, fit_rows = [], [], []
for f in fits:
    tr = valid & np.isfinite(y) & (pos <= f - GAP - 1)
    te = valid & (pos >= f) & (pos < min(f + REFIT, len(dates)))
    Xtr, ytr = X[tr], y[tr]
    lo, hi = np.percentile(ytr, [1, 99]); ytr = np.clip(ytr, lo, hi)
    m = lgb.LGBMRegressor(n_estimators=200, max_depth=4, num_leaves=15, learning_rate=0.05, min_child_samples=50,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                          verbose=-1, n_jobs=4, random_state=0)
    m.fit(Xtr, ytr)
    P["lgbm"][pos[te], sidx[te]] = m.predict(X[te])
    g = m.booster_.feature_importance(importance_type="gain"); imp_gain.append(g / g.sum())
    med = np.nanmedian(Xtr, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    rg = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    rg.fit(np.where(np.isfinite(Xtr), Xtr, med), ytr)
    P["ridge"][pos[te], sidx[te]] = rg.predict(np.where(np.isfinite(X[te]), X[te], med))
    coefs.append(rg[-1].coef_)
    fit_rows.append(dict(fit_date=dates[f].date(), n_train=int(tr.sum()), train_from=dates[pos[tr].min()].date(),
                         train_to=dates[pos[tr].max()].date(), n_pred_days=len(np.unique(pos[te]))))
P = {m: pd.DataFrame(v, index=dates, columns=syms) for m, v in P.items()}
emit(f"\n{len(fits)} fits, first {dates[fit0].date()}, last {dates[fits[-1]].date()}; ML done in {time.time()-T0:.0f}s")

# ---------------------------------------------------------------- (1) rank IC
Yd10 = Y10.unstack(); Yd20 = Y20.unstack()
S_tlb2 = tlb2(C, IDX)
scores = {"lgbm": P["lgbm"], "ridge": P["ridge"], "tlb2_score": S_tlb2}


def daily_ic(S, Yd, min_n=15):
    out, spread = {}, {}
    for d in dates[fit0:]:
        s, yy = S.loc[d], Yd.loc[d]
        ok = s.notna() & yy.notna()
        if ok.sum() < min_n:
            continue
        s, yy = s[ok], yy[ok]
        out[d] = spearmanr(s, yy).correlation
        top = s.sort_values(ascending=False).index[:K]
        spread[d] = yy[top].mean() - yy.mean()
    return pd.Series(out), pd.Series(spread)


periods = {"2025": lambda d: d.year == 2025, "2026": lambda d: d.year == 2026,
           "2026 since May": lambda d: d >= pd.Timestamp("2026-05-01"), "all (2025-01 ->)": lambda d: True}
ic_rows = []
IC = {}
for name, S in scores.items():
    ic10, sp10 = daily_ic(S, Yd10); ic20, _ = daily_ic(S, Yd20)
    IC[name] = ic10
    for per, cond in periods.items():
        m10 = ic10[[cond(d) for d in ic10.index]]; s10 = sp10[m10.index]; m20 = ic20[[cond(d) for d in ic20.index]]
        ic_rows.append(dict(model=name, period=per, n_days=len(m10), ic10_mean=m10.mean(), ic10_std=m10.std(),
                            t_naive=m10.mean() / m10.std() * np.sqrt(len(m10)), t_NW9=nw_t(m10, H - 1),
                            hit=(m10 > 0).mean(), top10_spread_pct=100 * s10.mean(), t_NW_spread=nw_t(s10, H - 1),
                            ic20_mean=m20.mean(), t_NW19_ic20=nw_t(m20, 19)))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
fmt = {"ic10_mean": "{:.4f}", "ic10_std": "{:.3f}", "t_naive": "{:.2f}", "t_NW9": "{:.2f}", "hit": "{:.0%}",
       "top10_spread_pct": "{:.3f}", "t_NW_spread": "{:.2f}", "ic20_mean": "{:.4f}", "t_NW19_ic20": "{:.2f}"}
emit("\n=== (1) Daily rank IC (Spearman, cross-section of ~45 stocks) of score at t vs realised 10d excess return from t")
emit("    t_naive = mean/std*sqrt(n) (overstated: 10d targets overlap); t_NW9 = Newey-West 9 lags. top10_spread = mean 10d")
emit("    excess return of the 10 top-ranked names minus the universe mean, in % per 10 days, PRE-COST. ic20 = vs 20d target.")
emit(pd.DataFrame(ic_rows).to_string(index=False, formatters={k_: v_.format for k_, v_ in fmt.items()}))

emit("\n--- per-fit out-of-sample mean IC10 for the 20-day prediction block that followed each fit")
pf = []
for f, fr in zip(fits, fit_rows):
    blk = [d for d in dates[f:f + REFIT]]
    row = dict(fr)
    for name in ("lgbm", "ridge", "tlb2_score"):
        s = IC[name].reindex(blk).dropna(); row[f"ic_{name}"] = s.mean() if len(s) else np.nan
    pf.append(row)
emit(pd.DataFrame(pf).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

emit("\n--- univariate feature IC10 (raw feature, sign as defined) over the same eval dates; ic_all uses every date with a target")
uni = []
for k_ in raw:
    ic_e, _ = daily_ic(raw[k_], Yd10)
    full = {}
    for d in dates:
        s, yy = raw[k_].loc[d], Yd10.loc[d]; ok = s.notna() & yy.notna()
        if ok.sum() >= 15:
            full[d] = spearmanr(s[ok], yy[ok]).correlation
    full = pd.Series(full)
    uni.append(dict(feature=k_, ic_eval=ic_e.mean(), t_NW9_eval=nw_t(ic_e, H - 1), n_eval=len(ic_e),
                    ic_all=full.mean(), t_NW9_all=nw_t(full, H - 1), n_all=len(full)))
emit(pd.DataFrame(uni).sort_values("t_NW9_eval", key=abs, ascending=False)
     .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ---------------------------------------------------------------- (3) feature importance
emit("\n=== (3) Feature importance")
imp = pd.DataFrame({"lgbm_gain_share": np.mean(imp_gain, axis=0), "lgbm_gain_share_last": imp_gain[-1],
                    "ridge_coef_std": np.mean(coefs, axis=0), "ridge_coef_std_last": coefs[-1]}, index=feat_cols)
emit("LightGBM gain share averaged over fits (and at the last fit); ridge coefficient on standardised feature "
     "(units: target per 1 sd), mean over fits and last fit. Sorted by LightGBM gain.")
emit(imp.sort_values("lgbm_gain_share", ascending=False).to_string(float_format=lambda v: f"{v:.4f}"))
emit(f"\nridge |coef| ranking: {list(imp.ridge_coef_std.abs().sort_values(ascending=False).index[:12])}")

# ---------------------------------------------------------------- (2) backtests through bt.rolling
first = dates[fit0 + 1]           # first trading day whose rule(i) can read a prediction at i-1
score_of = lambda M: (lambda C_, I_: M)
cands = {
    "ml_lgbm_top10_rb10": R.topk_factory(score_of(P["lgbm"]), k=K, exit_rank=K, expo=EXPO, rebalance_every=H),
    "ml_ridge_top10_rb10": R.topk_factory(score_of(P["ridge"]), k=K, exit_rank=K, expo=EXPO, rebalance_every=H),
    "ml_lgbm_K10_ex18_rb10": R.topk_factory(score_of(P["lgbm"]), k=K, exit_rank=18, expo=EXPO, rebalance_every=H),
    "ml_lgbm_K10_ex18_rb1": R.topk_factory(score_of(P["lgbm"]), k=K, exit_rank=18, expo=EXPO),
    "ml_ridge_K10_ex18_rb1": R.topk_factory(score_of(P["ridge"]), k=K, exit_rank=18, expo=EXPO),
    "blend_tlb2+lgbm_K10_ex18": R.topk_factory(R.composite([(1.0, tlb2), (1.0, score_of(P["lgbm"]))]), k=K, exit_rank=18, expo=EXPO),
    "tlb2_K10_ex18 (ref)": R.topk_factory(tlb2, k=K, exit_rank=18, expo=EXPO),
    "ew_all_e90 (bench)": R.ew_all_factory(expo=EXPO),
}
rows = {W: ([], []) for W in (20, 15)}
for name, fac in cands.items():
    t1 = time.time()
    for W in (20, 15):
        df = bt.rolling(C, O, IDX, fac, W=W, first=first, step=1)
        rows[W][0].append(bt.summarize(df, name)); rows[W][1].append(bt.summarize(df[df.start >= "2026-05-01"], name))
    print(f"{name:32s} bt done {time.time()-t1:.1f}s", flush=True)
emit(f"\n=== (2) bt.rolling: 1-tick slippage + 0.168% commission per side, lots of 100, exec at open; windows start {first.date()} ->")
emit(f"    (tlb2 reference on windows from 2024-04-01: W=20 excess_mean -0.55 all / +1.65 since 2026-05-01)")
fmt2 = {c: "{:.2f}" for c in ["excess_mean", "excess_med", "q10", "q90", "pdd", "bdd", "ret_mean", "expo", "rt"]}
fmt2.update({c: "{:.0%}" for c in ["p_excess_pos", "pass_dd", "pass_expo", "ep_pos"]})
for W in (20, 15):
    for title, rr in (("ALL windows", rows[W][0]), ("windows starting since 2026-05-01", rows[W][1])):
        d = pd.DataFrame(rr).sort_values("excess_mean", ascending=False)
        emit(f"\n=== W={W} {title}"); emit(d.to_string(index=False, formatters={k_: v_.format for k_, v_ in fmt2.items()}))

# current picks
emit("\n--- latest ranking (features at %s -> targets for next trading day)" % dates[-1].date())
for name, S in scores.items():
    s = S.iloc[-1].dropna().sort_values(ascending=False)
    emit(f"{name:11s} top10: {list(s.index[:10])}")
emit(f"\ntotal runtime {time.time()-T0:.0f}s")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT)

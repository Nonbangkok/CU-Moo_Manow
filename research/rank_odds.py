"""Rough odds of finishing first among criteria-eligible CU teams, from the 2026-11-05 leaderboard.
Competitor model: each team keeps its current exposure in an equal-weight basket of its
'StocksTraded' names drawn at random from the universe; its future excess is that basket's
15-day return minus the index, scaled by its exposure. Eligibility: average exposure >= 50% over
20 days (5 days at the current average, 15 at the current exposure), round-trips >= 5 (teams
below 5 are counted with 50% probability), Expected Payoff > 0 (teams at <= 0 counted 50%),
Total Return >= 0 and Excess >= 0 at the end. Our path comes from research/from_here.py."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import bt, from_here as fh

rng = np.random.default_rng(7)
lb = pd.read_csv("research/data/kgi_leaderboards_2026-11-07.csv")
lb = lb[(lb.University == "CU") & (lb.Team != "Moo_Manow")].copy()
lb["n"] = lb.StocksTraded.fillna(0).astype(int)
C = fh.C; R = fh.R; M = fh.M
syms = [s for s in C.columns if s != "BANPU"]
starts = [i for i, d in enumerate(C.index) if d >= pd.Timestamp("2024-01-15") and i + fh.DAYS_LEFT <= len(C)]
ours = fh.run("v3", (), tp_until=10_000, add_w={"DELTA": 0.045, "PTT": 0.044})
wins, eligible_counts, our_ok = [], [], []
DRAWS = 2
for j, i in enumerate(starts):
    if j % 2: continue
    o = ours.iloc[j]
    idx_ret = C.index  # placeholder
    bench_end = o["bench"]  # % return of SET50 since Nov 2 at the end
    m15 = (1 + M.iloc[i:i + fh.DAYS_LEFT].fillna(0)).prod() - 1
    our_elig = (o["pmdd"] < 1.5 * o["bmdd"]) and o["expo"] >= 0.5 and o["cushion"] > 0 and o["ret"] >= 0 and o["excess"] >= 0
    our_ok.append(our_elig)
    for _ in range(DRAWS):
        best, n_elig = -1e9, 0
        for _, t in lb.iterrows():
            expo = float(t.AvgPortExposure)
            avg_expo = (expo * 5 + expo * 15) / 20 if expo > 0 else 0.0
            if avg_expo < 0.5: continue
            if t.TotalRoundTrip < 5 and rng.random() < 0.5: continue
            if t.ExpectedPayoff <= 0 and rng.random() < 0.5: continue
            n = max(int(t.n), 3)
            names = rng.choice(syms, size=min(n, len(syms)), replace=False)
            rets = (1 + R[names].iloc[i:i + fh.DAYS_LEFT].fillna(0)).prod() - 1
            basket = float(rets.mean())
            port_ret = float(t.PortReturn) * 100 + expo * basket * 100
            fut_excess = float(t.ExcessReturn) * 100 + expo * (basket - m15) * 100
            # competitor's own 15-day drawdown vs the cap: approximate with the basket's path
            path = (1 + (R[names].iloc[i:i + fh.DAYS_LEFT].fillna(0)).mean(axis=1)).cumprod()
            pdd = fh.mdd([1.0] + list(path)) * expo
            bdd = fh.mdd(fh.BENCH0 + list(fh.BENCH0[-1] * (1 + M.iloc[i:i + fh.DAYS_LEFT].fillna(0)).cumprod()))
            if port_ret < 0 or fut_excess < 0 or pdd >= 1.5 * bdd: continue
            n_elig += 1
            best = max(best, fut_excess)
        eligible_counts.append(n_elig)
        wins.append(our_elig and o["excess"] > best)
wins = np.array(wins); our_ok = np.array(our_ok)
print(f"paths {len(starts)} x {DRAWS} draws | P(we are eligible for Best Alpha) {our_ok.mean():.0%} | "
      f"P(we are eligible AND top excess among eligible competitors) {wins.mean():.0%} | mean eligible competitors {np.mean(eligible_counts):.1f}")
recent = slice(-65 * DRAWS, None)
print(f"paths since 2026-05: P(eligible) {our_ok[-65:].mean():.0%}  P(eligible and first) {wins[recent].mean():.0%}")
print("competitors with exposure >= 0.5 now:", len(lb[lb.AvgPortExposure >= 0.5]), "of", len(lb))

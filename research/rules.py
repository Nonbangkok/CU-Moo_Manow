"""Candidate rules. A factory takes (C, O, IDX) and returns rule(i) -> {symbol: weight}
using only rows < i. Hysteresis keeps turnover down: a held name stays while its rank <= exit_rank."""
import numpy as np, pandas as pd


def _ranked(score_row, universe):
    s = score_row.reindex(universe).dropna()
    return list(s.sort_values(ascending=False).index)


def topk_factory(score_fn, k=10, exit_rank=None, expo=0.9, rebalance_every=1, universe_fn=None):
    """score_fn(C) -> DataFrame of scores (higher = better), computed once."""
    def factory(C, O, IDX):
        S = score_fn(C, IDX)
        state = {"held": set(), "last_i": -10**9}
        ex = exit_rank or k
        universe = list(C.columns)

        def rule(i):
            if i - state["last_i"] >= rebalance_every or not state["held"]:
                row = S.iloc[i - 1]
                uni = universe_fn(C, i) if universe_fn else universe
                ranked = _ranked(row, uni)
                rank = {s: r + 1 for r, s in enumerate(ranked)}
                keep = {s for s in state["held"] if rank.get(s, 10**9) <= ex}
                for s in ranked:
                    if len(keep) >= k:
                        break
                    keep.add(s)
                state["held"] = keep; state["last_i"] = i
            h = state["held"]
            return {s: expo / len(h) for s in h} if h else {}
        return rule
    return factory


# ---- scores ----
def lowvol(n=60):
    return lambda C, IDX: -(C.pct_change(fill_method=None).rolling(n).std())

def trend(n=100):
    return lambda C, IDX: C / C.rolling(n).mean() - 1

def mom(n=60, skip=0):
    return lambda C, IDX: C.shift(skip) / C.shift(n + skip) - 1

def rev(n=5):
    return lambda C, IDX: -(C / C.shift(n) - 1)

def rel_rev(n=5):
    """Reversal relative to the index: most oversold vs SET50 over n days."""
    return lambda C, IDX: -((C / C.shift(n) - 1).sub(IDX / IDX.shift(n) - 1, axis=0))

def composite(parts):
    """parts: [(weight, score_fn)] -> weighted percentile ranks."""
    def f(C, IDX):
        tot = None
        for w, fn in parts:
            r = fn(C, IDX).rank(axis=1, pct=True)
            tot = w * r if tot is None else tot + w * r
        return tot
    return f

def beta(n=60):
    def f(C, IDX):
        r = C.pct_change(fill_method=None); m = IDX.pct_change()
        cov = r.rolling(n).cov(m); var = m.rolling(n).var()
        return cov.div(var, axis=0)
    return f

def ew_all_factory(expo=0.95):
    def factory(C, O, IDX):
        def rule(i):
            row = C.iloc[i - 1].dropna()
            row = row[row > 0]
            return {s: expo / len(row) for s in row.index}
        return rule
    return factory

def fixed_factory(symbols, expo=0.9):
    def factory(C, O, IDX):
        def rule(i):
            return {s: expo / len(symbols) for s in symbols}
        return rule
    return factory

def capweight_factory(shares, expo=0.95):
    """shares: dict symbol -> listed shares (cap ~ price * shares)."""
    def factory(C, O, IDX):
        def rule(i):
            row = C.iloc[i - 1]
            cap = {s: row[s] * shares[s] for s in shares if s in row and row[s] > 0}
            tot = sum(cap.values())
            return {s: expo * v / tot for s, v in cap.items()}
        return rule
    return factory

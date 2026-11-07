"""Does holding the heaviest index names at (partial) index weight cut the variance of our excess return?"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import from_here as fh
variants = [("v3 (ref)", None), ("v3 + DELTA 4.5%", {"DELTA": 0.045}), ("v3 + DELTA 9% (index weight)", {"DELTA": 0.09}),
            ("v3 + DELTA 4.5% + PTT 4.4%", {"DELTA": 0.045, "PTT": 0.044}),
            ("v3 + DELTA 4.5% + PTT 4.4% + AOT 2% + CPALL 2%", {"DELTA": 0.045, "PTT": 0.044, "AOT": 0.02, "CPALL": 0.02})]
rows = []
for name, aw in variants:
    df = fh.run("v3", (), tp_until=10_000, add_w=aw)
    for label, d in (("all", df), ("since 2026-05", df.iloc[-130:])):
        q = d.excess.quantile
        rows.append(dict(variant=name, paths=label, n=len(d), excess_mean=d.excess.mean(), excess_std=d.excess.std(), q10=q(.1), q90=q(.9),
                         p_excess_gt0=(d.excess > 0).mean(), p_gt1=(d.excess > 1).mean(), pass_mdd=(d.pmdd < 1.5 * d.bmdd).mean(),
                         pass_all=((d.pmdd < 1.5 * d.bmdd) & (d.expo >= 0.5) & (d.cushion > 0) & (d.excess >= 0) & (d.ret >= 0)).mean(), ret_mean=d.ret.mean()))
pd.set_option("display.width", 250)
fmt = {c: "{:.2f}".format for c in ["excess_mean", "excess_std", "q10", "q90", "ret_mean"]}
fmt.update({c: "{:.0%}".format for c in ["p_excess_gt0", "p_gt1", "pass_mdd", "pass_all"]})
print(pd.DataFrame(rows).to_string(index=False, formatters=fmt))

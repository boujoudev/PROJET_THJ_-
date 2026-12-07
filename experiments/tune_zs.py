"""Tuning of the chosen method (island duel) on the PILOT instances: one parameter at a time around the base
configuration (fewer configurations than PM / AP received, which is conservative for the new method)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy import stats

BASE = {"epoch": 25, "eta": 1.0, "alpha": 0.05, "a_min": 0.15}
VARY = {"epoch": [10, 50], "eta": [0.5, 2.0], "alpha": [0.02, 0.15], "a_min": [0.05, 0.3]}
configs = [("base", BASE)] + [(f"{k}={v}", {**BASE, k: v}) for k, vs in VARY.items() for v in vs]
insts = tuning_instances(); SEEDS = range(2000, 2010)
err = np.zeros((len(insts), len(configs))); t0 = time.time()
for j, (label, cfg) in enumerate(configs):
    for i, (name, prob) in enumerate(insts):
        e = []
        for s in SEEDS:
            mixes = profile_mixes(prob)[:2]
            r = run_duel(prob, mixes, seed=s, init_seed=s, record=False, **cfg)
            e.append(prob.error(r.best_fitness))
        err[i, j] = np.mean(e)
    print(f"{label:12s} done t={time.time() - t0:.0f}s", flush=True)
ranks = np.apply_along_axis(stats.rankdata, 1, err); score = ranks.mean(0)
for j in np.argsort(score):
    print(f"{configs[j][0]:12s} mean rank {score[j]:.2f}")
best = configs[int(np.argmin(score))][1]
params = tuned_params(); params["ZS4"] = best
json.dump(params, open(os.path.join(RESULTS, "tuned_params.json"), "w"), indent=1)
json.dump({lab: float(sc) for (lab, _), sc in zip(configs, score)}, open(os.path.join(RESULTS, "tuning_zs.json"), "w"), indent=1)
print("BEST", best)

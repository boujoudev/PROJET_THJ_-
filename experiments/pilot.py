"""PILOT: choose among the three zero-sum variants on instances that are NOT used in the final test.
7 algorithms x 6 pilot instances x 10 runs (seeds 2000+). Criterion: mean rank over the pilot instances.
    python experiments/pilot.py"""
import csv, os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy import stats

ALG7 = ["Classic", "Uniform", "PM", "AP", "ZS1", "ZS2", "ZS3", "ZS4", "ZS4n", "ZS4x3", "ZS4e25"]
params = {**DEFAULTS, **tuned_params()}
SEEDS = range(2000, 2010)
insts = tuning_instances()
err = np.zeros((len(insts), len(ALG7))); rt = np.zeros_like(err); rows = []; t0 = time.time()
for i, (name, prob) in enumerate(insts):
    for j, alg in enumerate(ALG7):
        e, t = [], []
        for s in SEEDS:
            r = run_alg(alg, prob, s, params, record=False)
            e.append(prob.error(r.best_fitness)); t.append(r.runtime)
        err[i, j], rt[i, j] = np.mean(e), np.mean(t)
        rows.append(dict(instance=name, algorithm=alg, mean_error=err[i, j], runtime=rt[i, j]))
    print(f"{name:14s} " + " ".join(f"{a}:{err[i, j]:.3g}" for j, a in enumerate(ALG7)) + f"   t={time.time() - t0:.0f}s", flush=True)
ranks = np.apply_along_axis(stats.rankdata, 1, err)
print("\nmean rank:", {a: round(float(r), 2) for a, r in zip(ALG7, ranks.mean(0))})
print("mean runtime (s):", {a: round(float(r), 2) for a, r in zip(ALG7, rt.mean(0))})
os.makedirs(RESULTS, exist_ok=True)
with open(os.path.join(RESULTS, "pilot_runs.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump({"mean_rank": dict(zip(ALG7, ranks.mean(0).tolist())), "mean_runtime": dict(zip(ALG7, rt.mean(0).tolist()))},
          open(os.path.join(RESULTS, "pilot_summary.json"), "w"), indent=1)

"""One-at-a-time sensitivity of the island duel (ZS) on one instance per family, 30 runs each (same seeds as the main
comparison). Also the references Classic / Uniform at the same (reduced) budgets.     python experiments/run_sensitivity.py"""
import csv, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

base = tuned_params()["ZS4"]
INSTS = [("rastrigin", ContinuousProblem("rastrigin", 30, seed=0, budget=150_000)),
         ("st70", TSPProblem("st70", budget=100_000)),
         ("kp-wc-250", KnapsackProblem("wc", 250, seed=0, budget=60_000))]
SWEEPS = {"epoch": [5, 10, 25, 50], "eta": [0.25, 1.0, 4.0], "alpha": [0.01, 0.05, 0.2], "a_min": [0.05, 0.15, 0.3]}
rows, t0 = [], time.time()
for inst, prob in INSTS:
    mixes = profile_mixes(prob)
    def go(param, value, label, **cfg):
        for seed in range(N_RUNS):
            r = run_duel(prob, cfg.get("_mixes", mixes[:2]), seed=seed, init_seed=seed, record=False,
                         **{k: v for k, v in cfg.items() if k != "_mixes"})
            rows.append(dict(instance=inst, parameter=param, value=value, algorithm=label, seed=seed, final_error=float(prob.error(r.best_fitness))))
    for p, values in SWEEPS.items():
        for v in values:
            go(p, v, "ZS", **{**base, p: v})
    go("migration", 1, "ZS", **base); go("migration", 0, "ZS", **{**base, "migrate": False})
    go("islands", 2, "ZS", **base); go("islands", 3, "ZS", **{**base, "_mixes": [mixes[0], mixes[1], mixes[3]]})
    for label in ("Classic", "Uniform"):
        for seed in range(N_RUNS):
            r = run_ga(prob, make_selector(label, prob), seed=seed, init_seed=seed, record=False)
            rows.append(dict(instance=inst, parameter="reference", value=0, algorithm=label, seed=seed, final_error=float(prob.error(r.best_fitness))))
    print(inst, f"t={time.time() - t0:.0f}s", flush=True)
    with open(os.path.join(RESULTS, "sensitivity_runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("done")

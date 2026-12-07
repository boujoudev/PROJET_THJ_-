"""Main comparison: 6 algorithms x 10 instances x 30 independent runs (paired initial populations). Resumable.
    python experiments/run_benchmark.py"""
import csv, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

params = {**DEFAULTS, **tuned_params()}
print("parameters used:", {k: params[k] for k in ("PM", "AP", "ZS4")}, flush=True)
os.makedirs(RESULTS, exist_ok=True)
RUNS_CSV, CURVES = os.path.join(RESULTS, "benchmark_runs.csv"), os.path.join(RESULTS, "benchmark_curves.npz")
rows, store, t0 = [], {}, time.time()
CP = np.unique(np.logspace(2, np.log10(300_000), 160).astype(int))          # common evaluation checkpoints
if os.path.exists(RUNS_CSV) and os.path.exists(CURVES):
    z = np.load(CURVES, allow_pickle=True); store = {k: z[k] for k in z.files if k != "checkpoints"}
    done = {k.split("|")[0] for k in store}
    with open(RUNS_CSV) as fh:
        rows = [{k: (v if k in ("instance", "family", "algorithm") else (int(float(v)) if k in ("seed", "success") else float(v)))
                 for k, v in r.items()} for r in csv.DictReader(fh)]
    rows = [r for r in rows if r["instance"] in done]
    print("resuming; done:", sorted(done), flush=True)


def at_checkpoints(evals_hist, err):
    idx = np.searchsorted(evals_hist, CP, side="right") - 1
    out = np.where(idx >= 0, err[np.clip(idx, 0, None)], np.nan)
    return out


for key, prob in test_instances():
    if f"{key}|ops" in store:
        continue
    for alg in ALGS:
        E, P = [], []
        for seed in range(N_RUNS):
            r = run_alg(alg, prob, seed, params)
            err = prob.error(r.best_hist)
            hit = np.nonzero(err <= prob.target)[0]
            rows.append(dict(instance=key, family=prob.family, algorithm=alg, seed=seed, final_error=float(err[-1]),
                             success=int(err[-1] <= prob.target),
                             evals_to_target=float(r.evals_hist[hit[0]]) if len(hit) else float("nan"), runtime=r.runtime))
            E.append(at_checkpoints(r.evals_hist, err))
            if alg in ("ZS", "ZSn"):
                P.append(r.p_hist.astype(np.float32))
        store[f"{key}|{alg}|err"] = np.array(E, dtype=np.float32)
        if P:
            store[f"{key}|{alg}|p"] = np.array(P)
        print(f"{key:12s} {alg:8s} mean error {np.mean([x['final_error'] for x in rows[-N_RUNS:]]):10.4g}  t={time.time() - t0:5.0f}s", flush=True)
    store[f"{key}|ops"] = np.array([o.name for o in prob.operators])
    np.savez_compressed(CURVES, checkpoints=CP, **store)
    with open(RUNS_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("done", time.time() - t0)

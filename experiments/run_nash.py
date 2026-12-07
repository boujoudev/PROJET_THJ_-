"""Application: mixed-strategy Nash equilibria of bimatrix games. GA with the zero-sum duel (ZS) vs the classic GA vs
Lemke-Howson vs support enumeration. Wall-clock times, on random general-sum games, random zero-sum games, Shapley's
game and Colonel Blotto.      python experiments/run_nash.py  (resumable)"""
import csv, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from zsmeta.problems import BimatrixNashProblem
from zsmeta.nash import (lemke_howson, support_enumeration, random_general, random_zero_sum, shapley, colonel_blotto,
                         exploitability)

EPS = (1e-2, 1e-3, 1e-6)
LAB = {1e-2: "1e-2", 1e-3: "1e-3", 1e-6: "1e-6"}
OUT = os.path.join(RESULTS, "nash_runs.csv")
params = {**DEFAULTS, **tuned_params()}


def time_limit(n):
    return 3.0 if n <= 20 else 6.0 if n <= 50 else 10.0 if n <= 100 else 15.0


CONFIGS = []   # (class, size, game generator, n_games)
for n, g in ((5, 8), (10, 8), (20, 8), (50, 8), (100, 4), (200, 3)):
    CONFIGS.append(("random-general", n, lambda s, n=n: random_general(n, seed=s), g))
for n, g in ((10, 8), (50, 8), (100, 4), (200, 3)):
    CONFIGS.append(("random-zero-sum", n, lambda s, n=n: random_zero_sum(n, seed=s), g))
CONFIGS.append(("shapley", 3, lambda s: shapley(), 1))
for S in (10, 15):
    CONFIGS.append(("blotto", S, lambda s, S=S: colonel_blotto(S), 1))

rows, done = [], set()
if os.path.exists(OUT):
    with open(OUT) as fh:
        rows = list(csv.DictReader(fh))
    done = {(r["game_class"], r["size"]) for r in rows}
    print("resuming; done:", sorted(done), flush=True)
t0 = time.time()
for cls, size, gen, ng in CONFIGS:
    if (cls, str(size)) in done:
        continue
    for gs in range(ng):
        A, B = gen(gs); m, n = A.shape; tl = time_limit(max(m, n))
        base = dict(game_class=cls, size=size, actions=m, game_seed=gs)
        t = time.perf_counter(); x, y, piv = lemke_howson(A, B); dt = time.perf_counter() - t
        rows.append({**base, "algorithm": "LH", "time": dt, "expl": exploitability(A, B, x, y) / max(np.ptp(A), np.ptp(B)),
                     "ok_1e-2": 1, "ok_1e-3": 1, "ok_1e-6": 1, "t_1e-2": dt, "t_1e-3": dt, "t_1e-6": dt, "note": f"pivots={piv}"})
        if m <= 15:
            t = time.perf_counter(); sol, tried, to = support_enumeration(A, B, time_limit=20.0); dt = time.perf_counter() - t
            ex = exploitability(A, B, *sol[0]) / max(np.ptp(A), np.ptp(B)) if sol else float("nan")
            ok = int(bool(sol))
            rows.append({**base, "algorithm": "SE", "time": dt, "expl": ex, "ok_1e-2": ok, "ok_1e-3": ok, "ok_1e-6": ok,
                         "t_1e-2": dt if ok else float("nan"), "t_1e-3": dt if ok else float("nan"),
                         "t_1e-6": dt if ok else float("nan"), "note": f"tried={tried};timeout={int(to)}"})
        prob = BimatrixNashProblem(A, B, f"{cls}-{size}")
        for alg in ("Classic", "ZS"):
            r = run_alg(alg, prob, gs, params, stop_error=EPS[-1], max_time=tl, record=False)
            e = prob.error(r.best_hist); th = r.time_hist
            cells = {}
            for eps in EPS:
                hit = np.nonzero(e <= eps)[0]
                cells[f"ok_{LAB[eps]}"] = int(len(hit) > 0); cells[f"t_{LAB[eps]}"] = float(th[hit[0]]) if len(hit) else float("nan")
            rows.append({**base, "algorithm": f"GA-{alg}", "time": float(th[-1]), "expl": float(e[-1]), **cells, "note": f"evals={r.evals}"})
    print(f"{cls:16s} size {size:4d} done  t={time.time() - t0:5.0f}s", flush=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("done")

"""Symmetric TSP (TSPLIB EUC_2D instances) with permutation operators, all vectorised."""
from __future__ import annotations
import os
import numpy as np
from .base import Problem, Operator

KNOWN_OPT = {"eil51": 426, "berlin52": 7542, "st70": 675, "eil76": 538, "kroA100": 21282}
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "tsplib")


def load_tsplib(name, data_dir=DATA_DIR):
    """Parse a TSPLIB EUC_2D file -> (n x 2 coordinates)."""
    pts, reading = [], False
    with open(os.path.join(data_dir, f"{name}.tsp")) as fh:
        for line in fh:
            s = line.strip()
            if s == "NODE_COORD_SECTION":
                reading = True
            elif s in ("EOF", ""):
                reading = False if s == "EOF" else reading
            elif reading:
                _, x, y = s.split()[:3]
                pts.append((float(x), float(y)))
    return np.array(pts)


def load_opt_tour(name, data_dir=DATA_DIR):
    tour, reading = [], False
    with open(os.path.join(data_dir, f"{name}.opt.tour")) as fh:
        for line in fh:
            s = line.strip()
            if s == "TOUR_SECTION":
                reading = True
            elif s in ("-1", "EOF"):
                reading = False
            elif reading:
                tour.append(int(s) - 1)
    return np.array(tour)


# ----------------------------------------------------------------------------- operators
def _cuts(n, m, rng):
    a, b = rng.integers(0, n, m), rng.integers(0, n, m)
    return np.minimum(a, b), np.maximum(a, b)


def _inversion(P, pop, fit, a, b, rng):                   # random 2-opt move (segment reversal)
    x = pop[a]; m, n = x.shape; i, j = _cuts(n, m, rng); idx = np.arange(n)
    inside = (idx >= i[:, None]) & (idx <= j[:, None])
    return np.take_along_axis(x, np.where(inside, i[:, None] + j[:, None] - idx, idx), 1)


def _swap(P, pop, fit, a, b, rng):
    x = pop[a].copy(); m, n = x.shape; r = np.arange(m)
    i, j = rng.integers(0, n, m), rng.integers(0, n, m)
    t = x[r, i].copy(); x[r, i] = x[r, j]; x[r, j] = t
    return x


def _insertion(P, pop, fit, a, b, rng):                   # remove city at i, re-insert at j
    x = pop[a]; m, n = x.shape; idx = np.arange(n)
    i, j = rng.integers(0, n, m)[:, None], rng.integers(0, n, m)[:, None]
    src = np.where(idx == j, i, np.where((i < j) & (idx >= i) & (idx < j), idx + 1,
                                         np.where((i > j) & (idx > j) & (idx <= i), idx - 1, idx)))
    return np.take_along_axis(x, src, 1)


def _scramble(P, pop, fit, a, b, rng):                    # random permutation of a segment
    x = pop[a]; m, n = x.shape; i, j = _cuts(n, m, rng); idx = np.arange(n)
    inside = (idx >= i[:, None]) & (idx <= j[:, None])
    keys = np.where(inside, i[:, None] + rng.random((m, n)) * (j - i + 1)[:, None], idx.astype(float))
    return np.take_along_axis(x, np.argsort(keys, axis=1), 1)


def _ox(P, pop, fit, a, b, rng):                          # order crossover (Davis 1985)
    p1, p2 = pop[a], pop[b]; m, n = p1.shape; i, j = _cuts(n, m, rng); idx = np.arange(n)
    seg = (idx >= i[:, None]) & (idx <= j[:, None])
    child = np.empty_like(p1)
    child[seg] = p1[seg]
    flag = np.zeros((m, n), bool)
    rr, cc = np.nonzero(seg); flag[rr, p1[rr, cc]] = True
    start = (j + 1) % n
    rot = np.take_along_axis(p2, (idx + start[:, None]) % n, 1)
    keep = ~np.take_along_axis(flag, rot, 1)
    rank = np.cumsum(keep, 1) - 1
    pos = (start[:, None] + rank) % n
    rr, cc = np.nonzero(keep); child[rr, pos[rr, cc]] = rot[rr, cc]
    return child


def _position_based(P, pop, fit, a, b, rng):              # position-based crossover (Syswerda 1991)
    p1, p2 = pop[a], pop[b]; m, n = p1.shape
    fixed = rng.random((m, n)) < 0.5
    child = np.empty_like(p1)
    child[fixed] = p1[fixed]
    flag = np.zeros((m, n), bool)
    rr, cc = np.nonzero(fixed); flag[rr, p1[rr, cc]] = True
    keep = ~np.take_along_axis(flag, p2, 1)
    rank = np.cumsum(keep, 1) - 1
    free_pos = np.argsort(fixed, axis=1, kind="stable")   # free positions first, in increasing order
    rr, cc = np.nonzero(keep); child[rr, free_pos[rr, rank[rr, cc]]] = p2[rr, cc]
    return child


class TSPProblem(Problem):
    family = "tsp"
    pop_size = 100

    def __init__(self, name="eil51", budget=60_000, data_dir=DATA_DIR):
        self.name, self.budget = name, budget
        xy = load_tsplib(name, data_dir)
        self.n = len(xy)
        d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
        self.dist = (d + 0.5).astype(np.int64)             # TSPLIB EUC_2D: nint
        self.opt = KNOWN_OPT.get(name)
        self.operators = [
            Operator("OX", "crossover", _ox),
            Operator("Position-based", "crossover", _position_based),
            Operator("Inversion (2-opt)", "mutation", _inversion),
            Operator("Insertion", "mutation", _insertion),
            Operator("Swap", "mutation", _swap),
            Operator("Scramble", "mutation", _scramble),
        ]
        self.classic_mix = {0: 0.8, 2: 0.2}                # OX crossover + inversion mutation
        self.target = 1.0                                  # success: within 1 % of the optimum

    def init_population(self, n, rng):
        return np.argsort(rng.random((n, self.n)), axis=1)

    def evaluate(self, pop):
        return self.dist[pop, np.roll(pop, -1, axis=1)].sum(1).astype(float)

    def tour_length(self, tour):
        return float(self.dist[tour, np.roll(tour, -1)].sum())

    def error(self, best_fitness):                         # gap to the optimum, in percent
        return 100.0 * (best_fitness - self.opt) / self.opt

    error_unit = "%"

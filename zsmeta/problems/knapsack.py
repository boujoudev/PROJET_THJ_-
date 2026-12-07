"""0/1 knapsack (Pisinger-style instances), exact optimum by dynamic programming, greedy repair."""
from __future__ import annotations
import numpy as np
from .base import Problem, Operator


def _one_point(P, pop, fit, a, b, rng):
    x, y = pop[a], pop[b]; m, n = x.shape
    cut = rng.integers(1, n, m)[:, None]
    return np.where(np.arange(n) < cut, x, y)


def _uniform(P, pop, fit, a, b, rng):
    x, y = pop[a], pop[b]
    return np.where(rng.random(x.shape) < 0.5, x, y)


def _flip(rate_factor):
    def op(P, pop, fit, a, b, rng):
        x = pop[a]
        return x ^ (rng.random(x.shape) < rate_factor / P.n).astype(x.dtype)
    return op


def _swap_move(P, pop, fit, a, b, rng):                   # one selected item out, one unselected item in
    x = pop[a].copy(); m, n = x.shape; r = np.arange(m)
    i = np.argmax(np.where(x == 1, rng.random((m, n)), -1.0), axis=1)
    j = np.argmax(np.where(x == 0, rng.random((m, n)), -1.0), axis=1)
    x[r, i] = 0; x[r, j] = 1
    return x


class KnapsackProblem(Problem):
    family = "knapsack"
    pop_size = 100

    def __init__(self, kind="sc", n=100, seed=0, budget=60_000, R=1000, capacity_ratio=0.5):
        self.kind, self.n, self.budget = kind, n, budget
        rng = np.random.default_rng(5000 + seed)
        self.w = rng.integers(1, R + 1, n)
        if kind == "u":                                    # uncorrelated
            self.v = rng.integers(1, R + 1, n)
        elif kind == "wc":                                 # weakly correlated
            self.v = np.maximum(1, self.w + rng.integers(-R // 10, R // 10 + 1, n))
        elif kind == "sc":                                 # strongly correlated (hard)
            self.v = self.w + R // 10
        else:
            raise ValueError(kind)
        self.cap = int(capacity_ratio * self.w.sum())
        self.name = f"knapsack-{kind}-{n}"
        self._order = np.argsort(self.v / self.w)          # lowest value/weight ratio first (dropped first)
        self.opt = self._dp_optimum()
        self.operators = [
            Operator("One-point", "crossover", _one_point),
            Operator("Uniform", "crossover", _uniform),
            Operator("Flip (1/n)", "mutation", _flip(1.0)),
            Operator("Flip (5/n)", "mutation", _flip(5.0)),
            Operator("Swap-move", "mutation", _swap_move),
        ]
        self.classic_mix = {1: 0.8, 2: 0.2}                # uniform crossover + bit-flip 1/n
        self.target = 0.1                                  # success: within 0.1 % of the optimum

    def _dp_optimum(self):
        dp = np.zeros(self.cap + 1, dtype=np.int64)
        for w, v in zip(self.w, self.v):
            if w <= self.cap:
                new = dp.copy()
                new[w:] = np.maximum(dp[w:], dp[: self.cap + 1 - w] + v)
                dp = new
        return int(dp[self.cap])

    def init_population(self, n, rng):
        return (rng.random((n, self.n)) < 0.5).astype(np.int8)

    def repair(self, children):                            # drop lowest-ratio items until feasible (vectorised)
        children = children.copy()
        weight = children.astype(np.int64) @ self.w
        excess = weight - self.cap
        bad = excess > 0
        if bad.any():
            o = self._order
            sel = children[bad][:, o].astype(np.int64)
            wsel = sel * self.w[o]
            cum = np.cumsum(wsel, axis=1)
            remove = (cum - wsel < excess[bad][:, None]) & (sel == 1)
            sub = children[bad]
            tmp = sub[:, o]
            tmp[remove] = 0
            sub[:, o] = tmp
            children[bad] = sub
        return children

    def value(self, pop):
        return pop.astype(np.int64) @ self.v

    def evaluate(self, pop):
        return -self.value(pop).astype(float)

    def error(self, best_fitness):                         # gap to the optimum, in percent
        return 100.0 * (self.opt + best_fitness) / self.opt

    error_unit = "%"

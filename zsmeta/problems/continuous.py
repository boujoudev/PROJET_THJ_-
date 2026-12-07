"""Continuous benchmark functions (shifted, dimension D) and real-coded operators."""
from __future__ import annotations
import numpy as np
from .base import Problem, Operator

_SPECS = {   # name: (lower, upper, half-range of the random shift of the optimum)
    "rastrigin": (-5.12, 5.12, 4.0),
    "rosenbrock": (-5.0, 10.0, 3.0),
    "ackley": (-32.768, 32.768, 20.0),
}


def _f(name, z):
    if name == "rastrigin":
        return 10 * z.shape[1] + (z ** 2 - 10 * np.cos(2 * np.pi * z)).sum(1)
    if name == "rosenbrock":
        return (100 * (z[:, 1:] - z[:, :-1] ** 2) ** 2 + (z[:, :-1] - 1) ** 2).sum(1)
    if name == "ackley":
        d = z.shape[1]
        return (-20 * np.exp(-0.2 * np.sqrt((z ** 2).sum(1) / d)) - np.exp(np.cos(2 * np.pi * z).sum(1) / d) + 20 + np.e)
    raise ValueError(name)


# ----------------------------------------------------------------------------- operators
def _blx(P, pop, fit, a, b, rng, alpha=0.5):
    x, y = pop[a], pop[b]
    lo, hi = np.minimum(x, y), np.maximum(x, y)
    d = hi - lo
    return rng.uniform(lo - alpha * d, hi + alpha * d)


def _sbx(P, pop, fit, a, b, rng, eta=15.0):
    x, y = pop[a], pop[b]
    u = rng.random(x.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u) + 1e-300)) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * x + (1 - beta) * y)
    c2 = 0.5 * ((1 - beta) * x + (1 + beta) * y)
    return np.where(rng.random((len(a), 1)) < 0.5, c1, c2)


def _binomial(target, mutant, rng, cr=0.9):
    m, d = target.shape
    mask = rng.random((m, d)) < cr
    mask[np.arange(m), rng.integers(0, d, m)] = True
    return np.where(mask, mutant, target)


def _de_rand1(P, pop, fit, a, b, rng, F=0.5):
    r = rng.integers(0, len(pop), (len(a), 3))
    return _binomial(pop[a], pop[r[:, 0]] + F * (pop[r[:, 1]] - pop[r[:, 2]]), rng)


def _de_ctb1(P, pop, fit, a, b, rng, F=0.5):
    r = rng.integers(0, len(pop), (len(a), 2))
    best = pop[int(np.argmin(fit))]
    x = pop[a]
    return _binomial(x, x + F * (best - x) + F * (pop[r[:, 0]] - pop[r[:, 1]]), rng)


def _gauss(sigma_frac, pm):
    def op(P, pop, fit, a, b, rng):
        x = pop[a]
        mask = rng.random(x.shape) < pm
        return x + mask * rng.normal(0.0, sigma_frac * getattr(P, 'span', P.hi - P.lo), x.shape)
    return op


class ContinuousProblem(Problem):
    family = "continuous"
    pop_size = 100

    def __init__(self, func="rastrigin", dim=30, seed=0, budget=100_000):
        self.func, self.dim, self.budget = func, dim, budget
        self.lo, self.hi, half = _SPECS[func]
        self.shift = np.random.default_rng(1000 + seed).uniform(-half, half, dim)   # optimum location
        self.name = f"{func}-{dim}d"
        self.operators = [
            Operator("BLX-0.5", "crossover", _blx),
            Operator("SBX", "crossover", _sbx),
            Operator("DE/rand/1", "de", _de_rand1),
            Operator("DE/current-to-best/1", "de", _de_ctb1),
            Operator("Gauss-large", "mutation", _gauss(0.10, 0.10)),
            Operator("Gauss-small", "mutation", _gauss(0.005, 0.10)),
        ]
        self.classic_mix = {0: 0.8, 5: 0.2}        # BLX crossover + small Gaussian mutation
        self.target = {"rastrigin": 1.0, "rosenbrock": 1.0, "ackley": 1e-2}[func]

    def init_population(self, n, rng):
        return rng.uniform(self.lo, self.hi, (n, self.dim))

    def repair(self, children):
        return np.clip(children, self.lo, self.hi)

    def evaluate(self, pop):
        z = pop - self.shift + (1.0 if self.func == "rosenbrock" else 0.0)
        return _f(self.func, z)

    def error(self, best_fitness):
        return best_fitness              # global minimum value is 0 (works on scalars and arrays)

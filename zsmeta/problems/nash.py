"""Mixed-strategy Nash equilibrium of a bimatrix game as a minimisation problem for the genetic algorithm.
genome = (logits of the row player, logits of the column player) -> softmax;  fitness = exploitability (0 <=> Nash).
Operators: the six real-coded operators of the continuous family + the damped BEST-RESPONSE step (game-specific)."""
from __future__ import annotations
import numpy as np
from .base import Problem, Operator
from .continuous import _blx, _sbx, _de_rand1, _de_ctb1, _gauss


def _softmax_rows(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class BimatrixNashProblem(Problem):
    family = "nash"
    pop_size = 100

    def __init__(self, A, B, name="nash", budget=1_000_000, with_br=True):
        self.A, self.B = np.asarray(A, float), np.asarray(B, float)
        self.m, self.n = self.A.shape
        self.dim, self.name, self.budget = self.m + self.n, name, budget
        self.lo, self.hi, self.span = -20.0, 20.0, 6.0
        self.scale = float(max(np.ptp(self.A), np.ptp(self.B))) or 1.0
        self.target = 1e-3
        ops = [Operator("BLX-0.5", "crossover", _blx), Operator("SBX", "crossover", _sbx),
               Operator("DE/rand/1", "de", _de_rand1), Operator("DE/current-to-best/1", "de", _de_ctb1),
               Operator("Gauss-large", "mutation", _gauss(0.10, 0.10)), Operator("Gauss-small", "mutation", _gauss(0.005, 0.10))]
        if with_br:
            ops.append(Operator("Best-response step", "mutation", _br_step))
        self.operators = ops
        self.classic_mix = {0: 0.8, 5: 0.2}

    def decode(self, pop):
        return _softmax_rows(pop[:, :self.m]), _softmax_rows(pop[:, self.m:])

    def init_population(self, n, rng):
        return rng.uniform(-3.0, 3.0, (n, self.dim))

    def repair(self, children):
        return np.clip(children, self.lo, self.hi)

    def action_values(self, p, q):
        return q @ self.A.T, p @ self.B                       # (pop, m) and (pop, n)

    def evaluate(self, pop):
        p, q = self.decode(pop)
        va, vb = self.action_values(p, q)
        return np.maximum(va.max(1) - (p * va).sum(1) + vb.max(1) - (q * vb).sum(1), 0.0)

    def error(self, best_fitness):
        return best_fitness / self.scale


def _step_sizes(m, rng):
    return np.exp(rng.uniform(np.log(0.01), np.log(0.5), (m, 1)))


def _br_step(P, pop, fit, a, b, rng):
    x = pop[a]
    p, q = P.decode(x)
    va, vb = P.action_values(p, q)
    alpha = _step_sizes(len(a), rng)
    bp = np.zeros_like(p); bp[np.arange(len(a)), va.argmax(1)] = 1.0
    bq = np.zeros_like(q); bq[np.arange(len(a)), vb.argmax(1)] = 1.0
    return np.hstack([np.log((1 - alpha) * p + alpha * bp + 1e-12), np.log((1 - alpha) * q + alpha * bq + 1e-12)])

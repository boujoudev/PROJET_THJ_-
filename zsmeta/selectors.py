"""Operator-allocation rules. All share the interface  probabilities() -> p ;  update(g, counts).

FixedSelector       : static mixture ('Classic' GA and 'Uniform' references)
ProbabilityMatching : Goldberg (1990)
AdaptivePursuit     : Thierens (2005)
ZS1 / ZS2 / ZS3     : zero-sum game components (see zerosum.py)
"""
from __future__ import annotations
import numpy as np
from .zerosum import FixedShareHedge, PortfolioHedge, MinimaxWindows


class FixedSelector:
    def __init__(self, probs, name="Fixed"):
        p = np.asarray(probs, float)
        self.p, self.name, self.K = p / p.sum(), name, len(p)
        self.gap = 0.0

    def probabilities(self):
        return self.p

    def update(self, g, counts):
        pass

    def entropy(self):
        return float(-(self.p * np.log(self.p + 1e-300)).sum())


class ProbabilityMatching:
    name = "PM"

    def __init__(self, n_ops, alpha=0.3, p_min=0.02):
        self.K, self.alpha, self.p_min = n_ops, alpha, p_min
        self.q = np.ones(n_ops); self.p = np.full(n_ops, 1.0 / n_ops); self.gap = 0.0

    def probabilities(self):
        return self.p

    def update(self, g, counts):
        used = counts > 0
        self.q[used] = (1 - self.alpha) * self.q[used] + self.alpha * g[used]
        s = self.q.sum()
        share = self.q / s if s > 1e-300 else np.full(self.K, 1.0 / self.K)
        self.p = self.p_min + (1 - self.K * self.p_min) * share

    def entropy(self):
        return float(-(self.p * np.log(self.p + 1e-300)).sum())


class AdaptivePursuit:
    name = "AP"

    def __init__(self, n_ops, alpha=0.3, beta=0.2, p_min=0.02):
        self.K, self.alpha, self.beta, self.p_min = n_ops, alpha, beta, p_min
        self.p_max = 1.0 - (n_ops - 1) * p_min
        self.q = np.ones(n_ops); self.p = np.full(n_ops, 1.0 / n_ops); self.gap = 0.0

    def probabilities(self):
        return self.p

    def update(self, g, counts):
        used = counts > 0
        self.q[used] = (1 - self.alpha) * self.q[used] + self.alpha * g[used]
        target = np.full(self.K, self.p_min); target[int(np.argmax(self.q))] = self.p_max
        self.p = self.p + self.beta * (target - self.p)

    def entropy(self):
        return float(-(self.p * np.log(self.p + 1e-300)).sum())


def profile_mixes(problem):
    """Prior operator mixtures used as pure strategies of ZS2: Classic, Uniform, crossovers only, mutations (and DE) only."""
    ops = problem.operators; K = len(ops)
    classic = np.zeros(K)
    for k, w in problem.classic_mix.items():
        classic[k] = w
    cross = np.array([1.0 if o.kind == "crossover" else 0.0 for o in ops])
    mut = np.array([1.0 if o.kind != "crossover" else 0.0 for o in ops])
    return [classic, np.ones(K), cross, mut]


def make_selector(name, problem, **params):
    K = len(problem.operators)
    if name == "Classic":
        p = np.zeros(K)
        for k, w in problem.classic_mix.items():
            p[k] = w
        return FixedSelector(p, "Classic")
    if name == "Uniform":
        return FixedSelector(np.ones(K), "Uniform")
    if name == "PM":
        return ProbabilityMatching(K, **params)
    if name == "AP":
        return AdaptivePursuit(K, **params)
    if name == "ZS1":
        return FixedShareHedge(K, **params)
    if name == "ZS2":
        return PortfolioHedge(profile_mixes(problem), **params)
    if name == "ZS3":
        return MinimaxWindows(K, **params)
    raise ValueError(name)

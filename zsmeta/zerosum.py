"""
Zero-sum game components for operator allocation in a genetic algorithm.

The optimizer (row player) chooses a mixture x over the K variation operators; "nature" (column player: the unknown
state of the search) chooses against it. Three ways of playing this repeated zero-sum game are piloted:

 ZS1  FixedShareHedge      - no-regret play (Hedge with an anytime learning rate and fixed-share mixing). By the
                             minimax theorem, no-regret dynamics against an adversary guarantee a payoff close to
                             the best fixed mixture in hindsight, and track the best operator when it changes.
 ZS2  PortfolioHedge       - the pure strategies of the optimizer are whole PROFILES (Classic mix, Uniform mix,
                             crossovers only, mutations only); Hedge plays the zero-sum game over profiles.
 ZS3  MinimaxWindows       - an explicit zero-sum MATRIX game: rows = operators, columns = the most recent windows of
                             the search (nature picks the window the algorithm will face). The maximin mixture
                             x* = argmax_x min_w x.A[:, w] is computed EXACTLY with Lemke-Howson (zsmeta.nash).

All share the engine interface: probabilities() and update(gains, counts).  The reward is the same for every rule:
the mean normalised improvement of the children of each operator (see engine.py), turned into a relative payoff
pi_k = u_k / max_j u_j in [0, 1] after exponential smoothing.
"""
from __future__ import annotations
import numpy as np
from .nash import lemke_howson


class _Smoothed:
    """Exponentially smoothed operator payoffs and their relative version."""

    def __init__(self, K, beta):
        self.K, self.beta = K, beta
        self.u = np.zeros(K); self._seen = np.zeros(K, bool)

    def observe(self, g, counts):
        used = counts > 0
        first = used & ~self._seen
        self.u[first] = g[first]
        rest = used & self._seen
        self.u[rest] = (1 - self.beta) * self.u[rest] + self.beta * g[rest]
        self._seen |= used
        m = self.u.max()
        return self.u / m if m > 1e-300 else np.zeros(self.K)


def _entropy(p):
    return float(-(p * np.log(p + 1e-300)).sum())


class FixedShareHedge:
    name = "ZS1"

    def __init__(self, n_ops, eta=1.0, alpha=0.02, beta=0.1, p_min=0.02):
        self.K, self.eta, self.alpha, self.p_min = n_ops, eta, alpha, p_min
        self.sm = _Smoothed(n_ops, beta)
        self.w = np.full(n_ops, 1.0 / n_ops); self.t = 0; self.gap = 0.0

    def probabilities(self):
        return self.p_min + (1 - self.K * self.p_min) * self.w

    def update(self, g, counts):
        pi = self.sm.observe(g, counts); self.t += 1
        eta_t = self.eta * np.sqrt(8.0 * np.log(self.K) / self.t)           # anytime Hedge learning rate
        w = self.w * np.exp(eta_t * (pi - pi.max()))
        w /= w.sum()
        self.gap = float(pi.max() - w @ pi)                                  # per-round regret vs the best operator
        self.w = (1 - self.alpha) * w + self.alpha / self.K                  # fixed share: keeps tracking possible

    def entropy(self):
        return _entropy(self.probabilities())


class PortfolioHedge:
    name = "ZS2"

    def __init__(self, mixes, eta=1.0, alpha=0.02, beta=0.1, p_min=0.02):
        self.M = np.asarray(mixes, float); self.M /= self.M.sum(1, keepdims=True)     # (S, K)
        self.S, self.K = self.M.shape
        self.eta, self.alpha, self.p_min = eta, alpha, p_min
        self.sm = _Smoothed(self.K, beta)
        self.v = np.full(self.S, 1.0 / self.S); self.t = 0; self.gap = 0.0

    def probabilities(self):
        x = self.v @ self.M
        return self.p_min + (1 - self.K * self.p_min) * x

    def update(self, g, counts):
        pi = self.sm.observe(g, counts); self.t += 1
        rho = self.M @ pi                                                   # expected relative payoff of each profile
        eta_t = self.eta * np.sqrt(8.0 * np.log(max(self.S, 2)) / self.t)
        v = self.v * np.exp(eta_t * (rho - rho.max()))
        v /= v.sum()
        self.gap = float(rho.max() - v @ rho)
        self.v = (1 - self.alpha) * v + self.alpha / self.S

    def entropy(self):
        return _entropy(self.probabilities())


class MinimaxWindows:
    name = "ZS3"

    def __init__(self, n_ops, n_windows=4, window_len=25, period=5, p_min=0.02, mix=0.5):
        self.K, self.W, self.L, self.period, self.p_min, self.mix = n_ops, n_windows, window_len, period, p_min, mix
        self.cols = []                                                      # completed windows (relative payoffs)
        self.acc = np.zeros(n_ops); self.cnt = np.zeros(n_ops); self.gens = 0
        self.x = np.full(n_ops, 1.0 / n_ops); self.gap = 0.0; self.value = 0.0

    def probabilities(self):
        return self.p_min + (1 - self.K * self.p_min) * self.x

    def _solve(self):
        A = np.stack(self.cols, axis=1)                                     # (K, W) payoffs of the optimizer
        from scipy.optimize import linprog
        K, W = A.shape
        result = linprog(
            np.r_[np.zeros(K), -1.0],
            A_ub=np.c_[-A.T, np.ones(W)],
            b_ub=np.zeros(W),
            A_eq=np.r_[np.ones(K), 0.0][None, :],
            b_eq=np.array([1.0]),
            bounds=[(0.0, None)] * K + [(None, None)],
            method="highs",
        )
        if not result.success:
            return np.full(K, 1.0 / K)
        x = result.x[:K]
        x /= x.sum()
        self.value = float((x @ A).min())
        y = np.full(W, 1.0 / W)
        self.gap = float((A @ y).max() - self.value)
        return x

    def update(self, g, counts):
        used = counts > 0
        self.acc[used] += g[used]; self.cnt[used] += 1; self.gens += 1
        if self.gens % self.L == 0:
            col = np.where(self.cnt > 0, self.acc / np.maximum(self.cnt, 1), 0.0)
            m = col.max()
            self.cols.append(col / m if m > 1e-300 else col)
            self.cols = self.cols[-self.W:]
            self.acc[:] = 0.0; self.cnt[:] = 0.0
        if self.cols and self.gens % self.period == 0:
            target = self._solve()
            self.x = (1 - self.mix) * self.x + self.mix * target            # smoothed move towards the maximin mixture

    def entropy(self):
        return _entropy(self.probabilities())

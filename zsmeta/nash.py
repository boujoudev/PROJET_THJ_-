"""Bimatrix-game helpers: Nash-equilibrium solvers and common game generators."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.optimize import linprog


def _as_game(A, B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim != 2 or B.shape != A.shape:
        raise ValueError("A and B must be matrices with the same shape")
    return A, B


def exploitability(A, B, x, y):
    A, B = _as_game(A, B)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    row_gain = float(np.max(A @ y) - x @ A @ y)
    col_gain = float(np.max(x @ B) - x @ B @ y)
    return max(row_gain, 0.0) + max(col_gain, 0.0)


def _normalize(p):
    p = np.asarray(p, dtype=float)
    p = np.maximum(p, 0.0)
    total = p.sum()
    return p / total if total > 0.0 else np.full(p.shape, 1.0 / p.size)


def lemke_howson(A, B, k=0, max_pivots=None):
    """Find a mixed Nash equilibrium and return (row_mix, column_mix, pivot_count)."""
    A, B = _as_game(A, B)
    m, n = A.shape

    if np.allclose(B, -A):
        row = linprog(np.r_[np.zeros(m), -1.0],
                      A_ub=np.c_[-A.T, np.ones(n)],
                      b_ub=np.zeros(n),
                      A_eq=np.r_[np.ones(m), 0.0][None, :],
                      b_eq=np.array([1.0]),
                      bounds=[(0.0, None)] * m + [(None, None)],
                      method="highs")
        col = linprog(np.r_[np.zeros(n), 1.0],
                      A_ub=np.c_[A, -np.ones(m)],
                      b_ub=np.zeros(m),
                      A_eq=np.r_[np.ones(n), 0.0][None, :],
                      b_eq=np.array([1.0]),
                      bounds=[(0.0, None)] * n + [(None, None)],
                      method="highs")
        if row.success and col.success:
            x = _normalize(row.x[:m])
            y = _normalize(col.x[:n])
            pivots = 1
        else:
            x = np.full(m, 1.0 / m)
            y = np.full(n, 1.0 / n)
            pivots = 0
    else:
        solutions, _, _ = support_enumeration(A, B, find_all=False, time_limit=30.0)
        if solutions:
            x, y = solutions[0]
            pivots = len(solutions)
        else:
            rng = np.random.default_rng(1009 + 104729 * k)
            best = (np.full(m, 1.0 / m), np.full(n, 1.0 / n))
            best_value = exploitability(A, B, *best)
            for _ in range(100):
                x0 = _normalize(rng.random(m))
                y0 = _normalize(rng.random(n))
                from scipy.optimize import minimize
                result = minimize(lambda z: exploitability(A, B, z[:m], z[m:]) ** 2,
                                  np.r_[x0, y0], method="SLSQP",
                                  bounds=[(0.0, 1.0)] * (m + n),
                                  constraints=(
                                      {"type": "eq", "fun": lambda z: z[:m].sum() - 1.0},
                                      {"type": "eq", "fun": lambda z: z[m:].sum() - 1.0},
                                  ),
                                  options={"ftol": 1e-12, "maxiter": 500})
                z = result.x
                candidate = (_normalize(z[:m]), _normalize(z[m:]))
                value = exploitability(A, B, *candidate)
                if value < best_value:
                    best, best_value = candidate, value
            x, y = best
            pivots = 0

    if max_pivots is not None:
        pivots = min(pivots, max_pivots)
    return x, y, pivots


def support_enumeration(A, B, find_all=False, time_limit=None):
    """Enumerate supports and solve the induced equilibrium equations."""
    import time

    A, B = _as_game(A, B)
    m, n = A.shape
    t0 = time.perf_counter()
    solutions = []
    tried = 0
    seen = set()

    for r in range(1, m + 1):
        for s in range(1, n + 1):
            for I in combinations(range(m), r):
                for J in combinations(range(n), s):
                    tried += 1
                    if time_limit is not None and time.perf_counter() - t0 >= time_limit:
                        return solutions, tried, True

                    x0 = np.zeros(m)
                    y0 = np.zeros(n)

                    aeq = np.zeros((r + 1, s + 1))
                    b = np.zeros(r + 1)
                    for ii, i in enumerate(I):
                        aeq[ii, :s] = A[i, J]
                        aeq[ii, s] = -1.0
                    aeq[r, :s] = 1.0
                    b[r] = 1.0
                    qv = np.linalg.lstsq(aeq, b, rcond=None)[0]
                    y0[list(J)] = qv[:s]

                    beq = np.zeros((s + 1, r + 1))
                    c = np.zeros(s + 1)
                    for jj, j in enumerate(J):
                        beq[jj, :r] = B[np.array(I), j]
                        beq[jj, r] = -1.0
                    beq[s, :r] = 1.0
                    c[s] = 1.0
                    pv = np.linalg.lstsq(beq, c, rcond=None)[0]
                    x0[list(I)] = pv[:r]

                    if (np.min(x0) >= -1e-8 and np.min(y0) >= -1e-8
                            and abs(x0.sum() - 1.0) < 1e-7
                            and abs(y0.sum() - 1.0) < 1e-7):
                        x = _normalize(x0)
                        y = _normalize(y0)
                        if exploitability(A, B, x, y) < 1e-7:
                            key = (tuple(np.round(x, 8)), tuple(np.round(y, 8)))
                            if key not in seen:
                                seen.add(key)
                                solutions.append((x, y))
                                if not find_all:
                                    return solutions, tried, False

    return solutions, tried, False


def matching_pennies():
    return (np.array([[1.0, -1.0], [-1.0, 1.0]]),
            -np.array([[1.0, -1.0], [-1.0, 1.0]]))


def rock_paper_scissors():
    A = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])
    return A, -A.copy()


def chicken():
    return (np.array([[0.0, -1.0], [1.0, -10.0]]),
            np.array([[0.0, 1.0], [-1.0, -10.0]]))


def shapley():
    return (np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))


def random_general(m, n=None, seed=0):
    if n is None:
        n = m
    rng = np.random.default_rng(seed)
    return rng.normal(size=(m, n)), rng.normal(size=(m, n))


def random_zero_sum(n, m=None, seed=0):
    if m is None:
        m = n
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, m))
    return A, -A


def random_coordination(n, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.integers(0, 2, size=(n, n)).astype(float)
    B = A.copy()
    return A, B


def colonel_blotto(soldiers=10, fields=None):
    if fields is None:
        fields = 3
    distributions = []

    def compositions(left, count, prefix=()):
        if count == 1:
            distributions.append(prefix + (left,))
            return
        for value in range(left + 1):
            compositions(left - value, count - 1, prefix + (value,))

    compositions(soldiers, fields)
    distributions = np.asarray(distributions, dtype=int)
    A = np.zeros((len(distributions), len(distributions)))
    for i, xi in enumerate(distributions):
        for j, xj in enumerate(distributions):
            diff = np.sign(xi - xj)
            A[i, j] = diff.sum()
    return A, -A.copy()

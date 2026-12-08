"""Known bimatrix games (A = row player's payoffs, B = column player's) and the exploitability metric."""
from __future__ import annotations
import itertools
import numpy as np


def exploitability(A, B, x, y):
    """Total gain available by deviating to a best response (0 <=> Nash equilibrium)."""
    return float((A @ y).max() - x @ A @ y + (x @ B).max() - x @ B @ y)


def random_general(m, n=None, seed=0):                       # GAMUT "RandomGame"-like: i.i.d. payoffs
    rng = np.random.default_rng(seed); n = n or m
    return rng.uniform(0, 1, (m, n)), rng.uniform(0, 1, (m, n))


def random_zero_sum(m, n=None, seed=0):
    rng = np.random.default_rng(seed); n = n or m
    A = rng.uniform(-1, 1, (m, n)); return A, -A


def random_coordination(m, seed=0):                          # identical interests: potential game
    rng = np.random.default_rng(seed); A = rng.uniform(0, 1, (m, m)); return A, A.copy()


def matching_pennies():
    A = np.array([[1.0, -1.0], [-1.0, 1.0]]); return A, -A


def rock_paper_scissors():
    A = np.array([[0.0, -1, 1], [1, 0, -1], [-1, 1, 0]]); return A, -A


def chicken():
    A = np.array([[0.0, -1], [1, -10]]); return A, A.T.copy()


def shapley():
    """Shapley's 3x3 game: unique mixed equilibrium (uniform); fictitious play does not converge."""
    A = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]]); B = np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])
    return A, B


def colonel_blotto(soldiers, fields=3):
    """Zero-sum Colonel Blotto: each player splits `soldiers` over `fields`; a field is won by the larger allocation.
    payoff = (fields won) - (fields lost). Number of pure strategies = C(soldiers + fields - 1, fields - 1)."""
    acts = [a for a in itertools.product(range(soldiers + 1), repeat=fields) if sum(a) == soldiers]
    P = np.array(acts)
    A = np.sign(P[:, None, :] - P[None, :, :]).sum(-1).astype(float)
    return A, -A

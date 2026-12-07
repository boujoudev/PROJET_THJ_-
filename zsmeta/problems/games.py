"""
Family 4: GAME-THEORETIC problems solved by the operator-game GA  (metaheuristic FOR game theory).

 * NashGameProblem     : mixed-strategy Nash equilibrium of an N-player matrix game.
                         genome = logits (one block per player) -> softmax;  fitness = exploitability (0 <=> Nash)
 * CournotGameProblem  : Cournot oligopoly with N firms, linear demand, exact equilibrium known.
                         genome = quantities;  fitness = exploitability
 * IPDGameProblem      : best memory-one strategy of the iterated Prisoner's Dilemma against a fixed pool of opponents.
                         genome = 5 logits -> sigmoid probabilities;  fitness = -mean payoff (exact Markov-chain payoff)

All use the same continuous operators as family 1, plus (for Nash and Cournot) a game-specific operator:
the BEST-RESPONSE STEP  x <- (1 - a) x + a BR(x), a log-uniform in [0.01, 0.5] (damped best-response dynamics,
the textbook adjustment process of game theory). The operator-game must discover whether it is worth using.
Evaluation is vectorised over the whole population (one call per generation).
"""
from __future__ import annotations
import numpy as np
from .base import Problem, Operator
from .continuous import _blx, _sbx, _de_rand1, _de_ctb1, _gauss


def _softmax_rows(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _step_sizes(m, rng):
    return np.exp(rng.uniform(np.log(0.01), np.log(0.5), (m, 1)))


def _generic_operators():
    return [Operator("BLX-0.5", "crossover", _blx), Operator("SBX", "crossover", _sbx),
            Operator("DE/rand/1", "de", _de_rand1), Operator("DE/current-to-best/1", "de", _de_ctb1),
            Operator("Gauss-large", "mutation", _gauss(0.10, 0.10)), Operator("Gauss-small", "mutation", _gauss(0.005, 0.10))]


# ======================================================================================= Nash
def rock_paper_scissors():
    A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], float)
    return np.stack([A, -A])


def chicken():
    A = np.array([[0, -1], [1, -10]], float)
    return np.stack([A, A.T])


def random_game(n_players, n_actions, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-10, 10, (n_players,) + (n_actions,) * n_players)


class NashGameProblem(Problem):
    family = "games"
    pop_size = 100

    def __init__(self, payoffs, name, budget=100_000, with_br=True):
        self.U = np.asarray(payoffs, float)
        self.n_players = self.U.shape[0]
        assert self.n_players in (2, 3), "vectorised evaluation implemented for 2 and 3 players"
        self.sizes = list(self.U.shape[1:])
        self._off = np.cumsum([0] + self.sizes)
        self.dim = int(sum(self.sizes))
        self.name, self.budget = name, budget
        self.lo, self.hi, self.span = -20.0, 20.0, 6.0
        self.scale = float(np.ptp(self.U)) or 1.0
        self.target = 1e-5                                   # normalised exploitability
        ops = _generic_operators()
        if with_br:
            ops.append(Operator("Best-response step", "mutation", _nash_br))
        self.operators = ops
        self.classic_mix = {0: 0.8, 5: 0.2}

    # --- helpers
    def decode(self, pop):
        return [_softmax_rows(pop[:, self._off[i]:self._off[i + 1]]) for i in range(self.n_players)]

    def action_values(self, probs):
        U, p = self.U, probs
        if self.n_players == 2:
            return [p[1] @ U[0].T, p[0] @ U[1]]
        return [np.einsum("ijk,mj,mk->mi", U[0], p[1], p[2]), np.einsum("ijk,mi,mk->mj", U[1], p[0], p[2]),
                np.einsum("ijk,mi,mj->mk", U[2], p[0], p[1])]

    # --- Problem interface
    def init_population(self, n, rng):
        return rng.uniform(-3.0, 3.0, (n, self.dim))

    def repair(self, children):
        return np.clip(children, self.lo, self.hi)

    def evaluate(self, pop):
        probs = self.decode(pop)
        vals = self.action_values(probs)
        return np.maximum(sum(v.max(1) - (p * v).sum(1) for v, p in zip(vals, probs)), 0.0)

    def error(self, best_fitness):
        return best_fitness / self.scale


def _nash_br(P, pop, fit, a, b, rng):
    x = pop[a]
    probs = P.decode(x)
    vals = P.action_values(probs)
    alpha = _step_sizes(len(a), rng)
    out = np.empty_like(x)
    for i, (p, v) in enumerate(zip(probs, vals)):
        br = np.zeros_like(p)
        br[np.arange(len(p)), v.argmax(1)] = 1.0
        out[:, P._off[i]:P._off[i + 1]] = np.log((1 - alpha) * p + alpha * br + 1e-12)
    return out


# ===================================================================================== Cournot
class CournotGameProblem(Problem):
    family = "games"
    pop_size = 100

    def __init__(self, n_firms, a=100.0, b=1.0, c=10.0, budget=200_000, with_br=True):
        self.n, self.a, self.b, self.c = n_firms, a, b, c
        self.dim, self.budget = n_firms, budget
        self.name = f"cournot-{n_firms}"
        self.lo, self.hi = 0.0, a / b
        self.init_hi = a / (b * n_firms)
        self.span = self.init_hi                              # domain scale used by Gaussian mutations
        self.scale = a * a / (4 * b)                          # monopoly profit
        self.q_star = (a - c) / (b * (n_firms + 1))           # exact equilibrium (identical firms)
        self.target = 1e-5
        ops = _generic_operators()
        if with_br:
            ops.append(Operator("Best-response step", "mutation", _cournot_br))
        self.operators = ops
        self.classic_mix = {0: 0.8, 5: 0.2}

    def init_population(self, n, rng):
        return rng.uniform(0.0, self.init_hi, (n, self.dim))

    def repair(self, children):
        return np.clip(children, self.lo, self.hi)

    def best_response(self, q):
        others = q.sum(axis=1, keepdims=True) - q
        return np.maximum(0.0, (self.a - self.b * others - self.c) / (2 * self.b))

    def profit(self, q):
        Q = q.sum(axis=1, keepdims=True)
        return np.maximum(self.a - self.b * Q, 0.0) * q - self.c * q

    def evaluate(self, pop):
        q = pop
        others = q.sum(axis=1, keepdims=True) - q
        br = self.best_response(q)
        profit_br = np.maximum(self.a - self.b * (others + br), 0.0) * br - self.c * br
        return np.maximum((profit_br - self.profit(q)).sum(axis=1), 0.0)

    def error(self, best_fitness):
        return best_fitness / self.scale


def _cournot_br(P, pop, fit, a, b, rng):
    q = pop[a]
    alpha = _step_sizes(len(a), rng)
    return (1 - alpha) * q + alpha * P.best_response(q)


# ========================================================================================= IPD
_U1 = np.array([3.0, 0.0, 5.0, 1.0])       # payoffs of player A in outcomes CC, CD, DC, DD
_PERM = [0, 2, 1, 3]
_POOL = {"ALLC": [1, 1, 1, 1, 1], "ALLD": [0, 0, 0, 0, 0], "TFT": [1, 1, 0, 1, 0],
         "WSLS": [1, 1, 0, 0, 1], "GRIM": [1, 1, 0, 0, 0], "RANDOM": [.5, .5, .5, .5, .5]}


def ipd_payoff(A, pool, delta=0.99):
    """Exact expected discounted average payoff of each row of A (m,5) against each strategy of pool (k,5)."""
    A = np.atleast_2d(A); pool = np.atleast_2d(pool)
    a = A[:, None, 1:]                                         # (m,1,4)
    b = pool[:, 1:][:, _PERM][None]                            # (1,k,4)
    a, b = np.broadcast_arrays(a, b)
    trans = np.stack([a * b, a * (1 - b), (1 - a) * b, (1 - a) * (1 - b)], -1)      # (m,k,4,4)
    p0a, p0b = np.broadcast_arrays(A[:, None, 0], pool[None, :, 0])
    mu0 = np.stack([p0a * p0b, p0a * (1 - p0b), (1 - p0a) * p0b, (1 - p0a) * (1 - p0b)], -1)
    w = np.linalg.solve(np.eye(4) - delta * trans, np.broadcast_to(_U1, a.shape)[..., None])[..., 0]
    return (1 - delta) * (mu0 * w).sum(-1)


class IPDGameProblem(Problem):
    family = "games"
    pop_size = 100

    def __init__(self, budget=30_000, delta=0.99):
        self.pool = np.array(list(_POOL.values()), float)
        self.delta, self.budget = delta, budget
        self.name = "ipd-vs-pool"
        self.dim, self.lo, self.hi, self.span = 5, -12.0, 12.0, 6.0
        self.scale = 5.0
        self.opt = float(ipd_payoff(np.array(_POOL["GRIM"]), self.pool, delta).mean())   # best known (Grim Trigger)
        self.target = 0.01                                    # payoff gap to the best known strategy
        self.operators = _generic_operators()
        self.classic_mix = {0: 0.8, 5: 0.2}

    def init_population(self, n, rng):
        return rng.uniform(-3.0, 3.0, (n, self.dim))

    def repair(self, children):
        return np.clip(children, self.lo, self.hi)

    def evaluate(self, pop):
        s = 1.0 / (1.0 + np.exp(-pop))
        return -ipd_payoff(s, self.pool, self.delta).mean(axis=1)

    def error(self, best_fitness):                            # payoff gap to the best known strategy
        return self.opt + best_fitness

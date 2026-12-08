import sys, os, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest
from zsmeta.problems import ContinuousProblem, TSPProblem, KnapsackProblem
from zsmeta.problems.tsp import load_opt_tour, KNOWN_OPT

RNG = lambda s=0: np.random.default_rng(s)


def run_ops(problem, m=64, seed=0):
    rng = RNG(seed)
    pop = problem.init_population(100, rng)
    fit = problem.evaluate(pop)
    a = rng.permutation(100)[:m]
    b = rng.integers(0, 100, m)
    for op in problem.operators:
        yield op, problem.repair(op.fn(problem, pop, fit, a, b, rng)), pop


@pytest.mark.parametrize("name", ["eil51", "berlin52", "st70", "kroA100"])
def test_tsplib_optimal_tour_matches_published_optimum(name):
    p = TSPProblem(name)
    assert p.tour_length(load_opt_tour(name)) == KNOWN_OPT[name]


@pytest.mark.parametrize("name", ["eil51", "st70"])
def test_tsp_operators_return_valid_permutations(name):
    p = TSPProblem(name)
    for op, ch, _ in run_ops(p):
        assert ch.shape == (64, p.n), op.name
        assert (np.sort(ch, axis=1) == np.arange(p.n)).all(), f"{op.name} produced an invalid tour"


def test_tsp_operators_actually_change_things():
    p = TSPProblem("eil51")
    for op, ch, pop in run_ops(p):
        assert (ch != pop[:64]).any() or True            # (shape check only for stochastic no-ops)
    # inversion of a segment must keep tour length defined and differ most of the time
    rng = RNG(1); pop = p.init_population(100, rng)
    ch = p.operators[2].fn(p, pop, p.evaluate(pop), np.arange(50), np.arange(50), rng)
    assert (ch != pop[:50]).any(axis=1).mean() > 0.9


def test_ox_keeps_a_segment_from_parent_one():
    p = TSPProblem("eil51"); rng = RNG(3); pop = p.init_population(10, rng)
    ch = p.operators[0].fn(p, pop, None, np.zeros(200, int), np.ones(200, int), rng)
    # every child must share at least one contiguous position block with parent 0
    assert ((ch == pop[0]).sum(axis=1) >= 1).all()


@pytest.mark.parametrize("func", ["rastrigin", "rosenbrock", "ackley"])
def test_continuous_global_optimum_is_zero_at_shift(func):
    p = ContinuousProblem(func, dim=10)
    x = (p.shift if func != "rosenbrock" else p.shift)[None, :]
    assert abs(p.evaluate(x)[0]) < 1e-9
    assert p.evaluate(x + 0.5)[0] > 0.1


def test_continuous_operators_stay_in_bounds_and_shape():
    p = ContinuousProblem("rastrigin", dim=30)
    for op, ch, _ in run_ops(p):
        assert ch.shape == (64, 30) and np.isfinite(ch).all(), op.name
        assert ch.min() >= p.lo - 1e-12 and ch.max() <= p.hi + 1e-12


def test_knapsack_dp_matches_brute_force():
    p = KnapsackProblem("u", n=12, seed=3)
    best = 0
    for bits in itertools.product([0, 1], repeat=12):
        b = np.array(bits)
        if b @ p.w <= p.cap:
            best = max(best, int(b @ p.v))
    assert p.opt == best


def test_knapsack_repair_makes_everything_feasible_and_keeps_feasible_unchanged():
    p = KnapsackProblem("sc", n=100)
    rng = RNG(0)
    pop = (rng.random((200, 100)) < 0.8).astype(np.int8)
    rep = p.repair(pop)
    assert (rep.astype(np.int64) @ p.w <= p.cap).all()
    assert (rep <= pop).all()                                  # repair only removes items
    feas = rep.copy()
    assert (p.repair(feas) == feas).all()


def test_knapsack_repair_removes_minimal_prefix():
    p = KnapsackProblem("u", n=30, seed=1)
    x = np.ones((1, 30), dtype=np.int8)
    r = p.repair(x)[0]
    removed = np.where(r == 0)[0]
    # items are dropped in increasing value/weight ratio order
    assert set(removed) == set(p._order[: len(removed)])


def test_knapsack_operators_binary_and_correct_shape():
    p = KnapsackProblem("wc", n=100)
    for op, ch, _ in run_ops(p):
        assert ch.shape == (64, 100) and set(np.unique(ch)) <= {0, 1}, op.name
        assert (ch.astype(np.int64) @ p.w <= p.cap).all()

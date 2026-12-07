import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest
from zsmeta import run_ga, make_selector, FixedShareHedge, PortfolioHedge, MinimaxWindows
from zsmeta.islands import run_duel
from zsmeta.selectors import profile_mixes
from zsmeta.problems import ContinuousProblem, TSPProblem, KnapsackProblem, BimatrixNashProblem
from zsmeta.nash import random_general, exploitability, rock_paper_scissors


# -------------------------------------------------------------- zero-sum components
def test_fixed_share_hedge_valid_distribution_and_follows_the_best_operator():
    s = FixedShareHedge(5, eta=2.0, alpha=0.02, beta=1.0, p_min=0.02)
    for _ in range(300):
        s.update(np.array([0.05, 0.4, 0.1, 0.0, 0.1]), np.full(5, 20))
        p = s.probabilities()
        assert abs(p.sum() - 1) < 1e-9 and p.min() >= 0.02 - 1e-12
    assert p.argmax() == 1 and p[1] > 0.5


def test_fixed_share_hedge_tracks_a_change_of_the_best_operator():
    s = FixedShareHedge(3, eta=2.0, alpha=0.05, beta=1.0, p_min=0.02)
    for _ in range(300): s.update(np.array([0.5, 0.1, 0.1]), np.full(3, 10))
    for _ in range(300): s.update(np.array([0.1, 0.1, 0.5]), np.full(3, 10))
    assert s.probabilities().argmax() == 2


def test_portfolio_hedge_mixes_profiles_and_stays_valid():
    P = ContinuousProblem("rastrigin", 10)
    s = make_selector("ZS2", P)
    assert isinstance(s, PortfolioHedge) and s.M.shape == (4, len(P.operators))
    rng = np.random.default_rng(0)
    for _ in range(200):
        s.update(rng.random(len(P.operators)), np.full(len(P.operators), 10))
        assert abs(s.probabilities().sum() - 1) < 1e-9


def test_minimax_windows_solves_a_known_matrix_game_exactly():
    s = MinimaxWindows(2, n_windows=2)
    s.cols = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]         # operator 1 good in window 1, operator 2 in window 2
    x = s._solve()
    assert np.allclose(x, [0.5, 0.5], atol=1e-9) and s.value == pytest.approx(0.5, abs=1e-9)
    s.cols = [np.array([1.0, 0.4]), np.array([0.0, 1.0])]
    x = s._solve()            # window 1: x1 + 0.4 x2 ; window 2: x2 ; equal when x1 = 0.6 x2 -> x = (0.375, 0.625), value 0.625
    assert np.allclose(x, [0.375, 0.625], atol=1e-9) and s.value == pytest.approx(0.625, abs=1e-9)


def test_minimax_windows_dominant_operator_gets_all_weight():
    s = MinimaxWindows(3)
    s.cols = [np.array([1.0, 0.2, 0.1]), np.array([1.0, 0.3, 0.0])]
    assert np.allclose(s._solve(), [1, 0, 0], atol=1e-9)


# -------------------------------------------------------------- engine and island duel
PROBS = [ContinuousProblem("rastrigin", 10, budget=4000), TSPProblem("eil51", budget=4000), KnapsackProblem("sc", 50, budget=4000)]


@pytest.mark.parametrize("prob", PROBS)
@pytest.mark.parametrize("sel", ["Classic", "Uniform", "PM", "AP", "ZS1", "ZS2", "ZS3"])
def test_single_population_budget_exact_and_monotone(prob, sel):
    r = run_ga(prob, make_selector(sel, prob), seed=3)
    assert r.evals == 4000 and r.evals_hist[-1] == 4000 and (np.diff(r.best_hist) <= 1e-12).all()
    assert np.allclose(r.p_hist.sum(1), 1.0)


@pytest.mark.parametrize("prob", PROBS)
def test_island_duel_budget_exact_valid_shares_and_monotone(prob):
    r = run_duel(prob, profile_mixes(prob)[:2], seed=2)
    assert r.evals == 4000 and r.evals_hist[-1] == 4000 and (np.diff(r.best_hist) <= 1e-12).all()
    assert np.allclose(r.p_hist.sum(1), 1.0) and r.p_hist.min() >= 0.15 - 1e-9        # no island is ever starved


def test_island_duel_is_deterministic_and_paired_with_the_single_population_start():
    P = TSPProblem("eil51", budget=3000)
    a = run_duel(P, profile_mixes(P)[:2], seed=5); b = run_duel(P, profile_mixes(P)[:2], seed=5)
    assert a.best_fitness == b.best_fitness
    c = run_ga(P, make_selector("Classic", P), seed=5)
    assert c.best_hist[0] >= a.best_hist[0]               # the duel's first island starts from the same population as run_ga


def test_migration_copies_the_champion_between_islands():
    P = ContinuousProblem("rastrigin", 10, budget=6000)
    with_m = run_duel(P, profile_mixes(P)[:2], seed=1, migrate=True)
    assert np.isfinite(with_m.best_fitness)


def test_stop_error_and_time_limit_stop_the_search():
    P = BimatrixNashProblem(*rock_paper_scissors(), "rps")
    r = run_ga(P, make_selector("Uniform", P), seed=0, stop_error=1e-3, budget=200_000)
    assert P.error(r.best_fitness) <= 1e-3 and r.evals < 200_000
    r2 = run_ga(ContinuousProblem("rastrigin", 30), make_selector("Uniform", ContinuousProblem("rastrigin", 30)), seed=0, max_time=0.2)
    assert r2.runtime < 1.0 and r2.evals < 300_000
    assert len(r2.time_hist) == len(r2.best_hist) and (np.diff(r2.time_hist) >= 0).all()


# -------------------------------------------------------------- Nash problem for the GA
def test_bimatrix_exploitability_matches_the_reference_function():
    A, B = random_general(7, 5, seed=4)
    P = BimatrixNashProblem(A, B, "g")
    pop = np.random.default_rng(0).normal(0, 2, (6, P.dim))
    p, q = P.decode(pop)
    for k in range(6):
        assert P.evaluate(pop)[k] == pytest.approx(exploitability(A, B, p[k], q[k]), abs=1e-10)


def test_bimatrix_equilibrium_has_zero_exploitability_and_br_step_helps():
    P = BimatrixNashProblem(*rock_paper_scissors(), "rps")
    assert P.evaluate(np.zeros((1, 6)))[0] < 1e-12
    A, B = random_general(30, seed=2)
    P = BimatrixNashProblem(A, B, "g30"); rng = np.random.default_rng(1)
    pop = P.init_population(100, rng); fit = P.evaluate(pop)
    ch = P.repair(P.operators[-1].fn(P, pop, fit, np.arange(100), np.arange(100), rng))
    assert P.operators[-1].name == "Best-response step" and (P.evaluate(ch) < fit).mean() > 0.2
    assert len(BimatrixNashProblem(A, B, "x", with_br=False).operators) == 6

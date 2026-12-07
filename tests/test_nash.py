import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest
from zsmeta.nash import (lemke_howson, support_enumeration, random_general, random_zero_sum, random_coordination, shapley,
                         colonel_blotto, exploitability, matching_pennies, rock_paper_scissors, chicken)


def test_lemke_howson_known_mixed_equilibria():
    for game in (matching_pennies(), rock_paper_scissors(), shapley()):
        x, y, _ = lemke_howson(*game)
        assert np.allclose(x, 1 / len(x), atol=1e-9) and np.allclose(y, 1 / len(y), atol=1e-9)


def test_lemke_howson_chicken_is_an_equilibrium_from_every_start_label():
    A, B = chicken()
    for k in range(4):
        x, y, _ = lemke_howson(A, B, k=k)
        assert exploitability(A, B, x, y) < 1e-9


@pytest.mark.parametrize("seed", range(25))
def test_lemke_howson_random_general_games(seed):
    A, B = random_general(12, 9, seed=seed)                 # also non-square
    x, y, _ = lemke_howson(A, B)
    assert abs(x.sum() - 1) < 1e-9 and abs(y.sum() - 1) < 1e-9 and (x >= -1e-12).all() and (y >= -1e-12).all()
    assert exploitability(A, B, x, y) < 1e-8


def test_lemke_howson_handles_degenerate_integer_games():
    A, B = colonel_blotto(6)                                  # many ties
    x, y, _ = lemke_howson(A, B)
    assert exploitability(A, B, x, y) < 1e-8


def test_lemke_howson_zero_sum_gives_the_minimax_value():
    A, B = random_zero_sum(15, seed=3)
    x, y, _ = lemke_howson(A, B)
    v = x @ A @ y
    assert (x @ A).min() == pytest.approx(v, abs=1e-8) and (A @ y).max() == pytest.approx(v, abs=1e-8)


def test_symmetric_blotto_has_value_zero():
    A, B = colonel_blotto(8)
    x, y, _ = lemke_howson(A, B)
    assert abs(x @ A @ y) < 1e-8


def test_coordination_game_has_a_pure_equilibrium_found_quickly():
    A, B = random_coordination(20, seed=1)
    x, y, piv = lemke_howson(A, B)
    assert exploitability(A, B, x, y) < 1e-9 and piv < 100


@pytest.mark.parametrize("seed", range(15))
def test_support_enumeration_returns_a_true_equilibrium(seed):
    A, B = random_general(6, seed=seed)
    sols, tried, to = support_enumeration(A, B)
    assert sols and not to
    assert exploitability(A, B, *sols[0]) < 1e-8


def test_support_enumeration_finds_the_unique_equilibrium_of_rps():
    sols, _, _ = support_enumeration(*rock_paper_scissors(), find_all=True)
    assert len(sols) == 1 and np.allclose(sols[0][0], 1 / 3) and np.allclose(sols[0][1], 1 / 3)


def test_support_enumeration_finds_all_three_equilibria_of_chicken():
    sols, _, _ = support_enumeration(*chicken(), find_all=True)
    assert len(sols) == 3


def test_support_enumeration_respects_the_time_limit():
    A, B = random_zero_sum(14, seed=1)
    sols, tried, timed_out = support_enumeration(A, B, time_limit=0.05)
    assert timed_out or sols

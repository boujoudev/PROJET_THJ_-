"""Shared experiment configuration: instances, algorithms, tuned parameters."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from zsmeta import run_ga, make_selector
from zsmeta.islands import run_duel
from zsmeta.selectors import profile_mixes
from zsmeta.problems import ContinuousProblem, TSPProblem, KnapsackProblem

RESULTS = os.path.join(ROOT, "results")
ALGS = ["Classic", "Uniform", "PM", "AP", "ZS", "ZSn"]
N_RUNS = 30
DEFAULTS = {"ZS1": {"eta": 1.0, "alpha": 0.02, "beta": 0.1, "p_min": 0.02}, "ZS2": {"eta": 1.0, "alpha": 0.02, "beta": 0.1, "p_min": 0.02},
            "ZS4": {"epoch": 10, "eta": 1.0, "alpha": 0.05, "a_min": 0.15},
            "ZS3": {"n_windows": 4, "window_len": 25, "period": 5, "p_min": 0.02, "mix": 0.5},
            "PM": {"alpha": 0.3, "p_min": 0.02},
            "AP": {"alpha": 0.3, "beta": 0.2, "p_min": 0.02}}


def test_instances():
    """The 10 instances of the final comparison (3 families)."""
    return [
        ("rastrigin", ContinuousProblem("rastrigin", 30, seed=0, budget=300_000)),
        ("rosenbrock", ContinuousProblem("rosenbrock", 30, seed=0, budget=300_000)),
        ("ackley", ContinuousProblem("ackley", 30, seed=0, budget=300_000)),
        ("eil51", TSPProblem("eil51", budget=200_000)),
        ("berlin52", TSPProblem("berlin52", budget=200_000)),
        ("st70", TSPProblem("st70", budget=200_000)),
        ("kroA100", TSPProblem("kroA100", budget=200_000)),
        ("kp-sc-100", KnapsackProblem("sc", 100, seed=0, budget=100_000)),
        ("kp-wc-250", KnapsackProblem("wc", 250, seed=0, budget=100_000)),
        ("kp-u-500", KnapsackProblem("u", 500, seed=0, budget=100_000)),
    ]


def tuning_instances():
    """Disjoint from the test set: other dimensions / sizes / shifts, and eil76 for the TSP."""
    return [
        ("rastrigin-20", ContinuousProblem("rastrigin", 20, seed=7, budget=100_000)),
        ("ackley-20", ContinuousProblem("ackley", 20, seed=7, budget=100_000)),
        ("rosenbrock-20", ContinuousProblem("rosenbrock", 20, seed=7, budget=100_000)),
        ("eil76", TSPProblem("eil76", budget=100_000)),
        ("kp-sc-150", KnapsackProblem("sc", 150, seed=7, budget=100_000)),
        ("kp-wc-150", KnapsackProblem("wc", 150, seed=7, budget=100_000)),
    ]


def tuned_params():
    path = os.path.join(RESULTS, "tuned_params.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return DEFAULTS


def build(alg, problem, params=None, **override):
    params = params or tuned_params()
    kw = dict(params.get(alg, {}))
    kw.update(override)
    return make_selector(alg, problem, **kw)


DUEL_VARIANTS = {   # name: (islands, kwargs of run_duel)
    "ZS": ("2", {}),                       # the chosen method (parameters: tuned_params.json["ZS4"])
    "ZSn": ("2", {"migrate": False}),      # ablation: no migration
    "ZS4": ("2", {}),
    "ZS4n": ("2", {"migrate": False}),
    "ZS4x3": ("3", {}),
    "ZS4e25": ("2", {"epoch": 25}),
}


def run_alg(alg, prob, seed, params=None, **kw):
    """Run any algorithm of the study (single-population GA with a plug-in rule, or an island duel)."""
    params = params or {**DEFAULTS, **tuned_params()}
    if alg in DUEL_VARIANTS:
        n_isl, extra = DUEL_VARIANTS[alg]
        mixes = profile_mixes(prob)                      # [classic, uniform, crossovers only, mutations only]
        mixes = mixes[:2] if n_isl == "2" else [mixes[0], mixes[1], mixes[3]]
        cfg = {**params.get("ZS4", {}), **extra}
        return run_duel(prob, mixes, seed=seed, init_seed=seed, **cfg, **kw)
    return run_ga(prob, make_selector(alg, prob, **params.get(alg, {})), seed=seed, init_seed=seed, **kw)

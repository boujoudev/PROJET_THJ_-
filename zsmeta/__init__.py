"""zsmeta: a genetic algorithm whose operator allocation is a zero-sum game.   Core: standard library + NumPy only."""
from .engine import run_ga, RunResult
from .selectors import (FixedSelector, ProbabilityMatching, AdaptivePursuit, make_selector)
from .zerosum import FixedShareHedge, PortfolioHedge, MinimaxWindows

__all__ = ["run_ga", "RunResult", "FixedSelector", "ProbabilityMatching", "AdaptivePursuit", "make_selector",
           "FixedShareHedge", "PortfolioHedge", "MinimaxWindows"]

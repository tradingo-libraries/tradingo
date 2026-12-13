"""In-sample research loop: a fixed evaluator that agent iterations are scored by.

See ``loop.py`` for the workdir layout and ``templates/program.md`` for the agent's
instructions.
"""

from .data import G10_PAIRS, Panel, build_panel, load_panel
from .evaluate import CostModel, EvaluationError, Result, backtest, evaluate
from .loop import LoopConfig, Workdir, init_workdir

__all__ = [
    "G10_PAIRS",
    "CostModel",
    "EvaluationError",
    "LoopConfig",
    "Panel",
    "Result",
    "Workdir",
    "backtest",
    "build_panel",
    "evaluate",
    "init_workdir",
    "load_panel",
]

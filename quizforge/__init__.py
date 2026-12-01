"""QuizForge — a governed squad of agents that turns raw lesson material
into a classroom-ready quiz pack.

Everything is extractive and deterministic: no external models, no network,
Python 3 standard library only. A safety Governor supervises every stage.
"""

from .pipeline import run_pipeline

__all__ = ["run_pipeline"]
__version__ = "1.0.0"

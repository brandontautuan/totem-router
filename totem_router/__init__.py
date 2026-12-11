"""Totem Router: pick the right agent for a task, or abstain, in one forward pass of a fine-tuned Qwen3-8B."""
from .encoding import INSTR, MAX_CANDIDATES, SYMBOLS
from .router import DEFAULT_ADAPTER, DEFAULT_BASE, KINDS, Decision, Router, validate

__all__ = ["Router", "Decision", "validate", "DEFAULT_ADAPTER", "DEFAULT_BASE", "KINDS", "INSTR", "SYMBOLS", "MAX_CANDIDATES"]
__version__ = "1.0.0"

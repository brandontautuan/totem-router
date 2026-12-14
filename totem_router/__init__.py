"""Totem Router: pick the right agent for a task, or abstain, in one forward pass of a fine-tuned Qwen3-8B."""
from .encoding import INSTR, MAX_CANDIDATES, SYMBOLS
from .router import (DEFAULT_ADAPTER, DEFAULT_ADAPTER_REVISION, DEFAULT_BASE, DEFAULT_BASE_REVISION, KINDS, Decision, Router,
                     resolve_revision, validate)

__all__ = ["Router", "Decision", "validate", "resolve_revision", "DEFAULT_ADAPTER", "DEFAULT_BASE", "DEFAULT_ADAPTER_REVISION",
           "DEFAULT_BASE_REVISION", "KINDS", "INSTR", "SYMBOLS", "MAX_CANDIDATES"]
__version__ = "1.0.0"

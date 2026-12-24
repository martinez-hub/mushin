"""Statistically rigorous evaluation of LLM systems: `compare_scores` compares
systems from their per-item scores, and `llm_judge` makes a judge LLM a metric."""
# ruff: noqa: E402 - the install-hint guard runs before the imports it protects

# Part of the optional evaluation layer — surface a clear install hint instead of
# a raw scipy/torchmetrics ImportError when the `eval` extra is missing.
from .._extras import require_eval as _require_eval

_require_eval(
    "mushin's LLM evaluation features require the optional 'eval' extra:\n\n"
    "    pip install mushin-py[eval]\n"
)

from ._compare import compare_scores
from ._judge import llm_judge

__all__ = ["compare_scores", "llm_judge"]

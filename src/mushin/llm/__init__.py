"""Reproducible, statistically-rigorous evaluation of LLM systems.

`compare_llms`, with the `System`, `Metric` and `Example` aliases that type its
arguments, is deprecated in 0.22 and removed in 0.23; `compare_scores` and
`llm_judge` stay."""
# ruff: noqa: E402 - the install-hint guard runs before the imports it protects

from typing import TYPE_CHECKING

# Part of the optional evaluation layer — surface a clear install hint instead of
# a raw scipy/torchmetrics ImportError when the `eval` extra is missing.
from .._extras import require_eval as _require_eval

_require_eval(
    "mushin's LLM evaluation features require the optional 'eval' extra:\n\n"
    "    pip install mushin-py[eval]\n"
)

from ._compare import compare_llms, compare_scores
from ._judge import llm_judge

if TYPE_CHECKING:
    # For type checkers and the API reference, which read the module without
    # running it; at runtime the aliases come through __getattr__ below.
    from ._types import Example, Metric, System  # noqa: F401

# The aliases that type compare_llms' arguments go with it in 0.23. Until then
# each still resolves, with a DeprecationWarning on every access: never cached
# in globals(), so a later access warns too, and kept out of __all__, so
# help(mushin.llm), dir() and a star-import do not read it and warn.
_GOING_WITH_COMPARE_LLMS = frozenset({"System", "Metric", "Example"})


def __getattr__(name: str):
    if name in _GOING_WITH_COMPARE_LLMS:
        from .. import _zen
        from . import _types

        _zen._warn_from_caller(
            f"mushin.llm.{name} is deprecated and will be removed in mushin "
            "0.23, with compare_llms, whose arguments it types.",
            DeprecationWarning,
        )
        return getattr(_types, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["compare_llms", "compare_scores", "llm_judge"]

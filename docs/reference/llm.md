# llm

Evaluation of LLM systems, built on `compare_methods` with an item-level
bootstrap on top; the [LLM evaluation guide](../guides/llm.md) walks through
it. Needs the `eval` extra.

`compare_llms`, with the three types below, is deprecated in 0.22 and removed
in 0.23: score each item yourself and compare the scores with
`compare_scores`, which stays, as does `llm_judge`. The guide's
[Moving off compare_llms](../guides/llm.md#moving-off-compare_llms) shows how.

## Types

The shapes `compare_llms` accepts for its systems, examples and metrics, and
`llm_judge` returns a `Metric`. The signatures below spell them as `Any`, so
any callable or mapping of the right shape passes. Each name warns when read
from `mushin.llm`, and goes with `compare_llms` in 0.23.

::: mushin.llm.System
    options:
      heading_level: 3

::: mushin.llm.Metric
    options:
      heading_level: 3

::: mushin.llm.Example
    options:
      heading_level: 3

::: mushin.llm.compare_llms

::: mushin.llm.compare_scores

::: mushin.llm.llm_judge

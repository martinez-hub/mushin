The MCP server, deprecated in 0.22, is removed: the `mushin-mcp` command, the `mushin.mcp` module and the `mcp` extra.

  Migration: read finished runs with `mushin.show(root)`, `mushin.best(root, metric)` and `mushin.diff(root_a, root_b)`, or reload one sweep with `MultiRunMetricsWorkflow().load_from_dir(root, "mushin_metrics.json")`, whose `failures` and `skipped` list the cells with no result. An agent can call them from Python; `python -m mushin guide` prints the agent guide, which the server also offered, and the [Claude Code plugin](https://martinez-hub.github.io/mushin/for-agents/) loads it as a skill. Take `mcp` out of any `mushin-py[mcp]` requirement, and the `mushin-mcp` entry out of your MCP client's configuration.

  `Experiment` (what `load_experiment` returns) loses its `errors` field. Only the server filled it: from `load_experiment` it was always empty.

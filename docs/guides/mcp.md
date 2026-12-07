# Analyzing from Claude Code (MCP)

!!! warning "Deprecated"
    mushin's MCP server (`mushin-mcp`, `mushin.mcp.create_server`) is
    deprecated in 0.22 and removed in 0.23, with the `mcp` extra. The script
    prints a deprecation notice on stderr, and `create_server` warns. An agent
    with a shell reads the same runs from Python: `mushin.show(root)`,
    `mushin.best(root, metric)`, `mushin.diff(root_a, root_b)` and
    `MultiRunMetricsWorkflow().load_from_dir(...)`.
    `python -m mushin guide` shows how, and the
    [For AI agents](../for-agents.md) page installs that guide as a Claude
    Code skill, which needs no server.

`mushin-mcp` is a read-only [Model Context Protocol](https://modelcontextprotocol.io)
server. Point it at a directory of completed mushin runs and an MCP client
(Claude Code, Claude Desktop, or any MCP-compatible tool) can load, summarize,
and compare them conversationally, without training, launching sweeps, or
loading model weights.

## Install

```bash
pip install "mushin-py[mcp]"
```

## Connect Claude Code

```bash
claude mcp add mushin -- mushin-mcp --root ./outputs
```

`--root` restricts the server to one directory tree; omit it to allow the
server to read from the current working directory.

After adding the server, restart Claude Code and confirm it appears in the
active server list. You can also run `mushin-mcp --help` to verify the install.

## Connect Claude Desktop

Add an entry to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "mushin": {
      "command": "mushin-mcp",
      "args": ["--root", "/path/to/your/outputs"]
    }
  }
}
```

## Tools

| Tool | What it returns |
|---|---|
| `list_experiments` | Run directories (those containing `.hydra/`) under the root. |
| `describe_experiment` | Swept parameters, metric keys, run and checkpoint counts. |
| `get_metrics` | Per-run metrics; optional `mean`/`std` reduction across runs. |
| `get_config` | The Hydra config for a run (or all runs), as written: interpolations are not resolved. |
| `read_dataset` | Dimensions, coordinates, data variables, and basic statistics of a saved netCDF file. |
| `get_failures` | Failed cells of the sweep's latest run, as `mushin.show` lists them: combo, directory, the error the manifest records, and the recorded traceback. |
| `get_provenance` | Per-run provenance records: git SHA, package versions, accelerator (CUDA/cuDNN/device, when the cell's process imported torch). |

All tools are read-only. The server never writes files, trains models, or
launches sweeps.

A metric's key is the path of keys to it, each as written, joined with `.`:
`fit_metrics.accuracy` for the `accuracy` list of `fit_metrics.pt`, and
`mushin_metrics.val.acc` for a workflow metric named `val.acc`. `get_metrics`'
`metrics` filter takes a full key, or a leaf's own key (`val.acc`, not
`acc`). Two different paths can give one key (`{"a.b": 1}` beside
`{"a": {"b": 2}}`, or the keys `1` and `"1"`), in one run or across runs;
such a key names no one metric, so `describe_experiment` and `get_metrics` list
it under `ambiguous_metric_keys` with its paths, and leave it out of
`metric_keys`, a filtered `per_run` and `reduced`. An unfiltered `per_run`
still holds each run's metrics as written, with one exception: JSON cannot key
two entries of one mapping whose keys are equal only as text (`1` and `"1"`,
which a `.pt` file or a YAML config can hold), so neither is served, and the
run's `unreadable` (`config_error` for a config) names the file, the keys and
why. Config keys follow the same rule, with `ambiguous_params` beside
`swept_params`.

A run whose config or metrics file cannot be read (cut short, damaged, or a
pickle the server refuses to load) is still served, without that file, and
says so: `get_config` gives the run's `config_error` (`config_errors`, by
job, for all runs), and `describe_experiment` and `get_metrics` list such
files under `unreadable`, by job, each with the reason, as `get_provenance`
does for a provenance record it cannot read. So is a run whose
`mushin_metrics.json` is not the file its record wrote (a write cut short,
or one written over it since), which is not that run's result: it is listed
under `unreadable` with that reason, and `get_failures` lists its cell as
failed, with that reason as its `error`, as `mushin.show` does. A run whose
record is another run's (a copy of the sweep made without its files' times),
or of another cell than its config (its job ended before its runner
started, or its run wrote no `.hydra/` snapshot, `hydra.output_subdir=null`,
so the dir kept an earlier run's), is served without its metrics file,
which is not that config's result, and `unreadable` says why, whichever
run is the latest. A run whose record names another run than its snapshot,
of the same cell, is served its metrics, and `unreadable` notes under its
`.hydra/config.yaml` that the config is that other run's: only its swept
values are known to match, so its other values may differ from those that
computed the metrics. That note follows any other reason given for the
config (keys equal only as text, left out), joined with `; `.
`get_failures` reads the cells' own records, so a manifest it cannot read
leaves out only the errors the manifest holds, and says so under
`unreadable`. A cell of the latest run that no record of it stands for (its
job died before recording anything, or a late job of an earlier run wrote
over its record) is listed when the run's manifest says it failed, with the
manifest's error, as `mushin.show` and a reload list it. A failure's
`traceback` is its cell's `mushin_error.txt` only when that file is the
failure's run's (it names its run on its first line; an older file must
date between the cell's snapshot and the manifest, which a copy that did
not keep the files' times no longer shows); otherwise
`traceback_error` says the file is another run's, or cannot be shown to be
the failure's. Which cell a dir with no record that stands held is what
its snapshot's `overrides.yaml` says, a file read only when it is a regular
one within `--root`. A run dir of a mushin
sweep with no record beside a snapshot that names a run (its job died
before recording anything) is served without its metrics file, as a
reload counts it not run; a plain Hydra run keeps its files.

A file that a symlink leads out of `--root` is not read, and the tools say
so where they would for a file that cannot be read: in `config_error`,
under `unreadable`, or in a failure's `traceback_error`. A record or
snapshot reached that way says whose a run's metrics are, so the run is
served without its metrics file too, and `unreadable` names the file that
led out. `get_failures` lists under `unreadable`, by dir, each cell it did
not judge because one of its files leads out of the root: `mushin.show`,
which reads such files, may list that cell as failed.

A tool that cannot answer returns an error whose text says why: the path is
not found, or is outside `--root` (`RootError`), the `job` is out of range,
or the file is not a dataset.

## Prompt and resource

The server also serves mushin's usage guide for AI coding agents, matching
the installed version (what `python -m mushin guide` prints):

| | Name | In Claude Code |
|---|---|---|
| Prompt | `guide` | `/mushin:guide (MCP)` |
| Resource | `mushin://guide` | `@mushin:mushin://guide` |

Use it before asking the agent to write or change an experiment. The
[For AI agents](../for-agents.md) page has the same guide as a plugin skill
that does not need the server.

## Example prompts

Once connected, you can ask questions like:

- "List the experiments under ./outputs and tell me what each one swept."
- "Summarize the accuracy metric for the lr sweep, averaged across seeds."
- "Open results.nc and tell me which method scored highest on mean IoU."
- "What were the Hydra config differences between the two best runs?"
- "Plot the accuracy vs. learning rate curve from the sweep dataset."

## Running directly

You can also run the server manually (useful for debugging):

```bash
mushin-mcp --root ./outputs
```

The server starts on stdio (standard MCP transport). Use `--help` for all
options.

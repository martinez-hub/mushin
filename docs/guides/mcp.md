# Analyzing from Claude Code (MCP)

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
started), is served without its metrics file, which is not that config's
result, and `unreadable` says why. `get_failures` reads
the cells' own records, so a manifest it cannot read leaves out only the
errors the manifest holds, and says so under `unreadable`.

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

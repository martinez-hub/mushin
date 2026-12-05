# Inventory: what replacing Hydra (and OmegaConf) in mushin would take

**Date:** 2026-12-03; decision recorded 2026-12-04
**Status:** Research, with the maintainer's decision in section 6. Nothing in
`src/` changed with it. Steps 1 and 2 of option (b) have landed since, on
`refactor/hydra-seams`: `mushin._hydra.job_context` (step 1) and the layout
names and paths in `mushin._sweep_io` (step 2), each kept to its module by a
test. Line numbers below are in the tree before them.
**Branch:** `docs/hydra-inventory`, on `main` at dbcb7cf (#453 merged).

Line numbers (`file:line`) are in this tree. Upstream line numbers are in
hydra-core 1.3.8 and omegaconf 2.3.1 as `uv sync` installs them on Python
3.14.6, or in hydra-core 1.4.0rc3 and omegaconf 2.4.1rc3 (the pins of CI's
`hydra-prerelease` job, `.github/workflows/ci.yml:394-398`) where marked
"1.4".

## Question

mushin now launches every sweep through Hydra's own multirun
(`src/mushin/_hydra.py:767-845`) and no longer imports hydra-zen
(`src/mushin/_zen.py`). The obvious next question is whether it should own
the rest too: composition, the override grammar, the sweeper, the launchers,
the per-job runner, and OmegaConf underneath. This document lists what
mushin takes from Hydra and OmegaConf, which of it users can see, and what
replacing each piece would cost. It ends with options and a recommendation.
It does not propose building anything.

## Key findings

1. **Footprint.** 10 modules under `src/` import `hydra` and 16 import
   `omegaconf` (section 1). Private upstream uses sit behind
   `src/mushin/_hydra.py` (1,665 lines) or in the allowlist of
   `tests/test_upstream_internals.py:84-160` (four files).
2. **Hydra is part of mushin's public contract, not only its machinery.**
   The docs promise raw `overrides=` strings, `hydra.*` keys (sweep dir and
   subdir, launcher fields, job logging, callbacks, `env_set`), ConfigStore
   groups and defaults lists as sweep axes, the joblib, submitit and Ray
   launcher plugins, the `${hydra:...}` and `${now:...}` resolvers, the
   `.hydra/` directory read back by `load_experiment` and the MCP server,
   `run()` inside a `@hydra.main` app, and `HydraDDP`/`HydraFSDP` in plain
   Hydra apps (section 3).
3. **Most Hydra-specific code in mushin bridges Hydra rather than calls it:**
   setting aside and restoring process-wide singletons and logging
   (`_hydra.py:512-764`), absorbing the 1.3 to 1.4 and OmegaConf 2.2 to 2.4
   differences (section 3.19), and refusing values the override grammar
   would mangle. That cost is real, but it is fenced in one module and
   pinned by tests and two CI jobs.
4. **The sweeper and the job runner are the only pieces whose replacement
   buys something** (swept values passed as data instead of override text,
   the gain the values-as-data spike measured). Composition, ConfigStore,
   the grammar and `instantiate` carry documented contracts and would cost
   L each to replace compatibly.
5. **OmegaConf: keep.** It is the data model of every config users build,
   its interpolation syntax is documented, resume fingerprints are computed
   from its conversion, and Hydra requires it, so it cannot go before Hydra
   does (section 4).
6. **Dropping hydra-core would not shrink most users' installs.** hydra-zen
   0.17.2 requires `hydra-core>=1.2.0`, and the docs build configs with
   hydra-zen (`docs/guides/workflows.md:554-590`), so those users keep
   hydra-core whatever mushin does.
7. **Decision, 2026-12-04:** keep Hydra (option a), take the two cheap
   seams of option (b) soon, then build its step 3, a sweeper that passes
   swept values as data, by choice rather than on the spike's revisit
   criterion: it lets keyword sweeps take strings refused today. Do not
   start a replacement. Section 6 gives the reasons, the decision and what
   would change it.

## 1. Scope and method

What was read: `src/mushin/_hydra.py` end to end; every import of `hydra`,
`omegaconf` and `hydra_plugins` under `src/` (including
`src/hydra_plugins/mushin_submitit/`); the allowlist and the scan in
`tests/test_upstream_internals.py`; the docs under `docs/`, the agent guide
`src/mushin/agent_guide.md`, `README.md` and `examples/`, to decide what is
user-facing; the installed Hydra 1.3.8 and OmegaConf 2.3.1 sources; the
1.4.0rc3 and 2.4.1rc3 wheels, unpacked; `pyproject.toml` and the CI
workflows.

Modules that import Hydra (10): `src/hydra_plugins/mushin_submitit/launcher.py`,
`src/mushin/_collect.py`, `_hydra.py`, `_packing.py`, `_sweep_io.py`,
`_tuning.py`, `_utils.py`, `lightning/_pl_main.py`, `lightning/launchers.py`,
`workflows.py`. Modules that import OmegaConf (16): those but `_pl_main.py`,
plus `_hydra_yaml.py`, `_provenance.py`, `_resume.py`, `_show.py`, `_zen.py`,
`llm/_system.py` and `mcp/server.py`.

On the test side: 60 files under `tests/` import `hydra` or `omegaconf`
(36 and 38), 81 call `.run(` or `launch(`, and 571 lines name `.hydra`,
`multirun.yaml`, `hydra.yaml` or `overrides.yaml`. The suite has 2,450 test
functions in all.

Upstream sizes, in lines of Python (1.3.8, generated grammar apart):

| Hydra component | Lines |
| --- | --- |
| Composition: `config_loader_impl.py`, `defaults_list.py`, `default_element.py`, `config_repository.py`, `core/config_loader.py` | 2,426 |
| Config sources and search path (`core_plugins/` but the sweeper and launcher, `config_search_path*`, `plugins/config_source.py`) | about 1,060 |
| Override grammar (`core/override_parser/`) | 1,035, plus about 1,860 generated by ANTLR |
| `Hydra` class (`multirun`, `compose_config`) | 703 |
| `hydra.main` and `_internal/utils.py` | 782 |
| `instantiate` (`_internal/instantiate/`) | 450 |
| `core/utils.py` (`run_job`, `setup_globals`, `JobReturn`, `configure_log`) | 324 |
| Plugin discovery (`core/plugins.py`) | 272 |
| BasicSweeper, BasicLauncher | 199, 83 |
| Structured `hydra.*` schema (`conf/__init__.py`) | 184 |
| ConfigStore, HydraConfig | 152, 41 |

In all, Hydra 1.3.8 is about 12,770 lines plus 1,860 generated, OmegaConf
2.3.1 about 7,130 plus 2,180 generated. In 1.4, Hydra is about 16,280 lines
and OmegaConf 2.4.1rc3 about 26,030, since it vendors the ANTLR runtime.

Upstream is active, not stalled. PyPI, checked 2026-12-03: hydra-core
1.3.7 (2026-09-14), 1.4.0rc1 (10-10), 1.4.0rc2 (10-21), 1.3.8 and 1.4.0rc3
(both 10-25); omegaconf 2.4.0 (10-09), 2.4.1rc1 (10-13), rc2 (10-28), rc3
(11-29), rc4 (12-03).

Each item in section 3 is marked:

- **Contract:** documented in `docs/`, the agent guide or a public
  signature, so users can rely on it.
- **Internal:** nothing outside `src/` names it.
- **Unclear:** said so, with what was checked.

Sizes, for a replacement that keeps today's behaviour:

- **S:** days; under about 300 lines in `src/`; no documented contract
  changes.
- **M:** one to three weeks; a new module of several hundred lines, or a
  contract change a deprecation warning covers.
- **L:** a month or more; more than about 1,500 lines, or the loss of a
  documented contract with no drop-in substitute.

## 2. API inventory

### 2.1 Launch and composition

| API | Where | Public? |
| --- | --- | --- |
| `hydra.initialize(config_path=None, job_name=..., version_base=...)` | `_hydra.py:455-484` | public |
| `GlobalHydra.instance()`, `.hydra`, `.config_loader()`, `.clear()` | `_hydra.py:455-604`; `workflows.py:350-400` | public module; `.hydra` returns the internal `Hydra` |
| `Hydra.multirun(config_name, task_function, overrides, with_log_configuration)` | `_hydra.py:767-845` | internal class (`hydra/_internal/hydra.py:136`); same arguments 1.3.7 to 1.4 (1.4 adds an optional `parsed_overrides`) |
| `Hydra.compose_config(..., run_mode=RunMode.MULTIRUN)` | `_hydra.py:943-948, 1339-1366`; `workflows.py:350-400` | internal class (`hydra/_internal/hydra.py:576`) |
| `ConfigLoader.get_group_options`, `.load_sweep_config` | `workflows.py:350-400`; `_hydra.py:1230-1272`; `launcher.py:543-595` | public interface |
| `ConfigStore.instance()`, `.store(...)`, `.repo`, `.get_type`, `ObjectType` | `_hydra.py:382-438, 487-509`; `workflows.py:834-844`; `launcher.py:1249-1260` | public |
| `RunMode` | `_hydra.py:931`; `_tuning.py:36-55` | public |
| BasicSweeper's target, as a string | `_hydra.py:35`; `_collect.py:361`; `_show.py:25` | private module path |

### 2.2 Process-wide state

| API | Where | Public? |
| --- | --- | --- |
| `Singleton._instances`, `Singleton.get_state()` / `set_state()` | `_hydra.py:567-604`; `launcher.py:339, 937-949` | `_instances` private (allowlisted for `launcher.py`) |
| `HydraConfig.instance().cfg`, `HydraConfig.set_config` | `_hydra.py:568, 1014`; `launcher.py:543-595` | public class |
| `VersionBase` (`hydra.version`), `JobRuntime` (`hydra.core.utils`) | `_hydra.py:570-571` | public modules, undocumented classes |
| OmegaConf `BaseContainer._resolvers` | `_hydra.py:572`; `launcher.py:937-949` | private (allowlisted for `launcher.py`) |
| `Plugins.instance()`, to make Hydra scan for plugins | `_collect.py:508-524` | public module |
| stdlib `logging._handlerList`, `_handlers`, `_lock` | `_hydra.py:607-764` | private stdlib, listed at `tests/test_upstream_internals.py:74` |

### 2.3 Override grammar

| API | Where | Public? |
| --- | --- | --- |
| `OverridesParser.create()`, `.parse_overrides`, `.parse_override` | `workflows.py:28-35, 185-186, 4502-4533`; `_hydra.py:951-958`; `_sweep_io.py:1057`; `_collect.py:377` | public module |
| `Override.value()`, `.is_sweep_override()`, `.get_key_element()`, `.key_or_group`, `.package`, `.sweep_string_iterator()`, `.is_delete()` | `workflows.py:297-316, 3470`; `_hydra.py:1230-1272` | public |
| `ChoiceSweep`, `RangeSweep`, `QuotedString`, `Quote` | `workflows.py:28-35, 568-572, 4502-4533` | public |
| `filter_overrides` | `launcher.py:63` | public |
| `omegaconf.grammar_parser.parse` (interpolation grammar) | `_hydra.py:1039-1054` | public module |

### 2.4 Job time

| API | Where | Public? |
| --- | --- | --- |
| `HydraConfig.initialized()`, `.get()` (`job.num`, `job.id`, `job.name`, `runtime.choices`, `runtime.output_dir`, `runtime.cwd`, `mode`, `output_subdir`) | `workflows.py:1800-1915, 2504-2507`; `_packing.py:59-73`; `_tuning.py:36-55`; `_utils.py:23-36`; `lightning/launchers.py:21, 736-817` | public |
| `hydra.utils.get_original_cwd` | `_utils.py:23-36` | public |
| `env_override` | `workflows.py:2363-2387, 3507` | public module, undocumented |
| `JobReturn` (`cfg`, `hydra_cfg`, `overrides`, `working_dir`, `status`, `return_value`), `JobStatus` | `workflows.py:28-35, 4450, 6542-6572, 7412-7434`; `_collect.py:219` | public |
| `JobReturn._return_value` | `_hydra.py:53-58`; `launcher.py` | private (allowlisted) |

### 2.5 Plugins and launchers

| API | Where | Public? |
| --- | --- | --- |
| The `hydra_plugins` namespace package | `src/hydra_plugins/mushin_submitit/launcher.py:1-40` | Hydra's documented plugin mechanism |
| hydra-submitit-launcher's `BaseSubmititLauncher`, queue configs, subclassed | `launcher.py:52-58, 1230-1247` | third-party plugin's classes |
| Launcher interface: `setup(hydra_context, task_function, config)`, `launch(...)`, `hydra_context.config_loader` | `launcher.py:81-120, 543-595` | public plugin API |
| submitit's `._sub_jobs`, `._results_timeout_s` | `launcher.py:799-833, 920` | private (allowlisted) |

### 2.6 `instantiate` and the execution policy

| API | Where | Public? |
| --- | --- | --- |
| `hydra.utils.instantiate` | `_hydra.py:76-107`; used by `_zen.py:400-414`, `llm/_system.py:11` | public |
| `hydra.utils.UNSAFE_DISABLE_EXECUTION_CHECKS`, `execution_whitelist` (1.4) | `_hydra.py:96-102, 394-406` | public, feature-detected |
| `hydra._internal.execution_policy._get_active_execution_whitelist` (1.4) | `_hydra.py:201-213` | private |

### 2.7 `hydra.main` and the command line

| API | Where | Public? |
| --- | --- | --- |
| `@hydra.main(config_path=None, config_name="config", ...)` | `lightning/_pl_main.py:79-88` | public |
| `hydra._internal.utils.get_args_parser`, patched for Python 3.14 on Hydra 1.3 | `_hydra.py:269-310` | private |

### 2.8 Errors

`OverrideParseException` (`_collect.py:377`, `_sweep_io.py:1058`),
`MissingConfigException` (`workflows.py:1961-1989`), `HydraException`
(`workflows.py:6290`); from OmegaConf, `OmegaConfBaseException`,
`InterpolationResolutionError`, `InterpolationToMissingValueError`
(`_hydra.py:131, 167`) and `ConfigAttributeError`
(`lightning/launchers.py:22`).

### 2.9 OmegaConf calls

Counted over `src/` (some hits are docstrings): `OmegaConf.to_container`
43, `select` 21, `load` 21, `is_config` 14, `create` 13, `resolve` 10,
`is_dict` 8, `structured` 7, `update` 6, `is_interpolation` 5, `to_yaml` 4,
`is_missing` 4, `to_object`, `save` and `is_list` once each; `DictConfig`
45, `ListConfig` 22, `read_write` 12, `open_dict` 10. Private:
`omegaconf._utils` (`_hydra.py:245, 1433`; `_hydra_yaml.py:297-327, 445-446,
487`, allowlisted), `omegaconf.omegaconf.get_yaml_loader` on 2.4.1
(`_hydra.py:1547-1561`), `BaseContainer._resolvers` (above).

## 3. Behaviours relied on

### 3.1 ConfigStore groups and the defaults list

- **Relies on:** `run()` stores the task config in the ConfigStore under
  `config_name` (`_hydra.py:409-438, 487-509`) and composes it as Hydra
  would (`workflows.py:350-400`). It tells a config group from a key
  (`workflows.py:834-881`; `_hydra.py:1230-1272`, through
  `get_group_options`), and mushin_submitit registers its launchers in the
  `hydra/launcher` group (`launcher.py:1249-1260`).
- **Contract:** yes. "Sweep-axis support and limits"
  (`docs/guides/workflows.md:203-314`) documents config groups as axes,
  `+model=`, `hydra_defaults=[...]` and the `++` merge; the hyperparameter
  search example stores configs with `hydra.core.config_store.ConfigStore`
  (`docs/guides/workflows.md:390-410`). hydra-zen's `store` writes to the
  same ConfigStore.
- **A replacement needs:** a group registry and a defaults-list composer:
  `_self_` ordering, packages, `+group=`, `~group`, `optional`,
  interpolated defaults, and Hydra's own `hydra/*` groups. That is
  Hydra's largest part (2,426 lines of composition, table above).
- **Users would lose or migrate:** configs registered with ConfigStore or
  hydra-zen's `store`; `hydra_defaults` in `make_config`; swept groups.
- **Size:** L. No subset smaller than Hydra's own composer covers the
  documented examples, and the composed config also feeds resume
  fingerprints (3.18).

### 3.2 The override grammar

- **Relies on:** every swept and fixed value is written as override text
  (`workflows.py:112-166`, quoting at `568-572`), with `+` for a key the
  config lacks (`workflows.py:5775`) and `++` for a dict merged under
  struct mode (`workflows.py:5776-5796`), and read back through the same
  grammar: the grid (`workflows.py:4502-4533`; `_collect.py:366-410`), each
  job's values (`workflows.py:297-316`), and reloads
  (`_sweep_io.py:1043-1099`). Interpolations in values are parsed with
  OmegaConf's grammar (`_hydra.py:1039-1054, 1146-1227`).
- **Contract:** yes. `run(overrides=[...])` takes raw strings
  (`workflows.py:5343`); `choice(...)`, `range(...)` and the quoting rules
  are documented (`docs/guides/workflows.md:244-270`); every `hydra.*` key
  in the docs reaches Hydra as an override.
- **A replacement needs:** either a parser for the same text (quoted
  strings and escapes, nested lists and dicts, `choice`, `range`, `glob`,
  `interval`, `shuffle`, `sort`, casts, `${...}` passed through), or a
  narrower syntax of mushin's own plus a deprecation of raw overrides.
- **Users would lose or migrate:** raw override strings, unless the
  grammar is kept. mushin's own keyword axes would not need text at all;
  that is the gain the values-as-data spike describes
  (`docs/superpowers/specs/2026-11-29-swept-values-as-data.md`).
- **Size:** L for a compatible grammar. Passing mushin's own axes as data
  is M, but raw overrides keep Hydra's grammar beside it.

### 3.3 Multirun through a sweeper plugin

- **Relies on:** `run()` launches through `Hydra.multirun`
  (`_hydra.py:767-845`; `workflows.py:6510-6526`), which builds the sweeper
  from `hydra/sweeper` (`workflows.py:5642-5643`). BasicSweeper writes
  `multirun.yaml` (upstream `basic_sweeper.py:164`), splits jobs into
  batches (`hydra.sweeper.max_batch_size`) and numbers them; `run()`
  flattens the batches and orders results by `hydra.job.num`
  (`workflows.py:6542-6572`). Another sweeper is detected and parts of the
  pipeline step aside (`workflows.py:2076-2084, 6271`); `collect` refuses
  it with `wait=False` (`tests/test_collect.py:116-122`).
- **Contract:** partly. `sweeper=` is a `run()` parameter
  (`workflows.py:5340`), and `max_batch_size` is documented
  (`docs/guides/slurm.md:145, 397`). Adaptive sweepers (Optuna, Nevergrad,
  Ax) are documented as not supported
  (`docs/guides/workflows.md:307-313`); no grid sweeper other than
  BasicSweeper is tested end to end (only the test sweeper in
  `tests/plugins/hydra_plugins/mushin_test_sweeper/`).
- **A replacement needs:** the Cartesian product, batching, job numbering,
  and `multirun.yaml`. mushin already computes the grid
  (`workflows.py:4502-4533`) and settles cells that need no job in the
  driver (`launcher.py:184-275`).
- **Users would lose or migrate:** `sweeper=` with a third-party plugin,
  unless a mushin sweeper is registered as a Hydra plugin (which keeps
  Hydra).
- **Size:** M. BasicSweeper is 199 lines, but resume, `sample=`,
  `cache_dir`, `show` and `collect` all read its numbering and files.

### 3.4 Multirun through a launcher plugin

- **Relies on:** `launcher=` becomes `hydra/launcher=` and `launcher_config`
  becomes `hydra.launcher.<key>=` (`workflows.py:5645-5682`); known plugins
  are named for error hints (`workflows.py:1949-1989`); `submitit_slurm`
  and `submitit_local` are routed to mushin's own launchers
  (`workflows.py:2022-2046`), which subclass hydra-submitit-launcher's
  (`launcher.py:52-58, 1230-1260`) and copy its submission path
  (`launcher.py:277-354`). Each job then runs through the plugin's
  `__call__` and Hydra's `run_job` (`launcher.py:1157`). The joblib
  launcher with `n_jobs=1` runs jobs in this process and installs the
  driver's Singleton state in each (`tests/test_upstream_internals.py:1071`).
- **Contract:** yes. `launcher="joblib"`, `"submitit_slurm"`,
  `"submitit_local"` and the Ray launcher are documented
  (`src/mushin/agent_guide.md:31-34`; `docs/guides/workflows.md:425-518`;
  `docs/guides/packing.md:49-53, 104-105`; `docs/guides/multinode.md:58`;
  `examples/gpu_packing.py:52-54`). `mushin.slurm(...)` fills the
  hydra-submitit-launcher config fields (`src/mushin/_slurm.py:84-112`).
- **A replacement needs:** a launcher interface, a serial launcher, a
  process-pool launcher, and a SLURM launcher on submitit directly
  (mushin_submitit already owns submission, waiting, settling and
  collection, so this is the nearest to done). Ray and RQ would need a
  bridge or be dropped.
- **Users would lose or migrate:** `hydra/launcher=ray` and any custom
  launcher plugin; `hydra.launcher.*` keys would need mushin names.
- **Size:** L. Three launchers with Windows, macOS and SLURM behaviour, and
  `HydraDDP` under each.

### 3.5 The job runner (`run_job`): chdir, snapshots, `env_set`

- **Relies on:** Hydra's `run_job` (upstream `core/utils.py:102-205`)
  changes into the job directory (`170`), configures logging (`176`),
  writes `.hydra/config.yaml`, `hydra.yaml` and `overrides.yaml`
  (`182-184`), and sets `hydra.job.env_set`. `run()` turns on
  `hydra.job.chdir=True` (`workflows.py:5700-5705`). mushin already does
  part of `run_job` itself: it writes the same three files for cells it
  settles in the driver (`workflows.py:2405-2424`), applies `env_set` for
  its config hash (`workflows.py:2363-2387, 3507`), and composes each
  mushin_submitit job as `run_job` would, version by version
  (`launcher.py:543-595, 623-658`).
- **Contract:** yes for the behaviour: each job runs in its own directory,
  and `mushin.original_cwd()` exists because of it
  (`docs/concepts.md:128-140`; `src/mushin/agent_guide.md:139-140`);
  `hydra.job.env_set` is documented (`docs/guides/slurm.md:408`).
- **A replacement needs:** chdir and restore, the three snapshot files,
  `env_set`, the `HydraConfig` a job reads (3.6), logging (3.12) and
  callbacks (3.14).
- **Users would lose or migrate:** nothing, if the files and keys are kept.
- **Size:** M. The runner itself is about 100 lines, but third-party
  launchers call Hydra's `run_job`, so a mushin runner serves only
  mushin's own launchers, and the two must agree.

### 3.6 `HydraConfig` at job time

- **Relies on:** reads of `HydraConfig.get()` for the job number and id
  (`workflows.py:1882-1915`), the group choices (`workflows.py:1800-1813`),
  the original cwd (`workflows.py:2504-2507`; `_utils.py:23-36`), the run
  mode (`_tuning.py:36-55`), the GPU slot (`_packing.py:59-73`), and the
  output directory, `output_subdir` and job name a `HydraDDP` child needs
  (`lightning/launchers.py:736-817`, imported at module level at `21`).
- **Contract:** partly. `run()`'s own reads are internal. But
  `pin_gpu_round_robin`, `original_cwd`, the tuning helpers and
  `HydraDDP`/`HydraFSDP` are public and documented to work in a plain Hydra
  app (`docs/guides/packing.md:49-53`; `docs/guides/sharding.md:1-16`), so
  they must keep reading Hydra's `HydraConfig` there. Whether users'
  tasks read `HydraConfig` themselves is unclear: no doc tells them to
  (checked `docs/`, the agent guide, `examples/` and the notebooks), but a
  task written for Hydra would.
- **A replacement needs:** a job context mushin fills (number, id, choices,
  directories) and a fallback to `HydraConfig` inside a Hydra app.
- **Users would lose or migrate:** `HydraConfig.get()` inside a task run by
  `run()`, if they use it.
- **Size:** S for the seam (one helper, six call sites); the fallback keeps
  Hydra imported.

### 3.7 The output layout, read back

- **Relies on:** the files Hydra writes: `multirun.yaml` at the sweep root,
  and per cell `.hydra/config.yaml`, `hydra.yaml`, `overrides.yaml` and the
  job log. They are read by reload (`workflows.py:7343-7402, 7815-7939`),
  `_sweep_io.py` (`1043-1099, 1265, 1326, 1412, 1442, 1496`), `show`
  (`_show.py:89, 505, 533`), the MCP server, which finds runs by a
  `.hydra/` directory (`mcp/server.py:291, 495, 498, 1228`),
  `load_experiment` (`_utils.py:174-237`), resume, which reads
  `hydra.job.mushin_run_id` from `hydra.yaml` as text
  (`_resume.py:403-434`), and a fast reader that models OmegaConf
  2.2-2.3's YAML loader (`_hydra_yaml.py`, 492 lines).
- **Contract:** yes. The layout is documented
  (`src/mushin/agent_guide.md:358-377`; `docs/guides/resilience.md:44-50,
  93, 121-122`), and the MCP guide says a plain Hydra run is served too
  (`docs/guides/mcp.md:46, 108-110`).
- **A replacement needs:** to keep writing the same files (cheap; mushin
  writes them for settled cells already), or a new layout plus readers
  that accept the old one for as long as old runs exist.
- **Users would lose or migrate:** nothing if the files stay. A new layout
  would strand tools that read `.hydra/`.
- **Size:** S to keep the files; M to change the layout (dual readers in
  six modules).

### 3.8 `hydra.sweep.dir`, `hydra.sweep.subdir`, `override_dirname`

- **Relies on:** `working_dir` becomes `hydra.sweep.dir=`
  (`workflows.py:5636-5640`), resolved before launch against the sweep's
  own composed config (`_hydra.py:863-1036`), with Hydra's
  `override_dirname` computed at compose on 1.3 and by a resolver on 1.4
  (`_hydra.py:899-903, 972-979`). The default dir is Hydra's
  `multirun/<date>/<time>/` (`src/mushin/agent_guide.md:360-361`). Cell
  directories follow `hydra.sweep.subdir` (`workflows.py:2482-2525`), whose
  depth a launch records (`_jobs.py:108-142`).
- **Contract:** yes. `docs/guides/workflows.md:128-202` documents
  `${oc.env:...}`, `${hydra:job.name}` and `${now:...}` in `working_dir`,
  `hydra.sweep.subdir=${hydra:job.override_dirname}`, and the 1.3 and 1.4
  spellings of `exclude_keys`; `docs/guides/slurm.md:256` too.
- **A replacement needs:** mushin's own default dir and per-cell naming,
  the `override_dirname` algorithm (small), and the `hydra:` and
  `hydra_override_dirname` resolvers registered by mushin so documented
  interpolations still resolve.
- **Users would lose or migrate:** `hydra.sweep.*` keys, unless kept as
  aliases.
- **Size:** M. The logic is small, but every documented spelling must keep
  resolving, and resume matches cells by the resolved dir.

### 3.9 `instantiate` and the execution allowlist

- **Relies on:** `zen` instantiates each config field a task takes
  (`_zen.py:400-414`) and `mushin.llm` each system config
  (`llm/_system.py:11`), through `_hydra.instantiate` (`_hydra.py:76-107`):
  dataclass configs with `allow_objects`, checks off where no 1.4
  whitelist is active, a caller's whitelist carried into each job.
  Hydra 1.3.8 has a target policy too, a blocklist
  (upstream `_internal/target_policy.py:33-60`), the fix for the advisory
  behind the `hydra-core >= 1.3.7` floor (`pyproject.toml:47-56`).
  Escaped interpolations unescape differently on 1.3 and 1.4
  (`_zen.py:147-154`; `tests/test_upstream_internals.py:1408-1484`).
- **Contract:** yes. `builds` configs are instantiated for the task
  (`docs/guides/workflows.md:554-590`), and the docs show users
  `hydra.utils.execution_whitelist` (`docs/guides/workflows.md:670-682`).
- **A replacement needs:** `_target_`, `_args_`, `_partial_`, `_convert_`,
  `_recursive_`, positional and nested instantiation as hydra-zen's
  `builds` emits them, and a decision on the security policy (Hydra's is
  defence in depth for configs that may be untrusted).
- **Users would lose or migrate:** nothing visible if compatible, but
  hydra-zen's own `instantiate` would keep calling Hydra's.
- **Size:** L for compatibility (450 upstream lines, plus the policy). If
  Hydra 1.5 removes the escape hatch `_hydra.py:96-102` uses, an
  `instantiate` of mushin's own for `zen` alone would be M.

### 3.10 Resolvers

- **Relies on:** Hydra's `now`, `hydra` and `python_version`
  (upstream `core/utils.py:213-235`; 1.4 adds `hydra_override_dirname` and
  `hydra_deprecated_override_dirname`), and OmegaConf's `oc.env`,
  `oc.select`, `oc.decode`, `oc.create`. mushin classifies them to decide
  which `working_dir` interpolations it can resolve before launch
  (`_hydra.py:1059, 1062-1129`), marks values with `${oc.decode:...}`
  (`_hydra.py:1146-1204`), special-cases values that reach the `hydra`
  resolver (`workflows.py:1483, 1577`), and the leak guard tracks the
  resolver table (`tests/_global_state.py:117-160`).
- **Contract:** yes for `oc.env`, `now`, `hydra:` and
  `hydra_override_dirname` (`docs/guides/workflows.md:134-200`;
  `src/mushin/agent_guide.md:216`; `docs/guides/resilience.md:152`).
- **A replacement needs:** `oc.*` stay with OmegaConf; mushin would register
  `now`, `hydra` and `hydra_override_dirname` itself, and `hydra` needs a
  node to read (3.6).
- **Users would lose or migrate:** nothing if registered under the same
  names.
- **Size:** S each, once 3.6 exists.

### 3.11 `version_base`

- **Relies on:** `run(version_base=...)` (`workflows.py:5348`) and the
  `HydraDDP` child (`_pl_main.py:79-82`), through
  `_hydra.py:337-379`: passed on 1.3, left out by default on 1.4, which
  deprecates it.
- **Contract:** yes (`docs/guides/workflows.md:645-649`).
- **A replacement needs:** nothing; the parameter would be deprecated.
- **Users would lose or migrate:** a keyword that already does nothing on
  1.4 by default.
- **Size:** S.

### 3.12 Job logging

- **Relies on:** Hydra's `configure_log` (upstream `core/utils.py:36-72`)
  under `with_log_configuration` (`workflows.py:5352`), and mushin putting
  the caller's logging back afterwards: `_callers_logging`
  (`_hydra.py:607-764`, through stdlib internals), `_noting_loggers`
  (`1339-1366`), `LaunchLogging` (`1369-1421`).
- **Contract:** yes. The `[HYDRA]` console lines, `<job_name>.log` per
  job, `hydra.job_logging` overrides and what survives `run()` are
  documented (`docs/guides/workflows.md:591-625`); the log file is in the
  agent guide's layout (`src/mushin/agent_guide.md:377`).
- **A replacement needs:** a per-job file handler and console format; the
  restore code would mostly go, since mushin would no longer hand logging
  to a `dictConfig` it does not control.
- **Users would lose or migrate:** `hydra.job_logging.*`,
  `hydra.hydra_logging.*`, `hydra.verbose` and the `hydra/job_logging`
  presets.
- **Size:** M.

### 3.13 Plugin discovery through `hydra_plugins`

- **Relies on:** Hydra imports every module in the `hydra_plugins`
  namespace in every Hydra app (`launcher.py:1-40`); mushin_submitit
  therefore imports nothing heavy and, without the `slurm` extra, defines
  nothing. `collect` triggers the scan (`_collect.py:508-524`). The test
  sweeper is found the same way (`pyproject.toml:250`).
- **Contract:** internal, but visible: the module loads in users' own
  Hydra apps. The `core-only` job checks the scan stays silent
  (`.github/workflows/ci.yml:579-593`), as do
  `tests/test_submitit_launcher.py:26, 46`.
- **A replacement needs:** nothing if mushin owns its launchers outright;
  the namespace package would go.
- **Users would lose or migrate:** nothing.
- **Size:** S.

### 3.14 Hydra callbacks

- **Relies on:** `Hydra.multirun` runs `hydra.callbacks` (on 1.4 it calls
  `on_multirun_end` even when a job raises); mushin_submitit sends a cell
  to a job rather than settling it in the driver when callbacks are set,
  so `on_job_*` still run (`launcher.py:184-275`, check at `208`).
- **Contract:** yes (`docs/guides/workflows.md:652-657, 670-682`); pinned at
  `tests/test_upstream_internals.py:1241, 1281`.
- **A replacement needs:** a callback protocol, or a deprecation.
- **Users would lose or migrate:** `hydra.callbacks` entries.
- **Size:** M.

### 3.15 `run()` inside a Hydra app

- **Relies on:** `callers_hydra_state` (`_hydra.py:512-604`) sets aside
  the app's GlobalHydra, HydraConfig, VersionBase, JobRuntime, ConfigStore,
  resolver table and logging, and puts them back.
- **Contract:** yes (`docs/guides/workflows.md:626-638`); pinned at
  `tests/test_upstream_internals.py:898`.
- **A replacement needs:** nothing. With mushin's launch off Hydra there is
  no global state to set aside; this is the clearest saving of option (c).
- **Users would lose or migrate:** nothing.
- **Size:** S (deletion).

### 3.16 `HydraDDP` and `HydraFSDP` children through `hydra.main`

- **Relies on:** rank 0 starts each other rank as a `@hydra.main` script
  (`lightning/_pl_main.py:79-88`) that reads the job's
  `.hydra/config.yaml`, with `++pl_*` overrides, `hydra.run.dir`,
  `hydra.output_subdir=.pl_hydra_rank_N` and `hydra.job.name`
  (`lightning/launchers.py:736-817`; requirement stated at `1109-1124`);
  `_hydra.py:269-310` patches Hydra 1.3's argument parser for Python 3.14.
- **Contract:** yes. `HydraDDP` and `HydraFSDP` are public
  (`docs/reference/lightning.md`) and documented under plain
  `--multirun` (`docs/guides/sharding.md:1-16`;
  `docs/guides/multinode.md:58, 164`).
- **A replacement needs:** a child entry point that loads `config.yaml` and
  applies the rank overrides without `hydra.main`.
- **Users would lose or migrate:** nothing under `run()`. In a plain Hydra
  app these strategies stay Hydra-bound by purpose and name.
- **Size:** M.

### 3.17 Detached runs carry pickled Hydra state

- **Relies on:** each submitit submission pickles `Singleton.get_state()`
  (`launcher.py:339`), and `collect` unpickles the launcher and that state
  and installs it (`launcher.py:937-949`; `_collect.py:86-92, 150-206`).
- **Contract:** internal, but it spans versions: a run submitted by one
  mushin is collected by whatever mushin is installed later.
- **A replacement needs:** a versioned submission format, and a refusal
  (or a reader for the old format) for runs submitted before the switch.
- **Users would lose or migrate:** collecting across the switch.
- **Size:** S to refuse old submissions; M to read them.

### 3.18 Resume and cache fingerprints

- **Relies on:** resume and `cache_dir` key cells on JSON of the
  Hydra-composed, OmegaConf-resolved config
  (`_resume.py:457-503`); provenance records the unresolved one
  (`_provenance.py:398-418`).
- **Contract:** the behaviour is documented (`src/mushin/agent_guide.md:165-218`);
  the hash is internal.
- **A replacement needs:** to compose exactly as Hydra does, or to bump the
  fingerprint so every earlier cell misses once.
- **Users would lose or migrate:** reuse of cells computed before the
  switch, unless composition matches byte for byte.
- **Size:** S to accept one miss; L to guarantee identical composition.

### 3.19 Hydra 1.3 versus 1.4, and OmegaConf 2.2 to 2.4, absorbed

What mushin absorbs today, each behind a helper:

- `version_base` deprecated on 1.4 (`_hydra.py:337-379`;
  `_pl_main.py:79-82`).
- `ConfigStore.store(replace=)` added (`_hydra.py:382-424`).
- The execution whitelist and `allow_objects` (`_hydra.py:76-107,
  201-213, 394-406`).
- `Hydra.multirun` installing the sweep's config and setting
  `hydra.mode` on 1.4 (`_hydra.py:785-794, 949-950`).
- `override_dirname` as a resolver (`_hydra.py:899-903, 972-979`).
- A config-group option chosen through a resolver, refused on 1.4
  (`workflows.py:6017-6060`).
- `run_job` resolving `env_set` from 1.4 (`launcher.py:623-658`).
- Python 3.14's argparse on Hydra 1.3 (`_hydra.py:269-310`).
- OmegaConf 2.4.1's YAML node limit, loader move and nesting crash
  (`_hydra.py:1424-1665`), its stricter resolve of a missing value and
  `TupleConfig` (`_hydra.py:159-183`), and pathlib tags OmegaConf before
  2.4 cannot read on Python 3.13 (`_hydra.py:216-266`).
- Escaped interpolations under `instantiate` (`_zen.py:147-154`).
- Resolvers registered by `setup_globals` and 1.4's `instantiate`
  (`tests/_global_state.py:117-160`).
- Plugins registered twice warning on 1.4 (`_hydra.py:536-540`).

Contract: the user-visible ones are in "Hydra 1.4"
(`docs/guides/workflows.md:639-682`). Under option (c) this list goes; in
its place comes mushin's own behaviour to keep stable.

## 4. OmegaConf: keep or replace

OmegaConf is a separate question from Hydra, with a clearer answer.

- **It is the users' data model.** Configs built with hydra-zen's `builds`
  and `make_config` become OmegaConf structured configs; a task run with
  `task_fn_wrapper=None` or `to_dictconfig=True` receives a `DictConfig`
  (`workflows.py:5349, 5442`); `Experiment.cfg` is typed
  `dict | ListConfig | DictConfig | None` (`_utils.py:167`).
- **Its semantics are documented.** Interpolation (`${base_lr}`), the
  backslash rule, `???`, struct mode behind `+` and `++`, and `oc.env`
  (`docs/guides/workflows.md:134-170, 211-243, 299-306`).
- **mushin's stored results depend on it.** Resume and cache fingerprints
  hash `OmegaConf.to_container(resolve=True)` output (`_resume.py:457-503`);
  resume parses the layout `OmegaConf.to_yaml` writes (`_resume.py:403-405`);
  `_hydra_yaml.py` models its 2.2-2.3 YAML loader; tuning pins are written
  with `OmegaConf.save` (`_tuning.py:123-128`).
- **Hydra requires it** (`omegaconf<2.4,>=2.2` for 1.3.8;
  `<2.5.0.dev0,>=2.4.1rc1` for 1.4.0rc3), as does hydra-zen
  (`omegaconf>=2.2.3`). Replacing it while Hydra stays is not possible, and
  hydra-zen users keep it regardless.
- **Its churn is fenced.** The 2.4.x changes are absorbed at
  `_hydra.py:159-183, 1424-1665`, pinned by
  `tests/test_upstream_internals.py:1532-1579` and the
  `hydra-prerelease` job.

Replacing it would mean an interpolation grammar, resolvers, structured
configs from dataclasses, struct and readonly flags, merges and missing
values: L, for no gain users would see. **Keep OmegaConf.** One small
gap found on the way: the `omegaconf >= 2.2` floor
(`pyproject.toml:78`) has no reason comment, which AGENTS.md already notes.

## 5. Options

### (a) Keep Hydra

- **Cost:** ongoing upkeep at today's rate. Of the 82 unreleased fragments
  in `changes/`, 41 mention Hydra, OmegaConf, overrides or interpolation
  (a keyword count, so an upper bound on Hydra-driven work).
- **Risk:** upstream breaks something `_hydra.py` cannot route around.
  Named: Hydra 1.5 refuses targets outside a whitelist
  (`docs/guides/workflows.md:670-673`); `Hydra.multirun` is internal; four
  files reach private upstream names. Mitigated: upstream is active, and
  CI runs Hydra's pre-releases on every PR and the newest releases daily.
- **Migration:** none.
- **Pinned by:** `tests/test_upstream_internals.py` (scan and pins),
  `tests/test_multirun_on_installed_hydra.py`, `tests/_global_state.py`
  with `tests/test_global_state_guard.py`; CI's `hydra-prerelease`
  (`.github/workflows/ci.yml:373-489`), `min-versions` (`347-371`) and
  `core-only` (`528-593`) jobs, and `.github/workflows/latest-deps.yml`.

### (b) Replace incrementally behind `_hydra.py`

In this order, each step shippable alone:

1. **A job-context seam (S).** One helper in `_hydra.py` for the job
   number, id, group choices and directories, replacing the scattered
   `HydraConfig` reads (3.6). It still reads `HydraConfig`; it only gives a
   later runner one place to fill.
2. **One reader for the on-disk layout (S to M).** Gather the `.hydra/`
   and `multirun.yaml` names and reads (3.7) into `_sweep_io.py`, keep
   writing the same files. Any later layout change is then one module.
3. **A sweeper of mushin's own (M).** Registered in `hydra/sweeper`, taking
   mushin's axes as Python values (the values-as-data spike), still
   writing `multirun.yaml` and numbering jobs as BasicSweeper does. Raw
   overrides keep Hydra's grammar. Chosen by the maintainer without
   waiting for the spike's revisit criterion, which #453 did not meet
   (section 6).
4. **A job runner of mushin's own for its own launchers (M to L).** It
   would subsume `_write_hydra_snapshot` and mushin_submitit's `_composed`,
   but Hydra's `run_job` stays for third-party launchers.
5. **Launchers last (L).** mushin_submitit is the nearest; basic, joblib
   and Ray remain Hydra's.

Not in (b): composition and ConfigStore, the override grammar,
`instantiate`, OmegaConf.

- **Cost:** steps 1 and 2 are S each; 3 is M; 4 and 5 are M to L.
- **Risk:** two paths during each step. Each step must hold the pins of
  `tests/test_override_grid.py`, `tests/test_regressions_overrides*.py`,
  `tests/test_interpolated_overrides.py`, `tests/test_submitit_launcher.py`,
  `tests/test_hydra_yaml_read.py`, `tests/test_regressions_hydra*.py`,
  `tests/test_reload_damaged_files.py` and `tests/test_collect.py`.
- **Migration:** none for steps 1 to 3 if the files on disk stay the same;
  steps 4 and 5 change launcher keys.

### (c) Replace Hydra wholesale (OmegaConf kept)

- **Cost:** L in every part of section 3. The upstream code mushin uses is
  roughly 7,000 lines plus the generated grammar (composition and sources
  3,490, grammar 1,035, the `Hydra` class 703, `instantiate` 450,
  `run_job` and friends 324, sweeper and launcher 282, the `hydra.*`
  schema 184); mushin_submitit (1,260 lines) would be rebuilt on submitit
  directly; 60 test files that import Hydra or OmegaConf, and the 571
  test lines naming Hydra's files, would be reworked.
- **Risk:** high. Resume and cache fingerprints change (3.18); runs
  submitted before the switch cannot be collected (3.17); the docs and
  positioning say "built on Hydra" (`pyproject.toml:10`;
  `docs/concepts.md:23`; `README.md:20-22`).
- **Migration:** users lose ConfigStore groups and defaults lists, raw
  overrides (unless the grammar is rebuilt), every `hydra.*` key the docs
  name (sweep dir and subdir, launcher fields, `max_batch_size`, job
  logging, callbacks, `env_set`, `job.chdir`), the `${hydra:...}`
  resolvers, the Ray launcher and other plugins, and `HydraDDP`/`HydraFSDP`
  as documented in plain Hydra apps. Users who build configs with
  hydra-zen keep hydra-core installed anyway (Key findings, 6).
- **Pinned by:** nearly the whole suite; all of the above.

### Summary

| | Cost | Risk | Users migrate | Gain |
| --- | --- | --- | --- | --- |
| (a) Keep | upkeep | upstream breaks a private use | nothing | none |
| (b) Seams only (steps 1-2) | S + S | low | nothing | later steps get cheaper |
| (b) Through step 3 | + M | medium | nothing | swept values as data |
| (b) Through step 5 | + L | medium-high | launcher keys | fewer Hydra internals |
| (c) Wholesale | L, months | high | most Hydra-facing docs | no Hydra upkeep |

## 6. Recommendation

**Keep Hydra (a). Do steps 1 and 2 of (b) soon, then step 3 as the next
project.** Do not start steps 4 and 5, or a replacement.

Reasoning:

- The pieces users depend on most (composition, groups, raw overrides,
  `hydra.*` keys, launcher plugins) are the ones that cost most to
  replace, and replacing them compatibly would reproduce Hydra rather than
  remove it.
- The upkeep is real but contained: private uses are listed and scanned,
  version differences sit behind one module, and CI runs Hydra's
  pre-releases and newest releases.
- Upstream is shipping (five Hydra and five OmegaConf releases since
  September), so the risk is churn, which the current setup absorbs, not
  abandonment.
- hydra-zen keeps hydra-core in most users' environments, so dropping it
  from mushin buys little install weight.
- Steps 1 and 2 are S each, change nothing users see, and gather the job
  context and the on-disk layout into one place each, so every later step
  is cheaper.
- The one replacement with a user-visible gain, a sweeper that takes
  values as data, can be built as a Hydra sweeper plugin, without the rest.

**Why step 3, and what it buys.** The spike
(`docs/superpowers/specs/2026-11-29-swept-values-as-data.md`, "Decision")
deferred it, to be revisited "if a later change makes the refusals grow
again (a new class of mangled value), or if mushin comes to own its
sweeper". #453 did not meet the first condition: what it added lies
outside what values passed as data reach. It refuses two swept values that
a job would take as one (`changes/+received-coordinates.fixed.md`), which
shows in raw `overrides=` sweeps (`x=choice(1.5,1.50)`,
`tests/test_regressions_views.py:1530-1540`), whose text stays Hydra's
grammar, and on typed fields (`1` and `1.0` on a `float` field), where the
conversion is OmegaConf's; and it refuses a dict swept onto a config
group's key, which merges into the option chosen there whatever the
sweeper. Step 3 is chosen for what it does reach. A keyword sweep of
strings that Hydra's `choice()` would retype (`multirun(['1.5', '1.50'])`,
`'1e3'`, `'null'`) is refused before launch today (#319, #341;
`_swept_strings_refusal`, `src/mushin/workflows.py:503`), with advice to
write a raw comma sweep instead; passed as data, those strings reach the
task as written. Owning the sweeper is also the spike's second condition:
by its own reading, it removes the undocumented Hydra invariant the spike's
design rested on.

Step 3 starts from the spike's "If it goes ahead" list: tokens in
base64url, old dirs read forever, an `override_dirname` subdir with a token
axis refused or rebuilt, `wait=False`/`collect`, `cells_per_job` and the
read-only tools tested on token dirs, and the new path behind a flag for a
release so a user can compare. Its costs stand as the spike measured them:
about 280 lines of source, dirs an older mushin cannot read, and larger
per-job pickles for long list axes.

What would change it:

- **Upstream stalls** (no Hydra release for about a year), or Hydra 1.5
  removes something `_hydra.py` cannot route around: the
  `Hydra.multirun` signature, `Singleton` state, or the
  `UNSAFE_DISABLE_EXECUTION_CHECKS` escape (then `zen` needs its own
  `instantiate`, M, not a new Hydra).
- **The maintainer narrows the contract** to Python values only: no raw
  overrides, no config groups, no `run()` inside Hydra apps. Then (c)
  shrinks to sweeper, runner and launchers, roughly steps 3 to 5.
- **Step 3 hits one of the spike's abandon criteria** (a value class that
  runs today hashing differently, a launcher that bypasses the wrapped
  loader), or reading across versions costs more than the refusals it
  removes; then the existing refusals, which fail before launch with
  advice, are the stopping point the spike named.
- **Measured overhead:** if composing per job (mushin_submitit's
  `load_sweep_config`, `launcher.py:543-595`) dominates short-cell sweeps.
  Not measured here.
- **The docs move off hydra-zen** to plain functions and dataclasses,
  which removes the reason hydra-core stays installed anyway.

### Decision

2026-12-04, by the maintainer: keep Hydra and OmegaConf; do steps 1 and 2
of (b); then build step 3, for the strings it lets keyword sweeps take, not
on the spike's revisit criterion, which #453 did not meet. Steps 4 and 5
and option (c) are not planned. The contract is not narrowed, and the docs
stay on hydra-zen.

Step 3 outcome, 2026-12-04: no sweeper was built. Where `choice()` would
not hand a swept string to its task as written (`'true'`, `'1'`, `"it's"`,
non-ASCII), which run() refused, an axis of two or more values is written as
a Hydra comma sweep instead: the basic sweeper keeps a comma sweep's quotes
in each job's override, so those strings reach the task as themselves, and
the sweep takes a null, which `choice()` does not. That reaches the goal of
step 3 for the strings run() refused. Every other axis is still written as
`choice()`, so every sweep that ran before is written byte for byte as it
was: writing every axis as a comma sweep would have quoted strings a typed
field takes only bare (an `Optional[int]` field's `'null'`, an Enum field's
`'1'`), and sweeps that ran would have failed at launch. Another sweeper is
handed `choice()`, as before, but for an axis holding None. An axis of one
value (which a comma sweep cannot hold) and an axis holding `${` (whose text
the sweep's readers look for) stay `choice()`, with their refusals.

## 7. Not verified

- No replacement was built or run; sizes are estimates from upstream line
  counts and mushin's call sites, not from a prototype.
- Third-party sweepers (Optuna, Nevergrad, Ax) and the Ray and RQ
  launchers were not run; their status comes from the docs and
  `workflows.py:1949-1956, 2076-2084`.
- Hydra 1.5's behaviour beyond the one sentence in the docs
  (`docs/guides/workflows.md:670-673`) is unknown; 1.4 comparisons are
  against 1.4.0rc3 and 2.4.1rc3 only, not the newer OmegaConf 2.4.1rc4.
- Whether users' tasks read `HydraConfig` directly is inferred from the
  docs, not from users (3.6).
- Per-job compose overhead was not measured.
- Line counts were taken on Linux; Windows and macOS were not checked for
  behaviour differences that a replacement would have to reproduce.
- The fragment count in section 5 is a keyword match, not a reading of
  each fragment.

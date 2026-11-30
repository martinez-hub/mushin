# Spike: swept values passed to jobs as data

Status: decided, not built (see "Decision" at the end). The prototype is on
branch `spike/swept-values-as-data` (on `fix/hydra-14`), off unless
`MUSHIN_TOKEN_AXES=1`.

## Question

Today `run()` writes every swept value as Hydra override text, and each job
reads it back through Hydra's grammar. That path mangles values (`'true'`
arrives as `True`, `"it's"` fails to parse, `None` crashes `choice()`), and
the defence is a growing set of pre-launch refusals (#319, #340, #341). The
spike tests the advisor's option C with application point I2: keep Hydra
enumerating the cells, but write each swept value that the text path cannot
carry as a self-describing token, and apply it as a Python value while the
job's config is composed.

## What was built

- **Token axes.** A keyword `multirun` axis holding any value outside the
  whitelist becomes one token axis, in the axis's place:
  `+_mushin_add.<key>=choice(mushin_<hex>,...)` (or `_mushin_set` when the
  config holds the key, the `+` the parameter's own override would not
  carry). A token is `mushin_` plus the hex of UTF-8 tagged JSON: scalars as
  themselves, a list as `{"l": [...]}`, a dict as `{"d": [[key, value], ...]}`
  so keys keep their type. Hex keeps the token in Hydra's unquoted-string
  alphabet, so the basic sweeper writes it into each job's override and every
  reader parses it back unchanged (property-tested).
- **Whitelist** (`_token_axes.token_values`): bool, int, float, and a string
  Hydra's sweeper writes and reads back as itself (asked of Hydra's own
  parser, `_swept_strings_read`). An axis stays text when any value holds
  `${` (the documented interpolation escapes), when a value has no token form
  (a dict key that is not a scalar, or a `None` key), when the key is a
  config group (a ConfigStore lookup) or a `hydra.` key, and when another
  sweeper is chosen (`sweeper=`, a raw `hydra/sweeper=` override, or the
  config's defaults list).
- **Application at composition** (`hydra_plugins/mushin_sweeper`): a sweep
  with a token axis gets `hydra/sweeper=mushin_basic`, a plugin that holds
  Hydra's basic sweeper and sets it up with a hydra context whose config
  loader is wrapped (`_token_axes.TokenLoader`). After Hydra composes a job's
  config, the wrapper decodes the reserved keys, applies each value with
  Hydra's own `ConfigLoaderImpl._apply_overrides_to_config` (an `Override` of
  type ADD or CHANGE holding the value), and deletes the reserved keys.
  `config.yaml`, `hydra.yaml`, callbacks, `hydra.*` interpolations and the
  task all see the values.
- **Readers.** `_parse_overrides` (so `multirun_task_overrides`,
  `_cell_overrides`, `target_dir_multirun_overrides`, `grid_size`, the dry
  run and the duplicate checks), `submitted_combos` and `_sets_interpolation`
  decode the reserved keys, whatever the flag says. The basic-sweeper checks
  (`run()`'s misread check, `show`'s grid size, `wait=False`) accept the new
  sweeper (`_hydra.BASIC_SWEEPERS`).
- **Boundary.** Every private Hydra use (`BasicSweeper`, the applier,
  `Override(_value=...)`) is a helper in `_hydra.py`; the plugin module
  imports nothing private and nothing of mushin's at module level.
- **Out of scope**, as briefed: config-group axes, fixed values, `hydra_list`,
  raw `overrides=[...]`, rebuilding `override_dirname`, Ray.

## Tests

`tests/test_token_axes.py` (21 tests) passes on Hydra 1.3.8 and 1.4.0rc3.

1. The values refused today (`None`, `'true'`, `"it's"`, `'héllo'`, `'a#b'`,
   `'1'`), plus `{'a b': 1}` and `[None, 'x']`, reach the task exactly as
   written; `to_xarray` and `load_from_dir` give the same dataset. A
   `target_job_dirs=` path holding `#` (refused today) runs. Seven dict keys
   Hydra cannot write (`'1'`, `'a '`, `'a:0,b'`, `'null'`, ...) reach the task.
2. Hypothesis: for a value the fixed text path composes, the token path
   composes the same config with the same `config_hash`, over 8 field types
   (Any, int, float, str, bool, Optional[str], list, dict, plus an added key)
   with and without `to_dictconfig`. In CI's `fast` profile it runs 10
   examples; a 2000-example run of the same property with counters (a
   scratch script, not committed): 919 cases composed on the fixed path,
   **919 equal hashes, 0 different, 0 where the token path failed**. 871 of
   them run today as swept text unchanged; all 871 equal. (512 were dict keys
   refused today; 569 failed on both paths, mostly a value the field rejects.)
3. A sweep of list and dict axes run with the flag off resumes with it on:
   0 task calls, no warning (warnings as errors). Under `submitit_local`, 0
   jobs submitted. A `cache_dir` filled by a text sweep is hit by a token
   sweep in a fresh `working_dir`: 0 calls. Token axes also run under joblib
   and `submitit_local`.
4. A mixed sweep (raw `+seed=0,1`, a token axis, a config-group axis) with
   `sample=5` maps every job number to the same combo, flag off and on.
5. A Hydra `on_job_start` callback, `.hydra/config.yaml` and the task all see
   the values; no reserved key is left in the config.
6. `hydra.sweep.subdir=${x}_${tag}` over a token axis names the dirs by the
   values (`1_it's`, `2_héllo`).
7. `test_override_grid.py`, `test_interpolated_overrides.py`,
   `test_resume.py`, `test_upstream_internals.py`, flag off: all pass on 1.3
   (226) and 1.4 (229, 1 skipped). Flag on: 37 failures, all in
   `test_override_grid.py`, the same 37 on both Hydra versions; the other
   three files pass. The 37:
   - 31 are refusals that no longer happen because the value now runs:
     misread or unparsable swept strings (#341: 19 tests, including the
     message-wording tests and the `sweeper="basic"` half of
     `test_another_sweeper_is_left_to_write_its_jobs`), dict keys Hydra
     cannot write (9), and three more refusal messages (`to_dictconfig`, a
     `str` field's advice, a one-value sweep).
   - 5 are sweeps that ran today and still give the task the same values, but
     whose `overrides.yaml` now holds tokens: a list/dict axis (1) and strings
     a typed field turns back, such as `'1'` into a `str` field (4).
   - 1 is a cost test: with the flag on, a string axis is read back through
     Hydra's parser twice (the whitelist, then the existing check).
8. HydraDDP, 2 CPU processes over gloo: each child rank's
   `.pl_hydra_rank_1/config.yaml` holds the token axis's values (`None`,
   `"it's"`, `{'a b': [None]}`) and no reserved key. 17 s.

A broader flag-off run (`test_workflows`, `test_show`, `test_show_progress`,
`test_sample`, `test_dry_run`, `test_cache_dir`, `test_submitit_launcher`,
`test_collect`, `test_submitit_local`, `test_sweep_decorator`,
`test_agents_md`): all pass, see "Broader regression run" below.

## Measurements

### 1. CHANGELOG classification

I could not reproduce the advisor's count of 68: the CHANGELOG has 254
entries (102 Fixed, 31 Changed). These 19, from all versions and the
unreleased fragments, concern values passed as override text or read back
from it; the rest do not.

| Entry | Class | With token axes |
| --- | --- | --- |
| 0.19.0 Changed (#341): swept strings that misread (`'true'`, `'null'`, `'1'`, `'1e3'`) or do not parse (`"it's"`, `#`, `~`, non-ASCII) are refused | A: mangled into the job | Removed for keyword axes: they run (test 1) |
| Live bug, not in the CHANGELOG: `multirun([None, ...])` raises `OverrideParseException` | A | Removed |
| 0.19.0 Fixed (#340): `hydra_list` backslashes, `None` as `'None'`, nested tuples/arrays; dict keys that do not read back are refused | A | Partly: removed inside a swept value (dict keys, arrays); `hydra_list` is fixed, out of scope |
| 0.18.1 (#320): backslashes doubled, swept or fixed | A | Partly: not needed for token axes; whitelisted strings and fixed values stay text |
| 0.10.0: a fixed string with `,` re-split into a sweep; fixed `"true"`/`"1"` | A | Not removed: fixed values out of scope (would be, as tokens) |
| 0.10.1 (#147): `working_dir` with `=` or `,` | A (a `hydra.*` override) | Not removed |
| 0.18.1 (#318): strings inside swept lists/dicts kept quoted, so all-NaN | B: text read back | Removed for token axes; raw sweeps, text axes and old dirs keep `_unquote` |
| 0.1.0: round-trip test excludes `null`/`none`/`nan`/`inf` strings | B | Removed for token axes |
| 0.10.1 (#145): a second `run()` reuses cached overrides | B (reader state) | Not removed |
| 0.10.1 (#147): params named `hydra...` dropped from the grid | B (override names) | Not removed; tokens add two reserved names a user key could collide with |
| 0.20.0 (#352, #386, #392, #393): interpolated fixed and swept values | C: interpolation | Not removed: `${` stays text |
| 0.20.0 (#383/#398, #397/#401): provenance as written, `${` backslash guide | C | Not removed |
| 0.20.0 (#382): NaN vs None and True vs 1 in records | records, not override text | Not removed |
| Unreleased: the string `'???'` refused | C: OmegaConf reads it as missing anywhere | Not removed: a token carries `'???'` and the refusal stays |
| Unreleased (Hydra 1.4): a group choice through a resolver | C (group axis) | Not removed: group axes stay text |

Net: three bug classes removed outright for keyword sweeps (misread or
unparsable swept strings, the `None` crash, quoted coordinates), two
partly, and the interpolation class, the largest recent one, not at all.

### 2. Cross-version resume

Seven sweeps built with `origin/main` (`f84c304`, 0.20.0 plus unreleased)
in a `git worktree`, then resumed with the spike, flag on and flag off:
list and dict axes; a `str` field swept over `'1'`, `'True'`, `'inf'`; an
`int` field over `'1'`, `'2'`; an `Optional[str]` field over `'1'`, `'007'`;
a whitelisted control; a dotted key (`model.width`) over lists; and a mixed
raw + token + group sweep with `sample=5`.

| | flag on | flag off |
| --- | --- | --- |
| Cells re-run | **0** in six sweeps; 3 in the sampled one, the 3 `sample=` had left out (resume and `sample` cannot combine) | same |
| Resume warnings | none | none |
| Token axes written by the resume | 6 of 7 (all but the control) | 0 |
| `cache_dir` filled by `origin/main`, hit by the spike in fresh dirs | 0 task calls in all 7 | |

The other direction: `origin/main` reading a dir the spike wrote with token
axes raises `KeyError: swept override '_mushin_add.x' not found in the job
config` from `load_from_dir`/`to_xarray`, in each of the six token sweeps;
the control loads. The spike reads both kinds of dir identically.

### 3. Per-job pickle size and `run()` overhead

What mushin's `submitit_local` launcher would pickle per job (the launcher
with its hydra context and master config, plus the job's params), measured
by stopping at `launch()`; nothing was submitted. Two shapes: S1, a token
axis of 2 lists times an int axis; S2, one axis of N lists `[i, 'x']`, the
worst case for text size. Flag off, the same values run as text.

| Cells | Shape | Per-job pickle, off | on | `multirun.yaml`, off | on |
| --- | --- | --- | --- | --- | --- |
| 10 | S1 | 64,379 B | 64,729 B | 3.9 kB | 4.1 kB |
| 10 | S2 | 64,339 B | 65,109 B | 4.0 kB | 4.6 kB |
| 1k | S1 | 68,170 B | 68,516 B | 7.7 kB | 7.9 kB |
| 1k | S2 | 83,994 B | 140,020 B (1.67x) | 23.6 kB | 79.5 kB |
| 50k | S1 | 342,186 B | 342,532 B | 282 kB | 282 kB |
| 50k | S2 | 1,242,010 B | 4,220,038 B (3.4x) | 1.18 MB | 4.16 MB |

A short token axis costs a few hundred bytes per job. A long one multiplies
the per-job pickle by up to 3.4x: the master config, which every job carries,
holds every token, and hex doubles the JSON, which itself adds a tag. The
per-job pickle was already O(N) (so O(N²) for the sweep) on the text path;
tokens raise its constant. Base64url (1.33x) instead of hex would cut most of
it.

`run()` time, a machine under load from two other suites (load average 7 to
27 on 4 cores), so differences under ~10% are noise:

| Cells | Shape | Up to `launch()`, off | on | `dry_run`, off | on |
| --- | --- | --- | --- | --- | --- |
| 10 | S1 / S2 | 0.77 / 0.60 s | 0.65 / 0.76 s | 0.03 / 0.02 s | 0.02 / 0.02 s |
| 1k | S1 / S2 | 46.0 / 50.0 s | 48.0 / 47.5 s | 0.05 / 0.20 s | 0.04 / 0.12 s |
| 1k, validation skipped | S1 / S2 | 0.24 / 0.70 s | 0.25 / 0.66 s | | |
| 50k, validation skipped | S1 / S2 | 4.4 / 24.7 s | 4.6 / 18.2 s | 1.5 / 7.8 s | 1.4 / 5.5 s |

At 1k cells `run()` is Hydra's `validate_batch_is_legal`, which composes
every cell in the driver (~45 ms each here); the 50k runs skip it (an
estimated 40 minutes per run) and it is measured on its own: one job's
`load_sweep_config`, median of 300, is **37.7 ms text, 39.2 ms token
(+1.4 ms, +4%)**. Each cell is composed twice (driver validation, then the
job), so a token cell costs about 3 ms more. Otherwise the token path adds
no measurable driver time; the whitelist check is one Hydra parse per string
axis, which the flag-on path does twice.

### 4. Lines

Against `fix/hydra-14`: `src` +521 / -11 lines, of which code (no blank,
comment or docstring lines) **+277 / -11**: `_token_axes.py` 181, the
sweeper plugin 33, `_hydra.py` helpers 19, `workflows.py` +40/-7, `_show.py`
and the submitit launcher +2/-2 each. Tests +670. Nothing of the text
machinery is deleted: the flag-off path, text axes, raw sweeps, fixed values
and every old dir still need it. A default-on version could retire the #319
misread refusal (`_swept_strings_refusal` 63 lines, `_job_value` 15, most of
the 155-line check block in `run()`), about 150 lines with their comments;
`_quoted`, `_unquote`, `_dict_key*` and `_swept_strings_read` (now also the
whitelist) stay. Net growth either way.

## What changes on disk

With the flag off: same sweeps (plain, lists, a `str` field, a dotted key,
fixed + `hydra_list`, a raw sweep, an interpolated axis) on `fix/hydra-14`
and on the spike, 124 YAML/JSON files compared after normalising run ids,
paths and times: **0 differ**. With the flag on, only the token-axis sweeps
differ, in `overrides.yaml`, `multirun.yaml`, `hydra.yaml` (task overrides,
`override_dirname`, the sweeper's target and choice) and the status record's
`choices["hydra/sweeper"]`; every `config.yaml` is identical in those
sweeps. One exception found: a token axis is applied after composition, so
when it precedes another added key, `config.yaml` lists it after that key
(`x: 1, tag: [1]` for `tag=..., x=...`). The fingerprint sorts keys, so the
hash is unaffected.

## The advisor's abandon criteria (section 4)

| Criterion | Hit? |
| --- | --- |
| A value class that runs today hashes differently | **No.** 919/919 property cases, 871 of them values that run today; 0 re-runs across versions in 7 sweeps; `cache_dir` hits across versions |
| I2 fails: the wrapped loader does not pickle, or a launcher bypasses `hydra_context.config_loader` | **No** for basic, joblib, `submitit_local` (driver validation, the driver's settled cells, and the job) and the HydraDDP child. Ray and RQ not tested |
| Defaults-list interpolation keyed on a token axis | **Moot.** Hydra resolves only group choices in a defaults list: `${name}` for a non-group key fails on the text path too, and the token path fails the same way (`ConfigCompositionException`); group axes stay text |
| Old mushin reading new dirs gives all-NaN | **Hit, more loudly than predicted:** `origin/main` raises `KeyError` naming the reserved key, for token-axis sweeps only |
| Private Hydra API | Contained: three uses, all in `_hydra.py`; the ADD and CHANGE branches of the applier are the same code on 1.3.8 and 1.4.0rc3 (1.4 changed DEL and added list extension, which the spike does not use). Pinned by one test |
| Long tokens in `override_dirname` subdirs (255-byte names) | Not tested (out of scope). It is real: a dict of about 120 characters gives a token over 255 bytes |
| The old-dir reading code never goes away | **Confirmed**: 11 lines deleted |

## Findings that differ from the advisor's report

- Not every sweep that runs today stays byte-identical except list and dict
  axes. A string that a typed field turns back (`'1'` into a `str` field, or
  into an `int` field) runs today but is outside the whitelist, so its axis
  becomes a token axis and its override files change. The task's values and
  the hash do not change. Telling these apart would take composing the
  config, which the whitelist avoids.
- Old mushin on new dirs raises instead of giving an all-NaN dataset.
- The defaults-list risk does not arise (above).
- A `None` dict key would have moved a pre-launch refusal to a failure in
  Hydra's validation, after `multirun.yaml` is written; the spike keeps such
  an axis as text, refused as today.
- The pickle cost is not "nothing else needs shipping": tokens are 3 to 4
  times the text of a short list value, and every job carries the master
  config.
- `config.yaml` key order can change (above).

## Riskiest part

The application point. Everything rests on an invariant Hydra does not
document: that every launcher composes each job through
`hydra_context.config_loader.load_sweep_config`, with the context the sweeper
set it up with. It holds for the four launchers tested, and for Hydra's own
basic launcher, joblib's `execute_job`, the submitit plugin's `__call__`
and mushin's `_composed`, by reading their code. A launcher that builds its
own loader (or Hydra moving composition elsewhere) would run the job with
the reserved key in its config and the parameter missing: the task fails
loudly, but every cell does. Second: values applied after composition rather
than in override order, which changes key order and would change the
outcome if a raw override also set the same key.

Checked once by a scratch script, not as tests: under `submitit_local` with
a token axis, `wait=False` then `mushin.collect` gives the values as written;
`cells_per_job=2` runs 6 cells in 3 jobs with the values as written; `show`
lists the cells by value and its progress line counts the grid (6 of 6).

## Not verified

- Ray, RQ and other third-party launchers; `submitit_slurm` on a cluster
  (only `submitit_local`).
- `best`, `diff`, CSV export and the MCP server on token-axis dirs (they
  read `config.yaml` and records, or `_parse_overrides`, which decodes; not
  run).
- `override_dirname`-based subdirs; `RobustnessCurve` and `Study` with token
  axes; Enum, Union and nested structured-config fields in the hash property;
  Windows; Python other than 3.13.
- The full suite with the flag on: only the four named files and the new one.
- Timings were taken on a loaded machine; the 50k runs skipped Hydra's
  validation compose, measured per cell instead.

## Broader regression run

Flag off, Hydra 1.3, the eleven files named under Tests plus
`test_upstream_internals`: **599 passed, 1 skipped**, 0 failed (13.5 min,
2 workers).

## Recommendation

**Go, narrowly.** Token axes applied at composition did what the spike had
to show: values that are refused or crash today reach the task as written,
on every launcher tested and in a HydraDDP child; no value class that runs
today hashes differently; a sweep made by `origin/main` resumes and hits its
cache with no cell re-run; and flag off leaves every file byte-identical.
None of the advisor's abandon criteria was hit.

What it buys is narrow: it removes the misread-string class (#319/#341), the
`None` crash and quoted coordinates for keyword sweeps, and lets dict keys
and `'#'` paths through; it does not touch interpolations, fixed values or
raw sweeps, and deletes no code. Its costs are a second sweeper, a wrapped
config loader resting on an undocumented Hydra invariant, two reserved key
names, larger pickles for long axes, and dirs that older mushin cannot read.

If it goes ahead: encode tokens in base64url rather than hex; make the
whitelist accept strings a typed field turns back only if composing for it
proves cheap, else accept the override change; refuse or rebuild an
`override_dirname` subdir with a token axis; read old dirs forever; test
`wait=False`/`collect`, `cells_per_job` and the read-only tools on token
dirs; and keep it behind the flag for a release so a user can compare. If
the maintainer weighs the loader invariant and the cross-version read
breakage above the refusals it removes, the existing refusals (which already
fail before launch, with advice) are a defensible stopping point.

## Decision

Not now. The spike showed the design works, and what it removes is narrow:
three classes of value for keyword sweeps, two of which are already refused
before launch with advice. Against that it adds about 280 lines of source
and a second sweeper, rests every launch on a Hydra invariant no document
states (each job composed through `hydra_context.config_loader`), writes
dirs an older mushin cannot read, and grows each job's pickle severalfold
for long list axes. That is the wrong direction while mushin is shrinking
what it depends on inside Hydra (`src/mushin/_hydra.py`).

The one crash it surfaced, `multirun([None, 1])`, is fixed without it: run()
refuses a swept None before launch and names the comma sweep that runs it.

Revisit if a later change makes the refusals grow again (a new class of
mangled value), or if mushin comes to own its sweeper, which would remove
the undocumented invariant.

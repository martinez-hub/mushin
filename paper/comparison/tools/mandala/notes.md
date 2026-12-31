# mandala (PyPI `pymandala` 0.2.0a0), Python 3.12

`D` is <https://amakelov.github.io/mandala>, `R` <https://github.com/amakelov/mandala>, `S` the
installed `mandala/`. No telemetry found in the source. What the versions pinned here avoid:
- The import fails until pyarrow, tqdm, graphviz and IPython, which it does not require, are there.
- pandas 3: `ComputationFrame.df()` raises `AttributeError: 'DataFrame' object has no attribute
  'applymap'` (`S/cf.py:1665`).
- Python 3.13 passes every probe too, but with `deps_path` any function in the folder that holds
  another, a lambda say, raises `TypeError: _Instruction.__new__() got an unexpected keyword
  argument 'is_jump_target'` (`S/deps/utils.py:156`). 3.12 does not.

## Probes

- **fresh, again, extended**: 12, 0 and 4 computed. `@op` "automatically reuses past results" <R>.
- **killed**: 0 of 5 finished cells again. A call is written when its `with storage:` ends
  (`S/storage.py:1206`), so the script opens one per cell. With one block around the loop, the
  documentation's form, 5 of 5 were computed again.
- **failing**: stops at the failed cell, exit 1: 7 others finished, the next run computes 5 (the same
  with one block, which saves on an exception too). No option to go on was found.
- **edited_body, edited_constant**: both noticed, 12 computed. mandala names what changed (`train`,
  `SPLIT`), shows the diff and asks "Does this change require recomputation of dependent calls?";
  after `n` it computed 0. No option answers it, so `rerun` pipes `yes` to it; with no input the run
  ends in `EOFError`, with no dataset.
- **parallel**: by hand, a process pool (`tool.json`). Planned: "support parallelization of `@op`
  execution via e.g. `dask` or `ray`" <R>. The dataset is right, but the next run computed 6 of the
  12 again: each process overwrites the one row that holds all versions (`S/storage.py:176`). Without
  `deps_path` it computed 0.

## Following the code

Off by default: without `deps_path` both edits are missed. "Passing a value to the `deps_path`
parameter of the `Storage` class enables dependency tracking and versioning." <D/topics/04_versions/>
`op(train)` is then followed with the globals it reads. Other functions of the folder that it calls
must be marked: tracking "requires you to explicitly put `@track` on non-memoized functions and classes
you want to track" (same page). With toy modules I found:
- An unmarked one stops the run, whether it is in the same module or imported by name from another:
  `ValueError: Function/class <function far at 0x...> from module other is accessed but not tracked`
  (`S/deps/tracers/dec_impl.py:71`). With `@track`, edits of its body and of its globals are noticed.
- Reached as `other.far(x)`, an unmarked one gives no error, and an edit of it is missed; so is one of
  a constant read as `other.OFFSET`. Modules are left out (`S/deps/utils.py:76`).

A global that joblib cannot hash, such as a dict of lambdas, raises "Failed to hash global variable"
at the next `with storage:`, though `skip_unhashable_globals=True` is the default: it is not passed on
in `S/deps/versioner.py:162`. `track_globals=False` avoids that, and no constant is followed.
`deps_path="__main__"`, usual in the documentation, raises `KeyError` for the imported `train`.

## Questions

- **SLURM**, **statistical tests**, **git commit or library versions**: none.
- **Arrays**: no xarray; `ComputationFrame.df()` gives a DataFrame, `to_xarray` is by hand (line 18).
- **More than a small sweep library**: programs of many memoized functions, queries over how results
  came about (`ComputationFrame`), all versions of the code with diffs, and the old results again when
  the code is put back. Its author: "The versioning system is currently not feature-rich and
  documented enough for realistic use cases." <R> Alpha; last commit January 2025.

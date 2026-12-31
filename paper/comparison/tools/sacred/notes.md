# Sacred 0.8.7 (Nov 2024, the newest release)

Python 3.13, the newest it runs on: on 3.14 `import sacred` raises, as
`sacred/utils.py:677` calls `pkgutil.find_loader`. A plain install with today's
setuptools fails to import on 3.13 too: `dependencies.py:11` does `import pkg_resources`,
undeclared and removed in setuptools 82; hence the pin to 81. No telemetry.
DOC = https://sacred.readthedocs.io/en/stable (built from 0.8.4). Sacred records single
runs; by hand are `completed()` in `sweep.py`, the loop and the table. A run returns its cell
with its score: Sacred keeps the configuration in another file, and reading both takes three
lines more.

- **fresh**: 12 runs, each a directory `runs/<id>/` written by the FileStorageObserver.
  Recorded by itself: git commit and dirty flag, a copy and md5 of source files, CPU,
  hostname, OS, Python version, times, stdout, result. "Sacred will also collect the url
  of the repository, the current commit hash and whether the repository is dirty"
  (DOC/collected_information.html). scikit-learn's version is NOT recorded: by default
  only modules the experiment's own file imports are looked at (`settings.py:112`), and
  versions are found by `top_level.txt` (`dependencies.py:529`), which the scikit-learn,
  pandas and scipy wheels lack. Two one-line ways list it in the experiment info (tried
  apart from the probe): `SETTINGS.DISCOVER_DEPENDENCIES = "pkg"` (every installed
  package; only in a comment of `settings.py`) or `ex.add_package_dependency(...)`.
- **again**: 0 computed. By hand: `completed()` and the `if` in the loop. Sacred never skips a run.
- **killed**: a cut run stays `RUNNING`, and `completed()` takes only `COMPLETED` ones: "the
  status of the crashed run will still be RUNNING" (same page). `run.json` is emptied and
  rewritten in place (`file_storage.py:218-221`), so a kill at that moment can leave
  it empty, which stops the script (`JSONDecodeError`; seen after emptying one by hand). A
  `try` around the reading would pass over such a run. This probe kills while a cell
  computes, so it does not meet that: 7 of 7 runs were right. A kill between the end of `train` and Sacred's
  `COMPLETED` loses a finished cell: 0 were computed again in 6 of 7 runs, 1 in the other.
- **failing**: Sacred records `FAILED` and the traceback, then raises again
  (`run.py:255-256`), so the plain loop stops: 7 others ran, 5 cells are left. With a
  hand-written `try/except` around `ex.run` (3 more lines): exit 0, 11 others ran, 1 left.
- **extended**: 4 new, 0 old. By hand, as in *again*.
- **edited**: 0 computed, old dataset. Each run keeps the md5 and a copy of `model.py`,
  but nothing compares them, whatever was edited (function or constant). By hand it can be
  done: with the experiment in its own `experiment.py` and `completed()` comparing the
  recorded md5s with `ex.get_experiment_info()["sources"]`, the probe gives 12 computed
  and the right dataset, and *extended* still 4 and 0. A file that only `model.py` imports
  is not among the sources unless `SETTINGS.DISCOVER_SOURCES = "sys"` (tried).
- **parallel**: 2 at a time, by hand with `multiprocessing.Pool` (3 lines more). The
  observer allows several processes on one directory ("Catch race conditions",
  `file_storage.py:123`). In a trial, joblib's processes failed to run an `ex` defined
  in the script, and threads lost records (one observer holds one run at a time).

- SLURM: not in Sacred. It can queue runs (`--queue`), but "there is no further support
  for this workflow" (DOC/experiment.html). SEML (0.5.7, May 2026, another project) adds
  YAML grids, duplicate detection and SLURM on top of Sacred, and needs a MongoDB
  (https://pypi.org/project/seml/). Not tried: it needs a server.
- Labeled arrays or a DataFrame: neither. Incense, the reader the README names, was last
  released in 2022 and does not build on Python 3.13. With the SqlObserver on SQLite,
  `pd.read_sql` reads the runs, but two processes starting at once failed in a trial.
- Statistical tests between methods: none.
- Code changes: recorded, not detected (see *edited*).
- More than a small library: config scopes, named configs and injection, a CLI for every
  experiment (`with n_train=400`, `print_config`), automatic seeding, stdout capture,
  heartbeats, live metrics, artifacts; observers for MongoDB, SQL, TinyDB, S3, GCS, Slack,
  Telegram; web dashboards by others (Omniboard, Sacredboard).

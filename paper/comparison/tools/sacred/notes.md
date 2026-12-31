# Sacred 0.8.7 (Nov 2024, the newest release)

Python 3.13, the newest it runs on: on 3.14 `import sacred` raises, as
`sacred/utils.py:677` calls `pkgutil.find_loader`. A plain `pip install sacred` with
today's setuptools fails to import on 3.13 too: `dependencies.py:11` does
`import pkg_resources`, undeclared and removed in setuptools 82; hence the pin to 81.
No telemetry. DOC = https://sacred.readthedocs.io/en/stable (built from 0.8.4).
Sacred records single runs. The grid, skip and table are by hand: `completed()`
(sweep.py 22-30), the loop (34-37), pandas to xarray (38-39).

- **fresh**: 12 runs, each a directory `runs/<id>/` (`run.json`, `config.json`,
  `cout.txt`), written by the FileStorageObserver. Recorded by itself: git commit and
  dirty flag, a copy and md5 of source files, CPU, hostname, OS, Python version, times,
  stdout, result. "Sacred will also collect the url of the repository, the current commit
  hash and whether the repository is dirty" (DOC/collected_information.html).
  scikit-learn's version is NOT recorded: by default only modules imported by the file
  that makes the `Experiment` are looked at (`settings.py:112`), and versions are looked
  up by `top_level.txt` (`dependencies.py:529`), which the scikit-learn, pandas and scipy
  wheels no longer have. Either of these records it (both tried): the line
  `SETTINGS.DISCOVER_DEPENDENCIES = "pkg"` (every installed package; only in a comment
  of `settings.py`), or `ex.add_package_dependency(name, version)` (documented).
- **again**: 0 computed. By hand: lines 27 and 36. Sacred never skips a run.
- **killed**: 0 finished cells computed again. The cut run stays `RUNNING`, and line 27
  takes only `COMPLETED` ones: "the status of the crashed run will still be RUNNING"
  (same page). `run.json` is rewritten in place (`file_storage.py`, `save_json`), so a
  kill during that write could leave a file that `completed()` cannot parse; not seen.
- **failing**: Sacred records `FAILED` and the traceback, then raises again
  (`run.py:255-256`), so the plain loop stops: 7 others ran, 5 cells are left. With a
  hand-written `try/except` around `ex.run` (3 more lines): exit 0, 11 others ran, 1 left.
- **extended**: 4 new, 0 old. By hand, as in *again*.
- **edited**: 0 computed, old dataset. Each run keeps the md5 and a copy of `model.py`,
  but nothing compares them. By hand it can be done: with the experiment in its own
  `experiment.py` and `completed()` also comparing the recorded md5s with
  `ex.get_experiment_info()["sources"]`, the probe gives 12 computed and the right
  dataset, and *extended* still 4 and 0. By default a file that only `model.py`
  imports is not among the sources; `SETTINGS.DISCOVER_SOURCES = "sys"` adds it (tried).
- **parallel**: 2 at a time, by hand with `multiprocessing.Pool` (3 lines more). The
  observer allows several processes on one directory ("Catch race conditions",
  `file_storage.py:123`). In a trial, joblib's processes failed to run an `ex` defined
  in the script, and threads lost records (one observer holds one run at a time).

Warnings `Added new config entry` are logged because the script defines no `@ex.config`
defaults, which every cell would override.

- SLURM: not in Sacred. It can queue runs (`--queue`), but "there is no further support
  for this workflow" (DOC/experiment.html). SEML (0.5.7, May 2026, another project) adds
  YAML grids, duplicate detection and SLURM on top of Sacred, and needs a MongoDB:
  "the missing link between ... `Slurm`, ... `sacred`, and a `MongoDB`"
  (https://pypi.org/project/seml/). Not tried: it needs a server.
- Labeled arrays or a DataFrame: neither. Incense, the reader the README names, was last
  released in 2022 and its sdist does not build on Python 3.13 (`SafeConfigParser`).
- Statistical tests between methods: none.
- Code changes: recorded, not detected (see *edited*).
- More than a small library: config scopes, named configs and injection, a CLI for every
  experiment (`with n_train=400`, `print_config`), automatic seeding, stdout capture,
  heartbeats, live metrics, artifacts and resources; observers for MongoDB, SQL, TinyDB,
  S3, GCS, Slack, Telegram; web dashboards by others (Omniboard, Sacredboard).

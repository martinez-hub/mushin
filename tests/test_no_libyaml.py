# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""mushin with a PyYAML that has no libyaml.

PyYAML's wheels bundle libyaml, and every CI leg installs one (6.0.4 has
wheels for Python 3.11 to 3.15 on Linux, macOS and Windows), so no leg runs
without it. A PyYAML built from source without libyaml's headers is still a
user's install: there `yaml._yaml` does not exist, mushin's fast hydra.yaml
read (`_hydra_yaml`) steps aside, every hydra.yaml goes to OmegaConf, and the
nesting check (`_hydra.check_yaml_nesting`) parses in Python. Each test here
runs that configuration in a fresh interpreter in which `yaml._yaml` cannot
be imported, beside one with PyYAML as installed, and requires the same
results from both.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from mushin import multirun
from mushin._resume import STATUS_FILE
from mushin.workflows import MultiRunMetricsWorkflow

# argv: "hidden" or "installed", then a JSON list of hydra.yaml files to read
# and the sweep directory to reload. Prints one JSON line.
_CHILD = """
import json
import sys

if sys.argv[1] == "hidden":
    # What a PyYAML built without libyaml lacks: its binding. yaml.cyaml then
    # fails to import, and PyYAML sets __with_libyaml__ = False.
    sys.modules["yaml._yaml"] = None

import yaml

from mushin import _hydra_yaml
from mushin._hydra_yaml import read_hydra_job
from mushin.workflows import MultiRunMetricsWorkflow


def outcome(path):
    try:
        return ["returns", repr(read_hydra_job(path))]
    except Exception as e:
        # The cause too: load_yaml's contract wraps a parse failure in
        # YamlReadError, so the cause says which check refused the file.
        cause = type(e.__cause__).__name__ if e.__cause__ is not None else None
        return ["raises", type(e).__name__, cause]


ds = MultiRunMetricsWorkflow().load_from_dir(sys.argv[3], "mushin_metrics.json")
print(json.dumps({
    "libyaml": [
        yaml.__with_libyaml__,
        hasattr(yaml, "CBaseLoader"),
        _hydra_yaml.CParser is not None,
        _hydra_yaml._plain_codecs() is not None,
    ],
    "reads": [outcome(p) for p in json.loads(sys.argv[2])],
    "dataset": ds.to_xarray().to_dict(data="list"),
}, default=str))
"""


def _run_child(mode: str, files, sweep) -> dict:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _CHILD,
            mode,
            json.dumps([str(f) for f in files]),
            sweep,
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.config_group("model")
def test_a_sweep_reads_back_alike_without_libyaml(tmp_path, restore_config_group):
    """A reload that reads every cell's hydra.yaml (a sweep from before the
    status records held the job fields), and reads of the files OmegaConf
    resolves, refuses or finds too deep, give the same results with and
    without libyaml."""
    from hydra.core.config_store import ConfigStore
    from hydra_zen import make_config

    cs = ConfigStore.instance()
    cs.store(group="model", name="small", node={"width": 4})
    cs.store(group="model", name="big", node={"width": 8})

    class G(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed, model=None):
            return dict(w=float(model["width"]) * seed)

    sweep = tmp_path / "s"
    G(make_config(model=None, seed=0)).run(
        working_dir=str(sweep), model=multirun(["small", "big"]), seed=multirun([1, 2])
    )
    cells = sorted(p for p in sweep.iterdir() if (p / STATUS_FILE).is_file())
    assert len(cells) == 4
    for cell in cells:
        # As a sweep from before mushin 0.17 recorded them, so the reload
        # takes each cell's job number and choices from its hydra.yaml.
        status = cell / STATUS_FILE
        record = json.loads(status.read_text(encoding="utf-8"))
        del record["job_num"], record["choices"]
        status.write_text(json.dumps(record), encoding="utf-8")

    odd = {
        "interpolated": "base: 3\nhydra:\n  job:\n    num: ${base}\n",
        "missing": "hydra:\n  job:\n    num: ???\n",
        "unparsable": "hydra:\n  job:\n    num: [1\n",
        "hand_edited": "hydra:\n\tjob:\n    num: 1\n",
        "deep": "hydra:\n  job:\n    num: 0\n  junk: " + "[" * 600 + "]" * 600 + "\n",
        "deeper": "hydra:\n  job:\n    num: 0\n  junk: "
        + "[" * 5000
        + "]" * 5000
        + "\n",
    }
    files = [cell / ".hydra" / "hydra.yaml" for cell in cells]
    for name, text in odd.items():
        path = tmp_path / f"{name}.yaml"
        path.write_text(text, encoding="utf-8")
        files.append(path)

    hidden = _run_child("hidden", files, str(sweep))
    installed = _run_child("installed", files, str(sweep))

    # The configuration under test: no libyaml anywhere mushin looks for it.
    assert hidden.pop("libyaml") == [False, False, False, False]
    installed.pop("libyaml")
    assert hidden == installed
    reads = hidden["reads"]
    assert [r[0] for r in reads[:4]] == ["returns"] * 4
    assert reads[4] == ["returns", "(3, None)"]  # the interpolation resolved
    # Too deeply nested: refused by the nesting guard (its RecursionError,
    # wrapped as load_yaml's contract says), not by a parser crash.
    assert reads[-2:] == [["raises", "YamlReadError", "RecursionError"]] * 2
    model = hidden["dataset"]["coords"]["model"]["data"]
    assert model == ["small", "big"]  # keyed by the choices read from hydra.yaml
    assert hidden["dataset"]["data_vars"]["w"]["data"] == [[4.0, 8.0], [8.0, 16.0]]

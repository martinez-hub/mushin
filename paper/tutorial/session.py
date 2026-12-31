# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Do what Section 3 of the paper tells its reader to do, in order, and keep
what the programs print: the paper shows these files, so no output in it is
typed by hand.

    python session.py            # about three minutes, in a fresh directory

It needs a SLURM to submit to: `tests/slurm_cluster/start.sh` starts one on this
machine. Writes `../results/tutorial.json` and the texts under `../results/tutorial/`.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
from common import RESULTS, save  # noqa: E402

OUT = RESULTS / "tutorial"
PROGRESS = (
    "import contextlib, io, mushin\n"
    "with contextlib.redirect_stdout(io.StringIO()):\n"
    "    shown = mushin.show('digits_sweep')\n"
    "print(shown.progress)"
)


def python(project, *args, **popen):
    return subprocess.Popen(
        [sys.executable, *args],
        cwd=project,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **popen,
    )


def printed(project, *args):
    """What a program printed itself: Hydra's own lines are left out."""
    out, err = (process := python(project, *args)).communicate()
    assert process.returncode == 0, err
    lines = [x for x in out.splitlines() if "[HYDRA]" not in x]
    return "\n".join(lines).strip() + "\n", err


def results(project, sweep="digits_sweep"):
    """The time each finished cell was computed, from the cells' own records: a
    cell that is computed again gets a new one, a reused cell keeps its own."""
    times = set()
    for status in project.glob(f"{sweep}/*/mushin_cell_status.json"):
        if json.loads(status.read_text())["status"] == "completed":
            made = status.with_name("mushin_provenance.json")
            times.add(json.loads(made.read_text())["timestamp"])
    return times


def output(*command):
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def edit(project, file, old, new):
    text = (project / file).read_text()
    assert text.count(old) == 1, (file, old)
    (project / file).write_text(text.replace(old, new))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    facts = {}

    def keep(name, text):
        (OUT / f"{name}.txt").write_text(text)
        print(f"--- {name}\n{text}", end="")

    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        for file in ("models.py", "digits.py", "analyze.py", "cluster.py"):
            shutil.copy(HERE / file, project)
        (project / ".gitignore").write_text("digits_sweep/\n__pycache__/\n")
        git = ["git", "-c", "user.name=reader", "-c", "user.email=reader@localhost"]
        for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "digits"]):
            subprocess.run([*git, *command], cwd=project, check=True)

        # The first run is killed about a third of the way.
        first = python(project, "digits.py", start_new_session=True)
        while len(results(project)) < 40:
            assert first.poll() is None, first.communicate()
            time.sleep(0.02)
        os.killpg(first.pid, signal.SIGKILL)
        first.communicate()
        keep("killed", printed(project, "-c", PROGRESS)[0])
        before = results(project)

        facts["finished before the kill"] = len(before)

        def computed():
            nonlocal before
            now = results(project)
            new, before = len(now - before), now
            return new

        # Run again, it computes the others.
        text, _ = printed(project, "digits.py")
        keep("dataset", text)
        facts["after the kill"] = computed()
        facts["cells"] = len(before)
        printed(project, "digits.py")
        facts["again"] = computed()

        text, _ = printed(project, "analyze.py")
        means, compared = text.split("  metric", 1)
        keep("means", means)
        keep("compare", "  metric" + compared)

        # What one cell keeps: some fields of its two records, as they are.
        cell = project / "digits_sweep" / "0"
        status = json.loads((cell / "mushin_cell_status.json").read_text())
        origin = json.loads((cell / "mushin_provenance.json").read_text())
        status["code_deps"] = status["code_deps"]["code"]
        origin["git"].pop("root")  # this script's temporary folder
        origin["packages"] = {k: v for k, v in origin["packages"].items() if v}
        fields = {
            "mushin_cell_status.json": (status, "status", "combo", "code_deps"),
            "mushin_provenance.json": (
                origin,
                *("timestamp", "python", "git", "packages"),
            ),
        }
        lines = []
        for file, (record, *names) in fields.items():
            lines += [file, *(f'  "{n}": {json.dumps(record[n])}' for n in names)]
        keep("record", "\n".join(lines) + "\n")
        facts["files of a cell"] = sorted(
            str(f.relative_to(cell)) for f in cell.rglob("*") if f.is_file()
        )

        # Two more seeds.
        edit(project, "digits.py", "range(10)", "range(12)")
        printed(project, "digits.py")
        facts["two more seeds"] = computed()

        # The same on two worker processes, elsewhere: the same numbers.
        shutil.copy(project / "digits.csv", project / "serial.csv")
        edit(
            project,
            "digits.py",
            'working_dir="digits_sweep",',
            'working_dir="parallel", launcher="joblib", '
            "launcher_config=dict(n_jobs=2),",
        )
        printed(project, "digits.py")
        serial = (project / "serial.csv").read_text()
        facts["joblib gives the same table"] = (
            project / "digits.csv"
        ).read_text() == serial

        # The models change: every cell runs again, and says why.
        shutil.copy(HERE / "digits.py", project)
        edit(project, "digits.py", "range(10)", "range(12)")
        edit(project, "models.py", "SVC()", "SVC(C=10)")
        _, err = printed(project, "digits.py")
        facts["the models changed"] = computed()
        warned = [x for x in err.splitlines() if "UserWarning: resume:" in x]
        assert len(warned) == 144, len(warned)
        keep("changed", warned[0].split("UserWarning: ")[1] + "\n")

        # The study as it was, as SLURM jobs: submitted and left, then collected.
        for file in ("models.py", "digits.py"):
            shutil.copy(HERE / file, project)
        printed(project, "cluster.py")
        while output("squeue", "--noheader"):
            time.sleep(1)
        shutil.copy(project / "analyze.py", project / "collect.py")
        edit(project, "collect.py", "digits_sweep", "digits_slurm")
        text, _ = printed(project, "collect.py")
        facts["slurm gives the same analysis"] = text == means + "  metric" + compared
        facts["cells computed on slurm"] = len(results(project, "digits_slurm"))
        records = project.glob("digits_slurm/*/mushin_cell_status.json")
        jobs = {json.loads(r.read_text())["job_id"] for r in records}
        states = output("sacct", "-X", "-n", "-o", "State", "-j", ",".join(jobs))
        assert set(states.split()) == {"COMPLETED"}, states
        facts["slurm jobs"] = len(jobs)
        facts["slurm"] = output("sinfo", "--version")
    save("tutorial", facts)


if __name__ == "__main__":
    main()

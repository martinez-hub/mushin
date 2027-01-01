# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Write numbers.tex: every measured number and table row the paper quotes,
from the files in results/. The paper holds none of them itself, so it cannot
disagree with what was measured. Needs only the standard library.

    python report.py            # write numbers.tex
    python report.py --check    # fail if it is out of date, or if the paper has
                                # an uncited or missing reference, a to-do or
                                # a date that changes with the day
    python report.py --against DIR  # fail if another run of the comparison,
                                # saved there, found anything else
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
OUT = PAPER / "numbers.tex"
#: What was measured with an installed mushin, which must share one environment:
#: the report states it once for all of them.
MEASURED = ("overhead", "crash", "edits", "tutorial", "claims")
#: The changes of results/edits.json that make every old result wrong, as the
#: text names them: those that mushin notices, and those that it does not.
NOTICED = [
    "the task function",
    "a function in an imported module",
    "a constant two imports away",
]
BLIND_SPOTS = [
    "a module loaded with \\code{importlib}",
    "a data file the task reads",
    "a setting the driver script changes in place",
]
#: What the text says of the changes in results/more_edits.json: the tools that
#: ended with the right dataset, and those that computed cells for it.
MORE_EDITS = {
    "unused": ({"mushin", "checkpointer", "mandala", "krum"}, {"mushin"}),
    "undone": ({"mushin", "checkpointer", "mandala", "krum"}, {"mushin"}),
    "setting": (
        {"checkpointer", "mandala", "krum"},
        {"checkpointer", "mandala", "krum"},
    ),
    "by_importlib": ({"mandala", "krum"}, {"mandala", "krum"}),
}
#: The changes after which it computed cells that did not need it.
NEEDLESS = [
    "a comment inside the task function",
    "a function of an imported module that the task never calls",
    "a seed added to the grid and to a table the task reads",
]


def load(name: str) -> dict:
    return json.loads((PAPER / "results" / f"{name}.json").read_text(encoding="utf-8"))


def count(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def word(n: int) -> str:
    small = "zero one two three four five six seven eight nine ten".split()
    return small[n] if n < len(small) else str(n)


def compared(results: Path = PAPER / "results" / "comparison") -> list[dict]:
    """Each tool's results, with what its tool.json declares, mushin first and
    then by the lines its script took."""
    tools = []
    for path in sorted(results.glob("*.json")):
        tool = json.loads(path.read_text(encoding="utf-8"))
        declared = PAPER / "comparison" / "tools" / path.stem / "tool.json"
        tool["id"] = path.stem
        tool["declared"] = json.loads(declared.read_text(encoding="utf-8"))
        tools.append(tool)
    return sorted(
        tools, key=lambda t: (t["id"] != "mushin", sum(t["lines"].values()), t["name"])
    )


def behavior(tool: dict) -> dict[str, str]:
    """What the probes saw a tool do, as the table's symbols. What a script does
    by hand is marked as such, for the credit or the blame is then not the tool's."""
    probes, by_hand = tool["probes"], tool["declared"]["by_hand"]

    def mark(happened: bool, what: str) -> str:
        if not happened:
            return r"\no{}"
        return r"\byhand{}" if what in by_hand else r"\yes{}"

    # A mark in the table means nothing beside a wrong dataset.
    wrong = [n for n, p in probes.items() if p.get("dataset right") is False]
    if (
        set(wrong) - {"edited_body", "edited_constant"}
        or not (probes["failing"]["dataset right after it"])
    ):
        sys.exit(f"{tool['name']}: a wrong dataset: {wrong}")

    # Nor beside a test that did not test anything.
    if (
        probes["fresh"]["cells computed"] != 12
        or probes["extended"]["new cells computed"] != 4
        or probes["killed"]["cells finished before the kill"] < 5
        or probes["parallel"]["cells at one time"] < 2
        or any(
            probes[edit]["cells whose score changed"] != 12
            for edit in ("edited_body", "edited_constant")
        )
    ):
        sys.exit(f"{tool['name']}: a test did not do what it is for")

    reuses = (
        probes["again"]["cells computed"] == 0
        and probes["killed"]["finished cells computed again"] == 0
        and probes["extended"]["old cells computed again"] == 0
    )
    # The table's column is what tool.json declares: hold it to what was found.
    commit, found = (
        tool["declared"]["records_commit"],
        probes["fresh"]["recorded"]["git commit"],
    )
    if (commit is True) != (found is not None):
        sys.exit(f"{tool['name']}: records_commit is {commit}, found: {found}")
    goes_on = probes["failing"]["other cells that finished"] == 11
    body = probes["edited_body"]["dataset right"]
    constant = probes["edited_constant"]["dataset right"]
    if constant and not body:
        sys.exit(f"{tool['name']}: the table has no mark for this")
    return {
        # The caption says what the star stands for.
        "reuse": mark(reuses, "reuse") + "$^{*}$" * ("new cells" in by_hand),
        "failures": r"\notasked{}"
        if "loop" in by_hand and not goes_on
        else mark(goes_on, "failures"),
        "edits": r"\notasked{}"
        if "reuse" in by_hand and not body
        else "function"
        if body and not constant
        else "listed"
        if constant and "listed" in by_hand
        else tool["declared"]["compares"]
        if not body and "compares" in tool["declared"]
        else mark(constant, "edits") + r"$^{\dagger}$" * ("answer" in by_hand),
        "dataset": mark(True, "dataset"),
        "commit": "option"
        if tool["declared"]["records_commit"] == "option"
        else mark(tool["declared"]["records_commit"], "commit"),
        "slurm": {"yes": r"\yes{}", "plugin": "plugin", "no": r"\no{}"}[
            tool["declared"]["slurm"]
        ],
    }


def discussed(tools: list[dict]) -> dict[str, str]:
    """The counts in the discussion of the table, once the results bear out the
    sentences that name tools: change the text and this together."""
    seen = {tool["id"]: behavior(tool) for tool in tools if tool["id"] != "plain"}
    lines = {tool["id"]: sum(tool["lines"].values()) for tool in tools}

    def those(what: str, *marks: str) -> set[str]:
        return {name for name, marked in seen.items() if marked[what] in marks}

    reusing = {name for name in seen if seen[name]["reuse"].startswith(r"\yes{}")}
    stale = {
        tool["id"]
        for tool in tools
        for edit in ("edited_body", "edited_constant")
        if tool["id"] in reusing and tool["probes"][edit]["dataset is the old one"]
    }
    said = {
        "a labeled dataset, finished cells skipped, going on after a failure": (
            reusing & those("failures", r"\yes{}") & those("dataset", r"\yes{}"),
            {"mushin", "pipefunc", "xyzpy", "xsweep", "sweepexp", "bencher"},
        ),
        "new cells, taken in by the closest tools": (
            {
                tool["id"]
                for tool in tools
                if tool["id"] in {"pipefunc", "xyzpy", "xsweep", "sweepexp", "bencher"}
                and "new cells" not in tool["declared"]["by_hand"]
            },
            {"pipefunc", "xyzpy", "bencher"},
        ),
        "both edits, not told where to look": (
            those("edits", r"\yes{}", r"\yes{}$^{\dagger}$"),
            {"mushin", "mandala", "checkpointer", "krum"},
        ),
        "both edits, the file listed": (
            those("edits", "listed"),
            {"snakemake", "dvc", "redun"},
        ),
        "old results, a choice": (
            stale & {"experimaestro", "machinable", "exca", "xsweep"},
            {"experimaestro", "machinable", "exca", "xsweep"},
        ),
        "old results, though the script exited with 0": (
            {
                tool["id"]
                for tool in tools
                for edit in ("edited_body", "edited_constant")
                if tool["id"] in stale
                and tool["probes"][edit]["dataset is the old one"]
                and not tool["probes"][edit]["exited 0"]
            },
            set(),
        ),
        "every tool with old results is accounted for": (
            stale,
            {
                *("exca", "experimaestro", "machinable", "joblib", "pipefunc"),
                *("benchopt", "xyzpy", "signac", "ray_tune", "xsweep", "sweepexp"),
                "bencher",
            },
        ),
        "plain Python": (
            {
                fact
                for fact in ("edited_body", "edited_constant")
                if next(t for t in tools if t["id"] == "plain")["probes"][fact][
                    "dataset is the old one"
                ]
            },
            {"edited_body", "edited_constant"},
        ),
        "the shortest script": (
            {name for name in lines if lines[name] == min(lines.values())},
            {"pipefunc"},
        ),
        "joblib stops at a failure and has no dataset": (
            {"joblib"}
            & those("failures", r"\no{}", r"\byhand{}")
            & those("dataset", r"\byhand{}"),
            {"joblib"},
        ),
        "the function's own source": (
            those("edits", "function"),
            {"joblib", "pipefunc"},
        ),
        "Krum stops at a failure and has no dataset": (
            {"krum"} & those("failures", r"\no{}") & those("dataset", r"\byhand{}"),
            {"krum"},
        ),
        "commits": (
            {"mushin", "krum"} & those("commit", r"\yes{}"),
            {"mushin", "krum"},
        ),
        "no commits": (
            {"joblib", "pipefunc", "xyzpy", "xsweep", "sweepexp"}
            & those("commit", r"\yes{}", "option"),
            set(),
        ),
        "a commit, if asked": (
            {"bencher"} & those("commit", "option"),
            {"bencher"},
        ),
    }
    for sentence, (found, written) in said.items():
        if found != written:
            sys.exit(f"the text on {sentence!r} is wrong: {found} for {written}")
    return {
        "ReusingTools": word(len(reusing - {"mushin"})),
        "StaleTools": word(len(stale)),
        "ShorterTools": word(sum(n < lines["mushin"] for n in lines.values())),
        "PipefuncLines": str(lines["pipefunc"]),
        "JoblibLines": str(lines["joblib"]),
    }


def macros() -> dict[str, str]:
    overhead, crash, edits = load("overhead"), load("crash"), load("edits")
    tutorial = load("tutorial")
    out = {}

    env = overhead["environment"]
    out["MushinVersion"] = env["packages"]["mushin-py"]
    out["PythonVersion"] = env["python"]
    out["HydraVersion"] = env["packages"]["hydra-core"]
    out["Cpus"] = word(env["cpus"])

    out["TutorialCells"] = str(tutorial["cells"])
    out["TutorialJobs"] = word(tutorial["slurm jobs"])
    out["TutorialRows"] = "\n".join(
        rf"{what} & {tutorial[key]} \\"
        for what, key in (
            ("None: it had been killed", "after the kill"),
            ("None: it was complete", "again"),
            (
                r"Added two seeds: \code{range(12)} for \code{range(10)}",
                "two more seeds",
            ),
            (
                r"Edited one classifier in \code{models.py}",
                "the models changed",
            ),
        )
    )

    tools = compared()
    others = [t for t in tools if t["id"] not in ("mushin", "plain")]
    out["ComparedTools"] = word(len(others))
    lines = {t["id"]: sum(t["lines"].values()) for t in tools}
    out["MushinLines"], out["PlainLines"] = str(lines["mushin"]), str(lines["plain"])
    out["FewestLines"] = str(min(lines[t["id"]] for t in others))
    out["MostLines"] = str(max(lines[t["id"]] for t in others))
    out |= discussed(tools)
    out["ComparisonRows"] = "\n".join(
        " & ".join(
            (
                r"\mushin{}" if t["id"] == "mushin" else t["name"],
                str(sum(t["lines"].values())),
                *behavior(t).values(),
            )
        )
        + r" \\"
        for t in tools
    )

    out["OverheadRepeats"] = word(overhead["repeats"])
    last = overhead["rows"][-1]
    out["OverheadCells"] = str(last["cells"])
    for key, name in (("hydra", "Hydra"), ("mushin", "Mushin"), ("resume", "Resume")):
        out[f"Overhead{name}"] = f"{last[key]['ms_per_cell']:.0f}"
    for key, name in (
        ("joblib", "Joblib"),
        ("pipefunc", "Pipefunc"),
        ("xyzpy", "Xyzpy"),
    ):
        out[f"Overhead{name}"] = f"{last[key]['ms_per_cell']:.1f}"
    # The text calls them far faster, and means the versions of the comparison.
    for name, timed in overhead["others"].items():
        (tool,) = (t for t in tools if t["id"] == name)
        if timed != tool["versions"][name]:
            sys.exit(f"{name} {timed} was timed, {tool['versions'][name]} compared")
        if last[name]["ms_per_cell"] > last["mushin"]["ms_per_cell"] / 10:
            sys.exit(f"{name} is not far faster than mushin")
    out["OverheadMinuteCell"] = f"{100 * last['mushin']['ms_per_cell'] / 60_000:.1f}"

    trials = crash["trials"]
    out["CrashCells"] = str(crash["cells"])
    out["CrashTrials"] = str(len(trials))
    out["CrashKills"] = count(sum(t["kills"] for t in trials))
    out["CrashDamaged"] = count(sum(t["damaged_cells"] for t in trials))
    # Counted another way: each start is a cell's first, or one that was cut short,
    # or one of a damaged cell.
    for t in trials:
        ran_again = t["starts"] - crash["cells"] - t["interrupted_cells"]
        if t["damaged_cells"] - ran_again != t["damaged_cells_reused"]:
            sys.exit(f"the starts of crash trial {t['seed']} do not add up: {t}")
    # The text says "every sweep" and "none of them": no number would show a miss.
    different = [t for t in trials if not t["equal"]]
    if different:
        sys.exit(f"{len(different)} sweeps ended with another dataset")
    if sum(t["completed_cells_rerun"] for t in trials):
        sys.exit("an intact finished cell was computed again")
    if sum(t["damaged_cells_reused"] for t in trials):
        sys.exit("a damaged cell was not computed again")

    # The first is a control, nothing changed, and no kind of change.
    kinds = [r for r in edits["changes"] if r["change"] != "nothing"]
    out["EditKinds"] = str(len(kinds))
    # Every old result was wrong, and not only some cells new: what a cache that
    # does not look at the code gets wrong.
    stale = [r for r in kinds if r["needed"] == edits["cells"]]
    out["EditStaleCap"] = word(len(stale)).capitalize()
    out["EditNoticed"] = word(sum(r["right"] for r in stale))
    noticed = [r["change"] for r in stale if r["right"]]
    if noticed != NOTICED or not all(r["right"] for r in kinds if r not in stale):
        sys.exit(f"the text names other changes than mushin noticed: {noticed}")
    needless = [r["change"] for r in kinds if r["ran"] > r["needed"]]
    if needless != NEEDLESS:
        sys.exit(f"the text names other needless work: {needless}")
    out["EditNeedless"] = word(len(needless))
    out["EditOther"] = word(len(kinds) - len(stale))
    return out


def render() -> str:
    lines = ["% Written by experiments/report.py from results/*.json. Do not edit."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros().items()]
    return "\n".join(lines) + "\n"


def problems() -> list[str]:
    """What must not go into a submission."""
    found = []
    if OUT.read_text(encoding="utf-8") != render():
        found.append("numbers.tex is not what results/ gives; run report.py")
    tex = (PAPER / "mushin.tex").read_text(encoding="utf-8")
    bib = (PAPER / "paper.bib").read_text(encoding="utf-8")
    cited = {
        key.strip()
        for keys in re.findall(r"\\cite[a-z]*\{([^}]*)\}", tex)
        for key in keys.split(",")
    }
    entries = set(re.findall(r"^@\w+\{([^,\s]+),", bib, re.M))
    found += [f"\\cite{{{key}}} is not in paper.bib" for key in cited - entries]
    found += [f"paper.bib's {key} is never cited" for key in entries - cited]
    # arXiv compiles a paper again later, and would then print that day's date.
    found += [f"mushin.tex holds {x}" for x in ("TODO", r"\today") if x in tex]
    changes = load("edits")["changes"]
    if [r["change"] for r in changes if not r["right"]] != BLIND_SPOTS:
        found.append(f"the report says that only {BLIND_SPOTS} leave a stale dataset")
    tried = load("more_edits")["tools"]
    for change, said in MORE_EDITS.items():
        right = {t for t, seen in tried.items() if seen[change]["dataset right"]}
        # All twelve cells or none: the text says "every cell" and "none".
        computed = {t: seen[change]["cells computed"] for t, seen in tried.items()}
        again = {t for t, n in computed.items() if n == 12}
        if (right, again) != said or set(computed.values()) - {0, 12}:
            found.append(f"the text says otherwise of {change!r}: {right}, {computed}")
        if not all(seen[change]["exited 0"] for seen in tried.values()):
            found.append(f"a tool failed after {change!r}")
    tutorial = load("tutorial")
    same = ("joblib gives the same table", "slurm gives the same analysis")
    if not all(tutorial[k] for k in same):
        found.append("the report says that joblib and SLURM gave the same results")
    claims = ast.parse((PAPER / "tutorial" / "claims.py").read_text(encoding="utf-8"))
    saying = {
        f.name: ast.get_docstring(f, clean=False)
        for f in claims.body
        if isinstance(f, ast.FunctionDef)
    }
    (listed,) = (
        x.value
        for x in claims.body
        if isinstance(x, ast.Assign) and x.targets[0].id == "CLAIMS"
    )
    names = [x.id for x in ast.walk(listed) if isinstance(x, ast.Name)]
    if sorted(load("claims")["held"]) != sorted(saying[name] for name in names):
        found.append("not every claim of tutorial/claims.py has held; run it")
    for tool in compared():
        file = PAPER / "comparison" / "tools" / tool["id"] / "requirements.txt"
        pins = re.findall(
            r"^([\w.-]+)(?:\[.*?\])?==(\S+)", file.read_text(encoding="utf-8"), re.M
        )
        found += [
            f"{tool['id']} pins {name} {pin}, measured with {tool['versions'][name]}"
            for name, pin in pins
            if tool["versions"].get(name, pin) != pin
        ]
    environments = {json.dumps(load(n)["environment"]) for n in MEASURED}
    if len(environments) != 1:
        found.append("the results come from several environments; measure again")
    return sorted(found)


def disagreements(results: Path) -> list[str]:
    """Where another run of comparison/run_all.sh found something else. Only the
    path of a recorded file (it may hold a time or a hash) and how far a sweep
    had come when it was killed may differ."""

    def facts(tools: list[dict]) -> dict[str, object]:
        found = {}
        for tool in tools:
            behavior(tool)  # exits if a test did not do what it is for
            found |= {f"{tool['name']}: {k}": tool[k] for k in ("lines", "versions")}
            for probe, seen in tool["probes"].items():
                for fact, value in seen.items():
                    if fact == "cells finished before the kill":
                        continue
                    if fact == "recorded":
                        value = {
                            what: isinstance(where, str) or where
                            for what, where in value.items()
                        }
                    found[f"{tool['name']}: {probe}: {fact}"] = value
        return found

    ours, theirs = facts(compared()), facts(compared(results))
    return [
        f"{fact}: {ours.get(fact)}, there: {theirs.get(fact)}"
        for fact in sorted({*ours, *theirs})
        if ours.get(fact) != theirs.get(fact)
    ]


if __name__ == "__main__":
    if "--against" in sys.argv[1:]:
        other = Path(sys.argv[sys.argv.index("--against") + 1])
        sys.exit("\n".join(disagreements(other)) or None)
    text = render()
    if "--check" in sys.argv[1:]:
        if found := problems():
            sys.exit("\n".join(found))
    else:
        OUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUT}")

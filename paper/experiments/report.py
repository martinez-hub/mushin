# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Write numbers.tex: every measured number and table row the paper quotes,
from the files in results/. The paper holds none of them itself, so it cannot
disagree with what was measured. Needs only the standard library.

    python report.py            # write numbers.tex
    python report.py --check    # fail if it is out of date, or if the paper has
                                # an uncited or missing reference, a to-do or
                                # a date that changes with the day
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
OUT = PAPER / "numbers.tex"
#: The results measured with an installed mushin, which must share one environment:
#: the paper states it once for all of them. The model's check reads the
#: specification, not the package.
MEASURED = ("overhead", "crash", "edits", "calibration", "digits")


def load(name: str) -> dict:
    return json.loads((PAPER / "results" / f"{name}.json").read_text(encoding="utf-8"))


def count(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def word(n: int) -> str:
    small = "zero one two three four five six seven eight nine ten".split()
    return small[n] if n < len(small) else str(n)


def percent(rate: dict | float) -> str:
    return f"{100 * (rate['rate'] if isinstance(rate, dict) else rate):.1f}"


def small(p: float) -> str:
    return f"{p:.4f}" if p < 0.01 else f"{p:.2f}"


def macros() -> dict[str, str]:
    overhead, crash = load("overhead"), load("crash")
    edits, model = load("edits"), load("model")
    calibration, digits = load("calibration"), load("digits")
    out = {}

    env = overhead["environment"]
    out["MushinVersion"] = env["packages"]["mushin-py"]
    out["PythonVersion"] = env["python"]
    out["HydraVersion"] = env["packages"]["hydra-core"]
    out["ScipyVersion"] = env["packages"]["scipy"]
    out["Cpus"] = word(env["cpus"])

    out["OverheadRepeats"] = str(overhead["repeats"])
    out["OverheadRows"] = "\n".join(
        " & ".join(
            [str(r["cells"])]
            + [f"{r[k]['ms_per_cell']:.0f}" for k in ("hydra", "mushin", "resume")]
        )
        + r" \\"
        for r in overhead["rows"]
    )
    last = overhead["rows"][-1]
    out["OverheadCells"] = str(last["cells"])
    for key, name in (("hydra", "Hydra"), ("mushin", "Mushin"), ("resume", "Resume")):
        out[f"Overhead{name}"] = f"{last[key]['ms_per_cell']:.0f}"
    first = overhead["rows"][0]
    out["OverheadFirstCells"] = str(first["cells"])
    extra = first["mushin"]["ms_per_cell"] - first["hydra"]["ms_per_cell"]
    out["OverheadFirstExtra"] = f"{extra:.0f}"
    out["OverheadMinuteCell"] = f"{100 * last['mushin']['ms_per_cell'] / 60_000:.2f}"

    trials = crash["trials"]
    out["CrashCells"] = str(crash["cells"])
    out["CrashTrials"] = str(len(trials))
    out["CrashKills"] = count(sum(t["kills"] for t in trials))
    midway = [n for t in trials for n in t["completed_at_each_kill"]]
    out["CrashMidway"] = count(sum(0 < n < crash["cells"] for n in midway))
    out["CrashInterrupted"] = count(sum(t["interrupted_cells"] for t in trials))
    out["CrashDamaged"] = count(sum(t["damaged_cells"] for t in trials))
    out["CrashEqual"] = str(sum(t["equal"] for t in trials))
    out["CrashKept"] = count(sum(t["completed_records_kept"] for t in trials))
    rerun = sum(t["completed_cells_rerun"] for t in trials)
    out["CrashRerun"] = count(rerun) if rerun else "none"

    out["EditCells"] = word(edits["cells"])
    out["EditRows"] = "\n".join(
        f"{r['change'][0].upper()}{r['change'][1:]} & {r['needed']} & {r['ran']}"
        + r" \\"
        for r in edits["changes"]
    )

    checks = model["checks"]
    designs = [r for r in checks if r["breaks"] is None]
    broken = sorted({r["name"] for r in checks if r["breaks"]})
    out["ModelDesigns"] = word(len(designs))
    out["ModelBugs"] = word(sum(n.startswith("bug") for n in broken))
    out["ModelGaps"] = word(sum(n.startswith("gap") for n in broken))
    out["ModelConfigurations"] = str(len(designs) + len(broken))
    out["ModelMostStates"] = count(max(r["states"] for r in designs))
    out["ModelRows"] = "\n".join(
        rf"\texttt{{{r['name']}}} & {count(r['states'])} \\" for r in designs
    )

    pairs = calibration["pairs"]
    names = {"normal": "normal", "accuracy": "accuracy of 100 items"}
    tests = ("welch", "ttest_rel", "wilcoxon", "mannwhitney")
    out["CalibrationReplicates"] = count(pairs[0]["welch"]["n"])
    out["CalibrationRows"] = "\n".join(
        " & ".join(
            [names[r["scores"]], str(r["seeds"])] + [percent(r[t]) for t in tests]
        )
        + r" \\"
        for r in pairs
    )
    tied = [r for r in pairs if r["scores"] == "accuracy"]
    gap = max(
        abs(r["mannwhitney"]["rate"] - r["scipy_mannwhitney"]["rate"]) for r in tied
    )
    out["TieLargestGap"] = percent(gap)
    out["CalibrationMost"] = percent(max(r[t]["rate"] for r in pairs for t in tests))
    out["CalibrationMostSe"] = (
        f"{100 * max(r[t]['se'] for r in pairs for t in tests):.1f}"
    )
    family = calibration["families"][-1]
    out["FamilyMethods"] = word(family["methods"])
    out["FamilyPairs"] = str(family["methods"] * (family["methods"] - 1) // 2)
    out["FamilyNone"] = percent(family["none"])
    out["FamilyHolm"] = percent(family["holm"])
    out["FamilyReplicates"] = count(family["holm"]["n"])
    power = {(r["difference_in_sd"], r["seeds"]): r for r in calibration["power"]}
    for seeds, name in ((5, "Five"), (6, "Six"), (10, "Ten")):
        out[f"PowerWelch{name}"] = percent(power[2, seeds]["welch"])
        out[f"PowerWilcoxon{name}"] = percent(power[2, seeds]["wilcoxon"])
    items = {r["noise"]: r for r in calibration["items"]}
    out["ItemSeeds"], out["ItemCount"] = (
        word(items[0.1]["seeds"]),
        str(items[0.1]["items"]),
    )
    out["ItemReplicates"] = count(items[0.1]["by_seed"]["n"])
    for noise, name in ((0.1, "Low"), (0.3, "Middle"), (1.0, "High")):
        out[f"ItemBySeed{name}"] = percent(items[noise]["by_seed"])
    by_item = [r["by_item"]["rate"] for r in items.values()]
    out["ItemByItemLeast"], out["ItemByItemMost"] = (
        percent(min(by_item)),
        percent(max(by_item)),
    )

    out["DigitsRows"] = "\n".join(
        " & ".join(
            [
                r["method_a"],
                r["method_b"],
                f"${r['mean_diff']:+.4f}$",
                f"${r['effect_size']:+.2f}$",
                small(r["p_value"]),
                small(r["p_corrected"]),
                "yes" if r["significant"] else "no",
            ]
        )
        + r" \\"
        for r in digits["comparison"]
    )
    grid = digits["accuracy"]
    out["DigitsCells"] = str(len(grid) * len(grid[0]) * len(grid[0][0]))
    out["DigitsSeeds"] = str(len(grid[0][0]))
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
    right = [r["right"] for r in load("edits")["changes"]]
    if right != [True] * (len(right) - 2) + [False] * 2:
        found.append("the caption of tab:edits says that the last two rows are stale")
    environments = {json.dumps(load(n)["environment"]) for n in MEASURED}
    if len(environments) != 1:
        found.append("the results come from several environments; measure again")
    return sorted(found)


if __name__ == "__main__":
    text = render()
    if "--check" in sys.argv[1:]:
        if found := problems():
            sys.exit("\n".join(found))
    else:
        OUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUT}")

# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Pin documented statistical thresholds to the code that enforces them.

The statistics guide tells a user who hit the underpowered-test warning how many
seeds will clear it. That number lives in prose, while the behaviour lives in
``warn_if_underpowered``, so the two can drift apart silently — and did: the
guide said 5 seeds made Wilcoxon viable when the floor is 6, so following the
documented remedy produced the same warning it promised to fix.

A paired Wilcoxon's best-case two-sided p-value is ``2 ** (1 - n)``: 0.25 at 3
seeds, 0.0625 at 5, 0.0313 at 6. Only the last clears ``alpha=0.05``.
"""

from __future__ import annotations

import ast
import functools
import json
import re
import sys
import warnings
from pathlib import Path

import pytest
import xarray as xr

from _separated import separated, underpowered_warnings
from mushin.benchmark import compare_methods
from mushin.benchmark._stats import warn_if_underpowered

ROOT = Path(__file__).resolve().parent.parent
STATISTICS_GUIDE = ROOT / "docs" / "guides" / "statistics.md"
ALPHA = 0.05


def _warns(test: str, n_seeds: int, alpha: float = ALPHA) -> bool:
    return bool(
        underpowered_warnings(warn_if_underpowered, test, n_seeds=n_seeds, alpha=alpha)
    )


def _seed_floor(test: str, alpha: float = ALPHA) -> int:
    """Smallest seed count at which `test` stops being flagged underpowered."""
    for n in range(2, 64):
        if not _warns(test, n, alpha):
            return n
    raise AssertionError(f"{test} never clears alpha={alpha}")


def test_wilcoxon_floor_is_six_seeds_not_five():
    """The arithmetic the guide now quotes: 2 ** (1 - n) first clears 0.05 at 6."""
    assert _warns("wilcoxon", 3) and _warns("wilcoxon", 5)
    assert not _warns("wilcoxon", 6)
    assert _seed_floor("wilcoxon") == 6


def test_guide_quotes_the_real_wilcoxon_seed_floor():
    """The number in the guide must be the number the warning enforces.

    If this fails, either the prose or `warn_if_underpowered` moved. Re-derive
    the floor and update the guide — do not just bump the constant here.
    """
    text = STATISTICS_GUIDE.read_text(encoding="utf-8")
    match = re.search(r"first clears `alpha=0\.05` at \*\*(\d+)\*\* seeds", text)
    assert match, (
        "could not find the documented Wilcoxon seed floor in "
        f"{STATISTICS_GUIDE.name}; if the wording changed, update this test"
    )
    documented = int(match.group(1))
    assert documented == _seed_floor("wilcoxon"), (
        f"{STATISTICS_GUIDE.name} says {documented} seeds make Wilcoxon viable, "
        f"but warn_if_underpowered still warns below {_seed_floor('wilcoxon')}"
    )
    assert _warns("wilcoxon", documented - 1), (
        "the documented floor is not tight: one seed fewer should still warn"
    )


def test_guide_does_not_recommend_the_default_test_for_small_n():
    """Wilcoxon is `compare`'s default and is the worst choice at small n.

    The test-selection table used to recommend it for "small n" while the same
    page documented that it cannot reach alpha there.
    """
    row = next(
        line
        for line in STATISTICS_GUIDE.read_text(encoding="utf-8").splitlines()
        if line.startswith('| `"wilcoxon"`')
    )
    assert "small n" not in row.lower(), (
        "the statistics guide recommends the default Wilcoxon test for small n, "
        "which it cannot serve: it needs "
        f"{_seed_floor('wilcoxon')} seeds to reach alpha={ALPHA}"
    )


# Every test's floor, not just Wilcoxon's. The LLM guide once grouped
# `ttest_rel` with the rank tests and said the group "cannot" reach alpha at
# small n. `ttest_rel` is paired but parametric and its floor is 2, so that was
# false: only the RANK tests have a floor above the minimum. Pinning all five
# keeps any future claim about any of them honest.
EXPECTED_FLOORS = {
    "wilcoxon": 6,
    "mannwhitney": 4,
    "welch": 2,
    "ttest_rel": 2,
    "ttest_ind": 2,
}


@pytest.mark.parametrize("test,expected", sorted(EXPECTED_FLOORS.items()))
def test_seed_floor_per_test(test: str, expected: int):
    assert _seed_floor(test) == expected, (
        f"{test}'s seed floor moved; the guides quote these numbers"
    )


@pytest.mark.parametrize("test", ["welch", "ttest_rel", "ttest_ind"])
def test_parametric_tests_can_reach_alpha_at_three_seeds(test: str):
    """The guide's other remedy — switch to a parametric test — must hold.

    `ttest_rel` is included deliberately: it is *paired*, and the guide used to
    imply the paired tests were all underpowered at small n.
    """
    assert not _warns(test, 3)


def test_guides_do_not_call_a_parametric_test_underpowered():
    """No "cannot reach alpha" sentence may name a test whose floor is 2.

    This is the claim that was wrong: a sentence saying the "rank/paired tests
    ... cannot" reach alpha, naming `ttest_rel` alongside `wilcoxon`.
    """
    parametric = [t for t, floor in EXPECTED_FLOORS.items() if floor <= 2]
    # The original defect elided the verb: "Welch ... can at least reach `alpha`
    # at 3 seeds, whereas the rank/paired tests (`wilcoxon`, `ttest_rel`) cannot
    # at small _n_". So match the negation plus any underpowered-ness marker,
    # not "cannot reach" specifically.
    negation = re.compile(r"\bcan(?:not|'t)\b|\bunable to\b")
    marker = re.compile(
        r"`?alpha`?|p *[<=] *0?\.\d|small _?n_?|underpowered|too few seeds"
    )
    for guide in ("llm.md", "statistics.md"):
        text = (STATISTICS_GUIDE.parent / guide).read_text(encoding="utf-8")
        for sentence in re.split(r"(?<=[.!?])\s", text):
            flat = " ".join(sentence.split())
            hit = negation.search(flat)
            if not (hit and marker.search(flat)):
                continue
            # Only the SUBJECT of the negation matters. "the parametric tests
            # (`welch`, `ttest_rel`) can reach alpha, while the rank tests
            # cannot" is correct and must not trip this.
            before = flat[: hit.start()]
            boundary = max(
                (
                    m.end()
                    for m in re.finditer(
                        r"[,;:]|\b(?:while|whereas|but|though|although)\b", before
                    )
                ),
                default=0,
            )
            subject = before[boundary:]
            named = [t for t in parametric if f"`{t}`" in subject]
            assert not named, (
                f"docs/guides/{guide} implies {named} cannot reach alpha at "
                f"small n, but their floor is 2 seeds: {flat[:170]}"
            )


AGENT_GUIDE = (
    Path(__file__).resolve().parent.parent / "src" / "mushin" / "agent_guide.md"
)


@functools.cache  # a brute-force search, asked for the same three counts repeatedly
def _holm_floor(n_methods: int, alpha: float = ALPHA) -> int:
    """Seeds at which compare_methods first calls every pair significant on data
    that separates the methods perfectly."""
    for n in range(2, 32):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the underpowered warning, below the floor
            if compare_methods(separated(n_methods, n), alpha=alpha)[
                "significant"
            ].all():
                return n
    raise AssertionError(f"{n_methods} methods never clear alpha={alpha}")


def _compare_warns(n_methods: int, n_seeds: int, alpha: float = ALPHA) -> bool:
    return bool(
        underpowered_warnings(
            compare_methods, separated(n_methods, n_seeds), alpha=alpha
        )
    )


@pytest.mark.parametrize("n_methods, floor", [(2, 6), (3, 7), (4, 8)])
def test_holm_seed_floor(n_methods: int, floor: int):
    """With m pairs, Holm needs m * 2 ** (1 - n) < alpha."""
    assert _holm_floor(n_methods) == floor


@pytest.mark.parametrize("n_methods", [2, 3, 4])
def test_underpowered_warning_fires_exactly_below_the_holm_floor(n_methods: int):
    """The warning promises that no pair can be significant. It must fire one
    seed below the floor at which every pair is, and not at the floor, or
    following the guides' seed counts would keep the warning (or lose it while
    nothing can be significant)."""
    floor = _holm_floor(n_methods)
    assert _compare_warns(n_methods, floor - 1), f"silent below the floor ({floor})"
    assert not _compare_warns(n_methods, floor), f"warns at the floor ({floor})"


@pytest.mark.parametrize("guide", [AGENT_GUIDE, STATISTICS_GUIDE])
def test_guides_quote_the_holm_seed_floors(guide: Path):
    text = guide.read_text(encoding="utf-8")
    match = re.search(
        r"at least (\d+) seeds for 2\s+methods, (\d+) for 3 and (\d+)\s+for 4", text
    )
    assert match, f"could not find the seed floors in {guide.name}"
    assert tuple(map(int, match.groups())) == tuple(_holm_floor(k) for k in (2, 3, 4))


def test_statistics_guide_quotes_the_warnings_the_code_emits():
    """Both ``UserWarning`` blocks in the guide are the messages the code formats:
    the first said ``p=0.2500`` for years where the code prints ``0.25``."""
    text = STATISTICS_GUIDE.read_text(encoding="utf-8")
    quoted = [
        " ".join(block.split())
        for block in re.findall(r"```\nUserWarning: (.*?)\n```", text, re.S)
    ]
    emitted = [
        underpowered_warnings(warn_if_underpowered, "wilcoxon", n_seeds=3, alpha=ALPHA)[
            0
        ],
        underpowered_warnings(compare_methods, separated(3, 6), alpha=ALPHA)[0],
    ]
    assert quoted == emitted


def test_the_statistics_guide_gives_the_constant_tolerance_the_code_uses():
    """The guide's "4 float32 epsilons" is the tolerance `_is_constant` uses."""
    import numpy as np

    from mushin.benchmark._stats import _FLOAT32_ULPS, _is_constant

    text = " ".join(STATISTICS_GUIDE.read_text(encoding="utf-8").split())
    assert "at most 4 float32 epsilons of their largest magnitude" in text
    eps = float(np.finfo(np.float32).eps)
    assert _FLOAT32_ULPS == 4 * eps
    assert _is_constant([1.0, 1.0 + 4 * eps]) and not _is_constant([1.0, 1.0 + 5 * eps])


def test_the_statistics_guide_gives_ttest_inds_rate_against_a_constant_method():
    """ "about 11% of the time at a nominal 5% over 3 seeds", as the warning
    compare_methods emits computes it."""
    import warnings

    import xarray as xr

    from mushin.benchmark import compare_methods

    text = " ".join(STATISTICS_GUIDE.read_text(encoding="utf-8").split())
    assert "about 11% of the time at a nominal 5% over 3 seeds" in text
    ds = xr.Dataset(
        {"m": (("method", "seed"), [[0.5] * 3, [0.6, 0.7, 0.95]])},
        coords={"method": ["a", "b"], "seed": [0, 1, 2]},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compare_methods(ds, test="ttest_ind", alpha=0.05)
    (pooled,) = [str(w.message) for w in caught if "pools their" in str(w.message)]
    assert "about 10.9% of the time instead of 5%" in pooled


def test_the_statistics_guide_says_where_the_rank_tests_are_exact():
    """The "Ties in the rank tests" section's example and sizes are what the
    code computes: [0, 0] against [1, 2] is 0.22 by scipy's approximation and
    1/3 by mushin's count, and the counts are exact up to 32 and 50 seeds."""
    import math

    from scipy import stats

    from mushin.benchmark import compare_methods
    from mushin.benchmark._stats import _EXACT_SPLITS, _WILCOXON_EXACT_SEEDS

    text = " ".join(STATISTICS_GUIDE.read_text(encoding="utf-8").split())
    assert "0.22 for `[0, 0]` against `[1, 2]`" in text
    assert "the exact p-value is 1/3" in text
    assert (
        "`mannwhitney` is exact up to 32 seeds a method and `wilcoxon` up to 50" in text
    )
    assert f"{stats.mannwhitneyu([0, 0], [1, 2]).pvalue:.2f}" == "0.22"
    ds = xr.Dataset(
        {"m": (("method", "seed"), [[0.0, 0.0], [1.0, 2.0]])},
        coords={"method": ["a", "b"], "seed": [0, 1]},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # two seeds cannot reach alpha
        rows = compare_methods(ds, test="mannwhitney")
    assert rows["p_value"].iloc[0] == 1 / 3
    # Mann-Whitney counts the splits of 2n seeds in int64: up to 32 a method.
    assert math.comb(64, 32) < _EXACT_SPLITS <= math.comb(66, 33)
    assert _WILCOXON_EXACT_SEEDS == 50


# --- Other pages pinned to the code ------------------------------------------
# These were checks inside the tests of the code they describe, which CI's
# `test` job runs and a docs-only PR skips. Here they run in the docs job too.

ROOT = Path(__file__).resolve().parent.parent


def test_the_resilience_guide_shows_the_lightning_recipe():
    """#368: the recipe that tests/test_resume.py runs
    (test_the_guides_lightning_recipe_resumes_from_its_checkpoint), which
    writes `last.ckpt` where `last_ckpt` looks."""
    guide = (ROOT / "docs" / "guides" / "resilience.md").read_text(encoding="utf-8")
    assert "ModelCheckpoint(dirpath=mushin_resume.dir, save_last=True)" in guide


def test_the_workflows_guide_quotes_the_yaml_limits():
    from mushin._hydra import (
        YAML_ALIAS_MIN_NODES,
        YAML_ALIAS_RATIO,
        YAML_MAX_NESTING,
        YAML_READ_NODE_LIMIT,
    )

    text = (ROOT / "docs" / "guides" / "workflows.md").read_text(encoding="utf-8")
    guide = " ".join(text.split())
    assert f"limit of {YAML_READ_NODE_LIMIT:,} nodes" in guide
    assert f"more than {YAML_MAX_NESTING:,} levels deep" in guide
    assert (
        f"past {YAML_ALIAS_MIN_NODES:,} nodes and to more than "
        f"{YAML_ALIAS_RATIO} times the nodes it holds, or past "
        f"{YAML_READ_NODE_LIMIT:,} nodes"
    ) in guide


def test_the_multinode_guide_quotes_how_long_a_rank_waits_for_rank_0s_record():
    from mushin._resume import ADOPT_WAIT_SECONDS

    text = (ROOT / "docs" / "guides" / "multinode.md").read_text(encoding="utf-8")
    guide = " ".join(text.split())
    assert ADOPT_WAIT_SECONDS == 10 * 60
    assert "waits for that record, for up to ten minutes," in guide


def test_the_workflows_guide_quotes_how_many_group_combinations_run_composes():
    from mushin.workflows import _HELD_COMPOSES

    text = (ROOT / "docs" / "guides" / "workflows.md").read_text(encoding="utf-8")
    guide = " ".join(text.split())
    assert f"options, up to {_HELD_COMPOSES:,} of them;" in guide


def test_the_adaptive_sweeper_refusal_names_a_section_of_the_workflows_guide():
    """run()'s refusal of the Optuna, Nevergrad and Ax sweepers sends the
    reader to a section of the workflows guide by its title: the section
    exists, and the guide names each sweeper it refuses."""
    from omegaconf import OmegaConf

    from mushin._hydra import ADAPTIVE_SWEEPERS, refuse_adaptive_sweeper

    target = next(iter(ADAPTIVE_SWEEPERS))
    cfg = OmegaConf.create({"hydra": {"sweeper": {"_target_": target}}})
    with pytest.raises(ValueError) as err:
        refuse_adaptive_sweeper(cfg)
    [section] = re.findall(r"see '([^']+)' in the workflows guide", str(err.value))
    text = (ROOT / "docs" / "guides" / "workflows.md").read_text(encoding="utf-8")
    assert f"\n## {section}\n" in text
    guide = " ".join(text.split())
    assert "adaptive sweeper plugins (Optuna/Nevergrad/Ax)" in guide
    assert "It refuses those sweepers before any job runs" in guide
    assert {name.lower() for name in ("Optuna", "Nevergrad", "Ax")} == set(
        ADAPTIVE_SWEEPERS.values()
    )


def test_the_workflows_guide_gives_the_job_log_override_a_test_runs():
    """The override the workflows guide gives to write a job's log in UTF-8
    ("Your own logging") is, as written there, the one that
    tests/test_regressions_launchers_misc.py runs under a non-UTF-8 locale
    on both Hydras (test_the_documented_ways_write_a_job_log_in_utf8, whose
    `_JOB_LOG_UTF8` it is): the guide once gave one without `+`, which
    fails on both, the handler having no `encoding` key."""
    import ast

    tests = ROOT / "tests" / "test_regressions_launchers_misc.py"
    [override] = [
        ast.literal_eval(node.value)
        for node in ast.parse(tests.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign)
        and [getattr(target, "id", None) for target in node.targets]
        == ["_JOB_LOG_UTF8"]
    ]
    assert override == "+hydra.job_logging.handlers.file.encoding=utf-8"
    guide = (ROOT / "docs" / "guides" / "workflows.md").read_text(encoding="utf-8")
    assert f'overrides=["{override}"]' in guide


LLM_GUIDE = ROOT / "docs" / "guides" / "llm.md"

# How the LLM guide states what `parse_score` does with a judge reply, in
# its section on the default parse, prose flattened to one line:
#
# - `X` reads N (or `still reads N`), and a list `A`, `B` and `C` read N;
# - `X` is refused, and a list `A`, `B` and `C` are refused;
# - each reply in parentheses after "refused" in the same sentence, as in
#   "is refused (`A`, `B`)", unless it reads N there;
# - a table row: | `X` | N | or | `X` | refused |.
#
# A reply of several lines is `A` then `B`, `A` over `B` and `C`, or `A`
# with `B` on the next. A list is joined by `, `, `, and`, `, or`, `and` or
# `or`; a `;` ends one.
_SPAN = re.compile(r"(`+)(.+?)(?<!`)\1(?!`)")
_READS = re.compile(r"\A,? (?:still )?reads? (\d+(?:\.\d+)?)\b")
_ARE_REFUSED = re.compile(r"\A (?:is|are) refused\b")
_LIST = re.compile(r"\A(?:, |, and |, or | and | or )\Z")
_ROW = re.compile(r"^\|\s*(`.*`)\s*\|\s*(refused|\d+(?:\.\d+)?)\s*\|\s*$")
_SENTENCE_END = re.compile(r'\."?(?=\s|\Z)')


def _spans(flat: str) -> tuple[list[str], list[str]]:
    """The code spans of ``flat`` (Markdown's: one space stripped from each
    end of a span that has both), and the prose before each and after the
    last."""
    codes, texts, at = [], [], 0
    for m in _SPAN.finditer(flat):
        code = m[2]
        if code.startswith(" ") and code.endswith(" ") and code.strip():
            code = code[1:-1]
        texts.append(flat[at : m.start()])
        codes.append(code)
        at = m.end()
    return codes, [*texts, flat[at:]]


def _replies(codes: list[str], texts: list[str]) -> list[tuple[str, int, int]]:
    """Each reply the spans state, with its first and last span: `A` then
    `B`, `A` over `B` and `C`, `A` with `B` on the next are one reply."""
    out, k = [], 0
    while k < len(codes):
        first, lines = k, [codes[k]]
        while k + 1 < len(codes):
            between = texts[k + 1]
            if between in (" then ", " over ") or (
                between == " with " and texts[k + 2].startswith(" on the next")
            ):
                lines.append(codes[k + 1])
                k += 1
                if (
                    between == " over "
                    and k + 1 < len(codes)
                    and texts[k + 1] == " and "
                ):
                    lines.append(codes[k + 1])
                    k += 1
            else:
                break
        out.append(("\n".join(lines), first, k))
        k += 1
    return out


def _in_refused_parentheses(codes: list[str], texts: list[str]) -> list[bool]:
    """For each span, whether it lies in parentheses opened after the word
    `refused` in the same sentence."""
    inside, stack, refused = [], [], False
    for k, text in enumerate(texts):
        for m in re.finditer(r"[()]|\brefused\b|" + _SENTENCE_END.pattern, text):
            if m[0] == "(":
                stack.append(refused)
            elif m[0] == ")":
                stack = stack[:-1]
            elif m[0] == "refused":
                refused = True
            else:
                stack, refused = [], False
        if k < len(codes):
            inside.append(bool(stack) and stack[-1])
    return inside


def _llm_guide_claims(markdown: str) -> list[tuple[str, float | str]]:
    """What a page states `parse_score` does with each judge reply it gives,
    in the spellings above: (reply, N) or (reply, "refused")."""
    claims: list[tuple[str, float | str]] = []
    prose = []
    for line in markdown.splitlines():
        if (row := _ROW.match(line)) is not None:
            codes, texts = _spans(" ".join(row[1].split()))
            [(reply, _, _)] = _replies(codes, texts)  # one reply a row
            outcome = row[2]
            claims.append((reply, outcome if outcome == "refused" else float(outcome)))
        else:
            prose.append(line)
    codes, texts = _spans(" ".join(" ".join(prose).split()))
    replies = _replies(codes, texts)
    in_refused = _in_refused_parentheses(codes, texts)
    lists: list[list[tuple[str, int, int]]] = []
    for i, reply in enumerate(replies):
        joined = i > 0 and _LIST.match(texts[reply[1]]) is not None
        if joined and lists:
            lists[-1].append(reply)
        else:
            lists.append([reply])
    for group in lists:
        after = texts[group[-1][2] + 1]
        if (reads := _READS.match(after)) is not None:
            claims += [(reply, float(reads[1])) for reply, _, _ in group]
        elif _ARE_REFUSED.match(after):
            claims += [(reply, "refused") for reply, _, _ in group]
        else:
            claims += [
                (reply, "refused") for reply, first, _ in group if in_refused[first]
            ]
    return claims


def _judge_section() -> str:
    """The LLM guide's section on the default parse."""
    text = LLM_GUIDE.read_text(encoding="utf-8")
    start = text.index("The default template asks the judge")
    return text[start : text.index("\n## ", start)]


def test_the_llm_guide_claims_reader_reads_each_spelling():
    """The reader of the guide's claims finds a reply and its outcome in
    each spelling the guide uses, and nothing in prose that states none."""
    page = "\n".join(
        [
            "A reply opens it (`0.8 because` reads 0.8), as do `a`, `b`",
            "and `c` read 0.5, though `x` then `y` still reads 1. One",
            "(`p`, `q`; `r` reads 0) is refused (`s`, `t` over `u` and",
            "`v`, or `w` with `z` on the next) or `e`; `f`. `g` is refused, and",
            "`h`, `i`, and `j` are refused: `k`, but (`l` reads 1). (`m` is)",
            "refused.",
            "| `n` then `o` | refused |",
            "| `` a`b `` | refused |",
            "| `0.25` | 0.25 |",
        ]
    )
    assert sorted(_llm_guide_claims(page)) == sorted(
        [
            ("0.8 because", 0.8),
            ("a", 0.5),
            ("b", 0.5),
            ("c", 0.5),
            ("x\ny", 1.0),
            ("r", 0.0),
            ("s", "refused"),
            ("t\nu\nv", "refused"),
            ("w\nz", "refused"),
            ("g", "refused"),
            ("h", "refused"),
            ("i", "refused"),
            ("j", "refused"),
            ("l", 1.0),
            ("n\no", "refused"),
            ("a`b", "refused"),
            ("0.25", 0.25),
        ]
    )


def test_the_llm_guide_reads_and_refuses_its_examples_as_it_says():
    """Each judge reply the LLM guide's section on the default parse states
    an outcome for (above) reads as it says, or is refused; the guide states
    at least as many as it did when this was written.

    Regression: round 14 (M4). Rule 3 said `No. A score of 1 would need a
    citation.` reads 0.0, which the mention check refuses. Round 15 (N10):
    the test then read 4 replies that read and 1 that is refused, so
    `Yes, score 0.2` made to read 1.0 passed."""
    from mushin.llm._judge import parse_score

    claims = _llm_guide_claims(_judge_section())
    reads = [c for c in claims if c[1] != "refused"]
    refused = [c for c in claims if c[1] == "refused"]
    assert len(reads) >= 16 and len(refused) >= 37, (reads, refused)
    for reply, outcome in claims:
        if outcome == "refused":
            with pytest.raises(ValueError):
                parse_score(reply)
        else:
            assert parse_score(reply) == outcome, reply


# What `llm_judge`'s default parse does with a reply that also mentions a
# score in a form no rule reads, said once, in the same words, to the judge
# model and to its users.
MENTION_RULE = (
    "A reply read by its verdict or leading number is refused if it mentions a "
    "score in any other form. One read by its labels is refused unless every "
    "mention states the score read."
)


def test_the_judge_mention_rule_is_stated_the_same_everywhere():
    """The default template, `llm_judge`'s and `parse_score`'s docstrings,
    the LLM guide and the agent guide state the mention rule in the same
    words, and none states it in others (each "every mention" is the
    rule's).

    Regression: round 14 (M5). The template, `llm_judge`'s docstring and the
    guide said a reply is refused unless every mention states the score
    read, but one read by its verdict or leading number is refused beside
    any mention, even one that agrees (`Yes. I give it a score of 1.`), so a
    judge following its prompt was refused."""
    from mushin.llm import _judge

    texts = {
        "default_template": _judge.default_template("Is it right?", "x", None),
        "llm_judge": _judge.llm_judge.__doc__,
        "parse_score": _judge.parse_score.__doc__,
        "docs/guides/llm.md": LLM_GUIDE.read_text(encoding="utf-8"),
        "agent_guide.md": AGENT_GUIDE.read_text(encoding="utf-8"),
    }
    for where, text in texts.items():
        flat = " ".join(text.split())
        assert MENTION_RULE in flat, where
        assert flat.count("every mention") == flat.count(MENTION_RULE), where


def test_the_concepts_page_says_how_each_task_predicts():
    """docs/concepts.md's task table describes each default predict_fn.

    Regression: the seventh docs audit. The segmentation row said the softmax
    ran "over spatial dims"; it runs over the class dim (1), and the argmax
    then picks one class per pixel."""
    import torch

    from mushin.benchmark import get_task

    flat = " ".join((ROOT / "docs" / "concepts.md").read_text().split())
    assert "| softmax over the class dim, argmax per pixel |" in flat
    assert "| softmax over the last dim, argmax |" in flat

    logits = torch.randn(2, 3, 4, 5)
    preds, probs = get_task("segmentation").predict_fn(lambda x: x, logits)
    torch.testing.assert_close(probs.sum(dim=1), torch.ones(2, 4, 5))
    assert torch.equal(preds, logits.argmax(dim=1))

    logits = torch.randn(6, 3)
    preds, probs = get_task("classification").predict_fn(lambda x: x, logits)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(6))
    assert torch.equal(preds, logits.argmax(dim=-1))


def test_the_concepts_page_names_each_entry_points_default_test():
    """docs/concepts.md and the statistics guide say which test each entry point
    defaults to: `compare_scores` defaults to Welch, the rest to Wilcoxon."""
    import inspect

    from mushin.benchmark import compare, compare_methods
    from mushin.llm import compare_scores

    for fn in (compare, compare_methods):
        assert inspect.signature(fn).parameters["test"].default == "wilcoxon"
    assert inspect.signature(compare_scores).parameters["test"].default == "welch"

    concepts = " ".join((ROOT / "docs" / "concepts.md").read_text().split())
    assert (
        "`compare` and `compare_methods` default to Wilcoxon, `compare_scores` "
        "to Welch" in concepts
    )
    guide = " ".join(STATISTICS_GUIDE.read_text().split())
    assert "Default (`compare_scores` defaults to `welch`)" in guide


def test_the_llm_notebooks_demos_show_what_their_text_says(capsys):
    """Regression: notebook 08's "When the two axes disagree" said the item
    axis was not decisive while its data made it as decisive as the seed
    axis (its label "straddles 0" was hard-coded), and its clustering demo
    added the group effect to both systems, where it cancels in their
    difference, so the clustered interval was wider only by the luck of the
    draw. The demos' code, run in order, now shows each claim."""
    import json

    path = ROOT / "docs" / "notebooks" / "08_llm_examples.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    text = "\n".join(
        "".join(c["source"]) for c in cells if c["cell_type"] == "markdown"
    )
    assert "the seed axis is decisive and the item\naxis is not" in text
    assert "The clustered interval is wider" in text
    namespace: dict = {}
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code":
            continue
        exec(compile(source, str(path), "exec"), namespace)
    capsys.readouterr()
    row = namespace["row"]
    assert row["p_value"] < 0.05  # the seed axis: decisive
    assert namespace["straddles"]  # the item axis: not
    assert row["item_ci_low"] < 0 < row["item_ci_high"]

    def width(r):
        return r["item_ci_high"] - r["item_ci_low"]

    assert width(namespace["grouped"]) > width(namespace["naive"])


_NUMBER_WORDS = dict(
    zip(
        "one two three four five six seven eight nine ten eleven twelve".split(),
        range(1, 13),
    )
)


@pytest.mark.parametrize("page", ["README.md", "docs/index.md"])
def test_the_notebook_count_is_the_number_of_notebooks(page):
    """Regression: both pages said "seven runnable" notebooks after the
    eighth (08_llm_examples) was added. (`tests/test_llms_txt.py` checks the
    page that lists them all, `docs/llms.txt`.)"""
    root = Path(__file__).resolve().parent.parent
    notebooks = sorted((root / "docs" / "notebooks").glob("[0-9][0-9]_*.ipynb"))
    text = " ".join((root / page).read_text(encoding="utf-8").split())
    (said,) = re.findall(rf"\b({'|'.join(_NUMBER_WORDS)}) runnable", text)
    assert _NUMBER_WORDS[said] == len(notebooks), page


# What brings each module that a core install does not have: the extras that
# do, or the package to install beside mushin.
_BROUGHT_BY = {
    "torch": {"eval", "lightning"},
    "pytorch_lightning": {"lightning"},
    "hydra_zen": {"zen"},
    "torchmetrics": {"eval"},
    "scipy": {"eval"},
    "matplotlib": {"viz"},
    "sklearn": {"scikit-learn"},
    "torchvision": {"torchvision"},
    "inspect_ai": {"inspect-ai"},
    "mushin.benchmark": {"eval"},
    "mushin.llm": {"eval"},
    "mushin.lightning": {"lightning"},
    "mushin.testing": {"lightning"},
}
_IN_THE_CORE = {"hydra", "mushin", "numpy", "omegaconf", "pandas", "xarray", "yaml"}


def _said_to_install(text: str) -> set[str]:
    """The packages and mushin extras that the `pip install`s in ``text`` name."""
    said = set()
    for command in re.findall(r"pip install ([^`#\n]+)", text):
        for name, extras in re.findall(r"([\w-]+)(?:\[([\w,-]+)\])?", command):
            said |= {name, *filter(None, extras.split(","))}
    return said


def _modules_of(tree: ast.AST) -> set[str]:
    """Every module an example imports, wherever in it, with mushin's own as
    `mushin.<subpackage>`: a lazy name (`mushin.compare`,
    `from mushin import HydraDDP`) as the subpackage it comes from."""
    import mushin

    def own(name: str) -> str:
        if name in mushin._LAZY_BENCHMARK:
            return "mushin.benchmark"
        return (
            "mushin.lightning" if name in mushin._LAZY_LIGHTNING else f"mushin.{name}"
        )

    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module == "mushin":
            names = [own(alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            names = [own(node.attr)] if node.value.id == "mushin" else []
        else:
            continue
        for name in names:
            top, _, rest = name.partition(".")
            found.add(
                f"mushin.{rest.split('.')[0]}" if top == "mushin" and rest else top
            )
    return found


def _missing(modules: set[str], text: str) -> set[str]:
    said = _said_to_install(text)
    return {m for m in modules if m in _BROUGHT_BY and not _BROUGHT_BY[m] & said}


_EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
_PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
_PAGES = [page for page in _PAGES if "superpowers" not in page.parts]


@pytest.mark.parametrize("path", _EXAMPLES, ids=lambda path: path.stem)
def test_an_example_says_to_install_what_it_imports(path):
    """torch, Lightning and hydra-zen left the core in 0.23. Six examples
    imported them, matplotlib, scikit-learn or the eval layer and did not say
    what to install, so each failed on a core install with no way forward."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = _modules_of(tree)
    unknown = {
        m
        for m in modules
        - set(_BROUGHT_BY)
        - _IN_THE_CORE
        - set(sys.stdlib_module_names)
        if not m.startswith("mushin.") and not (ROOT / "examples" / f"{m}.py").exists()
    }
    assert not unknown, f"say in _BROUGHT_BY what installs {unknown}"
    missing = _missing(modules, ast.get_docstring(tree) or "")
    assert not missing, f"{path.name}'s docstring has no `pip install` for {missing}"


@pytest.mark.parametrize(
    "path", _PAGES, ids=lambda path: path.relative_to(ROOT).as_posix()
)
def test_a_page_says_to_install_what_its_code_imports(path):
    """As above, for torch, Lightning and hydra-zen in a page's Python blocks,
    and in the examples it includes."""
    text = path.read_text(encoding="utf-8")
    code = "\n".join(re.findall(r"```python.*?\n(.*?)```", text, re.S))
    included = {
        name for name in re.findall(r"^\s*examples/(\w+\.py)(?::\w+)?$", code, re.M)
    }
    code += "\n".join((ROOT / "examples" / n).read_text("utf-8") for n in included)
    modules = {
        m
        for m in ("torch", "pytorch_lightning", "hydra_zen")
        if re.search(rf"^\s*(?:import|from) {m}\b", code, re.M)
    }
    missing = _missing(modules, text)
    assert not missing, f"{path.name} has no `pip install` for {missing}"


def test_the_install_checks_find_what_is_missing():
    tree = ast.parse(
        "import torch.nn as nn\n"
        "from mushin import HydraDDP, multirun\n"
        "import mushin\n"
        "def f():\n"
        "    from hydra_zen import builds\n"
        "    mushin.compare\n"
    )
    modules = _modules_of(tree)
    assert {"torch", "hydra_zen", "mushin.lightning", "mushin.benchmark"} <= modules
    everything = {"torch", "hydra_zen", "mushin.lightning", "mushin.benchmark"}
    assert _missing(modules, "pip install mushin-py") == everything
    said = 'pip install "mushin-py[eval]" x'
    assert _missing(modules, said) == {"hydra_zen", "mushin.lightning"}
    assert _missing(modules, 'pip install "mushin-py[eval,lightning,zen]"') == set()


def test_the_llm_guide_quotes_its_worked_case_as_it_runs():
    """The guide's worked case (`test_item_bootstrap_contradicts_seed_significance`
    in tests/test_llm/test_compare.py, rebuilt here) quoted `item_p = 0.22`
    and "~12% of resampled eval sets reverse the winner": `item_p` had moved
    from 0.23 and the share had not. `item_p` is two-sided, so the share of
    resamples that reverse the winner is half of it."""
    import numpy as np

    from mushin.llm import compare_scores

    rng = np.random.default_rng(7)
    n = 200
    adv = rng.choice([1.0, -1.0], size=n, p=[0.55, 0.45])
    base = rng.random(n)

    def scores(sign):
        noise = [np.random.default_rng(1000 + s).standard_normal(n) for s in range(5)]
        return base + 0.5 * sign * adv + 0.01 * np.array(noise)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compare_scores({"A": scores(+1), "B": scores(-1)}, test="welch")
    row = res.comparisons.iloc[0]
    flat = " ".join(
        (ROOT / "docs" / "guides" / "llm.md").read_text(encoding="utf-8").split()
    )
    quoted = (
        f"the seed test returns `p = {row['p_value']:.0e}` for a difference "
        "whose item-level interval straddles 0 "
        f"(`item_p = {row['item_p']:.2f}`, i.e. ~{round(50 * row['item_p'])}% of "
        "resampled eval sets reverse the winner)"
    )
    assert quoted in flat, quoted


def _hydra_idiom_sweep(seed: int = 0, lr: float = 0.1):
    return {"x": float(seed) + lr}


def test_the_workflows_guide_names_the_dir_hydras_idiom_gives(tmp_path, monkeypatch):
    """Hydra's override-dirname idiom names the swept overrides as written:
    `+lr=0.5` for a key the task config does not declare (the config
    `@mushin.sweep` builds declares none), `lr=0.5` for one it declares.
    The guide once said `lr=0.5` for both."""
    from hydra_zen import make_config

    import mushin
    from mushin import MultiRunMetricsWorkflow, multirun

    class Declared(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed, lr):
            return dict(x=float(seed) + lr)

    monkeypatch.chdir(tmp_path)
    where = "runs/${hydra:job.override_dirname}"
    overrides = ["hydra.job.config.override_dirname.exclude_keys=[seed]"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mushin.sweep(_hydra_idiom_sweep).run(
            seed=multirun([0, 1, 2]), lr=0.5, working_dir=where, overrides=overrides
        )
        Declared(make_config(seed=0, lr=0.1)).run(
            seed=multirun([0, 1, 2]), lr=0.5, working_dir=where, overrides=overrides
        )
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == [
        "+lr=0.5",
        "lr=0.5",
    ]
    text = (ROOT / "docs" / "guides" / "workflows.md").read_text(encoding="utf-8")
    guide = " ".join(text.split())
    assert "it names `+lr=0.5`" in guide
    assert "(`MultiRunMetricsWorkflow(make_config(lr=0.1))`) gets `lr=0.5`" in guide


@pytest.mark.config_group("mushin_docs_model", "mushin_docs_data")
def test_a_group_choice_reads_another_groups_only_from_the_defaults_list(
    tmp_path, restore_config_group
):
    """`model="${data}"` resolves when the config's defaults list chooses
    `data`, as the workflows guide says, and fails the run before any cell
    starts when only `data`'s override adds it (`+data=small`), on Hydra 1.3
    and 1.4 alike. The guide once offered `${group}` with no such word, beside
    a setup (`make_config(model=None, data=None)`) where it fails."""
    from hydra.core.config_store import ConfigStore
    from hydra.errors import ConfigCompositionException
    from hydra_zen import make_config

    from mushin import MultiRunMetricsWorkflow, multirun

    cs = ConfigStore.instance()
    for group in ("mushin_docs_model", "mushin_docs_data"):
        cs.store(group=group, name="small", node={"w": 4})
        cs.store(group=group, name="big", node={"w": 8})

    class Grouped(MultiRunMetricsWorkflow):
        @staticmethod
        def task(mushin_docs_model=None, mushin_docs_data=None):
            return dict(w=float(mushin_docs_model["w"]), d=float(mushin_docs_data["w"]))

    swept = dict(
        mushin_docs_data=multirun(["small", "big"]),
        mushin_docs_model="${mushin_docs_data}",
    )
    bare = make_config(mushin_docs_model=None, mushin_docs_data=None)
    with pytest.raises(ConfigCompositionException, match="mushin_docs_data"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Grouped(bare).run(working_dir=tmp_path / "bare", **swept)
    assert not (tmp_path / "bare").exists()
    chosen = make_config(
        mushin_docs_model=None,
        mushin_docs_data=None,
        hydra_defaults=["_self_", {"mushin_docs_data": "small"}],
    )
    wf = Grouped(chosen)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf.run(working_dir=tmp_path / "chosen", **swept)
    assert wf.metrics == {"w": [4.0, 8.0], "d": [4.0, 8.0]}
    text = (ROOT / "docs" / "guides" / "workflows.md").read_text(encoding="utf-8")
    guide = " ".join(text.split())
    assert (
        'Another group\'s choice (`model="${data}"`) resolves, on 1.3 and 1.4, '
        "only when the config's defaults list chooses that group "
        '(`hydra_defaults=["_self_", {"data": "small"}]`)'
    ) in guide


def test_the_workflows_guide_says_which_reader_raises_what_for_a_damaged_file(
    tmp_path,
):
    """A damaged multirun.yaml: `load_from_dir` raises a ValueError naming
    it, chained from the parser's error; `collect` a RuntimeError chained
    from that; `show` warns and shows the cells. A damaged cell config:
    `collect`'s reload raises the ValueError itself. The guide once said
    every reader raised the ValueError."""
    import mushin
    from mushin import MultiRunMetricsWorkflow, multirun

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            return dict(score=float(a))

    def damaged(name: str, file: str):
        wd = tmp_path / name
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            W().run(a=multirun([1, 2]), working_dir=wd)
        (wd / file).write_text("a: [1, 2\nb: {\n", encoding="utf-8")
        return wd

    wd = damaged("sweep", "multirun.yaml")
    with pytest.raises(ValueError, match="multirun.yaml") as raised:
        W().load_from_dir(wd, "mushin_metrics.json")
    assert raised.value.__cause__ is not None
    with pytest.raises(RuntimeError, match="multirun.yaml' cannot be read") as raised:
        mushin.collect(wd)
    assert isinstance(raised.value.__cause__, ValueError)
    with pytest.warns(UserWarning, match="multirun.yaml' could not be read"):
        shown = mushin.show(wd)
    assert [r["status"] for r in shown.rows] == ["completed", "completed"]

    wd = damaged("cell", "0/.hydra/config.yaml")
    with pytest.raises(ValueError, match="config.yaml"):
        mushin.collect(wd)

    text = (ROOT / "docs" / "guides" / "workflows.md").read_text(encoding="utf-8")
    guide = " ".join(text.split())
    assert (
        "cannot be read raises its `OSError`, from `load_from_dir` and from "
        "`mushin.collect`'s reload of the cells"
    ) in guide
    assert "it raises a `RuntimeError` chained from either, writing nothing" in guide
    assert "`mushin.show` warns of a `multirun.yaml` it cannot read" in guide


def test_no_code_selects_a_method_with_the_sel_keyword():
    """Selecting with ``.sel(method=...)`` passes ``method`` as xarray's own
    keyword (how to match inexact labels), not as the coordinate: it selects
    nothing and returns every method. Four tests did so, and still passed,
    reading the first method's value with ``.values.ravel()[0]``; they
    checked less than they seemed to. Code selects a method with
    ``.sel({"method": name})``. It reads the notebooks, so it lives here,
    where the docs job runs it on a docs-only PR."""
    root = ROOT
    keyword = re.compile(r"\.sel\(\s*method\s*=\s*[\"'\w]")
    offenders = []
    for top in ("src", "tests", "examples"):
        for path in sorted((root / top).rglob("*.py")):
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if keyword.search(line):
                    offenders.append(f"{path.relative_to(root)}:{n}")
    for path in sorted((root / "docs" / "notebooks").glob("*.ipynb")):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        for k, cell in enumerate(cells):
            if cell["cell_type"] == "code" and keyword.search("".join(cell["source"])):
                offenders.append(f"{path.relative_to(root)} cell {k}")
    assert offenders == []


def _progress_snippet() -> str:
    """The Python the agent guide's command runs to read a run's progress
    line (``python -c "..."``)."""
    text = AGENT_GUIDE.read_text(encoding="utf-8")
    found = [
        m.group(1)
        for m in re.finditer(r'^python -c "(.*)"$', text, flags=re.MULTILINE)
        if ".progress" in m.group(1)
    ]
    assert len(found) == 1, "the agent guide's progress command moved; update this test"
    return found[0]


def test_the_guides_progress_command_runs_before_during_and_after_a_run(tmp_path):
    """The command an agent polls a run with: it prints ``False`` while the
    ``working_dir`` does not exist (before the run launches), ``None``
    while it holds no run's line, and the run's start and whether it
    finished once it does.

    Regression: the guide said a fresh ``working_dir`` gave ``.progress``
    None, but `mushin.show` raises FileNotFoundError for a dir that does not
    exist, and the command, which did not check, raised it."""
    import subprocess
    import sys

    from mushin import MultiRunMetricsWorkflow, multirun

    code = _progress_snippet()
    assert "'runs/compare-v1'" in code

    def poll() -> str:
        done = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
        # `show` prints the sweep's table first; the command's own line is last.
        return done.stdout.strip().splitlines()[-1]

    wd = tmp_path / "runs" / "compare-v1"
    assert poll() == "False"
    wd.mkdir(parents=True)
    assert poll() == "None"

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            return {"score": float(x)}

    W().run(x=multirun([1, 2]), working_dir=wd)
    started, finished = poll().strip("()").split(", ")
    assert re.fullmatch(r"'\d{4}-\d{2}-\d{2}T[\d:.+]+'", started), started
    assert finished == "True"


def test_the_resilience_guides_training_recipe_runs_on_the_example(
    tmp_path, monkeypatch
):
    """The resilience guide's "Training runs, then compare" recipe, run as
    written with `train` from the example the study guide shows (as the
    guide says to): every run trains, and each model is saved.

    Regression: unreleased (found in review): the recipe swept methods the
    example does not define, so every run failed. It is here, not with the
    example's other tests, because the docs job runs this file on every PR."""
    from train_then_compare import train

    page = ROOT / "docs" / "guides" / "resilience.md"
    text = page.read_text(encoding="utf-8")
    section = text.split("## Training runs, then compare", 1)[1]
    block = section.split("```python\n", 1)[1].split("\n```", 1)[0]
    placeholder = '"/abs/path/to/checkpoints"'
    assert placeholder in block
    checkpoints = tmp_path / "checkpoints"
    block = block.replace(placeholder, repr(str(checkpoints)))
    monkeypatch.chdir(tmp_path)
    exec(compile(block, str(page), "exec"), {"train": train})
    assert train.workflow.is_complete
    saved = sorted(p.name for p in checkpoints.iterdir())
    assert saved == [f"{m}_seed{s}.pt" for m in ("linear", "mlp") for s in (0, 1, 2)]


def test_the_llm_guide_quotes_the_fewest_item_resamples_alpha_allows():
    """The LLM guide says how few item resamples are refused at alpha=0.05;
    `check_resamples` decides it."""
    from mushin.benchmark._stats import check_resamples

    text = " ".join(LLM_GUIDE.read_text(encoding="utf-8").split())
    assert "fewer than 40 at `alpha=0.05`" in text
    check_resamples(40, 0.05)
    with pytest.raises(ValueError, match="at least 40"):
        check_resamples(39, 0.05)


def test_the_statistics_guide_quotes_the_per_pair_underpowered_warning():
    """The statistics guide quotes the warning for a grid with failed cells,
    which judges each pair by the seeds it is tested on."""
    import numpy as np

    text = " ".join(STATISTICS_GUIDE.read_text(encoding="utf-8").split())
    quoted = (
        "cannot reach alpha=0.05 with 3 seeds a pair (those both its methods "
        "have a score on)"
    )
    assert quoted in text
    scores = np.array(
        [[0.70, 0.71, 0.72] + [np.nan] * 3, [0.8, 0.82, 0.81] + [np.nan] * 3]
    )
    failed = [f"method={m},seed={s}" for m in "AB" for s in (3, 4, 5)]
    ds = xr.Dataset(
        {"acc": (("method", "seed"), scores)},
        coords={"method": ["A", "B"], "seed": range(6)},
        attrs={"mushin_failures": json.dumps(failed)},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compare_methods(ds, allow_incomplete=True)
    assert any(quoted in str(c.message) for c in caught)


def test_the_slurm_guide_says_how_often_a_waiting_driver_asks_sacct():
    """The SLURM guide says a waiting driver sees a dead job end within a
    minute, however long it ran; the watcher's pace decides it (submitit's
    own asks at most every ten minutes once a launch is old)."""
    from hydra_plugins.mushin_submitit.launcher import _SACCT_EVERY_S, _slurm_watcher

    text = " ".join(
        (ROOT / "docs" / "guides" / "slurm.md").read_text(encoding="utf-8").split()
    )
    assert "asks `sacct` about its jobs at least once a minute" in text
    assert "within a minute of its end, however long the job ran" in text
    assert _SACCT_EVERY_S == 60
    assert _slurm_watcher()()._delay_s == _SACCT_EVERY_S


def test_a_resume_sees_an_option_passed_to_run_and_not_one_read_through_a_global(
    tmp_path,
):
    """The resilience guide says that a resume with another ``--lr`` reuses the
    cells of the first when the task reads the option through a global, and runs
    them again when it is passed to ``run``: the advice must work, and if mushin
    learns to see the global, the guide and the agent guide must stop saying it
    does not."""
    import subprocess

    page = (ROOT / "docs" / "guides" / "resilience.md").read_text(encoding="utf-8")
    assert "`ARGS = parser.parse_args()`" in page and "`lr=args.lr`" in page
    script = tmp_path / "study.py"
    script.write_text(
        "import argparse\n"
        "import mushin\n"
        "parser = argparse.ArgumentParser()\n"
        'parser.add_argument("--lr", type=float, default=0.1)\n'
        "ARGS = parser.parse_args()\n"
        "@mushin.sweep\n"
        "def read(x):\n"
        "    return dict(score=ARGS.lr * x)\n"
        "@mushin.sweep\n"
        "def passed(x, lr):\n"
        "    return dict(score=lr * x)\n"
        'if __name__ == "__main__":\n'
        "    x = mushin.multirun([1, 2])\n"
        '    read.run(x=x, working_dir="read", resume=True)\n'
        '    passed.run(x=x, lr=ARGS.lr, working_dir="passed", resume=True)\n'
        "    for sweep in (read, passed):\n"
        '        print("scores", sweep.workflow.to_xarray().score.values.tolist())\n',
        encoding="utf-8",
    )

    def scores(*options: str) -> list[str]:
        done = subprocess.run(
            [sys.executable, str(script), *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
        return [x for x in done.stdout.splitlines() if x.startswith("scores")]

    assert scores() == ["scores [0.1, 0.2]", "scores [0.1, 0.2]"]
    assert scores("--lr", "0.5") == ["scores [0.1, 0.2]", "scores [0.5, 1.0]"]


def test_the_command_line_warning_is_as_the_resilience_guide_says(tmp_path):
    """What the guide says that the warning does not see, that an option only an
    unused method reads is named all the same, and that the filter it shows turns
    the warning off. If mushin learns to tell one of these, the guide must stop
    saying that it does not."""
    import subprocess

    page = (ROOT / "docs" / "guides" / "resilience.md").read_text(encoding="utf-8")
    (silence,) = re.findall(r'`(warnings\.filterwarnings\("ignore", .*?\))`', page)
    head = (
        "import argparse, os, warnings\nimport config, mushin\n"
        "parser = argparse.ArgumentParser()\n"
        'parser.add_argument("--lr", type=float, default=0.1)\n'
    )
    parse = "ARGS = parser.parse_args()\n"
    unused = (
        f"{parse}class Model:\n"
        "    def fit(self, x):\n        return x\n"
        "    def export(self):\n        return ARGS.lr\n"
        "def task(x):\n    return dict(v=Model().fit(x))\n"
    )
    # The task's file, what the program does before `run()`, and whether it warns.
    studies = {
        "globals()": (
            f"{parse}def scaled(x):\n    return x * ARGS.lr\n"
            'def task(x):\n    return dict(v=globals()["scaled"](x))\n',
            "pass",
            False,
        ),
        "__subclasses__()": (
            f"class Base:\n    pass\n{parse}"
            "class Scaled(Base):\n"
            "    def fit(self, x):\n        return x * ARGS.lr\n"
            "def task(x):\n    return dict(v=Base.__subclasses__()[0]().fit(x))\n",
            "pass",
            False,
        ),
        "another module's function": (
            "def task(x):\n    return dict(v=config.CFG['lr'])\n",
            "config.setup(parser.parse_args())",
            False,
        ),
        "a task in another file": (
            "from config import task\n",
            "config.LR = parser.parse_args().lr",
            False,
        ),
        "an environment variable": (
            'LR = float(os.environ.get("LR", "1"))\n'
            "def task(x):\n    return dict(v=LR)\n",
            "pass",
            False,
        ),
        "an unused method": (unused, "pass", True),
        "an unused method, turned off": (unused, silence, False),
    }
    (tmp_path / "config.py").write_text(
        "CFG = {}\nLR = 0.0\n"
        'def setup(args):\n    CFG["lr"] = args.lr\n'
        "def task(x):\n    return dict(v=LR)\n",
        encoding="utf-8",
    )
    script = tmp_path / "study.py"
    warned = {}
    for study, (body, before, _) in studies.items():
        script.write_text(
            f'{head}{body}if __name__ == "__main__":\n'
            f"    {before}\n"
            "    mushin.sweep(task).run(\n"
            '        x=mushin.multirun([1]), working_dir="wd", resume=True\n'
            "    )\n",
            encoding="utf-8",
        )
        done = subprocess.run(
            [sys.executable, str(script), "--lr", "0.5"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
        warned[study] = "reads the command line by itself" in done.stderr
    assert warned == {study: says for study, (_, _, says) in studies.items()}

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

import functools
import re
import warnings
from pathlib import Path

import pytest

from _separated import separated, underpowered_warnings
from mushin.benchmark import compare_methods
from mushin.benchmark._stats import warn_if_underpowered

STATISTICS_GUIDE = (
    Path(__file__).resolve().parent.parent / "docs" / "guides" / "statistics.md"
)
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
    from mushin._hydra import YAML_MAX_NESTING, YAML_READ_NODE_LIMIT

    text = (ROOT / "docs" / "guides" / "workflows.md").read_text(encoding="utf-8")
    guide = " ".join(text.split())
    assert f"limit of {YAML_READ_NODE_LIMIT:,} nodes" in guide
    assert f"more than {YAML_MAX_NESTING:,} levels deep" in guide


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


def test_the_docs_name_the_mcp_guide_prompt_and_resource(tmp_path):
    """The docs name the prompt and the resource as the server registers them,
    in the forms each page uses (the MCP guide and llms.txt name them, the
    For AI agents page shows Claude Code's slash command and @-mention).
    Claude Code builds those from the name given to `claude mcp add`, which
    the MCP guide's setup line fixes, not from the server's own name."""
    import anyio
    from mcp import Client

    from mushin.mcp.server import create_server

    server = create_server(root=tmp_path)

    async def listed():
        async with Client(server, raise_exceptions=True) as client:
            return await client.list_prompts(), await client.list_resources()

    prompts, resources = anyio.run(listed)
    [prompt_name] = [p.name for p in prompts.prompts]
    [resource_uri] = [str(r.uri) for r in resources.resources]
    mcp_guide = (ROOT / "docs/guides/mcp.md").read_text(encoding="utf-8")
    [client_name] = re.findall(r"^claude mcp add (\S+) ", mcp_guide, re.M)
    assert client_name == server.name  # one name everywhere
    expected = {
        "docs/guides/mcp.md": (
            f"`{prompt_name}`",
            f"`{resource_uri}`",
            f"/{client_name}:{prompt_name} (MCP)",
        ),
        "docs/llms.txt": (f"`{prompt_name}`", f"`{resource_uri}`"),
        "docs/for-agents.md": (
            f"/{client_name}:{prompt_name} (MCP)",
            f"@{client_name}:{resource_uri}",
        ),
    }
    for page, names in expected.items():
        text = (ROOT / page).read_text(encoding="utf-8")
        for name in names:
            assert name in text, (page, name)


LLM_GUIDE = ROOT / "docs" / "guides" / "llm.md"


def test_the_llm_guide_reads_and_refuses_its_examples_as_it_says():
    """Each judge reply the LLM guide says `parse_score` reads as a number
    (`` `X` reads 0.8 ``, or `` `X` then `Y` reads 0.8 `` for two lines)
    reads as it, and each it says is refused is refused.

    Regression: round 14 (M4). Rule 3 said `No. A score of 1 would need a
    citation.` reads 0.0, which the mention check refuses (as the same page
    said further down)."""
    from mushin.llm._judge import parse_score

    text = " ".join(LLM_GUIDE.read_text(encoding="utf-8").split())
    two = r"`([^`]+)`(?: then `([^`]+)`)?"
    reads = re.findall(rf"{two} (?:still )?reads (\d+(?:\.\d+)?)", text)
    refused = re.findall(rf"{two} (?:is|are) refused", text)
    assert len(reads) >= 4 and refused, (reads, refused)
    for first, second, value in reads:
        reply = f"{first}\n{second}" if second else first
        assert parse_score(reply) == float(value), reply
    for first, second in refused:
        with pytest.raises(ValueError):
            parse_score(f"{first}\n{second}" if second else first)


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

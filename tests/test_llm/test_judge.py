import pytest

from mushin.llm import llm_judge


def test_judge_scores_and_is_seeded():
    seen = {}

    def fake_judge(prompt, seed):
        seen["seed"] = seed
        return "yes" if "correct" in prompt else "no"

    metric = llm_judge(fake_judge, "Is this correct? correct", seed=7)
    assert metric("anything", "ref") == 1.0
    assert seen["seed"] == 7


def test_parse_variants():
    from mushin.llm._judge import parse_score

    assert parse_score("Yes, correct") == 1.0
    assert parse_score("no") == 0.0
    assert parse_score("score: 0.75") == 0.75
    assert parse_score("0.4 because ...") == 0.4
    with pytest.raises(ValueError, match="could not parse"):
        parse_score("hmm, maybe?")


def test_judge_metric_flows_through_compare_llms():
    from mushin.llm import compare_llms

    data = [{"input": i, "reference": "yes" if i % 2 == 0 else "no"} for i in range(6)]

    def judge(prompt, seed):
        # the template embeds the candidate output; score 1 if it contains "yes"
        return "yes" if "Candidate answer:\nyes" in prompt else "no"

    def sysA(inputs, seed):
        return ["yes"] * len(inputs)

    metric = llm_judge(judge, "Is the answer yes?")
    result = compare_llms({"A": sysA}, data, metric=metric, seeds=range(2))
    assert "score" in result.data.data_vars


def test_parse_rejects_out_of_range():
    from mushin.llm._judge import parse_score

    with pytest.raises(ValueError, match="outside"):
        parse_score("score: 5")
    with pytest.raises(ValueError, match="outside"):
        parse_score("7")


def test_judge_receives_trial_seed():
    """compare_llms threads the per-trial seed through an llm_judge metric."""
    from mushin.llm import compare_llms

    seen = set()

    def judge(prompt, seed):
        seen.add(seed)
        return "yes"

    data = [{"input": i, "reference": "x"} for i in range(3)]

    def sysA(inputs, seed):
        return ["yes"] * len(inputs)

    compare_llms({"A": sysA}, data, metric=llm_judge(judge, "ok?"), seeds=[5, 9])
    assert seen == {5, 9}  # judge got the trial seeds, not the fixed default 0


def test_parse_explicit_score_beats_leading_verdict():
    """A hedged reply that states an explicit score uses the number, not the
    leading yes/no verdict."""
    from mushin.llm._judge import parse_score

    assert parse_score("no, but score: 0.9") == 0.9
    assert parse_score("Yes, although score: 0") == 0.0
    assert parse_score("yes") == 1.0  # a bare verdict still works


def test_parse_fraction_scale():
    """An N-scale fraction is divided out, not read as its numerator."""
    from mushin.llm._judge import parse_score

    assert parse_score("score: 1/10") == 0.1
    assert parse_score("8/10") == 0.8
    assert parse_score("score: 0/10") == 0.0
    with pytest.raises(ValueError, match="outside"):
        parse_score("score: 50/10")  # 5.0 still rejected as out of range


def test_parse_yes_no_requires_word_boundary():
    from mushin.llm._judge import parse_score

    assert parse_score("yes") == 1.0
    assert parse_score("no") == 0.0
    assert parse_score("Yes, definitely") == 1.0
    with pytest.raises(ValueError):  # "nope" must not match "no"
        parse_score("nope")
    with pytest.raises(ValueError):  # "yesterday" must not match "yes"
        parse_score("yesterday's answer is better")


def test_parse_rejects_incidental_leading_integer():
    """'0 issues found...' is a count, not a score -- it must raise loudly
    rather than silently scoring a praising reply as 0.0."""
    from mushin.llm._judge import parse_score

    with pytest.raises(ValueError, match="could not parse"):
        parse_score("0 issues found, the answer is excellent")
    with pytest.raises(ValueError, match="could not parse"):
        parse_score("1 thing to note: this is perfect")
    # a reply that IS the number still parses
    assert parse_score("0") == 0.0
    assert parse_score("1") == 1.0
    assert parse_score(" 1. ") == 1.0
    # decimal / fraction scores with a rationale keep working
    assert parse_score("0.4 because ...") == 0.4
    assert parse_score("8/10, well reasoned") == 0.8


@pytest.mark.parametrize("reply", [None, b"yes", 0.5, ["yes"]])
def test_a_reply_that_is_not_text_is_refused_as_unparsed(reply):
    """A judge API can return None for a refused or empty completion: its
    AttributeError (`.strip`) escaped a caller that retries on the
    ValueError parse_score documents."""
    from mushin.llm._judge import parse_score

    with pytest.raises(ValueError, match=r"could not parse .*a reply is text"):
        parse_score(reply)

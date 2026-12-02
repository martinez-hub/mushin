import json
import re
import tempfile
import warnings
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from mushin.llm._cache import OutputCache, _key


def test_partition_and_put(tmp_path):
    from mushin.llm._cache import OutputCache

    c = OutputCache(tmp_path)
    inputs = ["a", "b", "c"]
    cached, missing = c.partition("sys", 0, inputs)
    assert cached == {} and [m[1] for m in missing] == inputs

    c.put_many("sys", 0, [("a", "A"), ("c", "C")])
    cached, missing = c.partition("sys", 0, inputs)
    assert cached == {0: "A", 2: "C"}
    assert [m for m in missing] == [(1, "b")]  # only the uncached one


def test_key_is_type_preserving_and_injective():
    """Distinct Python inputs that JSON would conflate must hash differently."""
    from mushin.llm._cache import _key

    assert _key({1: "x"}) != _key({"1": "x"})  # int key vs str key
    assert _key(("a", 1)) != _key(["a", 1])  # tuple vs list
    # but equal values (any dict order) hash the same -> cache still hits
    assert _key({"a": 1, "b": 2}) == _key({"b": 2, "a": 1})


def test_distinct_structured_inputs_do_not_collide(tmp_path):
    """A cached output for one structured input must not be served for a different
    one that only JSON would treat as equal."""
    from mushin.llm._cache import OutputCache

    c = OutputCache(tmp_path)
    c.put_many("sys", 0, [({1: "x"}, "A")])  # cache an int-keyed input
    cached, missing = c.partition("sys", 0, [{1: "x"}, {"1": "x"}])
    assert cached == {0: "A"}  # the int-keyed input hits
    assert [m[1] for m in missing] == [{"1": "x"}]  # str-keyed input is a MISS, not "A"


def test_cache_path_stays_under_root(tmp_path):
    from mushin.llm._cache import OutputCache

    c = OutputCache(tmp_path)
    c.put_many("../evil/sys", 0, [("a", "A")])  # path-traversal-looking name
    written = list(tmp_path.rglob("*.jsonl"))
    assert written and all(str(p).startswith(str(tmp_path)) for p in written)
    cached, _ = c.partition("../evil/sys", 0, ["a"])
    assert cached == {0: "A"}  # still round-trips


def test_truncated_trailing_line_is_skipped_not_fatal(tmp_path):
    """A partial line left by a crash mid-write must not poison the whole cache:
    good records still load and the missing input is simply recomputed."""
    from mushin.llm._cache import OutputCache

    c = OutputCache(tmp_path)
    c.put_many("sys", 0, [("a", "A"), ("b", "B")])
    path = c._path("sys", 0)
    with path.open("a") as f:
        f.write('{"key": "deadbeef", "output": "partial')  # truncated, no newline

    with pytest.warns(UserWarning, match=r"skipped 1 unreadable line\(s\) of "):
        cached, missing = c.partition("sys", 0, ["a", "b", "c"])
    assert cached == {0: "A", 1: "B"}  # the two good records still load
    assert [m[1] for m in missing] == ["c"]  # corrupt/absent -> recompute


def test_a_stray_byte_spoils_only_its_own_line(tmp_path):
    """A byte that is not UTF-8 (a torn or foreign write) must not make the
    whole (system, seed) file unreadable, and a record it lands in must not be
    replayed with a replacement character in its output."""
    import json

    from mushin.llm._cache import OutputCache, _key

    c = OutputCache(tmp_path)
    c.put_many("sys", 0, [("a", "A"), ("b", "B")])
    record = json.dumps({"key": _key("c"), "output": "C"}).encode("ascii")
    with c._path("sys", 0).open("ab") as f:
        f.write(b"\xff\n")  # a line that is only a stray byte
        f.write(record.replace(b'"C"', b'"C\xff"') + b"\n")  # one inside a record

    with pytest.warns(UserWarning, match=r"skipped 2 unreadable line\(s\) of "):
        cached, missing = c.partition("sys", 0, ["a", "b", "c"])
    assert cached == {0: "A", 1: "B"}
    assert [m[1] for m in missing] == ["c"]


def test_a_record_appended_after_a_cut_off_line_is_kept(tmp_path):
    """A crash mid-append leaves a last line with no newline. The next append
    used to join its first record to that line, so that record was lost too,
    and the run after sent its input to the system again (a stochastic system
    then answering differently from the run that cached it)."""
    from mushin.llm._cache import OutputCache

    c = OutputCache(tmp_path)
    c.put_many("sys", 0, [("a", "A")])
    with c._path("sys", 0).open("a") as f:
        f.write('{"key": "deadbeef", "outp')  # cut off, no newline
    c.put_many("sys", 0, [("b", "B"), ("c", "C")])

    with pytest.warns(UserWarning, match=r"skipped 1 unreadable line\(s\) of "):
        cached, missing = c.partition("sys", 0, ["a", "b", "c"])
    assert cached == {0: "A", 1: "B", 2: "C"}
    assert missing == []


@pytest.mark.parametrize(
    "line",
    [
        "[1, 2]",
        '{"key": "x"}',
        '"text"',
        "null",
        # A key that cannot be a dict key raised TypeError for the whole file.
        '{"key": [1], "output": "X"}',
        '{"key": {"a": 1}, "output": "X"}',
        # A key no input's digest can equal: its output could never be replayed.
        '{"key": 5, "output": "X"}',
        '{"key": "x", "output": "X"}',
    ],
)
def test_a_line_that_is_json_but_not_a_record_spoils_only_itself(tmp_path, line):
    from mushin.llm._cache import OutputCache

    c = OutputCache(tmp_path)
    c.put_many("sys", 0, [("a", "A")])
    with c._path("sys", 0).open("a") as f:
        f.write(line + "\n")
    c.put_many("sys", 0, [("b", "B")])

    with pytest.warns(UserWarning, match=r"skipped 1 unreadable line\(s\) of "):
        cached, _ = c.partition("sys", 0, ["a", "b"])
    assert cached == {0: "A", 1: "B"}


def test_the_skipped_lines_notice_is_logged_under_warnings_as_errors(tmp_path, caplog):
    """The cache recovers from the damage, so -W error must not turn its
    notice into a failed comparison, nor drop it."""
    import logging
    import warnings

    from mushin.llm._cache import OutputCache

    c = OutputCache(tmp_path)
    c.put_many("sys", 0, [("a", "A")])
    with c._path("sys", 0).open("a") as f:
        f.write("{torn\n")
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING, logger="mushin"):
        warnings.simplefilter("error")
        cached, _ = c.partition("sys", 0, ["a"])
    assert cached == {0: "A"}
    assert "skipped 1 unreadable line(s)" in caplog.text


def _json(floats):
    """Any JSON value: scalars, and lists and objects of them, nested."""
    return st.recursive(
        st.none() | st.booleans() | st.integers() | floats | st.text(max_size=5),
        lambda inner: (
            st.lists(inner, max_size=3)
            | st.dictionaries(st.text(max_size=5), inner, max_size=3)
        ),
        max_leaves=6,
    )


_ANY_JSON = _json(st.floats())  # NaN and the infinities too: json writes them
_EQ_JSON = _json(st.floats(allow_nan=False))  # a value that equals itself
# Text in no digest's form: the wrong case, length or alphabet, or a trailing
# newline (which a `$`-anchored match would let through).
_NOT_A_DIGEST = st.sampled_from(
    ["F" * 64, "f" * 63, "f" * 65, "g" * 64, "f" * 64 + "\n"]
)
# A JSON line that is not a cache record, as an edit could leave one: any
# value (the text keys of its objects are too short to be a digest), an
# object with both fields whose key is any value but a digest, or a digest
# with no output.
_NOT_A_RECORD = st.one_of(
    _ANY_JSON,
    st.fixed_dictionaries(
        {"key": st.one_of(_ANY_JSON, _NOT_A_DIGEST), "output": _ANY_JSON}
    ),
    st.fixed_dictionaries({"key": st.just(_key("in0"))}),
)
_OUTPUT = st.one_of(st.text(max_size=8), st.integers(), st.lists(st.integers()))
_STEP = st.one_of(
    st.tuples(st.just("records"), st.lists(_OUTPUT, min_size=1, max_size=3)),
    # How far into its record a crashing put_many got before it died.
    st.tuples(st.just("cut"), st.floats(0.0, 1.0, exclude_max=True)),
    st.tuples(st.just("other"), _NOT_A_RECORD),
    # A whole record written by hand: any output, and fields of its own.
    st.tuples(
        st.just("hand"),
        st.tuples(_EQ_JSON, st.dictionaries(st.sampled_from(["x", "y"]), _EQ_JSON)),
    ),
)


@given(steps=st.lists(_STEP, max_size=8))
@example(steps=[("cut", 0.5), ("records", ["B"])])
@example(steps=[("records", ["A"]), ("cut", 0.0), ("cut", 0.9), ("other", None)])
@example(steps=[("other", {"key": 1}), ("records", ["A", "B"]), ("cut", 0.3)])
@example(steps=[("records", ["A"]), ("other", {"key": [1], "output": "X"})])
@example(steps=[("other", {"key": {"a": 1}, "output": "X"}), ("records", ["A"])])
@example(steps=[("other", {"key": 5, "output": "X"}), ("hand", ("H", {}))])
@example(steps=[("other", {"key": "f" * 64 + "\n", "output": "X"})])
def test_every_whole_record_reads_back_and_the_notice_counts_the_bad_lines(steps):
    """For any interleaving of records written by put_many, records written
    by hand, lines a crash cut off and JSON lines that are not records, every
    whole record reads back, and one notice per read counts exactly the bad
    lines (none, no notice).

    A cut line is what a put_many that died mid-record leaves: it ended any
    cut line before it, then wrote part of its record and no newline. A line
    that is not a record is written whole, as an edit would leave it: any
    JSON value, including an object with both fields whose key is not an
    input's digest. Regression: such a key that is a list or an object made
    the whole file raise TypeError, and one of another type was kept without
    a word though no input could ever replay it."""
    with tempfile.TemporaryDirectory() as root:
        c = OutputCache(root)
        path = c._path("sys", 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

        def append(text):
            ends = path.read_bytes()
            newline = "\n" if ends and not ends.endswith(b"\n") else ""
            with path.open("a", encoding="utf-8") as f:
                f.write(newline + text)

        written, bad = {}, 0
        for kind, arg in steps:
            if kind == "records":
                pairs = [(f"in{len(written) + i}", out) for i, out in enumerate(arg)]
                c.put_many("sys", 0, pairs)
                written.update(pairs)
            elif kind == "cut":
                line = json.dumps({"key": _key("lost"), "output": "never whole"})
                append(line[: 1 + int(arg * (len(line) - 1))])
                bad += 1
            elif kind == "hand":
                output, extra = arg
                inp = f"hand{len(written)}"
                append(json.dumps({**extra, "key": _key(inp), "output": output}) + "\n")
                written[inp] = output
            else:
                append(json.dumps(arg) + "\n")
                bad += 1

        inputs = list(written)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cached, missing = c.partition("sys", 0, inputs)
        assert cached == {i: written[inp] for i, inp in enumerate(inputs)}
        assert missing == []
        notices = [
            str(w.message) for w in caught if "LLM output cache" in str(w.message)
        ]
        if bad:
            assert len(notices) == 1, notices
            assert re.search(rf"skipped {bad} unreadable line\(s\) of ", notices[0])
            assert str(Path(path)) in notices[0]
        else:
            assert notices == []

import pytest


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

    with pytest.warns(
        UserWarning, match=r"skipped 1 unreadable line\(s\) .* \(line 3\)"
    ):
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

    with pytest.warns(
        UserWarning, match=r"skipped 2 unreadable line\(s\) .* \(lines 3, 4\)"
    ):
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

    with pytest.warns(
        UserWarning, match=r"skipped 1 unreadable line\(s\) .* \(line 2\)"
    ):
        cached, missing = c.partition("sys", 0, ["a", "b", "c"])
    assert cached == {0: "A", 1: "B", 2: "C"}
    assert missing == []


@pytest.mark.parametrize("line", ["[1, 2]", '{"key": "x"}', '"text"', "null"])
def test_a_line_that_is_json_but_not_a_record_spoils_only_itself(tmp_path, line):
    from mushin.llm._cache import OutputCache

    c = OutputCache(tmp_path)
    c.put_many("sys", 0, [("a", "A")])
    with c._path("sys", 0).open("a") as f:
        f.write(line + "\n")
    c.put_many("sys", 0, [("b", "B")])

    with pytest.warns(UserWarning, match="line 2\\)"):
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

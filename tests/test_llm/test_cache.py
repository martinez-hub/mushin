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


# The keys `_key` gave these JSON-typed inputs before arrays were keyed by
# content. They must not change: a changed key makes every cache made before
# it miss, so every system is called again on every input.
_KEYS_BEFORE = {
    "what is 2+2?": "b8a50d65b3e296dabce07fdade6b234343e5ded68a2664d33f2d85dbaabb34c4",
    7: "71a5c0150833f7bc2b99a8ad08af09f6e9ab327b6deb0474ffa2db9aff1b107b",
    1.5: "c4a486833d747f4bc1c96ca7b675d2fba034bab66af2aced562ac5e57a88b100",
    None: "45a544e3656c045a985458ca664531e60771d74fdfa465fceab8bcd8e391c768",
    b"\x00\xff": "a46c0a62ade5ea3b115c7bf005a59f54c84d9ea36fdeaddbbe7c9b943459ea9c",
    ("a", 1): "e0842718c0655b4962cda746d92a9a93d7957ad57fa863fba3a5bcfe35bb430a",
}


def test_json_inputs_keep_the_keys_they_had():
    assert {inp: _key(inp) for inp in _KEYS_BEFORE} == _KEYS_BEFORE
    assert (
        _key(["a", 1])
        == "9c67c0ec7ab61b87eb9b56ef993425d2746aa271bea33c159c540b29b992ccc3"
    )
    assert (
        _key({"q": "x", "n": [1, 2.0, None]})
        == "d7de43133e7f32d4a08088a343d4745fb77d134cb710a80c61d6f6b4750ba178"
    )


def _arrays_alike_but_one_value():
    """Pairs that differ in one value inside the part of the array that
    numpy's and torch's repr leave out (``...`` past 1000 elements)."""
    import numpy as np
    import torch

    a = np.zeros((64, 64), dtype=np.float32)
    b = a.copy()
    b[32, 32] = 1.0
    t = torch.zeros(40, 40)
    u = t.clone()
    u[20, 20] = 1.0
    return {
        "ndarray": (a, b),
        "tensor": (t, u),
        "bfloat16 tensor": (t.to(torch.bfloat16), u.to(torch.bfloat16)),
        "object ndarray": (a.astype(object), b.astype(object)),
    }


@pytest.mark.parametrize("kind", list(_arrays_alike_but_one_value()))
def test_arrays_that_differ_where_their_repr_is_cut_get_their_own_keys(kind):
    a, b = _arrays_alike_but_one_value()[kind]
    assert repr(a) == repr(b)  # what the key was made of
    assert _key(a) != _key(b)
    assert _key([a]) != _key({"image": b})  # inside a structure too


def test_equal_arrays_key_alike_however_they_are_stored():
    """A key is the values, not the memory: a strided view and its copy, or
    a tensor and its clone, are one input."""
    import numpy as np
    import torch

    a = np.arange(5000, dtype=np.float64).reshape(50, 100)
    assert _key(a[:, ::2]) == _key(np.ascontiguousarray(a[:, ::2]))
    t = torch.arange(5000.0).reshape(50, 100)
    assert _key(t.t()) == _key(t.t().contiguous())
    assert _key(t) == _key(t.clone().requires_grad_())
    # a view the library resolves lazily keys as its values
    z = torch.tensor([1 + 2j])
    assert _key(z.conj()) == _key(torch.tensor([1 - 2j]))
    assert _key(z.conj().imag) == _key(torch.tensor([-2.0]))  # stride 2, negated
    assert _key(torch.eye(3).to_sparse()) == _key(torch.eye(3))
    # but the dtype is part of the input
    assert _key(a) != _key(a.astype(np.float32))
    assert _key(t) != _key(t.double())


def test_object_arrays_alike_but_for_their_dtype_get_their_own_keys():
    """An array holding objects is keyed by its values and its dtype.

    Regression: the key held only `tolist()`, which drops a structured
    dtype's field names and types, so records alike but for them (a
    ``prompt`` field and a ``context`` one) shared a key, and a replay gave
    one the other's output."""
    import numpy as np

    def record(dtype):
        return np.array([("x", 1)], dtype=dtype)

    prompt = record([("prompt", object), ("n", "i4")])
    assert _key(prompt) != _key(record([("context", object), ("n", "i4")]))
    assert _key(prompt) != _key(record([("prompt", object), ("n", "i8")]))
    assert _key(prompt[0]) != _key(record([("context", object), ("n", "i4")])[0])
    assert _key(prompt) == _key(record([("prompt", object), ("n", "i4")]))


def test_an_array_subclass_is_keyed_with_what_it_adds():
    """A subclass adds state to its values: a masked array its mask, a tensor
    subclass its attributes. Arrays alike but for that state get two keys;
    alike in it too, one.

    Regression: the key read a masked array through `np.asarray`, which drops
    the mask, so [1, --] and [--, 2] (the same data, the masks swapped)
    shared a key, and a replay gave one the other's output."""
    import numpy as np
    import torch

    def masked(mask):
        return np.ma.array([1, 2], mask=mask)

    assert _key(masked([False, True])) != _key(masked([True, False]))
    assert _key(masked([False, True])) == _key(masked([False, True]))
    assert _key(masked([False, False])) != _key(np.array([1, 2]))

    class Boxes(torch.Tensor):
        pass

    def boxes(canvas_size):
        b = torch.tensor([0.0, 1.0]).as_subclass(Boxes)
        b.canvas_size = canvas_size
        return b

    assert _key(boxes((4, 4))) != _key(boxes((8, 8)))
    assert _key(boxes((4, 4))) == _key(boxes((4, 4)))


def test_a_tensor_whose_values_cannot_be_read_is_refused():
    """A tensor subclass with no storage of its own (a masked tensor) cannot
    be read as a plain tensor: refused, naming it, rather than keyed by less
    than it holds."""
    import torch
    from torch.masked import masked_tensor

    from mushin.llm._cache import input_keys

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch.masked is a prototype
        mt = masked_tensor(torch.tensor([1.0, 2.0]), torch.tensor([True, False]))
    with pytest.raises(TypeError, match="input 0, a MaskedTensor: cannot read its"):
        input_keys([mt])


def test_other_objects_are_keyed_by_their_whole_content():
    """A pandas Series' repr shows its head and tail: two that differ in
    the middle read alike and shared a key."""
    import pandas as pd

    s = pd.Series([f"prompt {i}" for i in range(200)])
    t = s.copy()
    t[100] = "another prompt"
    assert repr(s) == repr(t)
    assert _key(s) != _key(t)
    assert _key(s) == _key(s.copy())


def test_a_set_keys_alike_whatever_the_hash_seed():
    """A set of strings iterates in an order that changes with
    PYTHONHASHSEED: keyed in that order, every run would miss."""
    import os
    import subprocess
    import sys

    code = (
        "from mushin.llm._cache import _key;"
        "words = [f'w{i}' for i in range(50)];"
        "print(_key(set(words)), _key({'tags': frozenset(words)}))"
    )
    keys = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2", "3")
    }
    assert len(keys) == 1, keys


def test_a_replay_gives_each_array_its_own_output(tmp_path):
    from mushin.llm import compare_llms

    a, b = _arrays_alike_but_one_value()["ndarray"]
    data = [{"input": a, "reference": 0.0}, {"input": b, "reference": 1.0}]

    def system(inputs, seed):
        return [float(x.sum()) for x in inputs]

    runs = []
    for _ in range(2):  # the first run fills the cache; the second replays it
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = compare_llms(
                {"s": system},
                data,
                lambda o, r: float(o == r),
                seeds=[0, 1],
                cache=tmp_path,
                item_bootstrap=0,
            )
        runs.append(res.data["score"].values.tolist())
    assert runs[0] == runs[1] == [[1.0, 1.0]]


def test_an_input_the_cache_cannot_key_is_refused_before_any_call(tmp_path):
    from mushin.llm import compare_llms

    class Local:  # a class inside a function cannot be pickled
        pass

    calls = []

    def system(inputs, seed):
        calls.append(seed)
        return ["x"] * len(inputs)

    with pytest.raises(TypeError, match=r"cannot key input 1, a .*Local"):
        compare_llms(
            {"s": system}, ["ok", Local()], lambda o, r: 1.0, seeds=[0], cache=tmp_path
        )
    assert calls == []
    assert list(tmp_path.iterdir()) == []


def test_put_many_names_an_input_without_a_key_not_its_output(tmp_path):
    """An unkeyable input is not reported as an output that is not JSON, and
    the file is left as it was."""
    c = OutputCache(tmp_path)
    c.put_many("sys", 0, [("a", "A")])
    path = next(tmp_path.rglob("*.jsonl"))
    before = path.read_bytes()
    with pytest.raises(TypeError, match=r"cannot key input 1, a function") as err:
        c.put_many("sys", 0, [("b", "B"), (lambda: 0, "C")])
    assert "JSON-serializable" not in str(err.value)
    assert path.read_bytes() == before


def test_each_input_is_keyed_once_per_call(tmp_path, monkeypatch):
    """Not once per (system, seed): keying an image hashes all of it."""
    from mushin.llm import _cache, compare_llms

    keyed = []
    real = _cache._key
    monkeypatch.setattr(_cache, "_key", lambda v: keyed.append(v) or real(v))

    def system(inputs, seed):
        return ["x"] * len(inputs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compare_llms(
            {"s": system, "t": system},
            ["p", "q", "r"],
            lambda o, r: 1.0,
            seeds=[0, 1, 2],
            cache=tmp_path,
        )
    assert keyed == ["p", "q", "r"]


def test_a_set_inside_a_pickled_input_keys_alike_whatever_the_hash_seed():
    """An input keyed by its pickle (a dataclass, not JSON data) holding a
    set: pickle writes a set in iteration order, which the hash seed decides
    for strings, so its key changed from one process to the next and the
    cache never hit. An object without a set keeps the key it had."""
    import os
    import subprocess
    import sys

    code = (
        "import dataclasses\n"
        "from mushin.llm._cache import input_keys\n"
        "@dataclasses.dataclass\n"
        "class Prompt:\n"
        "    text: str\n"
        "    tags: frozenset\n"
        "words = [f'w{i}' for i in range(50)]\n"
        "print(input_keys([Prompt('q', frozenset(words)), ('q', {*words})]))\n"
    )
    keys = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2", "3")
    }
    assert len(keys) == 1, keys


def test_a_pickled_input_without_a_set_keeps_its_key():
    """The pickler writes anything but a set as pickle.dumps does, so a
    cache filled before keeps hitting."""
    import io
    import pickle
    from fractions import Fraction

    from mushin.llm._cache import _SortedSetPickler

    for value in (Fraction(3, 7), range(3), [Fraction(1, 2), {"a": (1, 2)}]):
        buffer = io.BytesIO()
        _SortedSetPickler(buffer, protocol=4).dump(value)
        assert buffer.getvalue() == pickle.dumps(value, protocol=4)
    # The key range(3) had before the pickler.
    assert _key(range(3)) == (
        "0f547ea7bdcc60edf581e5ddbce6e95494219a75b57839a2ee7dea9b36d555b3"
    )


def test_a_config_node_is_keyed_by_what_it_holds_not_its_whole_config(tmp_path):
    """An example from a Hydra config reaches the system as a DictConfig
    node, whose pickle holds its parents: the whole config. Adding an example,
    or changing a value the input never reads (the model's name), gave every
    input a new key and called the system again on all of them."""
    from omegaconf import OmegaConf

    from mushin.llm import compare_llms

    calls = []

    def system(inputs, seed):
        calls.extend(inputs)
        return [f"answer to {i['q']}" for i in inputs]

    def called_on(cfg):
        before = len(calls)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compare_llms(
                {"s": system},
                cfg.data,
                lambda o, r: float(len(o)),
                seeds=[0, 1],
                cache=tmp_path,
                item_bootstrap=0,
            )
        return len(calls) - before

    xy = [{"input": {"q": "x"}}, {"input": {"q": "y"}}]
    assert called_on(OmegaConf.create({"model": "m1", "data": xy})) == 4
    assert called_on(OmegaConf.create({"model": "m1", "data": xy})) == 0
    xyz = [*xy, {"input": {"q": "z"}}]
    assert called_on(OmegaConf.create({"model": "m1", "data": xyz})) == 2
    assert called_on(OmegaConf.create({"model": "m2", "data": xy})) == 0
    # Interpolations are resolved: a node keys by the value it reads.
    cfg = OmegaConf.create({"v": "x", "data": [{"input": {"q": "${v}"}}]})
    assert called_on(cfg) == 0


def test_a_replay_gives_each_duplicate_input_its_own_output(tmp_path):
    """Two examples with one input shared a key: a stochastic system answered
    them differently in the run that filled the cache, and the replay gave
    both the answer written last, so its scores were not the run's."""
    import itertools

    from mushin.llm import compare_llms

    counter = itertools.count()

    def sampler(inputs, seed):  # samples anew on every call
        return [f"{x}:{next(counter)}" for x in inputs]

    data = [
        {"input": "same prompt", "reference": None},
        {"input": "same prompt", "reference": None},
        {"input": "other", "reference": None},
    ]
    runs = []
    for _ in range(2):  # the first run fills the cache; the second replays it
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = compare_llms(
                {"s": sampler},
                data,
                lambda out, ref: float(out.split(":")[1]),
                seeds=[0, 1],
                cache=tmp_path,
                item_bootstrap=0,
            )
        runs.append(res.data["score"].values.tolist())
    assert runs[0] == runs[1]
    assert next(counter) == 6  # the replay called nothing


def test_a_duplicate_input_keeps_the_first_occurrence_key():
    """The first occurrence of an input keeps the key it always had, so a
    cache filled before still hits for every input that occurs once."""
    from mushin.llm._cache import input_keys

    keys = input_keys(["a", "b", "a", "a"])
    assert keys[:2] == [_key("a"), _key("b")]
    assert len(set(keys)) == 4
    assert input_keys(["a", "b", "a", "a"]) == keys


# Two names that slug alike ("gpt____4o") and share 8 hex digits of their
# SHA-256, found by a birthday search over 141,018 such names: before the
# identity file, both systems wrote to and replayed from one directory.
_COLLIDING = ("gpt %..4o", "gpt+ =]4o")


def test_systems_whose_directory_names_collide_replay_only_their_own(tmp_path):
    """Each system replays its own outputs, in a fresh OutputCache too (a
    later run), and the second system's outputs live in a directory of its
    own, named by its full hash."""
    from mushin.llm._cache import _safe_dir

    a, b = _COLLIDING
    assert _safe_dir(a) == _safe_dir(b)
    first = OutputCache(tmp_path)
    first.put_many(a, 0, [("q", "from a"), ("r", "a's r")])
    first.put_many(b, 0, [("q", "from b")])
    first.put_many(a, 0, [("s", "a's s")])  # back to a's own directory
    for cache in (first, OutputCache(tmp_path)):
        assert cache.partition(a, 0, ["q", "r", "s"]) == (
            {0: "from a", 1: "a's r", 2: "a's s"},
            [],
        )
        assert cache.partition(b, 0, ["q", "r", "s"]) == (
            {0: "from b"},
            [(1, "r"), (2, "s")],
        )
    from mushin.llm._cache import _IDENTITY

    dirs = sorted(d.name for d in tmp_path.iterdir())
    assert dirs == sorted([_safe_dir(a), _safe_dir(b, 64)])
    for name, digits in ((a, 8), (b, 64)):
        identity = tmp_path / _safe_dir(name, digits) / _IDENTITY
        assert json.loads(identity.read_text(encoding="utf-8")) == {"system": name}


def test_compare_llms_replays_each_colliding_system_its_own_outputs(tmp_path):
    """End to end: a replay of two systems whose directories collided gave
    each the outputs written last, the other's."""
    from mushin.llm import compare_llms

    def system(answer):
        return lambda inputs, seed: [f"{answer}-{x}" for x in inputs]

    a, b = _COLLIDING
    runs = []
    for _ in range(2):  # the first run fills the cache; the second replays it
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = compare_llms(
                {a: system("long answer"), b: system("short")},
                ["p", "q"],
                lambda out, ref: float(len(out)),
                seeds=[0, 1],
                cache=tmp_path,
                item_bootstrap=0,
            )
        runs.append(res.data["score"].values.tolist())
    assert runs[0] == runs[1] == [[13.0, 13.0], [7.0, 7.0]]


def test_a_directory_an_older_mushin_wrote_still_replays(tmp_path):
    """A system directory with no identity file, as every mushin before it
    wrote, is read and appended to as before, and left without one."""
    from mushin.llm._cache import _safe_dir

    legacy = tmp_path / _safe_dir("sys")
    legacy.mkdir()
    (legacy / "seed0.jsonl").write_text(
        json.dumps({"key": _key("q"), "output": "old"}) + "\n", encoding="utf-8"
    )
    cache = OutputCache(tmp_path)
    assert cache.partition("sys", 0, ["q", "r"]) == ({0: "old"}, [(1, "r")])
    cache.put_many("sys", 0, [("r", "new")])
    assert OutputCache(tmp_path).partition("sys", 0, ["q", "r"]) == (
        {0: "old", 1: "new"},
        [],
    )
    assert sorted(p.name for p in legacy.iterdir()) == ["seed0.jsonl"]


def test_the_first_process_to_make_a_directory_owns_it(tmp_path):
    """Two processes making one directory at once (two systems whose names
    share it): it appears whole, holding its identity file, and the second
    rename fails onto it, so the loser reads the winner's file and leaves no
    staging directory behind."""
    from mushin.llm._cache import _claim

    path = tmp_path / "gpt____4o-996b2e38"
    assert _claim(path, "gpt %..4o") == "gpt %..4o"
    assert _claim(path, "gpt+ =]4o") == "gpt %..4o"
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_an_identity_file_that_names_no_system_is_no_system_s(tmp_path):
    """An edited identity file names no system, so none replays that
    directory's outputs; the system writes its own beside it."""
    from mushin.llm._cache import _IDENTITY, _safe_dir

    cache = OutputCache(tmp_path)
    cache.put_many("sys", 0, [("q", "kept")])
    (tmp_path / _safe_dir("sys") / _IDENTITY).write_text("edited", encoding="utf-8")
    assert cache.partition("sys", 0, ["q"]) == ({}, [(0, "q")])
    cache.put_many("sys", 0, [("q", "again")])
    assert cache.partition("sys", 0, ["q"]) == ({0: "again"}, [])
    assert (tmp_path / _safe_dir("sys", 64)).is_dir()


def test_systems_sharing_every_directory_name_are_refused(tmp_path, monkeypatch):
    """Past the 64-digit directory (a SHA-256 collision, or edits), a system
    is refused rather than given another's outputs."""
    from mushin.llm import _cache

    monkeypatch.setattr(_cache, "_dir_hash", lambda name: "0" * 64)
    cache = OutputCache(tmp_path)
    cache.put_many("x y", 0, [("q", "1")])
    cache.put_many("x/y", 0, [("q", "2")])
    with pytest.raises(RuntimeError, match=r"system 'x\.y' .* another system's"):
        cache.put_many("x.y", 0, [("q", "3")])
    assert cache.partition("x y", 0, ["q"])[0] == {0: "1"}
    assert cache.partition("x/y", 0, ["q"])[0] == {0: "2"}


def test_systems_named_by_anything_but_str_are_cached_by_their_text(tmp_path):
    """compare_llms accepts systems named 0 and 1; with `cache=` their
    directory names were made from the name itself, which raised TypeError
    for an int."""
    from mushin.llm import compare_llms

    def system(inputs, seed):
        return [f"{x}-{seed}" for x in inputs]

    for _ in range(2):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = compare_llms(
                {0: system, 1: system},
                ["p", "q"],
                lambda out, ref: float(len(out)),
                seeds=[0, 1],
                cache=tmp_path,
                item_bootstrap=0,
            )
        assert res.data["score"].values.tolist() == [[3.0, 3.0], [3.0, 3.0]]

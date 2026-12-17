"""On-disk output cache keyed by (system, seed, input)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import re
import shutil
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .._console import warn_best_effort

#: The types whose ``repr`` is their whole value, so it keys them. They key as
#: they always have: a change here would make every existing cache miss.
_WHOLE_REPR = (str, int, float, bool, type(None), bytes, complex)


def _sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _canonical(value: Any) -> Any:
    """A type-preserving, order-stable structure for hashing inputs.

    `json.dumps` is **not** injective for Python inputs: it coerces non-string
    dict keys to strings (`{1: ...}` and `{"1": ...}` serialize identically) and
    renders tuples and lists the same way. Two distinct inputs hashing alike would
    make the cache replay the wrong output. Tagging every node with its type, and
    sorting dict items by a stable key, keeps distinct inputs distinct while
    staying independent of dict insertion order.

    Any other value is keyed by its content (`_content`), never by its
    ``repr``: numpy and torch shorten the repr of a large array with ``...``,
    so two images that differ only inside it shared a key, and a replay gave
    one the other's output."""
    if isinstance(value, dict):
        items = ((_canonical(k), _canonical(v)) for k, v in value.items())
        return ("dict", sorted(items, key=repr))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, [_canonical(v) for v in value])
    if isinstance(value, (set, frozenset)):
        # Sorted, as dict items are: a set of strings iterates in an order
        # that changes with the interpreter's hash seed, which would make
        # every run miss.
        return (type(value).__name__, sorted((_canonical(v) for v in value), key=repr))
    if type(value) in _WHOLE_REPR:
        return (type(value).__name__, value)
    return (type(value).__name__, _content(value))


def _content(value: Any) -> tuple:
    """A digest of everything in ``value``: an array's dtype, shape and bytes,
    a tensor's likewise (with a subclass's own attributes), or any other
    object's pickle.

    numpy and torch are looked up in `sys.modules` rather than imported: an
    input can only be one of their arrays if its library is loaded already.
    Raises TypeError for an object that is none of these and cannot be
    pickled, and for a tensor whose values cannot be read as a plain one's."""
    np = sys.modules.get("numpy")
    # Only a plain ndarray by its bytes: `np.asarray` drops what a subclass
    # adds to them (a masked array's mask), so two masked arrays alike but
    # for their masks shared a key. A subclass goes to its pickle below,
    # which numpy writes the same for equal arrays and which holds the mask.
    if np is not None and (type(value) is np.ndarray or isinstance(value, np.generic)):
        arr = np.asarray(value)
        if arr.dtype.hasobject:
            # The bytes of an object array are pointers, not its values. Its
            # dtype too: `tolist` drops a structured dtype's field names and
            # types, so two records alike but for them would share a key.
            return ("ndarray", repr(arr.dtype), arr.shape, _canonical(arr.tolist()))
        data = np.ascontiguousarray(arr).tobytes()
        return ("ndarray", repr(arr.dtype), arr.shape, _sha256(data))
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        try:
            # A subclass read as a plain tensor: its values, and below its
            # attributes (where it keeps what it adds to them, a bounding
            # box's canvas size, say). Not its pickle, which torch writes
            # differently for equal tensors, so every run would miss.
            t = value.detach()
            if t.layout != torch.strided:  # a sparse tensor: key its values
                t = t.to_dense()
            if type(t) is not torch.Tensor:
                t = t.as_subclass(torch.Tensor)
            # Bytes as stored, whatever the dtype (numpy has no bfloat16): a
            # conjugate or negative view is resolved first, as its storage
            # holds the values before that. A clone, not `contiguous()`,
            # which keeps a one-element view's stride (the imaginary part of
            # a complex tensor has 2), and `view` then refuses it.
            t = t.resolve_conj().resolve_neg().cpu()
            flat = t.reshape(-1).clone(memory_format=torch.contiguous_format)
            data = flat.view(torch.uint8).numpy().tobytes()
        except Exception as err:  # no storage to read (a masked or meta tensor)
            raise TypeError(
                f"cannot read its values as a plain tensor's "
                f"({type(err).__name__}: {err})"
            ) from err
        key = ("tensor", str(t.dtype), tuple(t.shape), _sha256(data))
        state = vars(value)  # empty for a plain tensor or a Parameter
        return (*key, _canonical(dict(state))) if state else key
    oc = sys.modules.get("omegaconf")
    if oc is not None and isinstance(value, (oc.DictConfig, oc.ListConfig)):
        # A node of a Hydra config by what it holds, resolved: its pickle
        # holds its parent chain, the whole config, so adding an example, or
        # changing a value the input never reads, gave every input a new key
        # and called the system again on all of them.
        try:
            plain = oc.OmegaConf.to_container(value, resolve=True)
        except Exception as err:  # resolution fails with several types: one answer
            raise TypeError(f"cannot resolve it ({type(err).__name__}: {err})") from err
        return ("omegaconf", _canonical(plain))
    try:
        # Protocol 4 rather than the interpreter's default, which a newer
        # Python raises: the key must not change with the Python version.
        buffer = io.BytesIO()
        _SortedSetPickler(buffer, protocol=4).dump(value)
        blob = buffer.getvalue()
    except Exception as err:  # pickling fails with several types: one answer
        raise TypeError(f"cannot pickle it ({type(err).__name__}: {err})") from err
    return ("pickle", _sha256(blob))


class _SortedSetPickler(pickle.Pickler):
    """A pickler that writes each set and frozenset as its items' keys,
    sorted, so a pickled input holding one keys alike in every process.

    pickle writes a set's items in iteration order, which the hash seed
    decides for strings, and `_canonical`'s sort reaches only a set it sees
    itself, not one inside a pickled object (a dataclass of tags): every run
    missed, called the system again, and a stochastic system answered other
    than the run it should have replayed. Anything without a set pickles as
    `pickle.dumps` writes it, so its key is the one it always had. The bytes
    are only hashed, never loaded."""

    def persistent_id(self, obj: Any) -> Any:
        if type(obj) in (set, frozenset):
            return (type(obj).__name__, sorted(_key(v) for v in obj))
        return None


def _key(value: Any) -> str:
    return _sha256(repr(_canonical(value)).encode())


def input_keys(inputs: Sequence[Any]) -> list[str]:
    """Each input's cache key, raising TypeError for one that has none.

    An input that occurs again (a duplicate prompt) is keyed by its content
    and its occurrence: the first keeps the content's key, the k-th takes
    one made from it and k. Keyed by content alone, both occurrences were
    called, both outputs written under one key, and a replay gave both the
    last one's output, so a stochastic system's replayed scores differed
    from the run they replayed."""
    keys = []
    seen: dict[str, int] = {}
    for i, inp in enumerate(inputs):
        try:
            key = _key(inp)
        except TypeError as err:
            raise TypeError(
                f"`cache=` cannot key input {i}, a {type(inp).__qualname__}: "
                f"{err}. The cache keys an input by its content: JSON data, "
                "numpy arrays, torch tensors, and objects that can be pickled. "
                "Pass inputs of those kinds, or call without `cache=`."
            ) from err
        occurrence = seen.get(key, 0)
        seen[key] = occurrence + 1
        keys.append(key if occurrence == 0 else _sha256(f"{key}#{occurrence}".encode()))
    return keys


#: What `_key` gives: a SHA-256 digest in lowercase hex.
_KEY = re.compile(r"[0-9a-f]{64}")


def _is_record(rec: Any) -> bool:
    """Whether a parsed cache line is a record `put_many` could have written:
    an object with an ``output`` and a ``key`` in `_key`'s form.

    The key is checked, not only present: an edited line whose key is a list
    or an object made ``out[key]`` raise TypeError for the whole (system,
    seed) file, and one whose key is any other value (a number, other text)
    can never equal an input's digest, so its output could never be replayed
    though no notice counted it."""
    return (
        isinstance(rec, dict)
        and "output" in rec
        and isinstance(rec.get("key"), str)
        and _KEY.fullmatch(rec["key"]) is not None
    )


#: The file in a system's directory that names the system, the text its
#: directory's hash is computed from. Written with the directory, before any
#: output (`_claim`).
_IDENTITY = "system.json"

#: How many hex digits of the name's SHA-256 a system's directory carries:
#: 8 first, as every directory an older mushin wrote does, then all 64 for a
#: system whose 8-digit directory is another's. Names that slug alike share
#: their directory's name when 8 digits match, about one pair in 4e9, and a
#: search of 141,018 such names found one ("gpt %..4o" and "gpt+ =]4o").
_DIR_DIGITS = (8, 64)

#: What `_owner` reports for a directory that is not there, for one with no
#: identity file (an older mushin's, or an empty one), and for an identity
#: file that names no system (an edit), which is no system's.
_ABSENT = object()
_UNCLAIMED = object()
_UNREADABLE = object()


def _dir_hash(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _safe_dir(name: str, digits: int = 8) -> str:
    """A filesystem-safe directory name for a system, so an odd name (with `/`,
    `..`, etc.) can't escape the cache root: a slug of the name and ``digits``
    hex digits of its hash. The hash tells apart names that slug alike, though
    at 8 digits not always: the directory's identity file settles it
    (`OutputCache._dir`)."""
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", name) or "_"
    return f"{slug}-{_dir_hash(name)[:digits]}"


def _owner(path: Path) -> Any:
    """The system the directory ``path`` holds outputs for, as its identity
    file names it; `_ABSENT` or `_UNCLAIMED` when there is no directory or no
    file, and `_UNREADABLE` when the file names none (an edit), so that no
    system reads that directory's outputs."""
    try:
        text = (path / _IDENTITY).read_text(encoding="utf-8")
    except FileNotFoundError:
        return _UNCLAIMED if path.is_dir() else _ABSENT
    try:
        owner = json.loads(text)["system"]
    except (ValueError, TypeError, KeyError):  # not JSON, or no "system" in it
        return _UNREADABLE
    return owner if isinstance(owner, str) else _UNREADABLE


def _claim(path: Path, name: str) -> Any:
    """Make the directory ``path`` for the system ``name``, holding its
    identity file, and return the owner the directory then has.

    The directory is filled under a temporary name and renamed into place,
    so it never exists without the file naming its system, and the first
    of two processes to rename wins (two systems whose names share it, or
    one system run twice): the rename onto a directory holding a file fails,
    and the loser reads the winner's file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    stage.mkdir()
    try:
        (stage / _IDENTITY).write_text(
            json.dumps({"system": name}) + "\n", encoding="utf-8"
        )
        try:
            os.rename(stage, path)
        except OSError:
            # Made first by another process; anything else (no permission, a
            # file in its place) is this call's own error.
            if not path.is_dir():
                raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return _owner(path)


class OutputCache:
    """JSONL-per-(system, seed) cache of system outputs."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root)

    def _dir(self, system: Any, *, claim: bool = False) -> Path:
        """The directory of ``system``'s outputs, made with its identity file
        if ``claim`` and it has none yet.

        Its 8-digit directory unless another system's identity file is there,
        else its 64-digit one: two systems whose names share 8 digits once
        shared one directory, and each replayed the other's outputs. A
        directory with no identity file, which an older mushin wrote, is read
        and written as before. Named by ``str()``, as the comparison names
        systems (`check_method_names` refuses two that read alike)."""
        name = str(system)
        for digits in _DIR_DIGITS:
            path = self.root / _safe_dir(name, digits)
            owner = _owner(path)
            if owner is _ABSENT and claim:
                owner = _claim(path, name)
            if owner is _ABSENT or owner is _UNCLAIMED or owner == name:
                return path
        raise RuntimeError(
            f"LLM output cache: the directories of system {name!r} under "
            f"{self.root} hold another system's outputs ({_IDENTITY} names it). "
            "Use a fresh cache directory, or remove those directories."
        )

    def _path(self, system: Any, seed: int, *, claim: bool = False) -> Path:
        return self._dir(system, claim=claim) / f"seed{seed}.jsonl"

    def _load(self, system: str, seed: int) -> dict[str, Any]:
        path = self._path(system, seed)
        if not path.exists():
            return {}
        out: dict[str, Any] = {}
        damaged = 0  # lines that are not a whole record
        # errors="replace": a stray byte (a torn write) must spoil only its own
        # line, not raise UnicodeDecodeError here and block the whole (system,
        # seed) file.
        text = path.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            if not line.strip():
                continue
            # put_many writes ASCII (json.dumps escapes everything else), so a
            # line holding any other character, the U+FFFD of a stray byte
            # included, is damage, like a line that is not a whole record.
            # Each spoils only itself: rather than replay an output with a
            # replacement character in it, or let one line make the whole
            # (system, seed) file unreadable on every load, its input is
            # called for again.
            try:
                rec = json.loads(line) if line.isascii() else None
            except json.JSONDecodeError:  # a crash, OOM or full disk mid-append
                rec = None
            if not _is_record(rec):
                damaged += 1
                continue
            out[rec["key"]] = rec["output"]
        if damaged:
            # Said, not skipped in silence: the system is called again for an
            # input whose output only such a line held, and a stochastic system
            # then answers differently from the run that cached it. One notice
            # per file read, however many lines are damaged.
            warn_best_effort(
                f"LLM output cache: skipped {damaged} unreadable line(s) of "
                f"{path}: a write cut off by a crash, or an edit. An input whose "
                "output was only on such a line is sent to the system again. "
                "Remove the lines that are not whole JSON records to stop this "
                "warning.",
                stacklevel=5,  # _load, partition, _run, compare_llms: its caller
            )
        return out

    def partition(
        self,
        system: str,
        seed: int,
        inputs: list[Any],
        keys: Sequence[str] | None = None,
    ):
        """Return (cached: dict[index -> output], missing: list[(index, input)]).

        ``keys`` are the inputs' keys when the caller has them (`input_keys`),
        so a sweep over many systems and seeds hashes each input once."""
        keys = input_keys(inputs) if keys is None else keys
        store = self._load(system, seed)
        cached, missing = {}, []
        for i, (inp, k) in enumerate(zip(inputs, keys, strict=True)):
            if k in store:
                cached[i] = store[k]
            else:
                missing.append((i, inp))
        return cached, missing

    def put_many(
        self,
        system: str,
        seed: int,
        pairs: list[tuple[Any, Any]],
        keys: Sequence[str] | None = None,
    ):
        """Append (input, output) pairs to the cache; ``keys``, when given,
        are the inputs' keys, as for `partition`."""
        # Keyed before the file is opened: an input that has no key raises
        # here, naming the input, and leaves the file as it was.
        keys = input_keys([inp for inp, _ in pairs]) if keys is None else keys
        # Made, if new, with the file naming its system before any output.
        path = self._path(system, seed, claim=True)
        # A crash mid-append leaves a last line with no newline. Appending after
        # it would join this call's first record to it, losing that record
        # too, so end that line first.
        cut_off = False
        if path.exists() and path.stat().st_size:
            with path.open("rb") as f:
                f.seek(-1, os.SEEK_END)
                cut_off = f.read(1) != b"\n"
        with path.open("a", encoding="utf-8") as f:
            if cut_off:
                f.write("\n")
            for (_, output), key in zip(pairs, keys, strict=True):
                try:
                    record = json.dumps({"key": key, "output": output})
                except TypeError as e:
                    raise TypeError(
                        f"system {system!r} produced an output that is not "
                        f"JSON-serializable and cannot be cached: {output!r}. "
                        "Return JSON-serializable outputs (e.g. strings) when "
                        "using `cache=`, or call without a cache."
                    ) from e
                f.write(record + "\n")

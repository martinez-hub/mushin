"""On-disk output cache keyed by (system, seed, input)."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from .._console import warn_best_effort


def _canonical(value: Any) -> Any:
    """A type-preserving, order-stable structure for hashing inputs.

    `json.dumps` is **not** injective for Python inputs: it coerces non-string
    dict keys to strings (`{1: ...}` and `{"1": ...}` serialize identically) and
    renders tuples and lists the same way. Two distinct inputs hashing alike would
    make the cache replay the wrong output. Tagging every node with its type, and
    sorting dict items by a stable key, keeps distinct inputs distinct while
    staying independent of dict insertion order."""
    if isinstance(value, dict):
        items = ((_canonical(k), _canonical(v)) for k, v in value.items())
        return ("dict", sorted(items, key=repr))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, [_canonical(v) for v in value])
    return (type(value).__name__, value)


def _key(value: Any) -> str:
    blob = repr(_canonical(value)).encode()
    return hashlib.sha256(blob).hexdigest()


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


def _safe_dir(name: str) -> str:
    """A filesystem-safe directory name for a system, so an odd name (with `/`,
    `..`, etc.) can't escape the cache root. A short hash keeps it unambiguous."""
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", name) or "_"
    return f"{slug}-{hashlib.sha256(name.encode()).hexdigest()[:8]}"


class OutputCache:
    """JSONL-per-(system, seed) cache of system outputs."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root)

    def _path(self, system: str, seed: int) -> Path:
        return self.root / _safe_dir(system) / f"seed{seed}.jsonl"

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

    def partition(self, system: str, seed: int, inputs: list[Any]):
        """Return (cached: dict[index -> output], missing: list[(index, input)])."""
        store = self._load(system, seed)
        cached, missing = {}, []
        for i, inp in enumerate(inputs):
            k = _key(inp)
            if k in store:
                cached[i] = store[k]
            else:
                missing.append((i, inp))
        return cached, missing

    def put_many(self, system: str, seed: int, pairs: list[tuple[Any, Any]]):
        """Append (input, output) pairs to the cache."""
        path = self._path(system, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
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
            for inp, output in pairs:
                try:
                    record = json.dumps({"key": _key(inp), "output": output})
                except TypeError as e:
                    raise TypeError(
                        f"system {system!r} produced an output that is not "
                        f"JSON-serializable and cannot be cached: {output!r}. "
                        "Return JSON-serializable outputs (e.g. strings) when "
                        "using `cache=`, or call without a cache."
                    ) from e
                f.write(record + "\n")

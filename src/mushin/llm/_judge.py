"""llm_judge: turn a user judge-call into a pointwise metric."""

from __future__ import annotations

import re
from collections.abc import Callable
from fractions import Fraction
from typing import Any

# An unsigned number: digits with an optional point and more digits (`1.`,
# `0.25`), or a point and digits (`.5`), then an optional exponent (`1e-3`).
_UNSIGNED = r"(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:e[+-]?[0-9]+)?"
# A score as a judge writes it: a number, signed or not, then optionally an
# N-point scale (`8/10`, `8 / 10`) or a percent sign (`80%`). Atomic, so a
# token that may not stop where it does (below) is refused rather than read
# as a shorter one: "1e-3" is not 1, nor "0,8" 0.
_TOKEN = (
    rf"(?>(?P<num>[+-]?{_UNSIGNED})"
    rf"(?:\s*/\s*(?P<den>{_UNSIGNED})|\s*(?P<pct>%))?)"
)
# What a number may not run into, since the reply then holds a longer run
# whose value is not that number: a digit, a `.`, `,`, `/` or `_` and a
# number (`0.5.3`, `0,8`, `8/10/2`, `1_000`, and `.5..5`, whose second number
# starts with its point), an `e` and a sign or a number (`1e-`, `0e.5`), or a
# range: a dash (an en or em dash, a minus sign or a hyphen) and a number,
# spaces or tabs allowed around the dash (`0.8-0.9`, `0.8 – 0.9`), but not a
# line break, which a list item may follow ("score: 0.9\n- 2 small issues").
_DASHES = r"\-\u2010\u2011\u2012\u2013\u2014\u2212"  # for re, which reads \u escapes
_STOPS = (
    rf"(?![0-9]|[.,/_]\.?[0-9]|e(?:[+-]|\.?[0-9])|[ \t]*[{_DASHES}][ \t]*[+-]?\.?[0-9])"
)
_SCORE = re.compile(_TOKEN + _STOPS)
# Markdown emphasis a judge may put around a label or a number ("**score:**
# 0.8", "score: `0.8`"): none of `*`, `_` or a backtick can be part of a
# number, so skipping them changes no reply that parses without them.
_MARKS = "[*_`]*"
# A `score:` (or `score =`) label, its `score` not after a letter or digit:
# "final_score:" is one (`_` joins words as a space does), "underscore:" and
# "subscore:" are not.
_LABEL = re.compile(r"(?<![^\W_])score[\s*_`]*[:=][\s*_`]*")
# What follows a label that is meant as a number, which must then read as
# one; a label followed by a word ("the score: high") states no number.
_NUMERIC = re.compile(r"[+-]?\.?[0-9]")


def _log2_pow10(e: int) -> tuple[int, int]:
    """Integer bounds ``(lo, hi)`` on ``log2(10**e)``, from 3.3219 < log2(10)
    < 3.322: a value's magnitude is judged by them, without computing
    ``10**e``, which an exponent such as ``1e-999999999`` makes too large."""
    if e >= 0:
        return e * 33219 // 10000, -(-e * 3322 // 1000)
    return e * 3322 // 1000, -(-e * 33219 // 10000)


def _bits(q: Fraction) -> int:
    """Bounds ``|log2(q)|`` for a nonzero ``q``."""
    return q.numerator.bit_length() + q.denominator.bit_length()


class _Number:
    """A score as written in a reply: its text, and its exact value
    ``q * 10**e`` (``q`` a Fraction of the digits as written)."""

    __slots__ = ("e", "q", "text")

    def __init__(self, text: str, q: Fraction, e: int) -> None:
        self.text, self.q, self.e = text, q, e

    def same(self, other: _Number) -> bool:
        """Whether the two values are equal, exactly."""
        if self.q == 0 or other.q == 0 or (self.q > 0) != (other.q > 0):
            return self.q == other.q
        k = other.e - self.e  # equal iff self.q == other.q * 10**k
        # Equal values differ in log2(q) by |k| * log2(10), and each |log2(q)|
        # is below its _bits: past that, 10**k is not computed.
        if _log2_pow10(abs(k))[0] >= _bits(self.q) + _bits(other.q):
            return False
        return self.q == other.q * Fraction(10) ** k

    def score(self) -> float | None:
        """The value as a float, or None when it is outside [0, 1]."""
        q, e = self.q, self.e
        if q <= 0:
            return 0.0 if q == 0 else None
        # log2(q) lies within (b - 1, b + 1).
        b = q.numerator.bit_length() - q.denominator.bit_length()
        lo, hi = _log2_pow10(e)
        if b - 1 + lo >= 1:  # above 2
            return None
        if b + 1 + hi <= -1100:  # below 2**-1100, whose float is 0.0
            return 0.0
        value = q * Fraction(10) ** e
        return float(value) if value <= 1 else None


def _decimal(text: str) -> tuple[Fraction, int]:
    """``text``, an `_UNSIGNED` number with an optional sign, as ``(q, e)``,
    its value ``q * 10**e``, without computing ``10**e``."""
    mantissa, _, exp = text.partition("e")
    whole, _, part = mantissa.partition(".")
    # An exponent of more than 20 digits is read as 10**20: either is far
    # past what a reply's digits could offset, and int() refuses a string of
    # more than 4300 digits.
    digits = exp.lstrip("+-").lstrip("0") or "0"
    e = int(digits) if len(digits) <= 20 else 10**20
    e = (-e if exp.startswith("-") else e) - len(part)
    sign = -1 if whole.startswith("-") else 1
    return Fraction(sign * int((whole.lstrip("+-") + part) or "0")), e


def _read(m: re.Match, reply: str) -> _Number:
    try:
        q, e = _decimal(m["num"])
        if m["den"] is not None:
            dq, de = _decimal(m["den"])
            if dq == 0:
                raise ZeroDivisionError
            q, e = q / dq, e - de
        elif m["pct"]:
            e -= 2  # X% is X/100
    except ZeroDivisionError:
        raise ValueError(
            f"judge returned a zero denominator: {m.group(0)} (reply: {reply!r})"
        ) from None
    except ValueError as err:  # more digits than int() reads
        raise ValueError(
            f"could not read {m.group(0)[:40]!r} as a number in judge reply "
            f"{reply[:200]!r}"
        ) from err
    return _Number(m.group(0), q, e)


def _in_range(n: _Number, reply: str) -> float:
    score = n.score()
    if score is None:
        raise ValueError(
            f"judge returned a score of {n.text}, outside [0, 1] "
            f"(reply: {reply!r}). Use a 0-1 rubric, or pass a custom `parse` "
            "that rescales (e.g. a 1-10 scale)."
        )
    return score


def _unparsed(reply: str, why: str = "") -> ValueError:
    return ValueError(
        f"could not parse a score from judge reply: {reply!r}{why}. Have the "
        "judge reply `score: <0-1>`, or pass llm_judge a `parse=` that reads "
        "its replies."
    )


def parse_score(reply: str) -> float:
    """Extract a [0, 1] score from a judge reply: a ``score: X`` (or
    ``score = X``), a yes/no verdict, or a leading number.

    A number is digits with an optional point (``0.8``, ``.5``, ``1.``), an
    optional sign and an optional exponent (``1e-3``), then optionally an
    N-point scale (``8/10``) or a percent sign (``80%``), each divided out.
    It is read exactly, then must lie in [0, 1], or this raises ValueError;
    ``-0`` reads as 0. A number that runs on into more of one is refused
    rather than read in part: one followed by a digit, by a ``.``, ``,``,
    ``/`` or ``_`` and a number (``0.5.3``, ``0,8``, ``8/10/2``, ``1_000``),
    by an ``e`` and a sign or a number, or by a range (``0.8-0.9``).

    Every ``score:`` (or ``score =``) whose ``score`` follows no letter or
    digit (``final_score:``, not ``underscore:``) and that states a number is
    read, Markdown emphasis around the label or the number aside
    (``**score:** 0.8``, ``score: *0.8*``): the reply's score is theirs when
    they agree, and a reply whose stated scores differ, or with a
    ``score:`` whose number is refused, raises ValueError. An explicit
    ``score:`` wins over a leading yes/no, so a hedged reply such as ``"no,
    but score: 0.9"`` uses the stated number rather than the verdict.
    Without one, a leading ``yes``/``no`` is 1 or 0, then a leading number
    is the score; a leading bare integer followed by text (``"0 issues
    found"``) is refused as more likely a count than a score. Anything else
    raises ValueError.
    """
    text = reply.strip().lower()
    stated: list[_Number] = []
    for label in _LABEL.finditer(text):
        at = label.end()
        if not _NUMERIC.match(text, at):
            continue
        m = _SCORE.match(text, at)
        if m is None:
            raise _unparsed(
                reply,
                f" (its `{label.group(0).strip()}` is followed by "
                f"{text[at : at + 20]!r}, not one number)",
            )
        stated.append(_read(m, reply))
    if stated:
        first = stated[0]
        if not all(first.same(n) for n in stated[1:]):
            raise ValueError(
                f"judge reply states different scores "
                f"({', '.join(n.text for n in stated)}): {reply!r}"
            )
        return _in_range(first, reply)
    yn = re.match(r"(yes|no)\b", text)  # whole word: "nope"/"yesterday" don't match
    if yn:
        return 1.0 if yn.group(1) == "yes" else 0.0
    m = _SCORE.match(text, re.match(_MARKS, text).end())  # "**0.8**" too
    if not m:
        raise _unparsed(reply)
    # A leading bare integer followed by prose is far more likely a count
    # ("0 issues found...", "3 reasons...", "1. The answer...") than a score;
    # scoring it would be silently, maximally wrong. Only a decimal, an
    # exponent, a fraction, a percent, or a reply that IS the number is
    # unambiguous.
    is_bare_int = (
        m["den"] is None
        and m["pct"] is None
        and re.fullmatch(r"[+-]?[0-9]+\.?", m["num"]) is not None
    )
    if is_bare_int and text[m.end() :].strip(" .!*_`"):
        raise _unparsed(
            reply, " (a leading bare integer with trailing text is ambiguous)"
        )
    return _in_range(_read(m, reply), reply)


def default_template(rubric: str, output: Any, reference: Any) -> str:
    ref = "" if reference is None else f"\nReference answer:\n{reference}\n"
    return (
        f"{rubric}\n\nCandidate answer:\n{output}\n{ref}\n"
        "Reply with `yes`/`no` or `score: <0-1>`."
    )


def llm_judge(
    judge: Callable[[str, int], str],
    rubric: str,
    *,
    parse: Callable[[str], float] = parse_score,
    template: Callable[[str, Any, Any], str] = default_template,
    seed: int = 0,
) -> Callable[[Any, Any], float]:
    """Return a pointwise metric `(output, reference) -> float` that asks `judge`
    (a user-supplied, provider-agnostic `judge(prompt, seed) -> reply`) to score
    each output against `rubric`, parsing the reply to a float.

    The default `parse` reads a `score: X` the reply states (every one, which
    must agree; `final_score:` and Markdown emphasis such as `**score:** X`
    count), else a leading `yes`/`no` (1 or 0), else a leading number.
    `X` may be a decimal (`0.8`, `.5`), an exponent (`1e-3`), an N-point
    scale (`8/10`) or a percent (`80%`), and must lie in [0, 1]. A reply it
    cannot read as one score raises ValueError, such as a number that runs
    on into more of one (`0,8`, `0.5.3`, `0.8-0.9`) or a leading bare
    integer followed by text (`"0 issues found"`)."""

    def metric(output: Any, reference: Any, seed: int = seed) -> float:
        # `seed` defaults to the llm_judge seed; compare_llms overrides it with the
        # per-trial seed so a stochastic judge is tied to (and reproducible per) run.
        prompt = template(rubric, output, reference)
        return parse(judge(prompt, seed))

    return metric

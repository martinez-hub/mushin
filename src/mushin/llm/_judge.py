"""llm_judge: turn a user judge-call into a pointwise metric."""

from __future__ import annotations

import bisect
import re
import unicodedata
from collections.abc import Callable
from fractions import Fraction
from typing import Any

# A blank: Unicode horizontal whitespace, the space separators (category Zs:
# a space, a no-break or narrow no-break space, an ideographic space, ...)
# and a tab, but never a line break, which a list item may follow ("score:
# 0.9\n- 2 small issues"). One class wherever a number may hold or be
# followed by blanks: ASCII spaces alone let "0.8\u00a0-\u00a00.9" read as 0.8.
# (tests/test_regressions_stats_llm.py checks it against unicodedata.)
_BLANK = "[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
# A sign: `+` or `-`, or a minus sign (U+2212) or a fullwidth hyphen-minus
# (U+FF0D) directly before a digit, which a judge writing typeset or
# fullwidth text uses for `-`.
_MINUS = "\u2212\uff0d"
_SIGN = rf"(?:[+-]|[{_MINUS}](?=\d))"
# An unsigned number: digits with an optional point and more digits (`1.`,
# `0.25`), or a point and digits (`.5`), then an optional exponent (`1e-3`).
# A digit is any Unicode decimal digit (`\d` in a str pattern, as
# str.isdecimal: `０.８`, `٠.٨`), read by its value; a fullwidth full stop
# (U+FF0E) is a point between two of them (`０．８`), as `.` is.
_UNSIGNED = rf"(?:\d+(?:\.\d*|\uff0e\d+)?|\.\d+)(?:e{_SIGN}?\d+)?"
# A score as a judge writes it: a number, signed or not, then optionally an
# N-point scale (`8/10`, `8 / 10`, `8 out of 10`, `8 (out of 10)`) or a
# percent (`80%`, `80 percent`), the slash and the percent sign in their
# fullwidth forms too. The match is the longest, so a token that may not
# stop where it does (below) is refused rather than read as a shorter one:
# "1e-3" is not 1, nor "0,8" 0.
_TOKEN = re.compile(
    rf"(?P<num>{_SIGN}?{_UNSIGNED})"
    rf"(?:{_BLANK}*[/\uff0f]{_BLANK}*(?P<den>{_UNSIGNED})"
    rf"|{_BLANK}+out{_BLANK}+of{_BLANK}*(?P<out>{_UNSIGNED})"
    rf"|{_BLANK}*\({_BLANK}*out{_BLANK}+of{_BLANK}*(?P<paren>{_UNSIGNED}){_BLANK}*\)"
    rf"|{_BLANK}*(?P<pct>[%\uff05]|percent\b|per{_BLANK}+cent\b))?"
)
# Markdown emphasis or code marks a judge may put around a label or a
# number ("**score:** 0.8", "score: `0.8`"): none of `*`, `_` or a backtick
# can be part of a number, so skipping them changes no reply that parses
# without them.
_MARKS = re.compile("[*_`]*")
_PAD = re.compile(rf"(?:[*_`]|{_BLANK})*")  # marks and blanks
# A number may be wrapped once in one of these pairs ("0.9", (0.2), [0.3],
# <0.9>), which must then close after it: **(0.2)** reads 0.2.
_WRAPS = {'"': '"', "'": "'", "(": ")", "[": "]", "<": ">"}
# A `score:` (or `score =`, a fullwidth colon or equals sign too) label, its
# `score` not after a letter or digit: "final_score:" is one (`_` joins
# words as a space does), "underscore:" and "subscore:" are not.
_LABEL = re.compile(r"(?<![^\W_])score[\s*_`]*[:=\uff1a\uff1d][\s*_`]*")

# What a number may not run into, since the reply then holds a longer run
# whose value is not that number, or a second number beside it, and
# reading the first would be a guess. A digit here is any character
# str.isdigit() calls one, so a superscript continues a number ("0.9²" is
# neither 0.9 nor 0.92). A number is refused when it is followed
#
# - by characters other than whitespace and then a digit, which join it to
#   more of one: `0.5.3`, `0,8`, `8/10/2`, `1_000`, `1:2`, `0·8`, `٠٫٨`,
#   `0x1`, `0.8-0.9`, and `.5..5`, whose second number starts with its point;
# - by an `e` and a sign (`1e-`), an exponent it does not read;
# - by blanks and a number: two numbers (`0.5 0.9`), or digits grouped by
#   blanks (`1 000`);
# - by a slash, a range mark (a dash or a tilde), the word `to` or `or`, or
#   `out of` (after a fraction or a percent, which the token did not read
#   it with), and a number, blanks around it or not: `8 / 10 / 2`,
#   `0.8 – 0.9`, `0.8 ~ 0.9`, `0.7 to 0.8`, `4/5 out of 10`, but not across
#   a line break.
_DASHES = "\\-\u2010\u2011\u2012\u2013\u2014\u2212\uff0d~\u301c\uff5e"
# Any sign a number may start with, a fullwidth plus sign too, and as a
# character class (escaped: "+-\u2212" in one would be a range of characters).
_SIGNS = f"+-{_MINUS}\uff0b"
_ANY_SIGN = f"[{re.escape(_SIGNS)}]"
_THEN_NUMBER = rf"{_BLANK}*{_ANY_SIGN}?[.\uff0e]?"  # then a digit, checked apart
_BLANKS_ON = re.compile(rf"{_BLANK}+{_ANY_SIGN}?[.\uff0e]?")
_JOINED_ON = re.compile(
    rf"(?:[*_`]|{_BLANK})*(?:[/\uff0f{_DASHES}]|(?<={_BLANK})(?:to|or)(?={_BLANK})"
    rf"|\(?{_BLANK}*out{_BLANK}+of){_THEN_NUMBER}"
)
# A number that is neither a fraction nor a percent, followed by `of` and a
# number ("1 of 5" may be a rank: of what?), or on its line by the word
# `scale` ("1 on a 1-10 scale", "7 on a scale of 10"), is on a scale this
# cannot know: refused, rather than read as the top of a 0-1 one.
_OF_ON = re.compile(
    rf"(?:[*_`]|{_BLANK})*[(,]?{_BLANK}*(?:out{_BLANK}+)?of{_THEN_NUMBER}"
)
_SCALE = re.compile(r"\bscale\b")
# What may follow a leading number that is the whole reply: blanks, Markdown
# marks, a closing wrapper and a full stop or exclamation mark ("1.", "(1)").
_TRAILER = re.compile(rf"(?:[.!*_`)\]>\"']|{_BLANK})*")


def _digit_at(text: str, i: int) -> bool:
    return i < len(text) and text[i].isdigit()


def _starts_number(text: str, i: int) -> bool:
    """Whether ``text`` at ``i`` is meant as a number: a digit, or a sign or
    a point and a digit, or both (`-.5`). A label followed by one states a
    number, which must then read as one; a label followed by anything else
    ("score: high") states none."""
    i += text[i : i + 1] in tuple(_SIGNS)
    i += text[i : i + 1] in (".", "\uff0e")
    return _digit_at(text, i)


def _runs_on(text: str, j: int) -> bool:
    """Whether the number that ends at ``j`` runs on into more of one."""
    k = j  # characters other than whitespace, one of them a digit
    while k < len(text) and not text[k].isspace():
        if text[k].isdigit():
            return True
        k += 1
    if text[j : j + 1] in ("e", "\uff45") and text[j + 1 : j + 2] in tuple(_SIGNS):
        return True
    return any(
        (m := on.match(text, j)) is not None and _digit_at(text, m.end())
        for on in (_BLANKS_ON, _JOINED_ON)
    )


class _Scales:
    """Where `scale` (`_SCALE`) and the line breaks are in a reply, found
    once: whether the word follows a number on its line is then a lookup,
    where searching the rest of the line from each number made a reply
    with many on one line take time quadratic in its length."""

    __slots__ = ("breaks", "words")

    def __init__(self, text: str) -> None:
        self.words = [m.start() for m in _SCALE.finditer(text)]
        self.breaks = [m.start() for m in re.finditer("\n", text)]

    def follows(self, j: int) -> bool:
        """Whether `scale` is on the line after ``j``."""
        k = bisect.bisect_left(self.words, j)
        if k == len(self.words):
            return False
        b = bisect.bisect_left(self.breaks, j)
        return b == len(self.breaks) or self.words[k] < self.breaks[b]


def _on_a_scale(text: str, j: int, scales: _Scales) -> bool:
    """Whether the number that ends at ``j`` is followed by `of` and a
    number (`_OF_ON`), or on its line by `scale`."""
    m = _OF_ON.match(text, j)
    return (m is not None and _digit_at(text, m.end())) or scales.follows(j)


def _scan(text: str, at: int, scales: _Scales) -> tuple[re.Match | None, int, str]:
    """Read the number at ``at``: Markdown marks, an opening wrapper, the
    number, its closing wrapper. Returns ``(token, end, why)``: the token,
    where the number and its wrapper end, and, when it is not one number
    this reads, ``why`` (else ``""``)."""
    i = _MARKS.match(text, at).end()
    close = _WRAPS.get(text[i : i + 1])
    if close is not None:
        i = _PAD.match(text, i + 1).end()
    m = _TOKEN.match(text, i)
    if m is None or _runs_on(text, m.end()):
        return m, i, "not one number"
    end = m.end()
    if close is not None:
        end = _PAD.match(text, end).end()
        if not text.startswith(close, end):
            return m, end, f"not one number closed by {close!r}"
        end += 1
    plain = m["den"] is None and m["out"] is None and m["paren"] is None
    if (
        plain
        and m["pct"] is None
        and (_on_a_scale(text, m.end(), scales) or _on_a_scale(text, end, scales))
    ):
        return m, end, "a number on a scale it does not give as a fraction"
    return m, end, ""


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


# How a number's characters other than ASCII ones read: a Unicode decimal
# digit as its value (below), a fullwidth full stop as a point, a minus sign
# or a fullwidth hyphen-minus as `-`.
_ASCII = {"\uff0e": ".", "\u2212": "-", "\uff0d": "-"}


def _decimal(text: str) -> tuple[Fraction, int]:
    """``text``, an `_UNSIGNED` number with an optional sign, as ``(q, e)``,
    its value ``q * 10**e``, without computing ``10**e``."""
    text = "".join(
        str(unicodedata.decimal(c)) if c.isdecimal() else _ASCII.get(c, c) for c in text
    )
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
    den = m["den"] or m["out"] or m["paren"]  # N/M, N out of M, N (out of M)
    try:
        q, e = _decimal(m["num"])
        if den is not None:
            dq, de = _decimal(den)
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
    N-point scale (``8/10``, ``8 out of 10``, ``8 (out of 10)``) or a
    percent (``80%``, ``80 percent``), each divided out. A digit is any
    Unicode decimal digit (``０.８``, ``٠.٨``), a fullwidth full stop
    between two is a point, and a minus sign (U+2212) or a fullwidth
    hyphen-minus directly before a digit is ``-``; the slash and the
    percent sign may be fullwidth too.
    The number may be wrapped once in quotes, parentheses, brackets or
    angle brackets (``"0.8"``, ``(0.8)``, ``<0.8>``), and in Markdown
    emphasis or code marks (``**(0.8)**``, ```0.8```). It is read exactly,
    then must lie in [0, 1], or this raises ValueError; ``-0`` reads as 0.

    A number that runs on into more of one, or that a second number
    follows, is refused rather than read in part: one followed by a digit
    (any character ``str.isdigit()`` calls one, so ``0.9²`` is refused), by
    other characters than whitespace and a digit (``0.5.3``, ``0,8``,
    ``8/10/2``, ``1_000``, ``1:2``, ``0x1``), by an ``e`` and a sign, by
    blanks and a number (``0.5 0.9``, ``1 000``), or by a slash, a range
    mark (a dash or a tilde), ``to``, ``or`` or ``out of`` and a number,
    blanks around it or not (``8 / 10 / 2``, ``0.8 – 0.9``, ``0.7 to
    0.8``). A blank is Unicode horizontal whitespace (a space, a tab, a
    no-break space, ...), never a line break, which a list item may follow.
    A number that is neither a fraction nor a percent is refused when
    ``of`` and a number follow it (``1 of 5`` may be a rank) or when its
    line goes on to say ``scale`` (``1 on a 1-10 scale``): its scale is not
    one this can read.

    Every ``score:`` (or ``score =``, ``score：``) whose ``score`` follows
    no letter or digit (``final_score:``, not ``underscore:``) is read,
    Markdown emphasis around the label aside (``**score:** 0.8``): the
    reply's score is theirs when they agree, and a reply whose stated
    scores differ, or with a ``score:`` whose number is refused, raises
    ValueError. A ``score:`` followed by no number (``score: high``) is
    skipped when another states one, and otherwise the reply raises
    ValueError: it used the label and gave no score this can read. An
    explicit ``score:`` wins over a leading yes/no, so a hedged reply such
    as ``"no, but score: 0.9"`` uses the stated number rather than the
    verdict. Without one, a leading ``yes``/``no`` is 1 or 0, then a
    leading number is the score; a leading bare integer followed by text
    (``"0 issues found"``) is refused as more likely a count than a score.
    Anything else raises ValueError.
    """
    text = reply.strip().lower()
    scales = _Scales(text)
    stated: list[_Number] = []
    unstated: list[re.Match] = []  # labels followed by no number
    for label in _LABEL.finditer(text):
        at = label.end()
        i = _MARKS.match(text, at).end()
        if text[i : i + 1] in _WRAPS:
            i = _PAD.match(text, i + 1).end()
        if not _starts_number(text, i):
            unstated.append(label)
            continue
        m, _, why = _scan(text, at, scales)
        if why:
            raise _unparsed(
                reply,
                f" (its `{label.group(0).strip()}` is followed by "
                f"{text[at : at + 20]!r}, {why})",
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
    if unstated:
        # The reply used the label and gave no score this reads: a leading
        # yes/no or number would be a guess at what it meant.
        at = unstated[0].end()
        raise _unparsed(
            reply,
            f" (its `{unstated[0].group(0).strip()}` is followed by "
            f"{text[at : at + 20]!r}, not a number)",
        )
    yn = re.match(r"(yes|no)\b", text)  # whole word: "nope"/"yesterday" don't match
    if yn:
        return 1.0 if yn.group(1) == "yes" else 0.0
    m, end, why = _scan(text, 0, scales)  # "**0.8**" and "(0.8)" too
    if m is None:
        raise _unparsed(reply)
    # A leading bare integer followed by prose is far more likely a count
    # ("0 issues found...", "3 reasons...", "1. The answer...") than a score;
    # scoring it would be silently, maximally wrong. Only a decimal, an
    # exponent, a fraction, a percent, or a reply that IS the number is
    # unambiguous. Checked first: "1 of 5" is a count before it is a rank.
    is_bare_int = (
        m.group(0) == m["num"]
        and re.fullmatch(rf"{_SIGN}?\d+\.?", m["num"]) is not None
    )
    if is_bare_int and not _TRAILER.fullmatch(text, m.end()):
        raise _unparsed(
            reply, " (a leading bare integer with trailing text is ambiguous)"
        )
    if why:
        raise _unparsed(reply, f" (it opens with {text[:20]!r}, {why})")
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
    must agree; `final_score:`, a fullwidth `score：` and Markdown emphasis
    such as `**score:** X` count), else a leading `yes`/`no` (1 or 0), else
    a leading number. `X` may be a decimal (`0.8`, `.5`), an exponent
    (`1e-3`), an N-point scale (`8/10`, `8 out of 10`) or a percent (`80%`),
    in any script's decimal digits, wrapped once in quotes or brackets
    (`"0.8"`, `(0.8)`, `**(0.8)**`), and must lie in [0, 1]. A reply it
    cannot read as one score raises ValueError rather than guessing: a
    number that runs on into more of one (`0,8`, `0.5.3`, `0.8 - 0.9`,
    `1 000`), one on a scale it cannot read (`1 of 5`, `1 on a 1-10
    scale`), a `score:` followed by no number and no other `score:` that
    states one (`score: high`), or a leading bare integer followed by text
    (`"0 issues found"`)."""

    def metric(output: Any, reference: Any, seed: int = seed) -> float:
        # `seed` defaults to the llm_judge seed; compare_llms overrides it with the
        # per-trial seed so a stochastic judge is tied to (and reproducible per) run.
        prompt = template(rubric, output, reference)
        return parse(judge(prompt, seed))

    return metric

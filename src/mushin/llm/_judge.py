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
# A raw string: the pattern names each character by its escape, so the
# literal stays ASCII as mushin's runtime strings must
# (tests/test_console_encoding.py), and `re` reads the escapes.
_BLANK = r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
# A sign: `+` or `-`, or a minus sign (U+2212), a fullwidth hyphen-minus
# (U+FF0D) or a fullwidth plus sign (U+FF0B) directly before a digit, which
# a judge writing typeset or fullwidth text uses for `-` and `+`.
# Spelled by code point, since they are matched as characters too (`_SIGNS`),
# not only in a pattern: a literal would not be ASCII.
_WIDE_SIGNS = "".join(map(chr, (0x2212, 0xFF0D, 0xFF0B)))
_SIGN = rf"(?:[+-]|[{_WIDE_SIGNS}](?=\d))"
# A point: `.`, or between two digits a fullwidth full stop (U+FF0E) or an
# Arabic decimal separator (U+066B), as a judge writing those forms uses.
_POINTS = "".join(map(chr, (0xFF0E, 0x066B)))  # by code point, as `_WIDE_SIGNS`
# An unsigned number: digits with an optional point and more digits (`1.`,
# `0.25`), or a point and digits (`.5`), then an optional exponent (`1e-3`).
# A digit is any Unicode decimal digit (`\d` in a str pattern, as
# str.isdecimal: `０.８`, `٠.٨`), read by its value.
_UNSIGNED = rf"(?:\d+(?:\.\d*|[{_POINTS}]\d+)?|\.\d+)(?:e{_SIGN}?\d+)?"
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
_SPACED = re.compile(r"[\s*_`]*")  # marks and whitespace, line breaks too
# A number may be wrapped once in one of these pairs ("0.9", (0.2), [0.3],
# <0.9>, curly quotes, guillemets), which must then close after it:
# **(0.2)** reads 0.2.
_WRAPS = {'"': '"', "'": "'", "(": ")", "[": "]", "<": ">"}
# Curly quotes and guillemets, by code point (as `_WIDE_SIGNS`).
_WRAPS |= {chr(0x201C): chr(0x201D), chr(0x2018): chr(0x2019), chr(0xAB): chr(0xBB)}
# A label: `score`, not after or before a letter or digit ("final_score" is
# one, as `_` joins words as a space does; "underscore", "subscore" and
# "scores" are not), then `is` or `of` or neither, then a colon or an
# equals sign (fullwidth too) or neither: "score: 0.8", "score = 0.8",
# "the score is 0.8", "a score of 0.8", "score 0.8". One with a colon or an
# equals sign is a label whatever follows it; one without is a label only
# when a number follows it on its line, as "a high score." states none.
_LABEL = re.compile(
    r"(?<![^\W_])score(?![^\W_])(?:[\s*_`]*(?:is|of)(?![^\W_]))?"
    r"(?:[\s*_`]*(?P<colon>[:=\uff1a\uff1d]))?"
)

# What a number may not run into, since the reply then holds a longer run
# whose value is not that number, or a second number beside it, and
# reading the first would be a guess. A digit here is any character
# str.isdigit() calls one, so a superscript continues a number ("0.9²" is
# neither 0.9 nor 0.92). A number is refused when it is followed
#
# - by characters other than whitespace and then a digit, which join it to
#   more of one: `0.5.3`, `0,8`, `8/10/2`, `1_000`, `1:2`, `0·8`, `0x1`,
#   `0.8-0.9`, and `.5..5`, whose second number starts with its point;
# - by an `e` and a sign (`1e-`), or blanks, an `e` and a sign or a number
#   (`0.8 E5`), an exponent it does not read;
# - by blanks and a number: two numbers (`0.5 0.9`), or digits grouped by
#   blanks (`1 000`);
# - by a slash, a range mark (a dash or a tilde), or the word `to` or `or`,
#   and a number, blanks around it or not: `8 / 10 / 2`, `0.8 – 0.9`,
#   `0.8 ~ 0.9`, `0.7 to 0.8`;
# - by an operator (`x`, `×`, `*`, `+`, `=`) and a number: `0.5 x 2`,
#   `8/10 = 0.8`;
# - by a range mark that ends its line (`0.8 –` and `0.9` on the next): a
#   line break ends a number, but a dash before it leaves the range open,
#   where a list item after it ("0.9\n- 2 issues") does not;
# - by `,` or `;` and a number that ends its line or that another `,` or
#   `;` and a number follows: a list (`0.5, 0.6`, `1, 2, 3`), where
#   "0.8, 2 minor issues" is a score and a count.
_DASHES = (
    r"\-\u2010\u2011\u2012\u2013\u2014\u2212\uff0d~\u301c\uff5e"  # raw, as `_BLANK`
)
# Any sign a number may start with, and as a character class (escaped:
# "+-\u2212" in one would be a range of characters).
_SIGNS = f"+-{_WIDE_SIGNS}"
_ANY_SIGN = f"[{re.escape(_SIGNS)}]"
_THEN_NUMBER = rf"{_BLANK}*{_ANY_SIGN}?[.{_POINTS}]?"  # then a digit, checked apart
# Blanks, Markdown marks around them aside ("**0.8** 2"), and a sign or a point.
_BLANKS_ON = re.compile(rf"(?:[*_`]|{_BLANK})*{_BLANK}[*_`]*{_ANY_SIGN}?[.{_POINTS}]?")
_BLANK_E_ON = re.compile(rf"{_BLANK}+[e\uff45]")
_JOINED_ON = re.compile(
    rf"(?:[*_`]|{_BLANK})*(?:[/\uff0f{_DASHES}]|(?<={_BLANK})(?:to|or)(?={_BLANK}))"
    rf"{_THEN_NUMBER}"
)
_OPERATOR_ON = re.compile(rf"{_BLANK}*[x\u00d7*+=]{_THEN_NUMBER}")
_OPEN_RANGE = re.compile(rf"(?:[*_`]|{_BLANK})*[{_DASHES}]{_BLANK}*(?:\n|\Z)")
_LISTED = rf"{_BLANK}*[,;]{_BLANK}*{_ANY_SIGN}?{_UNSIGNED}(?:{_BLANK}*[%\uff05])?"
_LINE_END = rf"(?:[.!*_`)\]>\"'\u201d\u2019\u00bb]|{_BLANK})*(?:\n|\Z)"
_LIST_ON = re.compile(rf"{_LISTED}(?:{_LISTED}|{_LINE_END})")
# A number followed by `of` and a number ("1 of 5" may be a rank, "80% of
# 10" a share: of what?), or by `out of` and no number it reads ("1 out of
# ten"), is not a score. Nor is one that is neither a fraction nor a percent
# when the word `scale` follows it on its line ("1 on a 1-10 scale", "7 on
# a scale of 10"), or when the reply names, anywhere, a scale with a stated
# range ("On a 1-10 scale, score: 1"), unless that scale is 0 to 1 ("0.8
# (on a 0-1 scale)", as the default template asks for `score: <0-1>`): this
# cannot read another one. A score that carries its scale ("8/10", "8 out
# of 10", "80%") is read whatever scale the reply names, and the word alone
# ("the scale of the problem") names none.
_OF_ON = re.compile(rf"(?:[*_`]|{_BLANK})*[(,]?{_BLANK}*of(?![^\W\d_]){_THEN_NUMBER}")
_OUT_OF_ON = re.compile(rf"(?:[*_`]|{_BLANK})*[(,]?{_BLANK}*out{_BLANK}+of(?![^\W\d_])")
_SCALE = re.compile(r"\bscale\b")
# The numbers a scale is stated with, before `scale` or after it: a range
# ("a 1-10 scale", "a 1 to 10 scale", "a [0, 1] scale", "a scale from 1 to
# 10", "scale 1-10"), or its top where a word says it is one ("a 10-point
# scale", "a scale of 10", "scale: 10"). A number alone beside the word
# ("would scale 10x", "2 scale issues") states none. A range of exactly 0
# to 1 (its ends are checked by value) is the scale a score is read on.
_NUM = rf"\d+(?:[.{_POINTS}]\d+)?"
_TO = rf"{_BLANK}*(?:[{_DASHES}]|to|and|,|\.\.){_BLANK}*"
_RANGED = rf"(?:[\[(]{_BLANK}*)?(?P<lo>{_NUM}){_TO}(?P<hi>{_NUM})(?:{_BLANK}*[\])])?"
_TOPPED = rf"(?P<lo>{_NUM})(?:{_TO}(?P<hi>{_NUM}))?"
_SCALE_KINDS = "point|rating|likert|grading|scoring"  # "a 1-5 Likert scale"
_KIND = rf"-?{_BLANK}*(?:{_SCALE_KINDS}){_BLANK}*"
_STATED = (
    re.compile(rf"{_RANGED}{_BLANK}*(?:{_KIND})?\Z"),  # searched up to `scale`
    re.compile(rf"{_TOPPED}{_BLANK}*{_KIND}\Z"),
    re.compile(rf"scale{_BLANK}*:?{_BLANK}*{_RANGED}"),  # matched at `scale`
    re.compile(rf"scale{_BLANK}*(?:(?:of|from|between)(?![^\W_])|:){_BLANK}*{_TOPPED}"),
)
# What may follow a leading bare integer that is the whole reply, its
# closing wrapper aside: blanks, Markdown marks, and a full stop or an
# exclamation mark ("1.", "**1**!").
_TRAILER = re.compile(rf"(?:[.!*_`]|{_BLANK})*")


def _digit_at(text: str, i: int) -> bool:
    return i < len(text) and text[i].isdigit()


def _starts_number(text: str, i: int) -> bool:
    """Whether ``text`` at ``i`` is meant as a number: a digit, or a sign or
    a point and a digit, or both (`-.5`). A label followed by one states a
    number, which must then read as one; a label followed by anything else
    ("score: high") states none."""
    i += text[i : i + 1] in tuple(_SIGNS)
    i += text[i : i + 1] in (".", *_POINTS)
    return _digit_at(text, i)


def _opening(text: str, at: int) -> tuple[int, str | None]:
    """Where a number written at ``at`` starts, past Markdown marks and an
    opening wrapper, and the wrapper's closing character (or None)."""
    i = _MARKS.match(text, at).end()
    close = _WRAPS.get(text[i : i + 1])
    if close is not None:
        i = _PAD.match(text, i + 1).end()
    return i, close


def _then_digit(pattern: re.Pattern, text: str, j: int) -> bool:
    m = pattern.match(text, j)
    return m is not None and _digit_at(text, m.end())


def _runs_on(text: str, j: int) -> bool:
    """Whether the number that ends at ``j`` runs on into more of one, or a
    second number follows it (the list above)."""
    k = j  # characters other than whitespace, one of them a digit
    while k < len(text) and not text[k].isspace():
        if text[k].isdigit():
            return True
        k += 1
    if text[j : j + 1] in ("e", chr(0xFF45)) and text[j + 1 : j + 2] in tuple(_SIGNS):
        return True
    e = _BLANK_E_ON.match(text, j)
    if e is not None and (
        text[e.end() : e.end() + 1] in tuple(_SIGNS) or _starts_number(text, e.end())
    ):
        return True
    return (
        any(_then_digit(on, text, j) for on in (_BLANKS_ON, _JOINED_ON, _OPERATOR_ON))
        or _OPEN_RANGE.match(text, j) is not None
        or _LIST_ON.match(text, j) is not None
    )


def _ends(lo: str, hi: str) -> bool:
    """Whether a range written ``lo`` to ``hi`` is exactly 0 to 1."""
    (low, _), (high, e) = _decimal(lo), _decimal(hi)
    return low == 0 and high * Fraction(10) ** e == 1


class _Scales:
    """Where `scale` is in a reply, other than as a 0-1 scale, whether the
    reply states another scale's range, and where its line breaks are,
    found once: whether such a scale follows a number on its line is then a
    lookup, where searching the rest of the line from each number made a
    reply with many on one line take time quadratic in its length."""

    __slots__ = ("breaks", "ranged", "words")

    def __init__(self, text: str) -> None:
        self.words: list[int] = []  # `scale`, not stated as 0 to 1
        self.ranged = False  # a scale stated with numbers other than 0 to 1
        for word in _SCALE.finditer(text):
            k = word.start()
            before, kind, after, word_after = _STATED
            stated = [
                m
                for m in (
                    before.search(text, max(0, k - 60), k),
                    kind.search(text, max(0, k - 60), k),
                    after.match(text, k),
                    word_after.match(text, k),
                )
                if m is not None
            ]
            if any(m["hi"] is not None and _ends(m["lo"], m["hi"]) for m in stated):
                continue  # a 0-1 scale
            self.words.append(k)
            self.ranged = self.ranged or bool(stated)
        self.breaks = [m.start() for m in re.finditer("\n", text)]

    def follows(self, j: int) -> bool:
        """Whether a scale other than 0 to 1 is on the line after ``j``."""
        k = bisect.bisect_left(self.words, j)
        if k == len(self.words):
            return False
        b = bisect.bisect_left(self.breaks, j)
        return b == len(self.breaks) or self.words[k] < self.breaks[b]


def _refused(text: str, m: re.Match, j: int, scales: _Scales) -> str:
    """Why the number ``m``, which ends (with its wrapper, if any) at
    ``j``, is not one score this reads; ``""`` when it is."""
    if _runs_on(text, j):
        return "not one number"
    if _then_digit(_OF_ON, text, j):
        return (
            "a number with `of` and a number after it: a rank or a share, not a score"
        )
    if _OUT_OF_ON.match(text, j):
        return "a number with `out of` after it and no number this reads"
    plain = m.group(0) == m["num"]  # neither a fraction nor a percent
    if plain and scales.follows(j):
        return "a number on a scale other than 0 to 1"
    if plain and scales.ranged:
        return "a bare number in a reply that names a scale other than 0 to 1"
    return ""


def _scan(text: str, at: int, scales: _Scales) -> tuple[re.Match | None, int, str]:
    """Read the number at ``at``: Markdown marks, an opening wrapper, the
    number, its closing wrapper. Returns ``(token, end, why)``: the token,
    where the number and its wrapper end, and, when it is not one number
    this reads, ``why`` (else ``""``). A wrapped number is checked after
    its closing wrapper too: "(0.8) 0.9" is two numbers."""
    i, close = _opening(text, at)
    m = _TOKEN.match(text, i)
    if m is None:
        return None, i, "not one number"
    if why := _refused(text, m, m.end(), scales):
        return m, m.end(), why
    end = m.end()
    if close is not None:
        end = _PAD.match(text, end).end()
        if not text.startswith(close, end):
            return m, end, f"not one number closed by {close!r}"
        end += 1
        if why := _refused(text, m, end, scales):
            return m, end, why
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
# digit as its value (below), a fullwidth full stop or an Arabic decimal
# separator as a point, a minus sign or a fullwidth hyphen-minus as `-`, a
# fullwidth plus sign as `+`.
_ASCII = {
    chr(0xFF0E): ".",
    chr(0x066B): ".",
    chr(0x2212): "-",
    chr(0xFF0D): "-",
    chr(0xFF0B): "+",
}  # by code point, as `_WIDE_SIGNS`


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
    ``score = X``, ``score is X``, ``score of X``, ``score X``), a yes/no
    verdict, or a leading number.

    A number is digits with an optional point (``0.8``, ``.5``, ``1.``), an
    optional sign and an optional exponent (``1e-3``), then optionally an
    N-point scale (``8/10``, ``8 out of 10``, ``8 (out of 10)``) or a
    percent (``80%``, ``80 percent``), each divided out. A digit is any
    Unicode decimal digit (``０.８``, ``٠.٨``); a fullwidth full stop or an
    Arabic decimal separator between two is a point (``٠٫٨``); a minus sign
    (U+2212), a fullwidth hyphen-minus or a fullwidth plus sign directly
    before a digit is ``-`` or ``+``; the slash and the percent sign may be
    fullwidth too. The number may be wrapped once in quotes (straight or
    curly), guillemets, parentheses, brackets or angle brackets (``"0.8"``,
    ``“0.8”``, ``«0.8»``, ``(0.8)``, ``<0.8>``), and in Markdown emphasis or
    code marks (``**(0.8)**``, ```0.8```), and is then checked after its
    closing wrapper as before it. It is read exactly, then must lie in
    [0, 1], or this raises ValueError; ``-0`` reads as 0.

    A number that runs on into more of one, or that a second number
    follows, is refused rather than read in part: one followed by a digit
    (any character ``str.isdigit()`` calls one, so ``0.9²`` is refused), by
    other characters than whitespace and a digit (``0.5.3``, ``0,8``,
    ``8/10/2``, ``1_000``, ``1:2``, ``0x1``), by an ``e`` and a sign, or
    blanks, an ``e`` and a sign or a digit (``0.8 E5``), by blanks and a
    number (``0.5 0.9``, ``1 000``), by a slash, a range mark (a dash or a
    tilde), ``to`` or ``or`` and a number, blanks around it or not
    (``8 / 10 / 2``, ``0.8 – 0.9``, ``0.7 to 0.8``), by an operator (``x``,
    ``×``, ``*``, ``+``, ``=``) and a number (``0.5 x 2``, ``8/10 = 0.8``),
    by a range mark that ends its line (``0.8 –`` with ``0.9`` on the next),
    or by ``,`` or ``;`` and a number that ends its line or that another
    such pair follows (``0.5, 0.6``, ``1, 2, 3``; "0.8, 2 minor issues"
    reads 0.8). A blank is Unicode horizontal whitespace (a space, a tab, a
    no-break space, ...), never a line break, which a list item may follow.
    A number followed by ``of`` and a number (``1 of 5``, ``80% of 10``), or
    by ``out of`` and no number this reads (``1 out of ten``), is refused;
    so is one that is neither a fraction nor a percent when its line goes
    on to say ``scale``, or when the reply names anywhere, on any line,
    before or after it, a scale stated with numbers (``On a 1-10 scale,
    score: 1``, ``a scale of 10``, ``a 10-point scale``), unless that scale
    is 0 to 1 (``0.8 (on a 0-1 scale)`` reads 0.8, ``1 on a 1-10 scale`` is
    refused): this cannot read another scale. A score that carries its own
    (``8/10``, ``8 out of 10``, ``80%``) is read whatever scale the reply
    names, and the word alone (``the scale of the issue``) names none.

    Every ``score:`` (or ``score =``, ``score：``, ``score is:``) whose
    ``score`` has no letter or digit on either side (``final_score:``, not
    ``underscore:`` or ``scores:``) is read, Markdown emphasis around the
    label aside (``**score:** 0.8``), and so is a ``score``, ``score is`` or
    ``score of`` followed on its line by a number (``yes, score 0.2``, ``a
    score of 0.2``): the reply's score is theirs when they agree, and a
    reply whose stated scores differ, or with a label whose number is
    refused, raises ValueError. A ``score:`` followed by no number
    (``score: high``) is skipped when another label states one, and
    otherwise the reply raises ValueError: it used the label and gave no
    score this can read. An explicit label wins over a leading yes/no, so
    a hedged reply such as ``"no, but score: 0.9"`` uses the stated number
    rather than the verdict. Without one, a leading ``yes``/``no`` is 1 or
    0, then a leading number is the score; a leading bare integer followed
    by text, wrapped or not (``"0 issues found"``, ``"(1) The answer..."``),
    is refused as more likely a count than a score. Anything else raises
    ValueError.
    """
    text = reply.strip().lower()
    scales = _Scales(text)
    stated: list[_Number] = []
    unstated: list[re.Match] = []  # labels followed by no number
    for label in _LABEL.finditer(text):
        if label["colon"] is not None:  # a label whatever follows it
            at = _SPACED.match(text, label.end()).end()
        elif "\n" in label.group(0):
            continue
        else:  # a label only if a number follows on its line
            at = _PAD.match(text, label.end()).end()
        if not _starts_number(text, _opening(text, at)[0]):
            if label["colon"] is not None:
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
    close = _opening(text, 0)[1]
    # A leading bare integer followed by prose is far more likely a count
    # ("0 issues found...", "3 reasons...", "1. The answer...") than a score;
    # scoring it would be silently, maximally wrong. Only a decimal, an
    # exponent, a fraction, a percent, or a reply that IS the number is
    # unambiguous, wrapped or not: "(1) The answer..." is a numbered list.
    # Checked first: "1 of 5" is a count before it is a rank.
    is_bare_int = (
        m.group(0) == m["num"]
        and re.fullmatch(rf"{_SIGN}?\d+\.?", m["num"]) is not None
    )
    k = _PAD.match(text, m.end()).end()
    if close is not None and text.startswith(close, k):
        k += 1
    if is_bare_int and not _TRAILER.fullmatch(text, k):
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
    must agree; `final_score:`, a fullwidth `score：`, `score is X`, `score
    of X`, `score X` and Markdown emphasis such as `**score:** X` count),
    else a leading `yes`/`no` (1 or 0), else a leading number. `X` may be a
    decimal (`0.8`, `.5`), an exponent (`1e-3`), an N-point scale (`8/10`,
    `8 out of 10`) or a percent (`80%`), in any script's decimal digits,
    wrapped once in quotes or brackets (`"0.8"`, `“0.8”`, `(0.8)`,
    `**(0.8)**`), and must lie in [0, 1]. A reply it cannot read as one
    score raises ValueError rather than guessing: a number that runs on
    into more of one, or that a second number follows (`0,8`, `0.5.3`,
    `0.8 - 0.9`, `1 000`, `0.5, 0.6`, `0.5 x 2`), one on a scale it cannot
    read (`1 of 5`, `1 on a 1-10 scale`, a bare `score: 1` in a reply that
    names a 1-10 scale anywhere; a 0-1 scale, and a score written as `8/10`
    or `80%`, are read), a `score:`
    followed by no number and no other label that states one (`score:
    high`), or a leading bare integer followed by text (`"0 issues
    found"`)."""

    def metric(output: Any, reference: Any, seed: int = seed) -> float:
        # `seed` defaults to the llm_judge seed; compare_llms overrides it with the
        # per-trial seed so a stochastic judge is tied to (and reproducible per) run.
        prompt = template(rubric, output, reference)
        return parse(judge(prompt, seed))

    return metric

"""llm_judge: turn a user judge-call into a pointwise metric."""

from __future__ import annotations

import bisect
import json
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
_NUM = rf"\d+(?:[.{_POINTS}]\d+)?"  # a number as a scale's end is written
# The range marks: a hyphen, the dashes, a minus sign, the tildes.
_DASHES = (
    r"\-\u2010\u2011\u2012\u2013\u2014\u2212\uff0d~\u301c\uff5e"  # raw, as `_BLANK`
)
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
# equals sign is a label whatever follows it, and may name its scale before
# the colon ("Score (0-1): 0.75", "Score out of 10: 7"); one without is a
# label only when its line states nothing else (`_LEAD`, `_CLOSING`): "yes,
# score 0.2", "Overall, the score is 0.8.". Prose that names a score ("No.
# A score of 1, however, would require a citation.", "Accuracy score 1,
# style score 0.6") states none, as round 7 read it. The scale's text is
# bounded, so a reply with many unclosed "score (" stays linear.
_LABEL = re.compile(
    r"(?<![^\W_])score(?![^\W_])(?:[\s*_`]*(?:is|of)(?![^\W_]))?"
    r"(?:(?:[\s*_`]*(?P<scale>\([^()\n]{0,60}\)|\[[^\[\]\n]{0,60}\]"
    rf"|out{_BLANK}+of{_BLANK}*{_NUM}))?"
    r"[\s*_`]*(?P<colon>[:=\uff1a\uff1d]))?"
)
# A label with no colon counts only when its line states nothing else: an
# optional lead, the label, the number, then only closing punctuation or
# marks. The lead is any of `yes`, `no`, `overall`, `final`, `in summary`,
# an article (`a`, `an`, `the`) or a possessive (`my`, `our`, `your`,
# `his`, `her`, `its`, `their`), each with its punctuation and Markdown
# marks ("yes, score 0.2", "Overall, the score is 0.8.", "My final score is
# 0.8."). Each blank run follows a word or a punctuation mark, and the lead
# is read only within its line's first 80 characters, so the match is
# linear in the reply's length.
_PADDED = rf"(?:[*_`]|{_BLANK})*"
_LEADS = (
    rf"yes|no|overall|final|in{_BLANK}+summary|an?|the|my|our|your|his|her|its"
    rf"|their"
)
_LEAD = re.compile(
    rf"{_PADDED}(?:(?:{_LEADS})(?![^\W_]){_PADDED}"
    rf"(?:[.,;:!\-\u2013\u2014]+{_PADDED})?)*"
)
_CLOSING = re.compile(rf"(?:[.!)\]>\"'\u201d\u2019\u00bb*_`]|{_BLANK})*")
# A Markdown heading's marks before `score` with nothing else on its line:
# "### Score" then the number on the next line. A bare integer there is
# read only when it ends its clause (a line's or the reply's end, clause
# punctuation, a dash between blanks: "1", "1.", "1 - fully correct"), as
# a leading one: "1 issue found" is a count.
_HEADING = re.compile(rf"#{{1,6}}{_PADDED}")
_CLAUSE_END = re.compile(rf"{_PADDED}(?:[.,;:!?]|\n|\Z|[{_DASHES}](?:{_BLANK}|\n|\Z))")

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
# Two blank runs are never adjacent in a pattern here: with only optional
# items between them, a failed match tries every way of splitting a run of
# blanks between the two, which took seconds for a reply with a number and
# 40,000 spaces, and minutes for 100,000.
_OF_ON = re.compile(rf"{_PADDED}(?:[(,]{_BLANK}*)?of(?![^\W\d_]){_THEN_NUMBER}")
_OUT_OF_ON = re.compile(rf"{_PADDED}(?:[(,]{_BLANK}*)?out{_BLANK}+of(?![^\W\d_])")
_SCALE = re.compile(r"\bscale\b")
# The numbers a scale is stated with, before `scale` or after it: a range
# ("a 1-10 scale", "a 1 to 10 scale", "a [0, 1] scale", "a scale from 1 to
# 10", "scale 1-10"), or its top where a word says it is one ("a 10-point
# scale", "a scale of 10", "scale: 10"). A number alone beside the word
# ("would scale 10x", "2 scale issues") states none. A range of exactly 0
# to 1 (its ends are checked by value) is the scale a score is read on.
_TO = rf"{_BLANK}*(?:[{_DASHES}]|to|and|,|\.\.){_BLANK}*"
_RANGED = rf"(?:[\[(]{_BLANK}*)?(?P<lo>{_NUM}){_TO}(?P<hi>{_NUM})(?:{_BLANK}*[\])])?"
_TOPPED = rf"(?P<lo>{_NUM})(?:{_TO}(?P<hi>{_NUM}))?"
_SCALE_KINDS = "point|rating|likert|grading|scoring"  # "a 1-5 Likert scale"
_KIND = rf"{_BLANK}*(?:-{_BLANK}*)?(?:{_SCALE_KINDS})"
_STATED = (
    re.compile(rf"{_RANGED}(?:{_KIND})?{_BLANK}*\Z"),  # searched up to `scale`
    re.compile(rf"{_TOPPED}{_KIND}{_BLANK}*\Z"),
    re.compile(rf"scale{_BLANK}*(?::{_BLANK}*)?{_RANGED}"),  # matched at `scale`
    re.compile(rf"scale{_BLANK}*(?:(?:of|from|between)(?![^\W_])|:){_BLANK}*{_TOPPED}"),
)
# A scale a label names before its colon: `(0-1)`, `[0 to 1]`, `(0-1
# scale)`, `(scale of 0 to 1)`, or `out of M`, in parentheses or not.
_HEADER_RANGE = re.compile(
    rf"(?:scale{_BLANK}*(?:(?:of|from|between)(?![^\W_]){_BLANK}*|:{_BLANK}*)?)?"
    rf"(?P<lo>{_NUM}){_TO}(?P<hi>{_NUM})(?:{_BLANK}+(?:point{_BLANK}+)?scale)?"
)
_HEADER_OUT_OF = re.compile(rf"out{_BLANK}+of{_BLANK}*(?P<top>{_NUM})")
# A reply that is a JSON object (in a Markdown code fence or not), and a
# `<score>` element; their content is bounded, so a reply of many unclosed
# `<score>` stays linear.
_FENCE = re.compile(r"```[^\n`]*\n(.*?)\n?```", re.S)
_XML = re.compile(r"<score\s*>(.{0,1000}?)</score\s*>", re.S)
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

    __slots__ = ("breaks", "end", "ranged", "words")

    def __init__(self, text: str) -> None:
        self.end = len(text)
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

    def line(self, j: int) -> tuple[int, int]:
        """Where the line holding ``j`` starts and ends, by lookup."""
        b = bisect.bisect_left(self.breaks, j)
        start = self.breaks[b - 1] + 1 if b else 0
        return start, self.breaks[b] if b < len(self.breaks) else self.end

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


def _header_scale(scale: str) -> tuple[str, str | None] | None:
    """What a scale a label names before its colon is: ``("unit", None)`` for
    0 to 1, ``("other", None)`` for another range, ``("out", M)`` for `out
    of M`, or None when the parenthesis names no scale ("Score (overall):"
    or "Sub-score (accuracy):", which are not labels of the reply's score)."""
    inner = scale[1:-1].strip() if scale[:1] in "([" else scale
    if m := _HEADER_OUT_OF.fullmatch(inner):
        return "out", m["top"]
    if m := _HEADER_RANGE.fullmatch(inner):
        return ("unit" if _ends(m["lo"], m["hi"]) else "other"), None
    return None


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

    A reply that opens with a JSON object with a top-level ``score`` (in a
    code fence or not) is read by that value, a number or text read as
    above, its other keys and any prose after it aside (``{"score": 0.7,
    "reason": "..."}``); a reply with one ``<score>...</score>`` element is
    read by its content. A ``score:`` label elsewhere in such a reply must
    state the same score, and a JSON ``score`` key stated twice is refused.
    Any line break (CR LF, CR, U+2028, ...) ends a line, as a line feed
    does, though a JSON reply is read as written first.

    Every ``score:`` (or ``score =``, ``score：``, ``score is:``) whose
    ``score`` has no letter or digit on either side (``final_score:``, not
    ``underscore:`` or ``scores:``) is read, Markdown emphasis around the
    label aside (``**score:** 0.8``). It may name its scale before the colon:
    ``Score (0-1): 0.75`` reads 0.75, ``Score out of 10: 7`` reads 0.7, and
    another range (``Score (1-10): 7``) refuses a bare number, unless
    another label states a 0-1 score (``Score (1-10): 8`` then ``Score:
    0.8`` reads 0.8). A Markdown heading ``### Score`` is read by the number
    on the next line, a bare integer there only when it ends its clause
    (``1``, ``1 - fully correct``; ``1 issue found`` is a count). A
    ``score``, ``score is`` or ``score of`` with no colon is read only when
    its line states nothing else: an optional lead (``yes``, ``no``,
    ``overall``, ``final``, ``in summary``, ``a``, ``an``, ``the``, ``my``,
    ``our``, ``your``, ``his``, ``her``, ``its``, ``their``, with their
    punctuation and Markdown marks), the label, the number, then only
    closing punctuation or marks (``yes, score 0.2``, ``Overall, the score
    is 0.8.``, ``My score is 0.8.``). With any other text on its line it is
    prose (``No. A score of 1, however, would require a citation.``,
    ``Accuracy score 1, style score 0.6``), not the reply's score. The
    reply's score is the labels' when they agree, and a reply whose stated
    scores differ, or with a label whose number is refused, raises
    ValueError. A ``score:`` followed by no number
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
    # Every line break read as "\n" (CR LF, CR, U+2028, ...), once and before
    # anything reads the reply: a list or an open range ended by "\r\n" was
    # not seen to end its line.
    text = "\n".join(reply.splitlines()).strip()
    # A JSON reply is read as written first: U+2028, U+2029 and NEL are
    # legal inside a JSON string, and the line breaks above would make it
    # invalid JSON. The normalised text is tried next (a CR LF fence).
    found = _json_score(reply.strip())
    if found is _NOT_JSON:
        found = _json_score(text)
    if found is not _NOT_JSON:
        return _json_reply(*found, reply)
    text = text.lower()
    elements = _XML.findall(text)
    if len(elements) > 1:
        raise _unparsed(reply, " (it holds several <score> elements)")
    if elements:
        value = _parse(elements[0].strip(), reply)
        return _agreed(value, "its <score>", _XML.sub("\n", text), reply)
    return _parse(text, reply)


class _JsonNumber(str):
    """A number in a JSON reply, as written, read exactly by the grammar
    rather than through a float."""


_NOT_JSON = object()


_TWICE = object()  # a key a JSON object states twice


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object's keys and values, a key it states twice marked
    `_TWICE`: json.loads keeps the last, which would read one of two
    scores ("{"score": 0.7, "score": 0.1}") as the reply's."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        out[key] = _TWICE if key in out else value
    return out


_DECODER = json.JSONDecoder(
    object_pairs_hook=_pairs,
    parse_int=_JsonNumber,
    parse_float=_JsonNumber,
    parse_constant=_JsonNumber,  # NaN and the infinities, refused below
)


def _json_score(text: str):
    """``(score, after)`` for a reply that opens with a JSON object (in a
    code fence or not) with a top-level `score`, ``after`` the text that
    follows the object, or ``_NOT_JSON``: a JSON-mode judge's other keys
    (its reasons) are not read, so "A score of 1 would require..." in one is
    not its score, nor is prose after it."""
    after = ""
    if (fence := _FENCE.match(text)) is not None:
        text, after = fence[1].strip(), text[fence.end() :]
    if not text.startswith("{"):
        return _NOT_JSON
    try:
        reply, end = _DECODER.raw_decode(text)
    except (ValueError, RecursionError):
        return _NOT_JSON
    if not isinstance(reply, dict) or "score" not in reply:
        return _NOT_JSON
    return reply["score"], f"{text[end:]}\n{after}"


def _json_reply(score, after: str, reply: str) -> float:
    """A JSON reply's `score`, which no `score:` label in the text after the
    object may contradict (`_agreed`)."""
    after = "\n".join(after.splitlines()).strip().lower()
    return _agreed(_json_value(score, reply), "its JSON", after, reply)


def _agreed(value: float, where: str, rest: str, reply: str) -> float:
    """``value``, the score a reply's JSON object or `<score>` element
    states, if no `score:` label in the rest of the reply states another:
    "{"score": 0.3}" or "<score>0.3</score>" beside "Score: 0.9" states two
    scores, and is refused as any such reply is. Prose there, a label with
    no colon among it, is not read."""
    stated, _, _ = _labels(rest, reply, _Scales(rest), colon_only=True)
    if any(n.score() != value for n in stated):
        raise ValueError(
            f"judge reply states different scores ({value!r} in {where}, "
            f"{', '.join(n.text for n in stated)} beside it): {reply!r}"
        )
    return value


def _json_value(score, reply: str) -> float:
    """A JSON reply's `score`: a number, or text the grammar reads."""
    if score is _TWICE:
        raise ValueError(f"judge reply states its JSON `score` twice: {reply!r}")
    if isinstance(score, _JsonNumber):
        m = _TOKEN.fullmatch(score.lower())
        if m is None:
            raise _unparsed(reply, f" (its JSON `score` is {score}, not a number)")
        return _in_range(_read(m, reply), reply)
    if isinstance(score, str):
        return _parse("\n".join(score.splitlines()).strip().lower(), reply)
    raise _unparsed(
        reply, f" (its JSON `score` is {json.dumps(score)[:40]}, not a number)"
    )


def _labels(
    text: str, reply: str, scales: _Scales, *, colon_only: bool = False
) -> tuple[list[_Number], list[re.Match], str]:
    """The numbers the labels in ``text`` state; the labels with a colon (or
    a heading) that state none; and why a label on a scale other than 0 to
    1 was refused, which counts only if no other label states a number
    ("Score (1-10): 8" beside "Score: 0.8" reads 0.8). A label whose number
    is refused raises. ``colon_only``: only labels with a colon count."""
    stated: list[_Number] = []
    unstated: list[re.Match] = []  # labels followed by no number
    other = ""  # a bare number under a header's scale other than 0 to 1
    lines: set[int] = set()  # the lines whose first label was looked at
    for label in _LABEL.finditer(text):
        header = None  # a scale the label names: ("unit"|"other"|"out", M)
        heading = alone = False
        if label["colon"] is not None:  # a label whatever follows it
            if label["scale"] is not None:
                header = _header_scale(label["scale"])
                if header is None:  # "Sub-score (accuracy):" names no scale
                    continue
            at = _SPACED.match(text, label.end()).end()
        elif colon_only or "\n" in label.group(0):
            continue
        else:
            # Only a line's first label can open it, and only within its
            # first 80 characters: each line is looked at once, so a line of
            # many labels stays linear.
            line, line_end = scales.line(label.start())
            if line in lines or label.start() - line > 80:
                continue
            lines.add(line)
            at = _PAD.match(text, label.end(), line_end).end()
            if _HEADING.fullmatch(text, line, label.start()) and at == line_end:
                heading = True  # "### Score", its number on the next line
                at = _SPACED.match(text, label.end()).end()
            elif _LEAD.fullmatch(text, line, label.start()):
                alone = True  # "yes, score 0.2", if nothing else follows
            else:  # in prose: "the answer would need a citation to score 1"
                continue
        if not _starts_number(text, _opening(text, at)[0]):
            if not alone:
                unstated.append(label)
            continue
        m, end, why = _scan(text, at, scales)
        if alone and (
            m is None or not _CLOSING.fullmatch(text, end, scales.line(at)[1])
        ):
            continue  # its line goes on: "a score of 1, however, would ..."
        if not why and heading and _bare_int(m) and not _CLAUSE_END.match(text, end):
            # As a leading number: "## Score" then "1 issue found; ...".
            why = "a bare integer with text after it, more likely a count"
        if not why and header is not None:
            if (why := _under_header(m, header)) and header[0] == "other":
                other = other or (
                    f" (its `{label.group(0).strip()}` is followed by "
                    f"{text[at : at + 20]!r}, {why})"
                )
                continue
        if why:
            raise _unparsed(
                reply,
                f" (its `{label.group(0).strip()}` is followed by "
                f"{text[at : at + 20]!r}, {why})",
            )
        number = _read(m, reply)
        if header is not None and header[0] == "out":
            number = _out_of(number, header[1], reply)
        stated.append(number)
    return stated, unstated, other


def _bare_int(m: re.Match) -> bool:
    """Whether ``m`` is a bare integer: no point but a final one, no
    exponent, fraction or percent."""
    return (
        m.group(0) == m["num"]
        and re.fullmatch(rf"{_SIGN}?\d+\.?", m["num"]) is not None
    )


def _a_count(text: str, m: re.Match, close: str | None) -> bool:
    """Whether ``m``, a reply's leading number, is a bare integer that text
    follows, its closing wrapper aside: more likely a count ("0 issues
    found", "(1) The answer...") than a score."""
    if not _bare_int(m):
        return False
    k = _PAD.match(text, m.end()).end()
    if close is not None and text.startswith(close, k):
        k += 1
    return _TRAILER.fullmatch(text, k) is None


def _parse(text: str, reply: str) -> float:
    """`parse_score` of ``text``, the reply (or its `score` element or JSON
    text) with its line breaks read as "\n", stripped and in lower case."""
    scales = _Scales(text)
    stated, unstated, other = _labels(text, reply, scales)
    if stated:
        first = stated[0]
        if not all(first.same(n) for n in stated[1:]):
            raise ValueError(
                f"judge reply states different scores "
                f"({', '.join(n.text for n in stated)}): {reply!r}"
            )
        return _in_range(first, reply)
    if other:  # alone, a number on another scale is refused
        raise _unparsed(reply, other)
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
    if _a_count(text, m, close):
        raise _unparsed(
            reply, " (a leading bare integer with trailing text is ambiguous)"
        )
    if why:
        raise _unparsed(reply, f" (it opens with {text[:20]!r}, {why})")
    return _in_range(_read(m, reply), reply)


def _under_header(m: re.Match, header: tuple[str, str | None]) -> str:
    """Why the number ``m`` is refused under the scale its label names, or
    ``""``: under `out of M` only a bare number, which is divided by M, and
    under a range other than 0 to 1 only a fraction or a percent, which
    carries its own scale (as `_refused`'s scale rule)."""
    plain = m.group(0) == m["num"]
    if header[0] == "out" and not plain:
        return "a number with a scale of its own under a header that gives one"
    if header[0] == "other" and plain:
        return "a bare number under a header's scale other than 0 to 1"
    return ""


def _out_of(number: _Number, top: str, reply: str) -> _Number:
    """``number`` divided by ``top``, as `out of M` in a label's header."""
    q, e = _decimal(top)
    if q == 0:
        raise ValueError(
            f"judge returned a zero denominator: out of {top} (reply: {reply!r})"
        )
    return _Number(f"{number.text} out of {top}", number.q / q, number.e - e)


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

    The default `parse` reads a JSON object's `score` (`{"score": 0.7}`) or
    a `<score>X</score>` element, else a `score: X` the reply states (every
    one, which must agree; `final_score:`, a fullwidth `score：`, `Score
    (0-1): X`, `Score out of 10: X`, a `### Score` heading and Markdown
    emphasis such as `**score:** X` count, and so do `score is X`, `score of
    X` and `score X` alone on their line, as in `Overall, the score is
    X.`), else a leading `yes`/`no` (1 or 0), else a leading number. `X` may be a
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

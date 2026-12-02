"""llm_judge: turn a user judge-call into a pointwise metric."""

from __future__ import annotations

import bisect
import json
import re
import unicodedata
from collections.abc import Callable
from fractions import Fraction
from typing import Any, NamedTuple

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
# style score 0.6") states none, as round 7 read it. A quoted key
# ('"score": 0.9') is not a label: it is JSON, the judge's own only when it
# is the whole reply, and otherwise a quotation of someone else's. The
# scale's text is bounded, so a reply with many unclosed "score (" stays
# linear.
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
# - by an operator (`x`, `×`, `*`, `+`) and a number: `0.5 x 2`; an
#   equation whose sides agree states one value (`8/10 = 0.8`), and one
#   whose sides differ is refused (`5/6 = 0.83`, `_scan`);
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
_OPERATOR_ON = re.compile(rf"{_BLANK}*[x\u00d7*+]{_THEN_NUMBER}")
# An equation: "8/10 = 0.8" states one value when its sides read equal.
_EQUALS = re.compile(rf"{_PADDED}[=\uff1d]{_PADDED}")
_OPEN_RANGE = re.compile(rf"(?:[*_`]|{_BLANK})*[{_DASHES}]{_BLANK}*(?:\n|\Z)")
_LISTED = rf"{_BLANK}*[,;]{_BLANK}*{_ANY_SIGN}?{_UNSIGNED}(?:{_BLANK}*[%\uff05])?"
_LINE_END = rf"(?:[.!*_`)\]>\"'\u201d\u2019\u00bb]|{_BLANK})*(?:\n|\Z)"
_LIST_ON = re.compile(rf"{_LISTED}(?:{_LISTED}|{_LINE_END})")
# A number followed by `of` and a number ("1 of 5" may be a rank, "80% of
# 10" a share: of what?), or by `out of` and no number it reads ("1 out of
# ten"), is not a score. Which scale a bare number is on is judged once the
# whole reply is read (`_Ranges`): one inside a range the reply names other
# than 0 to 1 ("1" beside "a 1-10 scale") may be a score on that scale, and
# one outside it ("0.8" there) cannot be.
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
# A scale with a word before the colon of its range: "Scale used: 1-10".
_STATED_WORD = re.compile(rf"scale{_BLANK}+[^\W\d_]+{_BLANK}*:{_BLANK}*{_RANGED}")
# A scale a label names before its colon: `(0-1)`, `[0 to 1]`, `(0-1
# scale)`, `(scale of 0 to 1)`, or `out of M`, in parentheses or not.
_HEADER_RANGE = re.compile(
    rf"(?:scale{_BLANK}*(?:(?:of|from|between)(?![^\W_]){_BLANK}*|:{_BLANK}*)?)?"
    rf"(?P<lo>{_NUM}){_TO}(?P<hi>{_NUM})(?:{_BLANK}+(?:point{_BLANK}+)?scale)?"
)
_HEADER_OUT_OF = re.compile(rf"out{_BLANK}+of{_BLANK}*(?P<top>{_NUM})")
# A `<score>` element; its content is bounded, so a reply of many unclosed
# `<score>` stays linear.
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


class _Lines:
    """Where a text's line breaks are, found once, so that the line holding
    a position is a lookup rather than a search from it, which made a reply
    with many labels on one line take time quadratic in its length."""

    __slots__ = ("breaks", "end")

    def __init__(self, text: str) -> None:
        self.end = len(text)
        self.breaks = [m.start() for m in re.finditer("\n", text)]

    def line(self, j: int) -> tuple[int, int]:
        """Where the line holding ``j`` starts and ends."""
        b = bisect.bisect_left(self.breaks, j)
        start = self.breaks[b - 1] + 1 if b else 0
        return start, self.breaks[b] if b < len(self.breaks) else self.end


def _value(text: str) -> Fraction:
    """A scale's end, `_NUM`, as its exact value."""
    q, e = _decimal(text)
    return q * Fraction(10) ** e


class _Ranges:
    """The ranges of the scales a reply names other than 0 to 1: each
    `scale` it names with numbers ("a 1-10 scale", "a scale from 1 to 10";
    a top alone, "a scale of 10" or "a 10-point scale", as 1 to the top),
    and each range a label names before its colon ("Score (1-10):"). A bare
    number inside one may be a score on that scale rather than on 0 to 1,
    and is refused ("1" beside a 1-10 scale); one outside cannot be on it,
    and is read ("0.8" beside a 1-10 scale). Found once per reply, from a
    bounded window around each `scale`, and merged into sorted, disjoint
    ranges that a number is looked up in by bisection, so the reading stays
    linear however many ranges and statements the reply holds."""

    __slots__ = ("_his", "_los", "ranges")

    def __init__(self, text: str) -> None:
        self.ranges: list[tuple[Fraction, Fraction]] = []
        # The merged ranges' ends, built when first looked up (`holds`).
        self._los: list[Fraction] | None = None
        self._his: list[Fraction] = []
        before, kind, after, word_after = _STATED
        for word in _SCALE.finditer(text):
            k = word.start()
            stated = [
                m
                for m in (
                    before.search(text, max(0, k - 60), k),
                    kind.search(text, max(0, k - 60), k),
                    after.match(text, k),
                    word_after.match(text, k),
                    _STATED_WORD.match(text, k),
                )
                if m is not None
            ]
            if any(m["hi"] is not None and _ends(m["lo"], m["hi"]) for m in stated):
                continue  # a 0-1 scale
            for m in stated:
                self.add(m["lo"], m["hi"])

    def add(self, lo: str, hi: str | None) -> None:
        """Name the scale ``lo`` to ``hi``, or 1 to ``lo`` when ``hi`` is None."""
        low = _value(lo)
        high = _value(hi) if hi is not None else None
        if high is None:  # a top alone
            low, high = min(Fraction(1), low), low
        self.ranges.append((min(low, high), max(low, high)))
        self._los = None  # merged again at the next lookup

    def holds(self, number: _Number) -> bool:
        """Whether ``number`` lies inside a scale named other than 0 to 1.
        A number of a vast exponent lies inside none (and is outside [0, 1]
        besides, so refused there)."""
        if not self.ranges or abs(number.e) > 400:
            return False
        if self._los is None:
            # Walking every range for every statement took time quadratic in
            # the reply's length (each "Score (1-9): X" adds one of each).
            merged: list[list[Fraction]] = []
            for lo, hi in sorted(self.ranges):
                if merged and lo <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            self._los = [lo for lo, _ in merged]
            self._his = [hi for _, hi in merged]
        value = number.q * Fraction(10) ** number.e
        i = bisect.bisect_right(self._los, value) - 1
        return i >= 0 and value <= self._his[i]


def _refused(text: str, j: int) -> str:
    """Why the number that ends (with its wrapper, if any) at ``j`` is not
    one number this reads; ``""`` when it is. The scale it may be on is
    judged once the whole reply is read (`_Ranges`)."""
    if _runs_on(text, j):
        return "not one number"
    if _then_digit(_OF_ON, text, j):
        return (
            "a number with `of` and a number after it: a rank or a share, not a score"
        )
    if _OUT_OF_ON.match(text, j):
        return "a number with `out of` after it and no number this reads"
    return ""


def _header_scale(scale: str) -> tuple[str, str | None, str | None] | None:
    """What a scale a label names before its colon is: ``("unit", None,
    None)`` for 0 to 1, ``("other", lo, hi)`` for another range, ``("out",
    M, None)`` for `out of M`, or None when the parenthesis names no scale
    ("Score (overall):" or "Sub-score (accuracy):", which are not labels of
    the reply's score)."""
    inner = scale[1:-1].strip() if scale[:1] in "([" else scale
    if m := _HEADER_OUT_OF.fullmatch(inner):
        return "out", m["top"], None
    if m := _HEADER_RANGE.fullmatch(inner):
        if _ends(m["lo"], m["hi"]):
            return "unit", None, None
        return "other", m["lo"], m["hi"]
    return None


class _Read(NamedTuple):
    """A number read at a position: its first token, where it (and its
    wrapper) ends, why it is not one number this reads (or ``""``), its
    value, whether it carries its own scale (a fraction or a percent, on
    either side of an equation), and whether it is a bare integer."""

    token: re.Match | None
    end: int
    why: str
    number: _Number | None
    carries: bool
    bare: bool


def _scan(text: str, at: int, reply: str) -> _Read:
    """Read the number at ``at``: Markdown marks, an opening wrapper, the
    number, its closing wrapper. An equation whose sides agree (`_agree`)
    states one value ("8/10 = 0.8" is 0.8); one whose sides differ is
    refused ("5/6 = 0.83"). A
    wrapped number is checked after its closing wrapper too: "(0.8) 0.9" is
    two numbers."""
    i, close = _opening(text, at)
    m = _TOKEN.match(text, i)
    if m is None:
        return _Read(None, i, "not one number", None, False, False)
    sides, end = [m], m.end()
    while (eq := _EQUALS.match(text, end)) and (side := _TOKEN.match(text, eq.end())):
        sides.append(side)
        end = side.end()
    numbers = [_read(side, reply) for side in sides]
    carries = any(side.group(0) != side["num"] for side in sides)
    bare = len(sides) == 1 and _bare_int(m)
    number = numbers[0]
    if len(sides) > 1:
        number = _Number(text[i:end], number.q, number.e)
        # One equality rule: the sides agree as two statements do (`_agree`),
        # so "1/3 = 0.3333333333333333" is one value, and a rounded side
        # ("5/6 = 0.83") another.
        if not all(_agree(numbers[0], n) for n in numbers[1:]):
            why = "an equation whose sides differ"
            return _Read(m, end, why, None, carries, bare)
    if why := _refused(text, end):
        return _Read(m, end, why, number, carries, bare)
    if close is not None:
        end = _PAD.match(text, end).end()
        if not text.startswith(close, end):
            why = f"not one number closed by {close!r}"
            return _Read(m, end, why, number, carries, bare)
        end += 1
        if why := _refused(text, end):
            return _Read(m, end, why, number, carries, bare)
    return _Read(m, end, "", number, carries, bare)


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
    ``×``, ``*``, ``+``) and a number (``0.5 x 2``),
    by a range mark that ends its line (``0.8 –`` with ``0.9`` on the next),
    or by ``,`` or ``;`` and a number that ends its line or that another
    such pair follows (``0.5, 0.6``, ``1, 2, 3``; "0.8, 2 minor issues"
    reads 0.8). A blank is Unicode horizontal whitespace (a space, a tab, a
    no-break space, ...), never a line break, which a list item may follow.
    A number followed by ``of`` and a number (``1 of 5``, ``80% of 10``), or
    by ``out of`` and no number this reads (``1 out of ten``), is refused.
    A score that carries its own scale (``8/10``, ``8 out of 10``, ``80%``)
    is read whatever scale the reply names, and the word alone (``the scale
    of the issue``) names none.

    Every statement of a score the reply makes is read: a reply that is one
    JSON object, whole (in a code fence or not), states the score of its
    top-level ``score`` key, in any case (``Score``, ``SCORE``; not
    ``accuracy_score``): a number, or a string holding one number. Its other
    values, a ``score`` nested in another key among them, are not read, though
    its keys and strings may name a scale as prose does (``{"score": 1,
    "scale": "1-10"}`` is refused). It is read leniently about line breaks, as
    json's ``strict=False`` is about control characters: a Unicode line
    separator, a form feed or a vertical tab, between tokens or in a string,
    is a space. Any other ``{...}`` in a reply, JSON or not, quotes something
    (the candidate's output, the reference): it is neither a statement nor
    read for labels or scales, and a quoted key (``"score": 0.9``) is never a
    label, so ``No. The prediction {"label": "POSITIVE", "score": 0.99} is
    wrong.`` reads 0.0, and ``{"score": 0.4}`` then ``<score>0.9</score>``
    reads 0.9; a reply that is one brace block and not JSON is read as text
    (``{score: 0.6}`` reads 0.6). A ``<score>...</score>`` element states the
    one number it holds when nothing but blanks and Markdown marks shares its
    first and last line; in a line of other text it is a quotation (``No. The
    prediction <score>0.9</score> is wrong.`` reads 0.0). The labels and
    headings below state theirs. The reply is read when every statement agrees
    (the same value, or the same float) and refused when any two differ, a
    JSON object with ``score`` and ``Score`` keys that differ among them; a
    statement whose number is refused refuses the reply, and so does a JSON
    ``score`` key stated twice. An equation whose sides agree as two
    statements do states one value (``8/10 = 0.8``); one whose sides differ is
    refused (``5/6 = 0.83``). A scale the reply names other than 0 to 1,
    anywhere but in a quotation (``a 1-10 scale``, ``a scale of 10``, read as
    1 to 10, or a label's ``(1-10)``), puts a bare number inside its range in
    doubt, and the reply is refused, whatever else it states (``Score (1-10):
    8`` then ``Score: 0.8``); a number outside the range (``0.8``) is read.
    Any line break (CR LF, CR, U+2028, ...) ends a line, as a line feed does.

    Every ``score:`` (or ``score =``, ``score：``, ``score is:``) whose
    ``score`` has no letter or digit on either side (``final_score:``, not
    ``underscore:`` or ``scores:``) is read, Markdown emphasis around the
    label aside (``**score:** 0.8``). It may name its scale before the colon:
    ``Score (0-1): 0.75`` reads 0.75, ``Score out of 10: 7`` reads 0.7, and
    another range (``Score (1-10): 7``) is a scale the reply names, as above.
    A Markdown heading
    ``### Score`` is read by the number on the next line, a bare integer there
    only when it ends its clause (``1``, ``1 - fully correct``; ``1 issue
    found`` is a count). A ``score``, ``score is`` or ``score of`` with no
    colon is read only when its line states nothing else: an optional lead
    (``yes``, ``no``, ``overall``, ``final``, ``in summary``, ``a``, ``an``,
    ``the``, ``my``, ``our``, ``your``, ``his``, ``her``, ``its``, ``their``,
    with their punctuation and Markdown marks), the label, the number, then
    only closing punctuation or marks (``yes, score 0.2``, ``Overall, the
    score is 0.8.``, ``My score is 0.8.``). With any other text on its line it
    is prose (``No. A score of 1, however, would require a citation.``,
    ``Accuracy score 1, style score 0.6``), not the reply's score. A
    ``score:`` followed by no number (``score: high``) is skipped when another
    statement is read, and otherwise the reply raises ValueError: it used the
    label and gave no score this can read. An explicit label wins over a
    leading yes/no, so a hedged reply such as ``"no, but score: 0.9"`` uses
    the stated number rather than the verdict. Without one, a leading
    ``yes``/``no`` is 1 or 0, then a leading number is the score; a leading
    bare integer followed by text, wrapped or not (``"0 issues found"``,
    ``"(1) The answer..."``), is refused as more likely a count than a score.
    Anything else raises ValueError.
    """
    # Every statement of a score the reply makes is read, and the reply is
    # read when they all agree: a judge that corrects itself states two.
    #
    # JSON is the judge's own only when it is the whole reply (in a code
    # fence or not): then its top-level `score` is the statement, and
    # nothing else in it is read, though its keys and strings may name a
    # scale. Any other `{...}` in a reply quotes someone else's (the
    # candidate's output, the reference), and is neither a statement nor
    # read for labels or scales; a brace block that is the whole reply and
    # not JSON (`{score: 0.6}`) quotes nothing, and is read as text.
    body = _body(reply)
    found = _json_object(body)
    if found is not None:
        statements = [
            _json_statement(v, reply) for k, v in found.items() if _score_key(k)
        ]
        if not statements:
            raise _unparsed(reply, " (its JSON object has no top-level `score`)")
        text, unstated = "", []
        ranges = _Ranges(_json_text(found))
    else:
        text = "\n".join(reply.splitlines())
        if _quotations(body) != [(0, len(body))]:
            text = _put_out(text, _quotations(text))
        # `<score>` elements: one alone on its lines states the one number
        # it holds; one in a line of other text is a quotation.
        statements, text = _elements(text.lower(), reply)
        ranges = _Ranges(text)
        labelled, unstated = _labels(text, reply, ranges)
        statements += labelled
    if statements:
        # A bare number inside a scale the reply names other than 0 to 1 may
        # be a score on that scale: the reply is refused, whatever else it
        # states ("Score (1-10): 8" then "Score: 0.8" too).
        doubted = [s for s in statements if not s.carries and ranges.holds(s.number)]
        if doubted:
            raise _unparsed(
                reply,
                f" (its {doubted[0].number.text} is a bare number in a reply "
                "that names a scale other than 0 to 1, inside that scale)",
            )
        first = statements[0].number
        if not all(_agree(first, s.number) for s in statements[1:]):
            raise ValueError(
                f"judge reply states different scores "
                f"({', '.join(s.number.text for s in statements)}): {reply!r}"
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
    text = text.strip()
    yn = re.match(r"(yes|no)\b", text)  # whole word: "nope"/"yesterday" don't match
    if yn:
        return 1.0 if yn.group(1) == "yes" else 0.0
    found = _scan(text, 0, reply)  # "**0.8**" and "(0.8)" too
    if found.token is None:
        raise _unparsed(reply)
    # A leading bare integer followed by prose is far more likely a count
    # ("0 issues found...", "3 reasons...", "1. The answer...") than a score;
    # scoring it would be silently, maximally wrong. Only a decimal, an
    # exponent, a fraction, a percent, or a reply that IS the number is
    # unambiguous, wrapped or not: "(1) The answer..." is a numbered list.
    # Checked first: "1 of 5" is a count before it is a rank.
    if found.bare and _a_count(text, found.token.end(), _opening(text, 0)[1]):
        raise _unparsed(
            reply, " (a leading bare integer with trailing text is ambiguous)"
        )
    if found.why:
        raise _unparsed(reply, f" (it opens with {text[:20]!r}, {found.why})")
    if not found.carries and ranges.holds(found.number):
        raise _unparsed(
            reply,
            f" (it opens with {found.number.text}, a bare number in a reply that "
            "names a scale other than 0 to 1, inside that scale)",
        )
    return _in_range(found.number, reply)


def _agree(a: _Number, b: _Number) -> bool:
    """Whether two statements state one score: the same value, or the same
    float in [0, 1], as a JSON float and the fraction it rounds
    ("0.3333333333333333" and "1/3") do."""
    return a.same(b) or (a.score() is not None and a.score() == b.score())


class _Statement(NamedTuple):
    """A score the reply states: its number, and whether it carries its own
    scale (a fraction or a percent), which no scale the reply names puts in
    doubt."""

    number: _Number
    carries: bool


class _JsonNumber(str):
    """A number in a JSON reply, as written, read exactly by the grammar
    rather than through a float."""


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
# A reply in a code fence: three backticks, an optional language tag
# ("json"), then the reply and the closing backticks.
_FENCE = re.compile(r"```[^\s`]*\s(.*?)```", re.S)
# The line breaks str.splitlines() reads that JSON does not, by code point:
# read as a space, which JSON takes between tokens ('{"score": 0.3,\u2028
# "reason": ...}') and a string may hold (its other keys are not read).
_JSON_BREAKS = dict.fromkeys((0x0B, 0x0C, 0x1C, 0x1D, 0x1E, 0x85, 0x2028, 0x2029), " ")


def _body(reply: str) -> str:
    """The reply as JSON would be read from it: stripped, out of a code
    fence, and with the line breaks JSON does not take as whitespace read
    as spaces. JSON is so read leniently about line breaks, as json's
    ``strict=False`` is about control characters in strings: a Unicode
    line separator, a form feed or a vertical tab, between tokens or in a
    string, is a space (a string's text is not read)."""
    text = reply.strip().translate(_JSON_BREAKS)
    if (fence := _FENCE.fullmatch(text)) is not None:
        text = fence[1].strip()
    return text


def _json_object(body: str) -> dict[str, Any] | None:
    """``body`` (`_body`) as a JSON object, when it is one, whole; else
    None. One decode of the whole text: a JSON object inside other text is
    a quotation (`_quotations`), so none is looked for there."""
    if not body.startswith("{"):
        return None
    try:
        found = _DECODER.decode(body)
    except (ValueError, RecursionError):
        return None
    return found if isinstance(found, dict) else None


def _json_text(found: dict[str, Any]) -> str:
    """A JSON reply's keys and values, at any depth, as lines of text
    (``scale: 1-10``, a key's underscores as spaces, a list of numbers as
    ``[1, 10]``), lowercased: the text its scales are named in, as a
    reply's prose names them (``{"score": 1, "scale": "1-10"}`` names a
    1-10 scale, as ``Scale used: 1-10`` does)."""
    lines: list[str] = []
    todo: list[tuple[str, Any]] = [("", found)]
    while todo:
        key, item = todo.pop()
        if isinstance(item, dict):
            todo += reversed([(k.replace("_", " "), v) for k, v in item.items()])
        elif (
            isinstance(item, list)
            and item
            and all(type(v) is _JsonNumber for v in item)
        ):
            lines.append(f"{key}: [{', '.join(item)}]")
        elif isinstance(item, list):
            todo += reversed([(key, v) for v in item])
        elif isinstance(item, str):  # a string, or a number as written
            lines.append(f"{key}: {item}")
    return "\n".join("\n".join(lines).splitlines()).lower()


def _quotations(text: str) -> list[tuple[int, int]]:
    """Where each ``{...}`` in ``text`` is (braces counted, so a nested one
    is part of the outer): a JSON object, a dict or a code block inside a
    reply quotes something (the candidate's output, the reference), and
    what it holds is no statement of the judge's ('No. The prediction
    {"label": "POSITIVE", "score": 0.99} is wrong.' reads 0.0). A ``{``
    never closed quotes nothing."""
    spans: list[tuple[int, int]] = []  # the quotations closed so far
    opened: list[int] = []
    for m in re.finditer("[{}]", text):
        if m[0] == "{":
            opened.append(m.start())
        elif opened:
            at = opened.pop()
            while spans and spans[-1][0] > at:  # inside this one
                spans.pop()
            spans.append((at, m.end()))
    return spans


def _put_out(text: str, spans: list[tuple[int, int]]) -> str:
    """``text`` with each quotation in ``spans`` put out as a space, not a
    line break: the text around it stays on its line, so a label with no
    colon after it ('The output was {"x": 1} score 0.4') stays in its line
    of prose rather than opening one."""
    kept, done = [], 0
    for at, end in spans:
        kept += [text[done:at], " "]
        done = end
    kept.append(text[done:])
    return "".join(kept)


def _elements(text: str, reply: str) -> tuple[list[_Statement], str]:
    """The statements of the `<score>` elements in ``text`` that stand
    alone on their lines (nothing but blanks and Markdown marks shares an
    element's first and last line), and ``text`` with every element put
    out. An element in a line of other text quotes something ('No. The
    prediction <score>0.9</score> is wrong.' reads 0.0), as a JSON object
    in prose does, and is neither a statement nor read for labels."""
    lines = _Lines(text)
    stated: list[_Statement] = []
    kept, done = [], 0
    for m in _XML.finditer(text):
        first, last = lines.line(m.start())[0], lines.line(m.end())[1]
        alone = _PAD.fullmatch(text, first, m.start()) and _PAD.fullmatch(
            text, m.end(), last
        )
        if alone:
            stated.append(_lone(m[1], reply))
        # A quotation goes as a space, as a `{...}` does (`_put_out`).
        kept += [text[done : m.start()], "\n" if alone else " "]
        done = m.end()
    kept.append(text[done:])
    return stated, "".join(kept)


def _score_key(key: str) -> bool:
    """Whether a top-level JSON key names the score: `score` in any case
    ("Score", "SCORE"), as a label does, and no other name ("accuracy_score"
    is a sub-score, and a `score` nested in another key scores a part).
    ASCII only, so no other letter folds into it."""
    return key.isascii() and key.lower() == "score"


def _json_statement(value: Any, reply: str) -> _Statement:
    """A JSON `score` value as a statement: a number, read exactly, or text
    holding one number; anything else is refused."""
    if value is _TWICE:
        raise ValueError(f"judge reply states its JSON `score` twice: {reply!r}")
    if isinstance(value, _JsonNumber):
        m = _TOKEN.fullmatch(value.lower())
        if m is None:
            raise _unparsed(reply, f" (its JSON `score` is {value}, not a number)")
        return _Statement(_read(m, reply), m.group(0) != m["num"])
    if isinstance(value, str):
        return _lone(value, reply)
    raise _unparsed(
        reply, f" (its JSON `score` is {json.dumps(value)[:40]}, not a number)"
    )


def _lone(text: str, reply: str) -> _Statement:
    """The one number ``text`` (a `<score>` element's content, a JSON
    string) holds, Markdown marks and a wrapper aside, as a statement; text
    holding anything else is refused. It is not read for labels."""
    text = "\n".join(text.splitlines()).strip().lower()
    found = _scan(text, 0, reply)
    if found.number is None or found.why or not _CLOSING.fullmatch(text, found.end):
        why = found.why or "not one number"
        raise _unparsed(reply, f" (its score {text[:20]!r} is {why})")
    return _Statement(found.number, found.carries)


def _labels(
    text: str, reply: str, ranges: _Ranges
) -> tuple[list[_Statement], list[re.Match]]:
    """The statements the labels in ``text`` make, and the labels with a
    colon (or a heading) that state no number. A label whose number is not
    one number this reads raises; a range a label names before its colon
    joins ``ranges``."""
    lines = _Lines(text)
    stated: list[_Statement] = []
    unstated: list[re.Match] = []  # labels followed by no number
    looked: set[int] = set()  # the lines whose first label was looked at
    for label in _LABEL.finditer(text):
        header = None  # a scale the label names: ("unit"|"other"|"out", ...)
        heading = alone = False
        if label["colon"] is not None:  # a label whatever follows it
            if label["scale"] is not None:
                header = _header_scale(label["scale"])
                if header is None:  # "Sub-score (accuracy):" names no scale
                    continue
                if header[0] == "other":
                    ranges.add(header[1], header[2])
            at = _SPACED.match(text, label.end()).end()
        elif "\n" in label.group(0):
            continue
        else:
            # Only a line's first label can open it, and only within its
            # first 80 characters: each line is looked at once, so a line of
            # many labels stays linear.
            line, line_end = lines.line(label.start())
            if line in looked or label.start() - line > 80:
                continue
            looked.add(line)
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
        found = _scan(text, at, reply)
        if alone and (
            found.token is None
            or not _CLOSING.fullmatch(text, found.end, lines.line(at)[1])
        ):
            continue  # its line goes on: "a score of 1, however, would ..."
        why = found.why
        if (
            not why
            and heading
            and found.bare
            and not _CLAUSE_END.match(text, found.end)
        ):
            # As a leading number: "## Score" then "1 issue found; ...".
            why = "a bare integer with text after it, more likely a count"
        if not why and header is not None and header[0] == "out" and found.carries:
            why = "a number with a scale of its own under a header that gives one"
        if why:
            raise _unparsed(
                reply,
                f" (its `{label.group(0).strip()}` is followed by "
                f"{text[at : at + 20]!r}, {why})",
            )
        number, carries = found.number, found.carries
        if header is not None and header[0] == "out":  # its header's scale
            number, carries = _out_of(number, header[1], reply), True
        stated.append(_Statement(number, carries))
    return stated, unstated


def _bare_int(m: re.Match) -> bool:
    """Whether ``m`` is a bare integer: no point but a final one, no
    exponent, fraction or percent."""
    return (
        m.group(0) == m["num"]
        and re.fullmatch(rf"{_SIGN}?\d+\.?", m["num"]) is not None
    )


def _a_count(text: str, end: int, close: str | None) -> bool:
    """Whether the reply's leading bare integer, which ends at ``end``, has
    text after it, its closing wrapper aside: more likely a count ("0 issues
    found", "(1) The answer...") than a score."""
    k = _PAD.match(text, end).end()
    if close is not None and text.startswith(close, k):
        k += 1
    return _TRAILER.fullmatch(text, k) is None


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

    The default `parse` reads every score the reply states, which must all
    agree: the top-level `score` of a reply that is one JSON object, in any
    case (`{"score": 0.7}`, `{"Score": 0.7}`; JSON beside other text is a
    quotation and is not read), a `<score>X</score>` element alone on its
    line (in a line of other text it is a quotation too), and a `score: X`
    label (`final_score:`, a
    fullwidth `score：`, `Score (0-1): X`, `Score out of 10: X`, a `###
    Score` heading and Markdown emphasis such as `**score:** X` count, and
    so do `score is X`, `score of X` and `score X` alone on their line, as
    in `Overall, the score is X.`); else a leading `yes`/`no` (1 or 0), else
    a leading number. `X` may be a
    decimal (`0.8`, `.5`), an exponent (`1e-3`), an N-point scale (`8/10`,
    `8 out of 10`) or a percent (`80%`), in any script's decimal digits,
    wrapped once in quotes or brackets (`"0.8"`, `“0.8”`, `(0.8)`,
    `**(0.8)**`), and must lie in [0, 1]. A reply it cannot read as one
    score raises ValueError rather than guessing: a number that runs on
    into more of one, or that a second number follows (`0,8`, `0.5.3`,
    `0.8 - 0.9`, `1 000`, `0.5, 0.6`, `0.5 x 2`), one on a scale it cannot
    read (`1 of 5`, `1 on a 1-10 scale`, a bare `score: 1` in a reply that
    names a 1-10 scale anywhere, whatever else it states; a 0-1 scale, and a
    score written as `8/10` or `80%`, are read), a `score:`
    followed by no number and no other label that states one (`score:
    high`), or a leading bare integer followed by text (`"0 issues
    found"`)."""

    def metric(output: Any, reference: Any, seed: int = seed) -> float:
        # `seed` defaults to the llm_judge seed; compare_llms overrides it with the
        # per-trial seed so a stochastic judge is tied to (and reproducible per) run.
        prompt = template(rubric, output, reference)
        return parse(judge(prompt, seed))

    return metric

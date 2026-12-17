"""llm_judge: turn a user judge-call into a pointwise metric."""

from __future__ import annotations

import bisect
import json
import re
import unicodedata
from collections.abc import Callable
from fractions import Fraction
from typing import Any

# parse_score reads a judge's reply by a small grammar of five rules, the
# first that applies deciding, and refuses a reply none of them reads whole
# rather than read part of it. The grammar is fixed: each form it once read
# beyond these (labels with no colon, headings, `<score>` elements, quoted
# JSON, equations) brought a new misread with it, review after review.
#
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
# Markdown emphasis or code marks (`*`, `_`, a backtick): none can be part of
# a number. A label may hold them before its colon ("**score**: 0.8"), and a
# value may be wrapped in them ("score: **0.8**").
_MARKS = re.compile("[*_`]+")
_PADDED = rf"(?:[*_`]|{_BLANK})*"  # marks and blanks
_PADDED_MATCH = re.compile(_PADDED)
_BLANKS = re.compile(rf"{_BLANK}*")
_SPACE = re.compile(r"\s*")  # whitespace, line breaks too
# A value may be wrapped once in one of these pairs (brackets, quotes,
# straight or curly), which must then close after it: score: (0.2).
_WRAPS = {'"': '"', "'": "'", "(": ")", "[": "]"}
_WRAPS |= {chr(0x201C): chr(0x201D), chr(0x2018): chr(0x2019)}  # by code point
# Rule 2's label: `score`, not after a letter or digit ("final_score" is
# one, as `_` joins words; "subscore" is not), then marks and blanks, then a
# colon or an equals sign, ASCII or fullwidth. Nothing else is a label: not
# "score of 1" in prose, nor "Score (1-10):", nor a quoted JSON key.
_LABEL = re.compile(rf"(?<![^\W_])score{_PADDED}[:=\uff1a\uff1d]")
# Rule 3's verdict: `yes` or `no`, a whole word, opening the reply after
# optional marks ("**No.**").
_VERDICT = re.compile(r"[*_`]*(yes|no)\b")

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
#   "0.8, 2 minor issues" is a score and a count;
# - by `of` and a number ("1 of 5" may be a rank, "80% of 10" a share: of
#   what?), or by `out of` and no number it reads ("1 out of ten").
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
_OPERATOR_ON = re.compile(rf"{_BLANK}*[x\u00d7*+=\uff1d]{_THEN_NUMBER}")
_OPEN_RANGE = re.compile(rf"(?:[*_`]|{_BLANK})*[{_DASHES}]{_BLANK}*(?:\n|\Z)")
_LISTED = rf"{_BLANK}*[,;]{_BLANK}*{_ANY_SIGN}?{_UNSIGNED}(?:{_BLANK}*[%\uff05])?"
_LINE_END = rf"(?:[.!*_`)\]>\"'\u201d\u2019\u00bb]|{_BLANK})*(?:\n|\Z)"
_LIST_ON = re.compile(rf"{_LISTED}(?:{_LISTED}|{_LINE_END})")
# Two blank runs are never adjacent in a pattern here: with only optional
# items between them, a failed match tries every way of splitting a run of
# blanks between the two, which took seconds for a reply with a number and
# 40,000 spaces, and minutes for 100,000.
_OF_ON = re.compile(rf"{_PADDED}(?:[(,]{_BLANK}*)?of(?![^\W\d_]){_THEN_NUMBER}")
_OUT_OF_ON = re.compile(rf"{_PADDED}(?:[(,]{_BLANK}*)?out{_BLANK}+of(?![^\W\d_])")
# What may follow a leading bare integer that is the whole reply: blanks,
# Markdown marks, and a full stop or an exclamation mark ("1.", "1!").
_TRAILER = re.compile(rf"(?:[.!*_`]|{_BLANK})*")
# A label counts only outside braces: inside them ("No. The candidate wrote
# {score: 0.9}.") it quotes something. Braces are counted outside code (a
# run of backticks to the next run of as many: an inline span or a fence),
# and an escaped one (LaTeX's `\{`) is not counted, so a stray brace in
# code ("`function f() {`") or in math leaves the labels after it read.
_TICKS = re.compile("`+")
_BRACES = re.compile(r"\\[{}]|[{}]")
# The mention check: forms of a score that no rule reads, and that the
# reply's score must not contradict (`_mentions`): the word `score` with a
# number after it on its line, not as a label; a `<score>` element; a
# Markdown heading that ends in `score` over a line that opens with a
# number; a label inside braces.
_WORD = re.compile(r"(?<![^\W_])score(?![^\W\d_])")
_AHEAD = re.compile(rf"{_ANY_SIGN}?[.{_POINTS}]?\d")
_XML = re.compile(r"<score\s*>(.{0,1000}?)</score\s*>", re.S)

# The scale rule: a reply that names a scale with numbers other than 0 to 1
# may give its score on that scale, so a bare number inside the range is
# refused. The numbers a scale is stated with, before `scale` or after it:
# a range ("a 1-10 scale", "a 1 to 10 scale", "a [0, 1] scale", "a scale
# from 1 to 10", "scale: 1-10"), or its top where a word says it is one ("a
# 10-point scale", "a scale of 10"), read as 1 to the top; or a range
# before a label's colon ("Score (1-10):"). A number alone beside the word
# ("would scale 10x", "2 scale issues") states none, and a range of exactly
# 0 to 1 (its ends are checked by value) is the scale a score is read on.
_SCALE = re.compile(r"\bscale\b")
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
    # A word before the colon of its range: "Scale used: 1-10".
    re.compile(rf"scale{_BLANK}+[^\W\d_]+{_BLANK}*:{_BLANK}*{_RANGED}"),
)
_HEADER = re.compile(
    rf"(?<![^\W_])score{_PADDED}[(\[]{_BLANK}*(?P<lo>{_NUM}){_TO}(?P<hi>{_NUM})"
    rf"{_BLANK}*[)\]]{_PADDED}[:=\uff1a\uff1d]"
)
# A JSON key and string read as prose for the scale rule: a quote or an
# underscore as a blank, so '"rating_scale": "1-10"' names a 1-10 scale.
_AS_BLANKS = str.maketrans('"_', "  ")


def _digit_at(text: str, i: int) -> bool:
    return i < len(text) and text[i].isdigit()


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


def _starts_number(text: str, i: int) -> bool:
    """Whether ``text`` at ``i`` is a digit, or a sign or a point and a
    digit, or both (`-.5`)."""
    i += text[i : i + 1] in tuple(_SIGNS)
    i += text[i : i + 1] in (".", *_POINTS)
    return _digit_at(text, i)


def _refused(text: str, j: int) -> str:
    """Why the number that ends (with its wrapper, if any) at ``j`` is not
    one number this reads; ``""`` when it is."""
    if _runs_on(text, j):
        return "not one number"
    if _then_digit(_OF_ON, text, j):
        return (
            "a number with `of` and a number after it: a rank or a share, not a score"
        )
    if _OUT_OF_ON.match(text, j):
        return "a number with `out of` after it and no number this reads"
    return ""


def _ends(lo: str, hi: str) -> bool:
    """Whether a range written ``lo`` to ``hi`` is exactly 0 to 1."""
    (low, _), (high, e) = _decimal(lo), _decimal(hi)
    return low == 0 and high * Fraction(10) ** e == 1


def _value(text: str) -> Fraction:
    """A scale's end, `_NUM`, as its exact value."""
    q, e = _decimal(text)
    return q * Fraction(10) ** e


class _Ranges:
    """The ranges of the scales a reply names other than 0 to 1 (`_STATED`,
    `_HEADER`). Found once per reply, from a bounded window around each
    `scale`, and merged into sorted, disjoint ranges that a number is looked
    up in by bisection, so the reading stays linear however many ranges and
    statements the reply holds."""

    __slots__ = ("his", "los")

    def __init__(self, text: str) -> None:
        ranges: list[tuple[Fraction, Fraction]] = []
        before, kind, *after = _STATED
        for word in _SCALE.finditer(text):
            k = word.start()
            stated = [before.search(text, max(0, k - 60), k)]
            stated += [kind.search(text, max(0, k - 60), k)]
            stated += [pattern.match(text, k) for pattern in after]
            stated = [m for m in stated if m is not None]
            if any(m["hi"] is not None and _ends(m["lo"], m["hi"]) for m in stated):
                continue  # a 0-1 scale
            ranges += [_range(m["lo"], m["hi"]) for m in stated]
        for m in _HEADER.finditer(text):
            if not _ends(m["lo"], m["hi"]):
                ranges.append(_range(m["lo"], m["hi"]))
        # Merged, so that a lookup is one bisection: walking every range for
        # every statement took time quadratic in the reply's length.
        merged: list[list[Fraction]] = []
        for lo, hi in sorted(ranges):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        self.los = [lo for lo, _ in merged]
        self.his = [hi for _, hi in merged]

    def holds(self, number: _Number) -> bool:
        """Whether ``number`` lies inside a scale named other than 0 to 1.
        A number of a vast exponent lies inside none (and is outside [0, 1]
        besides, so refused there)."""
        if not self.los or abs(number.e) > 400:
            return False
        value = number.q * Fraction(10) ** number.e
        i = bisect.bisect_right(self.los, value) - 1
        return i >= 0 and value <= self.his[i]


def _range(lo: str, hi: str | None) -> tuple[Fraction, Fraction]:
    """The scale ``lo`` to ``hi``, or 1 to ``lo`` when ``hi`` is None."""
    low = _value(lo)
    high = _value(hi) if hi is not None else None
    if high is None:  # a top alone
        low, high = min(Fraction(1), low), low
    return min(low, high), max(low, high)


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


def _carries(m: re.Match) -> bool:
    """Whether a number states its own scale (`8/10`, `8 out of 10`, `80%`),
    which no scale the reply names puts in doubt."""
    return m.group(0) != m["num"]


def _bare_int(m: re.Match) -> bool:
    """Whether ``m`` is a bare integer: no point but a final one, no
    exponent, fraction or percent."""
    return (
        m.group(0) == m["num"]
        and re.fullmatch(rf"{_SIGN}?\d+\.?", m["num"]) is not None
    )


def _unparsed(reply: str, why: str = "") -> ValueError:
    return ValueError(
        f"could not parse a score from judge reply: {reply!r}{why}. A reply is "
        "read as a JSON object with a top-level `score`, else as `score: X` "
        "labels (all equal), else by a leading `yes` (1) or `no` (0), else by "
        "a leading number; X is a number from 0 to 1, a fraction (`8/10`) or a "
        "percent (`80%`). Have the judge reply in one of these, or pass "
        "llm_judge a `parse=` that reads its replies."
    )


def parse_score(reply: str) -> float:
    """Extract a [0, 1] score from a judge reply by a small, fixed grammar.

    The reply is stripped and its line breaks (CR LF, CR, U+2028, ...) read
    as line feeds. The first of these rules that applies decides:

    1. **JSON.** The whole reply, optionally in one code fence (three
       backticks, or three and ``json``, on the line before it, and three
       on the line after), is one JSON object, read as ``json.loads`` with
       ``strict=False`` does. A top-level key equal to ``score``
       ignoring case (``Score``, ``SCORE``; not ``accuracy_score``, nor a
       ``score`` nested in another key) holds a JSON number, or a string
       the number grammar reads whole (``"8/10"``): that is the score. Two
       such keys must agree, as labels do; a key stated twice, or a JSON
       object with no such key, is refused.
    2. **Labels.** A label is ``score`` not preceded by a letter or digit
       (``final_score:`` counts; ``subscore:`` and ``score of`` do not),
       then optional ``*``, ``_`` or backtick marks and blanks, then ``:``,
       ``=`` or their fullwidth forms. Its value, after whitespace, is a
       number by the grammar, optionally wrapped once in ``()``, ``[]``,
       quotes (straight or curly) or the same run of marks on both sides
       (``score: **0.8**``). A label counts only outside braces (counted
       outside backtick code and fences, an escaped ``\\{`` not counted):
       inside them (``{score: 0.6}``) it is a mention, below, and an
       unclosed ``{`` makes every label after it one. A label whose value
       is not one readable number refuses the reply; labels that agree
       (the same value, or the same float) give the score, and labels that
       differ are refused.
    3. **Verdict.** The first word, after optional marks, is ``yes`` or
       ``no``, a whole word: 1.0 or 0.0, whatever follows unless it
       mentions a score (below).
    4. **Leading number.** The reply opens with a number by the grammar:
       that is the score. A bare integer followed by more text is refused
       as more likely a count (``"0 issues found"``).
    5. Anything else is refused.

    A number is an optional sign (``+``, ``-``, U+2212), digits with an
    optional point or a point then digits (any script's decimal digits), and
    an optional exponent (``1e-3``), then optionally ``/N``, ``%`` or ``out of
    N``, blanks allowed around each, which is divided out. It is read exactly,
    and refused, never read in part, when it runs on: when it is followed by
    characters other than whitespace and then a digit (``0,8``, ``0.5.3``, a
    superscript), by an ``e`` and a sign or a digit, by blanks and a number
    (``0.5 0.9``), by a range (a dash, ``to`` or ``or`` and a number, or a
    dash that ends its line), by a list (``,`` or ``;`` and a number that ends
    its line or another such pair follows), by an operator (``x``, a
    multiplication sign, ``*``, ``+``, ``=``) and a number, or by ``of`` and a
    number (``1 of 5``) or ``out of`` and none it reads. It must lie in [0,
    1].

    The scale rule: a reply that names a range other than 0 to 1 (``a 1-10
    scale``, ``a 1 to 10 scale``, ``a scale of 10``, ``a scale from 1 to
    10``, ``scale: 1-10``, ``Score (1-10):``; a JSON key or string counts)
    may give its score on that scale, so a score with no ``/N``, ``%`` or
    ``out of N`` that lies inside the range is refused (``score: 1``
    beside ``a 1-10 scale``); ``0.8`` there, or ``8/10``, is read.

    A reply read by its verdict or leading number is refused if it mentions
    a score in any other form. One read by its labels is refused unless
    every mention states the score read. A mention is the word ``score``
    with a number after it on its line, not as a label (``score 0.9``, ``a
    score of 1``, ``the score is 0.8``, ``Score (1-10): 2``); a ``<score>``
    element; a Markdown heading that ends in ``score`` over a line that
    opens with a number; or a label inside braces. Its number is read by
    the same grammar, and one that does not read (``(1-10)``) states no
    score. So ``Yes. A score of 0 would be wrong.`` and ``Yes. I give it a
    score of 1.`` are refused, as is ``Score: 0.4`` then ``Overall, the
    score is 0.9.``, while ``Score: 0.8`` then ``the score is 0.8.`` reads
    0.8. A whole JSON reply (rule 1) is not checked.

    Any refusal raises ValueError, and its message gives these formats. A
    reply that is not text (``None``, which a judge API can give for a
    refused or empty completion; ``bytes``) is refused so too.
    """
    if not isinstance(reply, str):
        # Refused as any reply this cannot read, not with the AttributeError
        # or TypeError its string methods raised, which a caller retrying on
        # ValueError did not catch.
        raise _unparsed(
            reply, f" (a reply is text, and this is a {type(reply).__name__})"
        )
    text = "\n".join(reply.strip().splitlines())
    found = _json_object(text)
    if found is not None:  # 1. JSON
        values = [v for k, v in found.items() if _score_key(k)]
        if not values:
            raise _unparsed(reply, " (its JSON object has no top-level `score`)")
        return _decide([_json_number(v, reply) for v in values], text, reply)
    text = text.lower()
    found_labels = list(_LABEL.finditer(text))
    depths = _depths(text, [m.start() for m in found_labels])
    labels = [m for m, d in zip(found_labels, depths, strict=True) if d == 0]
    inner = [m for m, d in zip(found_labels, depths, strict=True) if d > 0]
    if labels:  # 2. Labels
        stated = [_labelled(text, m, reply) for m in labels]
        score = _decide(stated, text, reply)
        read, rule = stated[0][0], "labels"
    elif yn := _VERDICT.match(text):  # 3. Verdict
        score, read, rule = (1.0 if yn[1] == "yes" else 0.0), None, "verdict"
    else:
        m = _TOKEN.match(text)  # 4. Leading number
        if m is None:
            raise _unparsed(reply)  # 5.
        if _bare_int(m) and _TRAILER.fullmatch(text, m.end()) is None:
            # "0 issues found", "3 reasons...", "1. The answer...": a count,
            # and reading it as a score would be silently, maximally wrong.
            raise _unparsed(
                reply,
                " (a leading bare integer with text after it, more likely a count)",
            )
        if why := _refused(text, m.end()):
            raise _unparsed(reply, f" (it opens with {m.group(0)!r}, {why})")
        score = _decide([(_read(m, reply), _carries(m))], text, reply)
        read, rule = None, "leading number"
    # The mention check, refuse-only: a score the reply also mentions in a
    # form no rule reads may be the one it meant ("Yes.\n### Score\n0", a
    # retraction in a `<score>` element, a quoted "{score: 0.9}"). Beside a
    # verdict or a leading number any mention refuses the reply; beside
    # labels, one that does not state their score (or that does not read).
    mentions = _mentions(text, inner)
    if mentions and (
        read is None or any(n is None or not _agree(read, n) for n in mentions)
    ):
        raise _unparsed(
            reply,
            f" (it mentions a score in another form, which a reply read by its "
            f"{rule} may not)"
            if read is None
            else " (it mentions a score in another form, beside its labels, that "
            "it does not state as the score read)",
        )
    return score


def _depths(text: str, positions: list[int]) -> list[int]:
    """The brace depth at each of ``positions`` (ascending): braces counted
    outside code spans and fences, an escaped one not counted, a closing
    one with none open ignored. One pass over the text."""
    runs = [m.span() for m in _TICKS.finditer(text)]
    by_length: dict[int, list[int]] = {}
    for i, (a, b) in enumerate(runs):
        by_length.setdefault(b - a, []).append(i)
    code: list[tuple[int, int]] = []
    i = 0
    while i < len(runs):  # a run of backticks closes at the next as long
        same = by_length[runs[i][1] - runs[i][0]]
        k = bisect.bisect_right(same, i)
        if k < len(same):
            code.append((runs[i][0], runs[same[k]][1]))
            i = same[k] + 1
        else:
            i += 1  # a run never closed is text
    steps: list[tuple[int, int]] = []
    c = 0
    for m in _BRACES.finditer(text):
        if len(m[0]) == 2:
            continue  # escaped
        while c < len(code) and code[c][1] <= m.start():
            c += 1
        if c < len(code) and code[c][0] <= m.start():
            continue  # in code
        steps.append((m.start(), 1 if m[0] == "{" else -1))
    depths, depth, k = [], 0, 0
    for at in positions:
        while k < len(steps) and steps[k][0] < at:
            depth = max(0, depth + steps[k][1])
            k += 1
        depths.append(depth)
    return depths


def _mentions(text: str, inner: list[re.Match]) -> list[_Number | None]:
    """The numbers of the score's mentions in ``text`` that no rule reads,
    None for one whose number does not read (that None alone for a label
    inside braces): each label inside braces (``inner``), each `<score>`
    element, the word `score` with a number after it on its line (not as
    a label), and a heading that ends in `score` over a line that opens
    with a number. One pass over the text.

    Every error a read raises here is discarded (the mention is None), so
    none is given the reply to quote: a message holding the whole reply,
    built for each of many mentions, took time quadratic in its length."""
    found: list[_Number | None] = []
    for label in inner:
        try:
            found.append(_labelled(text, label, "")[0])
        except ValueError:
            # A mention that does not read refuses the reply whatever else it
            # holds, so the rest need not be read.
            return [None]
    for element in _XML.finditer(text):
        found.append(_number_at(element[1].strip().strip("*_`").strip(), 0))
    # The first number after a word on its line is found, and read, once per
    # run of words with no number between them: a line of many words is one
    # search, and one read of what follows the number (reading it again for
    # each word before it took quadratic time).
    line_end, ahead, hit = -1, -1, False
    number: _Number | None = None
    for word in _WORD.finditer(text):
        at = word.start()
        if text[max(0, at - 2) : at].endswith(("<", "</")) or _LABEL.match(text, at):
            continue  # a `<score>` tag, or a label
        if at > line_end:
            line_end = text.find("\n", at) % (len(text) + 1)
        if ahead < word.end():
            n = _AHEAD.search(text, word.end(), line_end)
            ahead, hit = (n.start(), True) if n else (line_end, False)
            if hit:
                number = _number_at(text, ahead)
        if hit:
            found.append(number)
    lines = text.split("\n")
    for line, after in zip(lines, lines[1:], strict=False):
        head = line.rstrip(" \t*_`")
        if (
            line.startswith("#")
            and head.endswith("score")
            and _WORD.match(head, len(head) - 5)
        ):
            at = _PADDED_MATCH.match(after).end()
            if _starts_number(after, at):
                found.append(_number_at(after, at))
    return found


def _number_at(text: str, at: int) -> _Number | None:
    """The number at ``at``, read whole, or None when none is."""
    m = _TOKEN.match(text, at)
    if m is None or _refused(text, m.end()):
        return None
    try:
        return _read(m, "")  # no reply to quote: the error is discarded
    except ValueError:  # a zero denominator, or more digits than int() reads
        return None


def _decide(stated: list[tuple[_Number, bool]], text: str, reply: str) -> float:
    """The score the numbers a reply states give: each passes the scale
    rule, and all agree, exactly or as the same float ("0.3333333333333333"
    and "1/3"); the score must lie in [0, 1]."""
    ranges = _Ranges(text.lower().translate(_AS_BLANKS))
    for number, carries in stated:
        if not carries and ranges.holds(number):
            raise _unparsed(
                reply,
                f" (its {number.text} is a bare number inside a scale the reply "
                "names other than 0 to 1)",
            )
    first = stated[0][0]
    if not all(_agree(first, number) for number, _ in stated[1:]):
        raise ValueError(
            f"judge reply states different scores "
            f"({', '.join(number.text for number, _ in stated)}): {reply!r}"
        )
    return _in_range(first, reply)


def _agree(a: _Number, b: _Number) -> bool:
    """Whether two statements state one score: the same value, or the same
    float in [0, 1]."""
    return a.same(b) or (a.score() is not None and a.score() == b.score())


def _in_range(n: _Number, reply: str) -> float:
    score = n.score()
    if score is None:
        raise ValueError(
            f"judge returned a score of {n.text}, outside [0, 1] "
            f"(reply: {reply!r}). Use a 0-1 rubric, or pass a custom `parse` "
            "that rescales (e.g. a 1-10 scale)."
        )
    return score


def _labelled(text: str, label: re.Match, reply: str) -> tuple[_Number, bool]:
    """A label's value (rule 2): one number, wrapped once or not."""
    at = _SPACE.match(text, label.end()).end()
    close = None
    i = at
    if (marks := _MARKS.match(text, at)) is not None:
        close, i = marks.group(0), marks.end()
    elif (close := _WRAPS.get(text[at : at + 1])) is not None:
        i = _BLANKS.match(text, at + 1).end()
    m = _TOKEN.match(text, i)
    why = "not a number" if m is None else _refused(text, m.end())
    if m is not None and not why and close is not None:
        end = _BLANKS.match(text, m.end()).end()
        if not text.startswith(close, end):
            why = f"not one number closed by {close!r}"
        else:
            why = _refused(text, end + len(close))
    if m is None or why:
        raise _unparsed(
            reply,
            f" (its `{label.group(0).strip()}` is followed by "
            f"{text[at : at + 20]!r}, {why})",
        )
    return _read(m, reply), _carries(m)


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


# strict=False: a line break normalised to "\n" inside a JSON string (from a
# U+2028 there) is a control character strict JSON refuses.
_DECODER = json.JSONDecoder(
    object_pairs_hook=_pairs,
    parse_int=_JsonNumber,
    parse_float=_JsonNumber,
    parse_constant=_JsonNumber,  # NaN and the infinities, refused below
    strict=False,
)
# A reply in a code fence: three backticks, optionally `json`, a line break,
# the reply, a line break and three backticks.
_FENCE = re.compile(r"```(?:json)?[ \t]*\n(.*)\n[ \t]*```", re.S | re.I)


def _json_object(text: str) -> dict[str, Any] | None:
    """The reply as one JSON object (rule 1), in a code fence or not; None
    when it is not one, whole."""
    if (fence := _FENCE.fullmatch(text)) is not None:
        text = fence[1]
    if not text.lstrip().startswith("{"):
        return None
    try:
        found = _DECODER.decode(text)
    except (ValueError, RecursionError):
        return None
    return found if isinstance(found, dict) else None


def _score_key(key: str) -> bool:
    """Whether a top-level JSON key names the score: `score` in any case,
    as a label does, and no other name. ASCII only, so no other letter
    folds into it."""
    return key.isascii() and key.lower() == "score"


def _json_number(value: Any, reply: str) -> tuple[_Number, bool]:
    """A JSON `score`: a number, read exactly, or a string the number
    grammar reads whole; anything else is refused."""
    if value is _TWICE:
        raise ValueError(f"judge reply states its JSON `score` twice: {reply!r}")
    if isinstance(value, str):  # a string, or a JSON number as written
        m = _TOKEN.fullmatch(value.strip().lower())
        if m is not None:
            return _read(m, reply), _carries(m)
    raise _unparsed(
        reply, f" (its JSON `score` is {json.dumps(value)[:40]}, not one number)"
    )


def default_template(rubric: str, output: Any, reference: Any) -> str:
    ref = "" if reference is None else f"\nReference answer:\n{reference}\n"
    return (
        f"{rubric}\n\nCandidate answer:\n{output}\n{ref}\n"
        "Reply with `yes` or `no`, or `score: <a number from 0 to 1>`. A reply "
        "read by its verdict or leading number is refused if it mentions a score "
        "in any other form. One read by its labels is refused unless every "
        "mention states the score read."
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

    The default template asks for `yes` or `no`, or `score: <a number from 0
    to 1>`. The default `parse` (`parse_score`) reads the reply by the first
    of these rules that applies: a reply that is one JSON object (in a code
    fence or not) by its top-level `score` key; else its `score: X` labels
    (`final_score:` and `**score**:` count; they must agree); else a first
    word `yes` (1) or `no` (0); else a leading number, a bare integer followed
    by text being refused as a count. `X` is a number from 0 to 1 (`0.8`,
    `.5`, `1e-3`), a fraction (`8/10`, `8 out of 10`) or a percent (`80%`),
    optionally wrapped once in brackets, quotes or Markdown marks. A reply it
    cannot read as one score raises ValueError rather than guessing: a number
    that runs on (`0,8`, `0.5.3`), opens a range, list or operation (`0.8 -
    0.9`, `0.5, 0.6`, `0.5 x 2`), or lies outside [0, 1], a label with no
    number (`score: high`), labels that differ, or a bare score inside a scale
    the reply names other than 0 to 1 (`score: 1` beside `a 1-10 scale`). A
    label inside braces is not read. A reply read by its verdict or leading
    number is refused if it mentions a score in any other form. One read by
    its labels is refused unless every mention states the score read. Pass
    `parse=` for another reply format or scale.

    The metric also takes `seed=`, which it passes to `judge` in place of the
    `seed` given here: pass each trial's seed when you score a run,
    `metric(output, reference, seed=seed)`, so a stochastic judge is tied to,
    and reproducible per, the trial."""

    def metric(output: Any, reference: Any, seed: int = seed) -> float:
        # `seed` defaults to the llm_judge seed; the caller passes the trial's
        # seed (compare_llms did), so a stochastic judge is tied to (and
        # reproducible per) run.
        prompt = template(rubric, output, reference)
        return parse(judge(prompt, seed))

    return metric

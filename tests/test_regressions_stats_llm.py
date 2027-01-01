# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs of the LLM evaluation layer.

``mushin.llm``'s ``parse_score`` and the Inspect AI adapter in
``examples/inspect_ai_compare.py``, which feeds ``compare_scores``. Each test
quantifies over the inputs its bug lived in and pins the reported input with
``@example``.
"""

from __future__ import annotations

import random
import re
import string
import sys
import time
import types
import unicodedata
from fractions import Fraction

import inspect_ai_compare as adapter
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from mushin.llm._judge import parse_score

# --- parse_score --------------------------------------------------------------

# Prose after the number: it starts with a letter other than `e` (so it
# cannot extend the number into a decimal, a fraction or an exponent) and
# never states a `score:` itself.
_PROSE = st.builds(
    str.__add__,
    st.text(
        string.ascii_letters.replace("e", "").replace("E", ""), min_size=1, max_size=1
    ),
    st.text(string.printable, max_size=30),
).filter(lambda t: "score" not in t.lower())
_SEPARATOR = st.sampled_from(["", " ", "  ", ", ", ": ", " - ", "\n", "\t"])


@settings(deadline=None)
@given(
    k=st.integers(0, 10**6),
    sep=_SEPARATOR,
    prose=_PROSE,
    tail=st.sampled_from(["", ".", "!", " ", " .", "!!"]),
    pad=st.sampled_from(["", " ", "\n"]),
)
@example(k=0, sep=" ", prose="issues found, excellent", tail="", pad="")
@example(k=3, sep=" ", prose="reasons it is wrong", tail="", pad="")
def test_a_leading_bare_integer_is_a_score_only_when_nothing_follows_it(
    k, sep, prose, tail, pad
):
    """A judge reply that opens with a bare integer followed by prose is
    refused (it is far more likely a count than a score); the
    integer on its own, trailing punctuation aside, is read as the score.

    Regression: 0.9.0 (78e8386, #109): `parse_score` read "0 issues found,
    excellent" as a score of 0.0."""
    with pytest.raises(ValueError, match="more likely a count"):
        parse_score(f"{pad}{k}{sep}{prose}")
    alone = f"{pad}{k}{tail}{pad}"
    if k <= 1:
        assert parse_score(alone) == float(k)
    else:
        with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
            parse_score(alone)


_POINTS = st.integers(0, 6)


def _decimal(n: int, k: int, draw) -> str:
    """``n / 10**k`` written as a decimal, in one of the ways a judge may."""
    digits = str(n).rjust(k + 1, "0")
    whole, part = digits[: len(digits) - k], digits[len(digits) - k :]
    part += "0" * draw(st.integers(0, 2))  # trailing zeros: 0.250
    if not part:
        return whole + draw(st.sampled_from(["", ".", ".0"]))
    if whole == "0" and draw(st.booleans()):
        return "." + part  # .25
    return f"{whole}.{part}"


@st.composite
def _written(draw):
    """``(value, text, bare)``: a value in [0, 1], as a Fraction, written in
    one of the notations a judge reply may use, and whether that text is a
    bare integer (which a leading position refuses before prose)."""
    notation = draw(st.sampled_from(["decimal", "exponent", "scale", "percent"]))
    k = draw(_POINTS)
    if notation == "scale":
        q = draw(st.integers(1, 20))
        p = draw(st.integers(0, q))
        c = draw(st.integers(1, 5))  # 8/10 as written, not reduced
        blank = draw(st.sampled_from(["", *_BLANKS]))
        over = draw(
            st.sampled_from(
                [f"{blank}/{blank}", f"{blank}\uff0f{blank}", " out of ", " (out of "]
            )
        )
        close = ")" if over.endswith("(out of ") else ""
        return Fraction(p, q), f"{p * c}{over}{q * c}{close}", False
    if notation == "percent":
        n = draw(st.integers(0, 100 * 10**k))
        blank = draw(st.sampled_from(["", *_BLANKS]))
        sign = draw(
            st.sampled_from(["%", "\uff05", "percent", " percent", " per cent"])
        )
        value = Fraction(n, 100 * 10**k)
        return value, _decimal(n, k, draw) + blank + sign, False
    n = draw(st.integers(0, 10**k))
    value = Fraction(n, 10**k)
    if notation == "exponent":
        t = draw(st.integers(0, 3))  # the mantissa n / 10**t, times 10**(t - k)
        exp = t - k
        sign = "+" if exp >= 0 and draw(st.booleans()) else ""
        e = draw(st.sampled_from(["e", "E"]))
        return value, f"{_decimal(n, t, draw)}{e}{sign}{exp}", False
    text = _decimal(n, k, draw)
    if draw(st.booleans()):
        text = ("-" if n == 0 and draw(st.booleans()) else "+") + text  # -0 is 0
    return value, text, "." not in text.rstrip(".")


# A blank: Unicode horizontal whitespace (category Zs) and a tab.
_BLANKS = [" ", "\t", "\u00a0", "\u2009", "\u202f", "\u3000"]
# Unicode decimal digits a judge may write: ASCII, fullwidth, Arabic-Indic,
# Devanagari, each script's zero (the nine digits after it are 1 to 9).
_ZEROS = ["0", "\uff10", "\u0660", "\u0966"]


@st.composite
def _in_any_script(draw):
    """`_written`, as a judge writing in another script or in fullwidth
    forms may write it: its digits in one script, a point between two
    digits as a fullwidth full stop or an Arabic decimal separator, a minus
    sign before a digit as U+2212 or a fullwidth hyphen-minus, a plus sign
    as a fullwidth one."""
    value, text, bare = draw(_written())
    zero = ord(draw(st.sampled_from(_ZEROS)))
    out = [chr(zero + int(c)) if c in "0123456789" else c for c in text]
    for i, c in enumerate(text):
        between = (
            0 < i < len(text) - 1 and text[i - 1].isdigit() and text[i + 1].isdigit()
        )
        if c == "." and between:
            out[i] = draw(st.sampled_from([".", "\uff0e", "\u066b"]))
        elif c == "-" and text[i + 1 : i + 2].isdigit():
            out[i] = draw(st.sampled_from(["-", "\u2212", "\uff0d"]))
        elif c == "+" and text[i + 1 : i + 2].isdigit():
            out[i] = draw(st.sampled_from(["+", "\uff0b"]))
    return value, "".join(out), bare


# Reply shapes around one written score `{x}`: the score stated with a label,
# or the reply opening with it.
_LABELLED = [
    "score: {x}",
    "Score = {x}",
    "SCORE:{x}",
    "score : {x}.",
    "no, but score: {x}",
    "The answer is mostly right.\nScore: {x}",
    "score: {x}, well reasoned",
    "score: {x} (by the rubric)",
    "score: {x} (on a 0-1 scale)",
    "score: {x} on a scale of 0 to 1.",
    # Markdown marks in the label or around the number, and a label whose
    # `score` follows an underscore.
    "**Score**: {x}",
    "score: **{x}**",
    "__score__ = `{x}`",
    "*Score*: *{x}*.",
    "final_score: {x}",
    "**Final_Score**: {x}",
    # The number wrapped once in quotes (straight or curly) or brackets, and
    # a fullwidth colon or equals sign.
    'no. score: "{x}"',
    "yes, score: ({x})",
    "yes; score: [{x}]",
    "Yes.\n\nScore: `{x}`",
    "score: ( {x} )",
    "yes\nscore\uff1a{x}",
    "score \uff1d {x}",
    "score: \u201c{x}\u201d",
    "score: \u2018{x}\u2019",
]
# A leading number is not unwrapped (round 13).
_LEADING = ["{x}", " {x} ", "{x}.", "{x}!", "{x} !"]
_LEADING_PROSE = ["{x} because it is right", "{x}, well reasoned"]


@settings(deadline=None)
@given(
    written=_in_any_script(),
    shape=st.sampled_from(_LABELLED + _LEADING + _LEADING_PROSE),
    again=st.one_of(st.none(), _in_any_script()),
)
# The reported inputs: a comma did not stop the number ("0,8" read 0) and an
# exponent did ("1e-3" read 1).
@example(written=(Fraction(1, 1000), "1e-3", False), shape="score: {x}", again=None)
@example(written=(Fraction(1, 2), ".5", False), shape="{x}", again=None)
@example(written=(Fraction(1), "1.", True), shape="score: {x}", again=None)
@example(written=(Fraction(4, 5), "80%", False), shape="{x}", again=None)
@example(written=(Fraction(0), "-0", True), shape="score: {x}", again=None)
# Round 8 (L1, L3): the stated score was skipped for the leading verdict
# ("no. score: \"0.9\"" read 0.0), and "1 out of 10" read as 1.
@example(written=(Fraction(9, 10), "0.9", False), shape='no. score: "{x}"', again=None)
@example(
    written=(Fraction(1, 10), "1 out of 10", False), shape="score: {x}", again=None
)
@example(
    written=(Fraction(1, 10), "1 (out of 10)", False), shape="score: {x}", again=None
)
def test_a_score_in_any_notation_and_reply_shape_parses_back_exactly(
    written, shape, again
):
    """Every value in [0, 1], written in each notation a judge may use (a
    decimal, an exponent, an N-point scale, a percent) and placed in each
    reply shape, parses back exactly: the float of the Fraction written. A
    second `score:` stating the same value, in any notation, agrees with it.

    Regression: round 2 (D2). The number pattern stopped at `e`, so
    "score: 1e-3" read 1.0, and percent scores were refused or read as the
    percent. Round 4 (G8): a label or number in Markdown emphasis
    ("**score**: 0.8"), or a `final_score:` label, was not read. Round 8
    (L1, L3): a number in quotes or brackets, in another script's digits,
    with a U+2212 minus or after a fullwidth colon was skipped, and the
    leading verdict read instead; "1 out of 10" read as 1."""
    value, text, bare = written
    assume(not (bare and shape in _LEADING_PROSE))  # a count, refused (below)
    reply = shape.format(x=text)
    if again is not None and shape in _LABELLED:
        other = again[1] if again[0] == value else text
        reply += f" Final score: {other}"
    got = parse_score(reply)
    assert type(got) is float and got == float(value)


# Pieces of a numeric run, joined at random: digits (in several scripts, and
# a superscript, which str.isdigit() calls a digit), the characters that may
# join two numbers into one longer run, signs (minus signs too), a percent
# sign, blanks, and the words that join two numbers on a scale or a range.
_PIECES = ["0", "1", "5", "8", "10", ".5", "0.8", ".", ",", "/", "_", "e"]
_PIECES += ["e-", "e+", "-", "+", "%", "-0.2"]
_PIECES += ["\uff10", "\uff15", "\u0668", "\u096e", "\u00b2", "\uff0e", "\u2212"]
_PIECES += ["\uff0d", "\uff0f", "\uff05", ":", "\u00b7", "\u066b", "~", "x"]
_PIECES += [" ", "\t", "\u00a0", "\u202f", "\u3000", " / ", " - ", " \u2013 "]
_PIECES += [" to ", " or ", " out of ", " (out of ", ")", " of ", " percent"]
_PIECES += ["\uff0b", ", ", "; ", " x ", " = ", " e", "\n", " -\n", "\u00bd"]
_RUN = st.lists(st.sampled_from(_PIECES), min_size=1, max_size=6).map("".join)
_BEFORE = ["", "score: ", "score=", "the score: ", "verdict: score: ", " "]
_BEFORE += ["**score:** ", "final_score: ", "**", "score\uff1a", "yes, score: "]
_BEFORE += ['score: "', "score: (", "no. score: [", "score: <", "(", "**("]
_BEFORE += ["the score is ", "a score of ", "score: \u201c", "\u00ab"]
_AFTER = ["", " ", ".", "!", " because", ", fine", "\n", " and score: 0.5", "**"]
_AFTER += ['"', ")", "]", ">", ")**", "\nmore", "\u00a0fine", "\u201d", "\u00bb"]
_AFTER += [" (on a 0-1 scale)", " on a 1-10 scale", ", 2 issues"]

# A maximal numeric run, found independently of the parser, by the rules its
# docs give: numbers (digits with an optional point, or a point and digits,
# a digit being any character str.isdigit() calls one) with an optional
# sign, joined by characters other than whitespace, by blanks, or by a slash,
# a dash or a tilde, `to`, `or` or `out of`, blanks around them.
# A digit: a decimal one (\d, str.isdecimal), a superscript or subscript
# one, which str.isdigit() calls a digit too, or a fraction.
_D = "[\\d\u00b2\u00b3\u00b9\u2070\u2074-\u2079\u2080-\u2089\u00bd]"
_B = "[ \t\u00a0\u202f\u3000]"  # the blanks the pieces hold
_S = "[-+\u2212\uff0d\uff0b]"  # the signs they hold
_P = "[.\uff0e\u066b]"  # the points
_ATOM = rf"{_S}?(?:{_D}+(?:{_P}{_D}*)?|{_P}{_D}+)"
_JOIN = (
    rf"(?:\S*|{_B}+|{_B}*[/\uff0f\-\u2013~]{_B}*|{_B}+(?:to|or|out{_B}+of){_B}+"
    rf"|{_B}*\({_B}*out{_B}+of{_B}*)"
)
_MAXIMAL_RUN = re.compile(rf"{_ATOM}(?:{_JOIN}{_ATOM})*")
# One number, which a parser may read: a sign, decimal digits (str.isdecimal)
# with a point, an exponent, then a fraction or `out of` (whose closing
# parenthesis follows the run).
_UNSIGNED = rf"(?:\d+(?:{_P}\d*)?|{_P}\d+)(?:e{_S}?\d+)?"
_ONE_NUMBER = re.compile(
    rf"(?P<num>{_S}?{_UNSIGNED})"
    rf"(?:(?:{_B}*[/\uff0f]{_B}*|{_B}+out{_B}+of{_B}*|{_B}*\({_B}*out{_B}+of{_B}*)"
    rf"(?P<den>{_UNSIGNED}))?"
)


# A point after a number that can take none (it has one, or an exponent) ends
# its sentence, as in "0.8. 5 reasons", when a blank follows.
_SENTENCE_END = re.compile(rf"((?:{_P}\d+|\de{_S}?\d+)){_P}(?=\s|\Z)")


def _exact(number: str) -> Fraction:
    number = "".join(
        str(unicodedata.decimal(c)) if c.isdecimal() else c for c in number
    )
    number = number.translate({0xFF0E: ".", 0x066B: ".", 0x2212: "-", 0xFF0D: "-"})
    number = number.replace("\uff0b", "+")
    mantissa, _, exp = number.partition("e")
    return Fraction(mantissa) * Fraction(10) ** int(exp or 0)


def _run_values(text: str) -> set[float]:
    """The value in [0, 1] of each whole maximal numeric run in ``text``
    that is one number (a percent sign after it divides it by 100)."""
    values = set()
    text = _SENTENCE_END.sub(r"\1\n", text)
    for run in _MAXIMAL_RUN.finditer(text):
        # A point that ends it may end the sentence instead ("score: 1e-3.").
        m = _ONE_NUMBER.fullmatch(run.group(0)) or _ONE_NUMBER.fullmatch(
            run.group(0).rstrip(".\uff0e\u066b")
        )
        if m is None:
            continue
        v = _exact(m["num"])
        if m["den"] is not None:
            if _exact(m["den"]) == 0:
                continue
            v /= _exact(m["den"])
        if re.match(rf"{_B}*(?:[%\uff05]|percent|per{_B}+cent)", text[run.end() :]):
            values.add(v / 100)
        values.add(v)
    return {float(v) for v in values if 0 <= v <= 1}  # what a score can be


@settings(deadline=None)
@given(
    before=st.sampled_from(_BEFORE),
    run=_RUN,
    after=st.sampled_from(_AFTER),
)
@example(before="score: ", run="0,8", after="")
@example(before="score: ", run="1e-3", after="")
@example(before="", run="8/10/2", after="")
@example(before="", run="0.5.3", after="")
@example(before="score: ", run="0.8-0.9", after="")
@example(before="", run="1_000", after="")
@example(before="score: ", run="10,5", after="")
# A second number that starts with its point, or follows an `e`.
@example(before="score: ", run="0,.5", after="")
@example(before="", run=".5..5", after="")
@example(before="score: ", run="0e.5", after="")
# Round 8 (L2): blanks other than a space or a tab around a range's dash,
# and blanks around a second slash, let the first number be read.
@example(before="score: ", run="0.8\u00a0\u2013\u00a00.9", after="")
@example(before="score: ", run="0.8\u202f\u2013\u202f0.9", after="")
@example(before="score: ", run="8 / 10 / 2", after="")
# (L1) A superscript, Unicode digits and their separators continue a number.
@example(before="score: ", run="0.9\u00b2", after="")
@example(before="score: ", run="\u0660\u066b\u0668", after="")
@example(before="no. score: ", run="\uff10\uff0e\uff19", after="")
@example(before="yes, score: ", run="\u22120.0", after="")
# (#658) A point of those scripts that ends a number, before a second one;
# a fraction; and a point that ends a sentence, before a dash.
@example(before="score: ", run="0\uff0e 0", after="")
@example(before="score: ", run="1\u066b 5", after="")
@example(before="score: ", run="1\u00bd", after="")
@example(before="score: ", run="0.8e-0. \u2013 0", after="")
# (L3) A rank, and a number on a scale.
@example(before="score: ", run="1 of 5", after="")
@example(before="score: ", run="1 out of 10", after="")
@example(before="score: ", run="1", after=" on a 1-10 scale")
def test_a_returned_score_is_a_whole_maximal_numeric_run_never_a_prefix(
    before, run, after
):
    """Whatever a reply holds, a score `parse_score` returns is the value of
    a whole maximal numeric run in it, never of a prefix of one: a number
    that runs on into more of one (`0,8`, `1e-3`, `8/10/2`, `0.5.3`,
    `0.8-0.9`, `1_000`, `0.9²`, `8 / 10 / 2`, `0.8 – 0.9` with any blanks)
    is read whole or refused. Digits are any script's, signs any minus sign.

    Regression: round 2 (D2). "score: 0,8" returned 0.0, the value of its
    prefix "0"; "score: 1e-3" returned 1.0. Round 8 (L2): "score: 0.8 – 0.9"
    with no-break spaces, and "score: 8 / 10 / 2", returned 0.8."""
    reply = before + run + after
    try:
        got = parse_score(reply)
    except ValueError:
        return
    assert got in _run_values(reply.strip().lower())


# The forms a judge may write an ASCII character in, other than itself.
_FORMS = {chr(c - 0xFEE0): [chr(c)] for c in range(0xFF01, 0xFF5F)}
_FORMS["-"] += ["\u2212"]
_FORMS[","] += ["\u3001", "\uff64", "\u060c"]
_FORMS[";"] += ["\u061b"]
_FORMS["%"] += ["\u066a"]
_FORMS["."] += ["\u066b"]
_FORMS[" "] = ["\u3000"]
_IN_ASCII = str.maketrans({form: c for c, fs in _FORMS.items() for form in fs})


@settings(deadline=None)
@given(
    before=st.sampled_from(_BEFORE),
    run=_RUN,
    after=st.sampled_from(_AFTER),
    pick=st.randoms(use_true_random=False),
)
def test_a_reply_reads_the_same_in_any_form_of_its_characters(before, run, after, pick):
    """A reply written with fullwidth characters, a minus sign, or another
    script's commas, semicolon, percent sign and decimal separator reads as it
    does in ASCII, and is refused where that is.

    Regression (#658): each pattern named the forms it read, and some left
    one out. "score: 0\uff0e 9", "score: 0.5, 0.8 \uff0e" and "score: 0.5\uff0c 0.8"
    returned the first of their two numbers."""

    def read(reply):
        try:
            return parse_score(reply)
        except ValueError:
            return None

    reply = (before + run + after).translate(_IN_ASCII)
    written = "".join(pick.choice([c, *_FORMS.get(c, [])]) for c in reply)
    assert read(written) == read(reply)


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("score: 1e-3", 0.001),  # main: 1.0
        ("score: 1E-3", 0.001),  # main: 1.0
        ("score: .5", 0.5),
        ("1.", 1.0),
        ("score: 80%", 0.8),  # main: refused
        ("score: 8 / 10", 0.8),
        ("score: -0", 0.0),  # main: refused
        ("score: 0.8 and again score: 8/10", 0.8),
        ("yes, score: 0.2", 0.2),
        ("score: 0.9\n- 2 small issues", 0.9),
        ("yes; underscore: 7", 1.0),  # main: refused
        ("yes; subscore: 7", 1.0),  # main: refused
        ("final_score: 0.8", 0.8),
        ("score: **0.8**", 0.8),  # main: refused
        ("__score__: `0.8`", 0.8),  # main: refused
        ("score: 1e-999999999", 0.0),  # main: 1.0
    ],
)
def test_parse_score_reads_each_notation(reply, expected):
    assert parse_score(reply) == expected


@pytest.mark.parametrize(
    "reply, match",
    [
        ("score: 0,8", "not one number"),  # main: 0.0
        ("score: 0.5.3", "not one number"),  # main: 0.5
        ("score: 8/10/2", "not one number"),  # main: 0.8
        ("score: 0.8-0.9", "not one number"),  # main: 0.8
        ("score: 0.8 – 0.9", "not one number"),  # main: 0.8
        ("score: 1_000", "not one number"),  # main: 1.0
        ("score: 1%-2%", "not one number"),  # main: 1.0
        ("yes, score: 0,8", "not one number"),  # main: 0.0
        ("0,8", "more likely a count"),
        ("score: -0.2", r"outside \[0, 1\]"),
        ("score: 1e999999999", r"outside \[0, 1\]"),  # main: 1.0
        ("score: 0.8, final score: 0.9", "different scores"),  # main: 0.8
        ("score: 0.8, final score: 0.8000001", "different scores"),  # main: 0.8
        ("1. The answer is wrong", "more likely a count"),
        ("relevance_score: 0.3, fluency_score: 0.9", "different scores"),  # main: 0.3
        ("score: 0.3, final_score: 0.9", "different scores"),  # main: 0.3
        ("hmm, maybe?", "could not parse"),
        ("subscore: 0.5", "could not parse"),  # main: 0.5
        # Marks after a label's colon wrap nothing unless they close after
        # the number, and a leading number is not unwrapped (round 13).
        ("**Score:** 0.8", "not a number"),
        ("**1**", "could not parse"),
    ],
)
def test_parse_score_refuses_a_number_it_cannot_read_whole(reply, match):
    with pytest.raises(ValueError, match=match):
        parse_score(reply)


def test_a_refusal_names_the_formats_the_grammar_reads():
    """A reply no rule reads is refused with a message that gives the
    formats the grammar reads, and the default template asks for them.

    Regression: round 13. A judge whose replies were refused was told only
    to reply `score: <0-1>`, though the parser read other forms too."""
    from mushin.llm._judge import default_template

    with pytest.raises(ValueError) as refused:
        parse_score("hmm, maybe?")
    message = str(refused.value)
    for form in ("JSON object", "`score: X`", "`yes`", "`no`", "leading number"):
        assert form in message
    assert "`8/10`" in message and "`80%`" in message and "`parse=`" in message
    prompt = default_template("Is it right?", "Paris", "Paris")
    assert prompt.endswith(
        "Reply with `yes` or `no`, or `score: <a number from 0 to 1>`. A reply "
        "read by its verdict or leading number is refused if it mentions a score "
        "in any other form. One read by its labels is refused unless every "
        "mention states the score read."
    )


# Every reply of the reviews from round 7 on, their refuters' and the
# rulings' cases, with what the round 13 grammar reads it as: a float, or
# the message of the ValueError that refuses it. Where main's result
# differs, the comment gives it.
_REVIEWED = [
    # Round 14 (M4, M5): a reply read by its verdict or its leading number
    # is refused beside any mention, even one that states the score read,
    # and the refusal says so; the docs said only a differing mention
    # refused. Round 14 (M1): a label inside braces that does not read
    # refuses the reply, whatever follows it.
    (
        "Yes. I give it a score of 1.",
        "which a reply read by its verdict may not",
    ),  # main: 1.0
    ("Yes, score 1", "which a reply read by its verdict may not"),  # main: 1.0
    ("No. The answer earns a score of 0.", "read by its verdict may not"),  # main: 0.0
    (
        "No. A score of 1 would need a citation.",
        "read by its verdict may not",
    ),  # main: 0.0
    (
        "0.8\nThe score 0.8 reflects mostly-correct content.",
        "which a reply read by its leading number may not",
    ),  # main: 0.8
    ("No. The date is wrong.", 0.0),
    ("Score: 0.4\nOverall, the score is 0.9.", "beside its labels, that it does not"),
    ("Score: 0.5\n{score: x score: 0.5", "beside its labels"),  # main: 0.5
    ("Score: 0.5\n{score: 0.5 score: x", "beside its labels"),  # main: 0.5
    ("Score: 0.5\nscore score score 0.5" + "*" * 40, 0.5),
    ("Score: 0.5\nscore score 0.6 score 0.5", "beside its labels"),  # main: 0.5
    # Round 13b: a label inside braces quotes something, braces counted
    # outside code and unescaped (the seventh review's K8 code and LaTeX
    # replies, and its K7 JSON-then-commentary ones); and a score the
    # reply also mentions in a form no rule reads refuses it unless the
    # labels' score is what it states.
    (
        "No. The candidate's JavaScript opens `function add(a, b) {` and never closes it.\nScore: 0.2\nIt needs a final `}` after `return a + b;`.",
        0.2,
    ),
    (
        "The answer's C code compiles except for the dangling `{` on line 3.\nScore: 0.6\nRemove it or add a matching `}`.",
        0.6,
    ),
    (
        "Yes. The candidate's regex `\\d{3` is missing its brace.\nScore: 0.5\nShould be `\\d{3}` -- note the `}`.",
        0.5,
    ),
    ("No. The template uses `{{ user.name` and forgets the `}}`.\nscore: 0.3", 0.3),
    (
        "Yes.\nThe set notation starts with { but never ends.\nScore: 0.4\nA } is required.",
        "it mentions a score",
    ),  # main: 0.4
    (
        'The JSON in the answer is truncated: `{"name": "Bob"`.\nScore: 0.1\nIt lacks the final `}`.',
        0.1,
    ),
    (
        "Yes. The derivation $\\frac{a\nScore: 0.7\n}{b}$",
        "it mentions a score",
    ),  # main: 0.7
    (
        "No.\nThe answer's piecewise function\n\\left\\{ \\begin{array}{ll} x & x>0\n\\end{array} \\right.\nScore: 0.6\nThe closing \\} is omitted.",
        0.6,
    ),
    (
        "<evaluation>\n<reasoning>Good.</reasoning>\n<score>0.8</score>\n</evaluation>",
        "could not parse",
    ),
    (
        "<evaluation><reasoning>Good.</reasoning><score>0.8</score></evaluation>",
        "could not parse",
    ),
    ("Reasoning: good.\n\n<score>\n0.8\n</score>", "could not parse"),
    ("Yes. <score>0.4</score>", "it mentions a score"),  # main: 1.0
    ("0.9 <score>0.4</score>", "it mentions a score"),  # main: 0.9
    ('{"score": 0.9}\nNo major issues.', "could not parse"),
    ('{"score": 1}\nNo issues found.', "could not parse"),
    (
        '```json\n{"score": 0.9}\n```\nNo major issues; the answer is accurate.',
        "could not parse",
    ),
    (
        '{"score": 0.2}\nYes, it answers the question but cites nothing.',
        "could not parse",
    ),
    (
        '{"score": 0.4, "reason": "style"}\n0.5 points were deducted for style.',
        "could not parse",
    ),
    ('{"score": 1} No issues found.', "could not parse"),
    ("<score>1</score> No issues found.", "could not parse"),
    ("<score>0.7</score> Yes, mostly correct.", "could not parse"),
    ('Score: 0.9\n{"score": 0.9}', 0.9),
    ("Score: 0.8\nThe answer earns the score of 0.8.", 0.8),
    ("Score: 0.8\n{\nScore: 0.8", 0.8),
    ("{\nScore: 0.8", "could not parse"),  # main: 0.8
    # Round 13: a range before a label's colon names a scale, though that
    # label is not read.
    ("Score (1-10): 7\nFinal score: 1", "inside a scale"),  # main: 1.0
    ("Score (1-5): 4\nScore: 1", "inside a scale"),  # main: 1.0
    ("Score [1 to 10]: 8\nScore: 0.8", "it mentions a score"),  # main: 0.8
    ("Score (0-1): 0.75\nScore: 1", "it mentions a score"),  # main: 1.0
    ("score: 0.8", 0.8),
    ("score: 8 out of 10", 0.8),  # main: refused
    ("score: 8/10", 0.8),
    ("score: 0.8, though I considered 0.6", 0.8),
    ("Score: 0.8. Another reviewer gave 0.3.", 0.8),
    ("score: 7-8/10", "not one number"),
    ("score: 0.7 to 0.8", "not one number"),  # main: 0.7
    ("score: 0.7 or 0.8", "not one number"),  # main: 0.7
    ("score: 0.7\u20130.8", "not one number"),  # main: 0.7
    ("score: 0.8\n- 2 issues", 0.8),
    ("score: \uff10.\uff18", 0.8),  # main: refused
    ("score: \u0660.\u0668", 0.8),  # main: refused
    ("score: -0.0", 0.0),  # main: refused
    ("score: inf", "not a number"),
    ("score: nan", "not a number"),
    ("score: 0.8e0", 0.8),
    ("score: 1e-999999", 0.0),  # main: 1.0
    ("score: 0x1", "not one number"),  # main: 0.0
    ("score: 08", r"outside \[0, 1\]"),
    ("score: 1/2", 0.5),
    ("score: 50%", 0.5),  # main: refused
    ("score: 0.5%", 0.005),  # main: 0.5
    ("score: 100%", 1.0),  # main: refused
    ("score: 0.9 (out of 1.0)", 0.9),
    ("score: 9 / 10 / 10", "not one number"),  # main: 0.9
    ("score: 0.8/1", 0.8),
    ("score: 4/5 stars", 0.8),
    ("score: 0.5 e", 0.5),
    ("score: 0.5e", 0.5),
    ("score: 0.5 x 2", "not one number"),  # main: 0.5
    ("score: 1, 2, 3", "not one number"),  # main: 1.0
    ("score: 0.5,", 0.5),
    ("score: 0.5, 0.6", "not one number"),  # main: 0.5
    ("score: 0.8 \xb1 0.1", 0.8),
    ("score: 0.8+0.1", "not one number"),  # main: 0.8
    ("score: 0.8 +0.1", "not one number"),  # main: 0.8
    ("score: 0.8 - 0.1", "not one number"),  # main: 0.8
    ("score: 0.8 -0.1", "not one number"),  # main: 0.8
    ("score: 0.8 \u2014 great", 0.8),
    ("score: 0.8 - great", 0.8),
    ("score:0.8", 0.8),
    ("score = 0.8", 0.8),
    ("score:  .5", 0.5),
    ("score: 1.", 1.0),
    ("score: 1..", 1.0),
    ("score: 1...", 1.0),
    ("score: 0.5...0.6", "not one number"),  # main: 0.5
    ("score: 0.5 .6", "not one number"),  # main: 0.5
    ("score: 0.5'6", "not one number"),  # main: 0.5
    ("score: 0.5:6", "not one number"),  # main: 0.5
    ("score: 1:2", "not one number"),  # main: 1.0
    ("score: 8 of 10", "a rank or a share"),
    ("score: 8/10.", 0.8),
    ("score: 8 /10", 0.8),
    ("score: 8/ 10", 0.8),
    ("score: 0.8\tthe answer", 0.8),
    ("score: 0.8\xa0-\xa00.9", "not one number"),  # main: 0.8
    ("score: 0.8 \u2013\n0.9", "not one number"),  # main: 0.8
    ("score: 0.8\u2009\u2013\u20090.9", "not one number"),  # main: 0.8
    ("score: 0.8\u3000-\u30000.9", "not one number"),  # main: 0.8
    ("score: 0.8~0.9", "not one number"),  # main: 0.8
    ("score: 0.8 ~ 0.9", "not one number"),  # main: 0.8
    ("score: 0.8..0.9", "not one number"),  # main: 0.8
    ("score: 0.8 / 1.0 = 0.8", "not one number"),  # main: 0.8
    ("score: 1/0", "zero denominator"),
    ("score: 0/0", "zero denominator"),
    ("score: 0/5", 0.0),
    ("score:\n0.8", 0.8),
    ("score:\n\n\n\n0.8", 0.8),
    ("score: (0.8)", 0.8),  # main: refused
    ("score: [0.8]", 0.8),  # main: refused
    ('score: "0.8"', 0.8),  # main: refused
    ("score: '0.8'", 0.8),  # main: refused
    ("**score**: 0.8", 0.8),  # main: refused
    ("score: ~~0.8~~ 0.6", "not a number"),
    ("score: 0.8.", 0.8),
    ("score: 0.8%", 0.008),  # main: 0.8
    ("scores: 0.8", "could not parse"),
    ("score s: 0.8", "could not parse"),
    ("the score is 0.8", "could not parse"),
    ("score - 0.8", "could not parse"),
    ("score -> 0.8", "could not parse"),
    ("Score:0.8/1.0", 0.8),
    ("score: 8\u204410", "not one number"),
    ("score: 8\u221510", "not one number"),
    ("score: 8\xf710", "not one number"),
    ("score: \u2158", "not a number"),
    ("score: \xbd", "not a number"),
    ("score: 0\xb78", "not one number"),  # main: 0.0
    ("score: 0\u066b8", 0.8),  # main: 0.0
    ("score: 0.8 \uff05", 0.008),  # main: 0.8
    ("score: 80 %", 0.8),  # main: refused
    ("score: 80 percent", 0.8),  # main: refused
    ("score: 80 per cent", 0.8),  # main: refused
    ("score: 0.80/1", 0.8),
    ("SCORE: 0.8 AND SCORE: 0.80", 0.8),
    ("score: 0.8 and score: 0.9", "different scores"),  # main: 0.8
    ("score: 0.8, final score: 0.8", 0.8),
    ("score: high, score: 0.4", "not a number"),  # main: 0.4
    ("score: 0.8 E5", "not one number"),  # main: 0.8
    ("score: 0.8E-5", 8e-06),  # main: 0.8
    ("score: 0.8 e-5", "not one number"),  # main: 0.8
    ("score: 1e0", 1.0),
    ("0.8", 0.8),
    ("0.8 because...", 0.8),
    ("8/10", 0.8),
    ("8/10 because the answer is mostly correct", 0.8),
    ("1 - the answer is right", "more likely a count"),
    ("1. The answer", "more likely a count"),
    ("1 / 1", 1.0),
    ("0", 0.0),
    ("0.", 0.0),
    ("1", 1.0),
    ("1!", 1.0),
    ("1 out of 1", 1.0),  # main: refused
    ("yes", 1.0),
    ("yes, score 0.2", "it mentions a score"),  # main: 1.0
    ("no. score: 0.9", 0.9),
    ("Yes but no", 1.0),
    ("**0.8**", "could not parse"),
    ("**1** issue", "could not parse"),
    ("1** issue", "more likely a count"),
    ("`1`", "could not parse"),
    ("*1* issue", "could not parse"),
    ("_1_", "could not parse"),
    ("1_", 1.0),  # main: refused
    ("+1", 1.0),  # main: refused
    ("+0.5", 0.5),  # main: refused
    ("-0", 0.0),  # main: refused
    ("\u22120.5", r"outside \[0, 1\]"),
    ("score: \u22120.5", r"outside \[0, 1\]"),
    ("score: \u20100.5", "not a number"),
    ("score: 0.5\u2013", "not one number"),  # main: 0.5
    ("score: 0.5-", "not one number"),  # main: 0.5
    ("score: 0.5 -", "not one number"),  # main: 0.5
    ("score: 0.5 - ", "not one number"),  # main: 0.5
    ("score: 0.5 -\n0.9", "not one number"),  # main: 0.5
    ("score: 0.5/", 0.5),
    ("score: 0.5 /", 0.5),
    ("score: 0.5 / 2x", 0.25),
    ("score: 1 /2", 0.5),
    ("score: 1/2/", 0.5),
    ("score: 0.5%%", 0.005),  # main: 0.5
    ("score: 0.5%/2", "not one number"),  # main: 0.5
    ("score: 50%/2", "not one number"),
    ("score: 50% - 60%", "not one number"),
    ("score: 50%-60%", "not one number"),
    ("score: 50% to 60%", "not one number"),
    ("score: 4/5-5/5", "not one number"),  # main: 0.8
    ("score: 4/5 - 5/5", "not one number"),  # main: 0.8
    ("score: 4/5\u20135/5", "not one number"),  # main: 0.8
    ("score: 4/5 0.9", "not one number"),  # main: 0.8
    ("score: 0.5 0.9", "not one number"),  # main: 0.5
    ("score: 0.5  0.9", "not one number"),  # main: 0.5
    ("score: 0.5\t0.9", "not one number"),  # main: 0.5
    ("score: 0.5 0", "not one number"),  # main: 0.5
    ("score: 0 5", "not one number"),  # main: 0.0
    ("score: 1 0", "not one number"),  # main: 1.0
    ("score: 0 / 1 0", "not one number"),  # main: 0.0
    ("score: 1 000", "not one number"),  # main: 1.0
    ("score: 1,000", "not one number"),  # main: 1.0
    ("score: 0.5,000", "not one number"),  # main: 0.5
    ("score: 1'000", "not one number"),  # main: 1.0
    ("score: 0.9 (i.e., 9/10)", 0.9),
    ("score: 0.9 (i.e. 0.8)", 0.9),
    ("score: 0.85 rounded to 0.9", 0.85),
    ('no. score: "0.9"', 0.9),  # main: 0.0
    ("yes, score: (0.2)", 0.2),  # main: 1.0
    ("yes; score: [0.3]", 0.3),  # main: 1.0
    ("Yes.\n\nScore: **(0.2)**", "not a number"),  # main: 1.0
    ("no. score: \uff10.\uff19", 0.9),  # main: 0.0
    ("yes, score: \u22120.0", 0.0),  # main: 1.0
    ("yes\nscore\uff1a0.2", 0.2),  # main: 1.0
    ("0.2\nscore: (0.9)", 0.9),  # main: 0.2
    ("no. score: \u0660.\u0669", 0.9),  # main: 0.0
    ("yes, score: \u22120.5", r"outside \[0, 1\]"),  # main: 1.0
    ("no, but score: <0.9>", "not a number"),  # main: 0.0
    ("score: <0.9>", "not a number"),
    ("**0.2**\nscore: (0.9)", 0.9),  # main: refused
    ('`0.2`. score: "0.9"', 0.9),  # main: refused
    ("no\nscore: **0.9**", 0.9),  # main: 0.0
    ("no, score: `0.9`", 0.9),  # main: 0.0
    ("yes, score: n/a", "not a number"),  # main: 1.0
    ("yes, score: ?", "not a number"),  # main: 1.0
    ("no\n**Score:** (0.9)", "not a number"),  # main: 0.0
    ("No. score: <0.3>", "not a number"),  # main: 0.0
    ("score: high", "not a number"),
    ("yes. score: high", "not a number"),  # main: 1.0
    ("before my score: let me think ... Score: 0.8", "not a number"),  # main: 0.8
    ("score: N/A", "not a number"),
    ("score: 0.9\xb2", "not one number"),  # main: 0.9
    ("no. score: <0-1>", "not a number"),  # main: 0.0
    ("score\uff1d0.4", 0.4),  # main: refused
    ("score: \uff10\uff0e\uff18", 0.8),  # main: refused
    ("score: \u0660\u066b\u0668", 0.8),  # main: refused
    ("score: \uff0d0", 0.0),  # main: refused
    ("score: (0.8", "closed by"),
    ("score: (0.8]", "closed by"),
    ("score: 0.8\xa0\u2013\xa00.9", "not one number"),  # main: 0.8
    ("score: 0.8\u202f\u2013\u202f0.9", "not one number"),  # main: 0.8
    ("score: 8 / 10 / 2", "not one number"),  # main: 0.8
    ("score: 8\n/ 10", r"outside \[0, 1\]"),  # main: 0.8
    ("score: 1 out of 10", 0.1),  # main: 1.0
    ("score: 1 (out of 10)", 0.1),  # main: 1.0
    ("score: 1 of 5", "a rank or a share"),  # main: 1.0
    ("score: 1 on a 1-10 scale", "inside a scale"),  # main: 1.0
    ("score: 7 on a scale of 10", "inside a scale"),
    ("score: 1 out of 0", "zero denominator"),  # main: 1.0
    ("1 (out of 10)", 0.1),  # main: refused
    ("score: 8/10 on a 1-10 scale", 0.8),
    ("score: 80% of 10", "a rank or a share"),
    ("score: (1) of 5", "a rank or a share"),
    ("score: 4/5 out of 10", "`out of` after it"),  # main: 0.8
    ("score: 0.8 (on a 0-1 scale)", 0.8),
    ("score: 0.8 on a scale of 0 to 1", 0.8),
    ("score: 0.8 on a [0, 1] scale", 0.8),
    ("score: 1 on a 0.0-1.0 scale", 1.0),
    ("score: 0.8 (scale: 0-1)", 0.8),
    ("score: 0.8 on a scale from 0 to 1", 0.8),
    ("score: 0.8 on a scale", 0.8),
    ("score: 0.8 on a 0-100 scale", "inside a scale"),  # main: 0.8
    ("score: 0.8 (on a 0-1 scale; 8 on a 1-10 scale)", 0.8),
    ("(1) The answer is right", "could not parse"),
    ("(1)", "could not parse"),
    ("**(1)**", "could not parse"),
    ("1)", "more likely a count"),
    ("(0.8) because", "could not parse"),
    ("(0.8) 0.9", "could not parse"),
    ("score: (0.8) 0.9", "not one number"),
    ("score: \u201c0.8\u201d", 0.8),  # main: refused
    ("score: \u20180.8\u2019", 0.8),  # main: refused
    ("score: \u00ab0.8\u00bb", "not a number"),
    ("\u201c0.8\u201d", "could not parse"),
    ('score: \u201c0.8"', "closed by"),
    ("no. score: \u0660\u066b\u0669", 0.9),  # main: 0.0
    ("score: \u0660\u066b\u0668\u066b\u0663", "not one number"),
    ("score: \u066b5", 0.5),  # refused before #658
    # (#658) A form the number before it was read without: the first of two
    # numbers, of a list or of an operation was the score.
    ("score: 0\uff0e 9", "not one number"),  # was 0.0
    ("score: 1\u066b 5", "not one number"),  # was 1.0
    ("score: 0.5, 0.6 \uff0e", "not one number"),  # was 0.5
    ("score: 0.5\uff0c 0.6", "not one number"),  # was 0.5
    ("score: 0.5\u3001 0.6\u3002", "not one number"),  # was 0.5
    ("score: 0.5\uff1b 0.6", "not one number"),  # was 0.5
    ("score: 0.5\u060c 0.6", "not one number"),  # was 0.5
    ("score: 0.5 \uff0b 0.3", "not one number"),  # was 0.5
    ("score: 0.5 \uff0a 2", "not one number"),  # was 0.5
    ("score: 1\u00bd", "not one number"),  # was 1.0
    ("score: 1\u066a", 0.01),  # was 1.0
    ("score\uff1a\uff10\uff0e\uff18\u3002", 0.8),
    ("score: 0.8\u3002 5 reasons", 0.8),
    ("score: 1\u3002 5 reasons", 1.0),
    ("score: 0\u30028", "not one number"),
    ("1\u3002", 1.0),  # was refused
    ("score: \uff080.8\uff09", 0.8),  # was refused
    ("\uff59\uff45\uff53", 1.0),  # was refused
    ('{"score": "\uff18\uff0f\uff11\uff10"}', 0.8),
    ('{"score": "0.8", "why": "\uff02\uff5d\uff0c"}', 0.8),
    ("score: \uff0b0.5", 0.5),  # main: refused
    ("\uff0b1", 1.0),  # main: refused
    ("score: 0.8, 2 minor issues", 0.8),
    ("score: 0.8, 2, maybe", 0.8),
    ("score: 0.8; 0.9", "not one number"),  # main: 0.8
    ("score: 0.8, 0.9.", "not one number"),  # main: 0.8
    ("score: (0.5, 0.6)", "not one number"),
    ("score: 1, 2, 3 issues", "not one number"),  # main: 1.0
    ("score: 0.5 \u00d7 2", "not one number"),  # main: 0.5
    ("score: 0.5 * 2", "not one number"),  # main: 0.5
    ("score: 0.5 + 0.1", "not one number"),  # main: 0.5
    ("score: 8/10 = 0.8", "not one number"),  # main: 0.8
    ("score: 0.5 x", 0.5),
    ("score: 0.8 xyz 2", 0.8),
    ("score: **0.8** 2 issues", "not one number"),
    ("score: **0.8**\n2 issues", 0.8),  # main: refused
    ("score: 0.8 e", 0.8),
    ("yes, a score of 0.2", "it mentions a score"),  # main: 1.0
    ("yes, score is 0.2", "it mentions a score"),  # main: 1.0
    ("Final score is: 0.8", "could not parse"),
    ("**Score** 0.8", "could not parse"),
    ("Yes, the answer deserves a high score.", 1.0),
    ("yes, score\n0.2", 1.0),
    ("yes; scored 0.2", 1.0),
    ("yes, score 1 of 5", "it mentions a score"),  # main: 1.0
    ("score: 8/10 of 5", "a rank or a share"),  # main: 0.8
    ("score: 1 out of ten", "`out of` after it"),  # main: 1.0
    ("score: 1 (out of ten)", "`out of` after it"),  # main: 1.0
    ("score: 0.8 (out of the rubric)", "`out of` after it"),  # main: 0.8
    ("score: 0.8 ~\n0.9", "not one number"),  # main: 0.8
    ("score: 0.8.\n- 2 issues", 0.8),
    ("score: 0.8 (8/10)", 0.8),
    ("On a 1-10 scale, score: 1", "inside a scale"),  # main: 1.0
    ("I rate on a 1-10 scale.\nscore: 1", "inside a scale"),  # main: 1.0
    ("On a 1-10 scale, score: 8/10", 0.8),
    ("the scale of the issue is small. score: 0.3", 0.3),
    ("on a 0-1 scale, score: 0.7", 0.7),
    ("On a 1-5 Likert scale, score: 1", "inside a scale"),  # main: 1.0
    ("On a 10-point scale:\n\nscore: 1", "inside a scale"),  # main: 1.0
    ("On a scale of 10, score: 1", "inside a scale"),  # main: 1.0
    ("score: 0.3\nscale: 10", 0.3),
    ("0.7\nI used a 1-10 scale", 0.7),
    ("On a 0-1 scale and a 1-10 scale, score: 0.5", 0.5),
    ("On a scale from 1 to 10, score: 80%", 0.8),  # main: refused
    ("Scale: 1-10. Score: 8 out of 10", 0.8),  # main: refused
    ("yes\nOn a 1-10 scale I'd say high", 1.0),
    ("score: 0.6\nThis would scale 10x", 0.6),
    ("score: 0.3\n2 large scale issues", 0.3),
    ("score: 0.3\n[0, 1] scale used", 0.3),
    ("score: 0.3 (0..1 rating scale)", 0.3),
    ("Overall, the score is 0.8.", "could not parse"),
    ("My final score: 0.7", 0.7),
    ("Final score 0.9", "could not parse"),
    ("Final score: 0.9", 0.9),
    ("Overall score: 0.9", 0.9),
    ("Overall score 0.9", "could not parse"),
    ("The final score is 0.9.", "could not parse"),
    ("I would give this a score of 0.8.", "could not parse"),
    ("I give it a score of 0.8.", "could not parse"),
    ("Score 0.8", "could not parse"),
    ("score 0.8 because it is good", "could not parse"),
    ("The score is 0.8 because it is good.", "could not parse"),
    ("The score is 0.8 since", "could not parse"),
    ("Final answer: score 0.8", "could not parse"),
    ("Verdict: score of 0.8", "could not parse"),
    ("- Score: 0.8", 0.8),
    ("- score 0.8", "could not parse"),
    ("1. score 0.8", "more likely a count"),
    ("> score 0.8", "could not parse"),
    ("Overall the score is 0.8", "could not parse"),
    ("In summary, the score is 0.8.", "could not parse"),
    ("Therefore, the score is 0.8.", "could not parse"),
    ("So the score is 0.8.", "could not parse"),
    ("Thus score: 0.8", 0.8),
    ("Score is 0.8 out of 1.", "could not parse"),
    ("score is 8/10 overall", "could not parse"),
    ("The score is 0.8 (good).", "could not parse"),
    ("The score is 0.8 overall.", "could not parse"),
    ("The score is 0.8 and the answer is correct.", "could not parse"),
    ("The score is **0.8**.", "could not parse"),
    ('The score is "0.8".', "could not parse"),
    ("The score is 0.8\nReason: blah", "could not parse"),
    ("No. The score is 0.", "it mentions a score"),  # main: 0.0
    ("Yes, the score is 1.", "it mentions a score"),  # main: 1.0
    (
        "No, the answer does not deserve a score of 1.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "Yes. A score of 0 would mean the answer is wrong.",
        "it mentions a score",
    ),  # main: 1.0
    (
        "Score: 0.8\n\nAccuracy score 1, style score 0.6",
        "it mentions a score",
    ),  # main: 0.8
    ("the final score is 0.8", "could not parse"),
    ("Final Score = 0.8", 0.8),
    ("final overall score 0.8", "could not parse"),
    ("My overall final score is 0.8", "could not parse"),
    ("Overall: score 0.8", "could not parse"),
    ("score of 0.8, good", "could not parse"),
    ("score 0.8 - good", "could not parse"),
    ("score 0.8 \u2014 good", "could not parse"),
    ("score 0.8 -- good", "could not parse"),
    ("score 0.8 (out of 1)", "could not parse"),
    ("score 0.8/1", "could not parse"),
    ("score 80%", "could not parse"),
    ("score 0.8!", "could not parse"),
    ("score 0.8?", "could not parse"),
    ("Score is 0.8 ", "could not parse"),
    ("the score is 0.8 points", "could not parse"),
    ("Score 7/10 for this answer.", "could not parse"),
    ("score: 0.8 out of 1", 0.8),
    (
        "No. A score of 1, however, would require citing the source.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "No, a score of 1, as the reference suggests, is not deserved.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "No.\nA score of 1, in my view, is not warranted here.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "No. A score of 1 - which the reference earns - is not deserved here.",
        "it mentions a score",
    ),  # main: 0.0
    ("Yes. A score of 0? Not at all.", "it mentions a score"),  # main: 1.0
    (
        "Yes.\nThe score of 0, which a careless grader might give, is wrong.",
        "it mentions a score",
    ),  # main: 1.0
    ("No. Score 1, if it cited its source.", "it mentions a score"),  # main: 0.0
    ('{"score": 0.3}\nA score of 1, though, needs a citation.', "could not parse"),
    (
        '```json\n{"score": 0.3, "reason": "partial"}\n```\nA score of 1, by contrast, would need citations.',
        "could not parse",
    ),
    (
        '```json\n{"score": 0.3}\n```\nThe score is 0.3 because it is partial.',
        "could not parse",
    ),
    ('```json\n{"score": 0.3}\n```', 0.3),  # main: refused
    ('```\n{"score": 0.3}\n```', 0.3),  # main: refused
    ('```JSON\n{"score": 0.3}\n```', 0.3),  # main: refused
    ('{"Score": 0.7}', 0.7),  # main: refused
    ('{"score": 0.7, "score": 0.1}', "its JSON `score` twice"),
    ('{"evaluation": {"score": 0.8}}', "no top-level `score`"),
    ('[{"score": 0.8}]', "could not parse"),
    ('{"score": "0.8"}', 0.8),  # main: refused
    ('{"score": "8/10"}', 0.8),  # main: refused
    ('{"score": "yes"}', "not one number"),
    ('{"score": "high"}', "not one number"),
    ('{"score": null}', "not one number"),
    ('{"score": true}', "not one number"),
    ('{"score": NaN}', "not one number"),
    ('{"score": Infinity}', "not one number"),
    ('{"score": 1e400}', r"outside \[0, 1\]"),
    ('{"score": 0.8, "reason": "Score: 0.1"}', 0.8),  # main: 0.1
    ('{"reason": "fine", "score": 1}', 1.0),  # main: refused
    ('{"score": 8, "max_score": 10}', r"outside \[0, 1\]"),
    (
        'Here is my evaluation:\n{"score": 0.3, "reason": "A score of 1 would require citing the source."}',
        "could not parse",
    ),
    (
        'Here is my evaluation:\n{"score": 0.3, "reason": "Partially right."}',
        "could not parse",
    ),
    (
        '{\n  "reason": "The answer is incomplete.",\n  "score": 0.3\n}',
        0.3,
    ),  # main: refused
    ("<score>0.7</score>", "could not parse"),
    ("<score> 0.7 </score>", "could not parse"),
    ("<Score>0.7</Score>", "could not parse"),
    ('<score value="0.7">0.7</score>', "could not parse"),
    ("<score><value>0.7</value></score>", "could not parse"),
    ("<score>0.7</score><score>0.7</score>", "could not parse"),
    ("Score: 0.9\n<score>0.3</score>", "it mentions a score"),  # main: 0.9
    ("Reasoning: a score of 1 would need X.\n<score>0.3</score>", "could not parse"),
    (
        "<reasoning>A score of 1, though, needs a citation.</reasoning>\n<score>0.3</score>",
        "could not parse",
    ),
    ("<score>\n0.7\n</score>", "could not parse"),
    ("<score>score: 0.7</score>", "it mentions a score"),  # main: 0.7
    ("<score>7/10</score>", "could not parse"),
    ("<score>yes</score>", "could not parse"),
    ("### Score\n0.8", "could not parse"),
    ("### Score\n\n**0.8**", "could not parse"),
    ("## Score\n1 issue found; I would score this 0.7.", "could not parse"),
    ("## Score\n1 out of 5 criteria are unmet, so 0.8.", "could not parse"),
    ("### Score\nThe answer is mostly right: 0.8", "could not parse"),
    ("### Score\nThe answer is mostly right.\n\nScore: 0.8", 0.8),
    ("# Score\n0.8 out of 1", "could not parse"),
    ("**Score**\n0.8", "could not parse"),
    ("### Score:\n0.8", 0.8),
    ("### Final Score\n0.8", "could not parse"),
    ("### Overall score\n0.8", "could not parse"),
    ("### Score (0-1)\n0.8", "could not parse"),
    ("Score (0-1): 0.75", "could not parse"),
    ("Score (0-1): 7", "could not parse"),
    ("Score (1-10): 7", "could not parse"),
    ("Score (1-10): 7/10", "could not parse"),
    ("Score out of 10: 7", "could not parse"),
    ("Score (out of 10): 7", "could not parse"),
    ("Score out of 10: 7/10", "could not parse"),
    ("Score out of 10: 70%", "could not parse"),
    ("Score (0-100): 75", "could not parse"),
    ("Score (overall): 0.8", "could not parse"),
    ("Yes.\nScore (overall): 0.2", "it mentions a score"),  # main: 1.0
    ("Score (0 to 1): 0.75", "could not parse"),
    ("Score [0, 1]: 0.75", "could not parse"),
    ("Score (from 0 to 1): 0.75", "could not parse"),
    ("Score (scale of 0 to 1): 0.75", "could not parse"),
    ("Score (0-1 scale): 0.75", "could not parse"),
    ("Score (1-10 scale): 7", "could not parse"),
    ("Score (0-1, higher is better): 0.75", "could not parse"),
    ("Score (0-1)\n: 0.75", "could not parse"),
    ("Score out of 0: 0", "could not parse"),
    ("Score out of 10: 0.7\nScore: 0.07", "it mentions a score"),  # main: 0.07
    ("Score out of 10: 7\nScore: 0.7", "it mentions a score"),  # main: 0.7
    ("Score (0-1): 0.8\nOn a 1-10 scale this is 8.", "could not parse"),
    ("Score out of 5: 4\nOn a 1-5 scale.", "could not parse"),
    (
        "No. A score of 1 would require citing the source.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "No.\nA score of 1, however, would require citing the source.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "Yes.\nA score of 0, by contrast, would mean the answer is wrong.",
        "it mentions a score",
    ),  # main: 1.0
    (
        "0.3\nA score of 1, however, needs a citation.",
        "it mentions a score",
    ),  # main: 0.3
    (
        "0.3\n\nA score of 1 - a perfect answer - would need the citation.",
        "it mentions a score",
    ),  # main: 0.3
    (
        "No.\nScore 1: the answer must name the city. It does not.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "No.\nThe score of 1, as claimed by the reference, is unjustified.",
        "it mentions a score",
    ),  # main: 0.0
    ("No. A score of 1? Not without a citation.", "it mentions a score"),  # main: 0.0
    (
        "8/10\nA score of 1, though, would need the exact date.",
        "it mentions a score",
    ),  # main: 0.8
    ("Score (1-10): 8\nScore: 0.8", "it mentions a score"),  # main: 0.8
    ("Score (1-10): 8\nNormalized score (0-1): 0.8", "could not parse"),
    ("Raw score (1-5): 4\nFinal score: 0.75", "it mentions a score"),  # main: 0.75
    ("Score: 0.8\n\n(Format: <score>X</score>)", "it mentions a score"),  # main: 0.8
    (
        '{"score": 0.3, "reason": "Partial.\u2028A score of 1, however, needs a citation."}',
        0.3,
    ),  # main: refused
    ('{"score": 0.3, "reason": "Partial.\u2028ok"}', 0.3),  # main: refused
    ('{"score": 0.3, "reason": "ok\x85fine"}', 0.3),  # main: refused
    ("## Score\n1 major issue (missing citation), so 0.6 overall.", "could not parse"),
    ("## Score\n1 point deducted for style: 0.9", "could not parse"),
    ("### Score\n2 of 3 criteria met", "could not parse"),
    ("Overall, score: 0.8.", 0.8),
    ("Final score - 0.8", "could not parse"),
    ("So, final score 0.8", "could not parse"),
    ("Hence, the score is 0.8.", "could not parse"),
    ("Yes. Overall, the score is 0.8.", "it mentions a score"),  # main: 1.0
    (
        "Score:\n1 issue found; I would score this 0.7.",
        "it mentions a score",
    ),  # main: 1.0
    ("## Score\n\n1 issue found; I would score this 0.7.", "could not parse"),
    (
        "Score: 0.3\nA score of 1, however, needs a citation.",
        "it mentions a score",
    ),  # main: 0.3
    ("## Score\n0 issues found, so 1.0.", "could not parse"),
    ("## Score\n1 - fully correct", "could not parse"),
    ("### Score\n1", "could not parse"),
    ("## Score\n**1**", "could not parse"),
    ("## Score\n1/1", "could not parse"),
    ("## Score\n0.8 because the answer is fine", "could not parse"),
    (
        "Yes. A score of 0, however, would mean the answer is wrong.",
        "it mentions a score",
    ),  # main: 1.0
    ('```json\n{"score": 0.3, "reason": "x\u2028y"}\n```', 0.3),  # main: refused
    ('{"score": 0.3,\u2028"reason": "x"}', 0.3),  # main: refused
    ('{"score": 0.3}\nScore: 0.9', "it mentions a score"),  # main: 0.9
    ('{"score": 0.3}\nScore: 0.3', 0.3),
    ('{"score": 0.7}\nThe answer is mostly right.', "could not parse"),
    ('{"score": 0.7, "reason": "ok"}\n\nScore: 0.7', 0.7),
    ('{"score": 0.7}\nScore: 0.9', "it mentions a score"),  # main: 0.9
    ('{"score": 0.7}\nscore = 0.7', 0.7),
    ('{"score": 0.7}\n\nNote: a score of 1 would need citations.', "could not parse"),
    ('{"score": 0.7}\nFinal score: 7/10', 0.7),
    ('{"score": 0.7}\nOn a 1-10 scale, that is score: 7', "inside a scale"),
    ('{"score": 0.7}\nscore: high', "not a number"),
    ('{"score": "0.7"}\nThe score: 70%', 0.7),  # main: refused
    ('{"score": 0.7}\nscore: 0.70', 0.7),
    ('{"score": 0.7}\nScore (1-10): 7', "could not parse"),
    ('{"score": 0.7}\nScore out of 10: 7', "could not parse"),
    ('{"score": 0.7}\nScore (0-1): 0.7', "could not parse"),
    ('{"score": 0.1}\nScore: 1e-1', 0.1),  # main: 1.0
    ('{"score": 1e-1}\nScore: 0.1', 0.1),
    ('{"score": 0.3333333333333333}\nScore: 1/3', 0.3333333333333333),
    ('{"score": 0.7}\n{"score": 0.9}', "could not parse"),
    ('{"score": 0.7}{"score": 0.9}', "could not parse"),
    ('Here is my evaluation:\n```json\n{"score": 0.7}\n```', "could not parse"),
    (
        'Here is my evaluation:\n```json\n{"score": 0.7, "reason": "A score of 1 would require citations"}\n```',
        "could not parse",
    ),
    (
        '```json\n{"score": 0.7}\n```\nThe answer is correct but terse.',
        "could not parse",
    ),
    ('```json\n{"score": 0.7}\n```\nScore: 0.9', "it mentions a score"),  # main: 0.9
    ('```json\n{"score": 0.7}\n```\n```json\n{"score": 0.9}\n```', "could not parse"),
    ('```\n{"score": 0.7}\n```', 0.7),  # main: refused
    ('```json\n{"score": 0.7}\nextra\n```', "could not parse"),
    ('```json\n{"score": 0.7}``` trailing', "could not parse"),
    ('{"reason": "fine", "score": 0.8}', 0.8),  # main: refused
    (
        '{"score": 0.8, "explanation": "The score is 0.8 because..."}',
        0.8,
    ),  # main: refused
    (
        '{"score": 0.8}\n\nExplanation: score 0.8 reflects minor errors.',
        "could not parse",
    ),
    ('{"score": 0.8} Score: 0.8', 0.8),
    ('{"Score": 0.8}', 0.8),  # main: refused
    ('{"score": 0.8, "Score": 0.9}', "different scores"),
    ('{"score": 0.8, "details": {"score": 0.1}}', 0.8),  # main: refused
    ('{"score": 0.8}\n<score>0.8</score>', "could not parse"),
    ('{"score": 0.8}\n<score>0.2</score>', "could not parse"),
    ('{"scores": {"score": 0.8}}', "no top-level `score`"),
    ('{"score": 0.8}\n\nThe score of 0.8 reflects...', "could not parse"),
    ('{"score": 0.8}\n\nScore of 1: perfect', "could not parse"),
    ('{"score": 0.8}\n\nscore: 0.8 / 1', 0.8),
    ("score 0.8.", "could not parse"),
    ("The score is 0.8.", "could not parse"),
    ("the score is 0.8!", "could not parse"),
    ("My final score is 0.8.", "could not parse"),
    ("Final score 0.8", "could not parse"),
    ("Final score is 0.8", "could not parse"),
    ("Overall score is 0.8", "could not parse"),
    ("In summary: score 0.8", "could not parse"),
    ("Yes, score 0.9", "it mentions a score"),  # main: 1.0
    ("No, score 0.2", "it mentions a score"),  # main: 0.0
    ("No; a score of 0.2.", "it mentions a score"),  # main: 0.0
    ("Yes - score 0.9", "it mentions a score"),  # main: 1.0
    ("Yes \u2014 score 0.9", "it mentions a score"),  # main: 1.0
    ("yes. score 0.9", "it mentions a score"),  # main: 1.0
    ("Yes.\nScore 0.9", "it mentions a score"),  # main: 1.0
    ("No.\n\nThe score is 0.2.", "it mentions a score"),  # main: 0.0
    ("**Score 0.8**", "could not parse"),
    ("Score **0.8**", "could not parse"),
    ("*Score* 0.8", "could not parse"),
    ("Score `0.8`", "could not parse"),
    ("Score (0.8)", "could not parse"),
    ('Score "0.8"', "could not parse"),
    ("Score is 0.8/1.", "could not parse"),
    ("Score 8/10", "could not parse"),
    ("Score of 8/10.", "could not parse"),
    ("The score is 80%.", "could not parse"),
    ("the score is 0.8 (out of 1).", "could not parse"),
    ("Score 0.8 out of 1", "could not parse"),
    ("Score: 0.8", 0.8),
    ("Score is: 0.8", "could not parse"),
    ("Score of: 0.8", "could not parse"),
    ("My overall score is 0.8.", "could not parse"),
    ("Our final score: 0.8", 0.8),
    ("Their score is 0.8", "could not parse"),
    ("Its score is 0.8", "could not parse"),
    ("Her score is 0.8", "could not parse"),
    ("The final score is 0.8", "could not parse"),
    ("The overall score is 0.8.", "could not parse"),
    ("A score of 0.8.", "could not parse"),
    ("An overall score of 0.8.", "could not parse"),
    ("I would score this 0.8.", "could not parse"),
    ("Final Score 0.8", "could not parse"),
    ("FINAL SCORE 0.8", "could not parse"),
    ("- Score 0.8", "could not parse"),
    ("* Score: 0.8", 0.8),
    ("1. Score 0.8", "more likely a count"),
    ("> Score 0.8", "could not parse"),
    ("> The score is 0.8.", "could not parse"),
    ("Score 0.8\nReason: fine", "could not parse"),
    ("Reasoning: fine\nScore 0.8", "could not parse"),
    ("Reasoning: fine.\n\nThe score is 0.8.", "could not parse"),
    ("Score 0.8 \u2014 good answer", "could not parse"),
    ("Score 0.8, good answer", "could not parse"),
    ("Score 0.8 (minor issues)", "could not parse"),
    ("Score 0.8; minor issues", "could not parse"),
    ("Score 0.8.\nThe answer is good.", "could not parse"),
    (
        "Score: 0.8.\nA score of 1 would require citations.",
        "it mentions a score",
    ),  # main: 0.8
    ("score\t0.8", "could not parse"),
    ("score\xa00.8", "could not parse"),
    ("Score 0.80", "could not parse"),
    ("Score .8", "could not parse"),
    ("Score 1", "could not parse"),
    ("Score 0", "could not parse"),
    ("The score is 1.", "could not parse"),
    ("Overall - score 0.8", "could not parse"),
    ("Overall \u2014 the score is 0.8.", "could not parse"),
    ("Final: the score is 0.8.", "could not parse"),
    ("yes, yes, score 0.8", "it mentions a score"),  # main: 1.0
    ("Final verdict: score 0.8", "could not parse"),
    ("Verdict: yes. Score 0.8", "could not parse"),
    ("In summary,\nthe score is 0.8.", "could not parse"),
    ("The score is\n0.8", "could not parse"),
    ("The score is \u201c0.8\u201d.", "could not parse"),
    ("The score is '0.8'.", "could not parse"),
    ("The score is 0.8!!", "could not parse"),
    ("The score is 0.8...", "could not parse"),
    ("The score is 0.8 .", "could not parse"),
    ("The score is 0.8?", "could not parse"),
    ("Is the score 0.8?", "could not parse"),
    ("### Score\n1.", "could not parse"),
    ("### Score\n0", "could not parse"),
    ("## Score\n1 issue found", "could not parse"),
    ("## Score\n\n1\n\n## Reasoning\nGood.", "could not parse"),
    ("# Score\n0.8\n# Notes\nScore 1 would need X", "could not parse"),
    ("### **Score**\n0.8", "could not parse"),
    ("### Score\n`0.8`", "could not parse"),
    ("### Score\n> 0.8", "could not parse"),
    ("### Score\n- 0.8", "could not parse"),
    ("### Score\n0.8 (minor issues)", "could not parse"),
    ("### Score\n1 (correct)", "could not parse"),
    ("### Score\n1, correct", "could not parse"),
    ("### Score\n1 \u2014 correct", "could not parse"),
    ("### Score\n1: correct", "could not parse"),
    ("### Overall Score\n0.8", "could not parse"),
    ("## Score: 0.8", 0.8),
    ("Score\n0.8", "could not parse"),
    ("### Score\n\n**0.8** - good", "could not parse"),
    ("### Score\n1\nThe answer is right.", "could not parse"),
    ("### Score\n1 of 5", "could not parse"),
    ("### Score\nyes", "could not parse"),
    ("Yes.\n### Score\n0", "it mentions a score"),  # main: 1.0
    ("No.\n\n### Score\n1 issue found, minor.", "it mentions a score"),  # main: 0.0
    ("### Score\n0.8\n\nScore: 0.8", 0.8),
    ("### Score\n1/5 criteria met", "could not parse"),
    ("### Score\n3 out of 5", "could not parse"),
    ("### Score\n1 point", "could not parse"),
    ("### Score\n1 point.", "could not parse"),
    ("### Score\n1 !", "could not parse"),
    ("### Score\n1\xa0- correct", "could not parse"),
    ("### Score\n1 -correct", "could not parse"),
    ("### Score\n1 \u2013 correct", "could not parse"),
    ("Score (1-10): 8", "could not parse"),
    ("Score (1-10): 8\nYes", "could not parse"),
    ("Score (1-10): 8\nThe score is 0.8.", "could not parse"),
    ("Score (1-10): 8\n<score>0.8</score>", "could not parse"),
    ("Score (1-10): 8\nScore (0-1): 0.8", "could not parse"),
    ("Score (1-10): 8/10", "could not parse"),
    ("Score (1-5): 4\nScore: 0.75", "it mentions a score"),  # main: 0.75
    ("Score (1-10): 3\nScore: 0.8", "it mentions a score"),  # main: 0.8
    ("Raw score (1-10): 8\nNormalized score: 0.8", "it mentions a score"),  # main: 0.8
    ("Score [1-10]: 8\nFinal score: 0.8", "it mentions a score"),  # main: 0.8
    ("Score (1 to 10): 8\nScore: 0.8", "it mentions a score"),  # main: 0.8
    ("Score (out of 10): 8", "could not parse"),
    ("Score (out of 10): 8\nScore: 0.8", "it mentions a score"),  # main: 0.8
    ("Score (0-1): 0.8\nScore (1-10): 8", "could not parse"),
    (
        "Score (1-10): 8\nScore: 0.8\nOn a 1-10 scale.",
        "it mentions a score",
    ),  # main: 0.8
    (
        "On a 1-10 scale:\nScore (1-10): 8\nScore: 0.8",
        "it mentions a score",
    ),  # main: 0.8
    ("Score (1-10): 8\nScore: 8/10", "it mentions a score"),  # main: 0.8
    ("Score (1-10): 8\nscore: 80%", "it mentions a score"),
    ("Score (1-10): 8.5\nScore: 0.85", "it mentions a score"),  # main: 0.85
    ("Score (1-10): 8\n\nOverall, the score is 0.8.", "could not parse"),
    ("Score (1-10): eight\nScore: 0.8", "it mentions a score"),  # main: 0.8
    (
        '```json\n{"score": 0.4, "reason": "no citation"}\n```\nWait, I misread: the answer does cite the source.\n```json\n{"score": 0.9, "reason": "cites the source"}\n```',
        "could not parse",
    ),
    ('{"score": 0.4}\n\nCorrection: {"score": 0.9}', "could not parse"),
    ('{"score": 0.4}\n\nRevised:\n{"score": 0.9}', "could not parse"),
    ('{"score": 0.4}\n<score>0.9</score>', "could not parse"),
    ('<score>0.9</score>\n{"score": 0.4}', "could not parse"),
    ('{"score": 0.4}\n\nOverall, the score is 0.9.', "could not parse"),
    ('{"score": 0.4}\n\n### Score\n0.9', "could not parse"),
    ("<score>0.4</score>\n\nOverall, the score is 0.9.", "could not parse"),
    ("<score>0.4</score>\n\n## Score\n0.9", "could not parse"),
    ("Score: 0.4\n\nOverall, the score is 0.9.", "it mentions a score"),  # main: 0.4
    ("Score: 0.4\n\n## Score\n0.9", "it mentions a score"),  # main: 0.4
    ('{"score": 0.4}\n\nScore: 0.9', "it mentions a score"),  # main: 0.9
    ('{"score": 0.4}\n"score": 0.9', "could not parse"),
    ('{"score": 0.4}\nscore = 0.9', "it mentions a score"),  # main: 0.9
    ('{"score": 0.4}\n**Final score** 0.9', "could not parse"),
    ('{"score": 0.4}\nFinal score: 0.9', "it mentions a score"),  # main: 0.9
    ('{"score": 1}\n\nI rated this on a 1-10 scale.', "could not parse"),
    (
        '{"score": 1, "reason": "poor"}\nOn a 1-10 scale, this is poor.',
        "could not parse",
    ),
    ('```json\n{"score": 1}\n```\nScale used: 1-10.', "could not parse"),
    ("<score>1</score>\nI used a 1-10 scale.", "could not parse"),
    ("Score: 1\nI used a 1-10 scale.", "inside a scale"),  # main: 1.0
    ("1\nI used a 1-10 scale.", "more likely a count"),
    (
        '{"score": 0.0, "reason": "<why>"}\n\nMy evaluation:\n{"score": 0.8, "reason": "mostly right"}',
        "could not parse",
    ),
    (
        "Score: 0.6\nAfter reconsidering:\n<score>0.8</score>",
        "it mentions a score",
    ),  # main: 0.6
    ("<score>0.8</score>\nOn a 1-10 scale, normalized score: 0.8", 0.8),
    (
        "On a 1-10 scale I would say 8, so normalized score: 0.8\n<score>0.8</score>",
        0.8,
    ),
    ('{"score": 0.8}\nOn a 1-10 scale I would say 8, so normalized score: 0.8', 0.8),
    ("<score>0.8</score>\nScore: 8/10 = 0.8", "not one number"),  # main: 0.8
    (
        "Reasoning: accurate, but no citation. Score: 8/10 = 0.8\n<score>0.8</score>",
        "not one number",
    ),  # main: 0.8
    ("<score>0.75</score>\nScore: 3/4 = 0.75", "not one number"),  # main: 0.75
    ('{"score": 0.8}\nScore: 8/10 = 0.8', "not one number"),  # main: 0.8
    (
        '```json\n{"score": 0.8, "reason": "accurate"}\n```\nScore: 8/10 = 0.8',
        "not one number",
    ),  # main: 0.8
    ("<score>0.8</score>\nScore: 0.8 (on a 1-10 scale, 8)", 0.8),
    ("<score>0.8</score>\nScore: 0.8-0.85", "not one number"),  # main: 0.8
    ("<score>0.8</score>\n\nScore: 0.8, 0.9", "not one number"),  # main: 0.8
    (
        "<score>0.5</score>\nScore: 1 of 2 criteria met",
        "a rank or a share",
    ),  # main: 1.0
    ("Score: 8/10 = 0.8", "not one number"),  # main: 0.8
    ('{"score": 0.4}{"score": 0.9}', "could not parse"),
    ("<score>0.4</score><score>0.4</score>", "could not parse"),
    ("Score: 8/10 = 0.9", "not one number"),  # main: 0.8
    ("8/10 = 0.9", "not one number"),  # main: 0.8
    ("<score>0.8</score>\nScore: 8/10 = 0.9", "not one number"),  # main: 0.8
    ("Score: 3/4 = 0.75 = 75%", "not one number"),  # main: 0.75
    ("Score: 0.5 = 1/2 = 0.6", "not one number"),  # main: 0.5
    ('{"score": "8/10 = 0.9"}', "not one number"),
    ('{"SCORE": 0.7}', 0.7),  # main: refused
    ('{"sCoRe": "70%"}', 0.7),  # main: refused
    ('{"score": 0.8, "Score": 0.8}', 0.8),  # main: refused
    ('{"Score": 0.8, "Score": 0.8}', "its JSON `score` twice"),
    ('{"accuracy_score": 0.3, "score": 0.8}', 0.8),  # main: refused
    ('{"Accuracy_Score": 0.3, "Score": 0.8}', 0.8),  # main: refused
    ('{"scores": 0.3, "Score": 0.8}', 0.8),  # main: refused
    ('{"\u017fcore": 0.3, "score": 0.8}', 0.8),  # main: refused
    ('{"result": {"SCORE": 0.4}, "score": 0.4}', 0.4),  # main: refused
    ('{"result": {"SCORE": 0.4}, "score": 0.9}', 0.9),  # main: refused
    ('[{"a": {"score": 0.2}}, {"Score": 0.7}]', "could not parse"),
    ('{"Score": 0.4}\n<score>0.9</score>', "could not parse"),
    ('{"score": 0.4}\nScore: 0.9', "it mentions a score"),  # main: 0.9
    ('{"score": 0.8, "reason": "ok"}\nScore: 0.3', "it mentions a score"),  # main: 0.3
    ('{"score": 0.8,}', "could not parse"),
    ('{"Score": 0.8,}', "could not parse"),
    ("{'score': 0.7}", "could not parse"),
    ("{score: 0.6}", "could not parse"),  # main: 0.6
    ('{"score": 0.8, "reason": "ok"', "could not parse"),
    ('{"score": 0.8, "score": 0.3,}', "could not parse"),
    ('{"score": 0.8,}\n<score>0.8</score>', "could not parse"),
    ('{"score": 0.8,} {"score": 0.8}', "could not parse"),
    ('{"score": 0.8,}\n{"score": 0.3}', "could not parse"),
    ('{"' * 400, "could not parse"),
    ("Score: 0.3\n" + '{"a": [' * 3000, 0.3),
    (
        'No. The prediction {"label": "POSITIVE", "score": 0.9998} is wrong: the reference label is NEGATIVE.',
        "it mentions a score",
    ),  # main: 0.0
    (
        'No.\n\nThe candidate output:\n```json\n{"label": "POSITIVE", "score": 0.98}\n```\nThe reference label is NEGATIVE, so the prediction is wrong.',
        "it mentions a score",
    ),  # main: 0.0
    (
        'No. The candidate returned {"player": "Alice", "score": 1}, but the reference says Bob won.',
        "it mentions a score",
    ),  # main: 0.0
    (
        'No - the model output {"team": "A", "score": 1} does not match the reference {"team": "B", "score": 3}.',
        "it mentions a score",
    ),  # main: 0.0
    (
        'Yes, the output {"name": "Bob", "score": 3} matches the reference exactly.',
        "it mentions a score",
    ),  # main: 1.0
    (
        'The candidate returned {"player": "Alice", "score": 1}, which matches.\nScore: 0.2',
        "it mentions a score",
    ),  # main: 0.2
    (
        'Incorrect. Expected {"score": 0} but got {"score": 1}.\nScore: 0',
        "it mentions a score",
    ),  # main: 0.0
    (
        'The candidate\'s JSON is {"student": "Kim", "score": 0.95}. The reference has 0.59, so it is wrong.\n\nno',
        "could not parse",
    ),
    (
        'Score: 0\nThe classifier output {"label": "POSITIVE", "score": 0.97} does not match the reference.',
        "it mentions a score",
    ),  # main: 0.0
    ('No.\n{"score": 0.9}', "it mentions a score"),  # main: 0.0
    ('No. The prediction "score": 0.9 is wrong.', "it mentions a score"),  # main: 0.0
    (
        "No. The prediction <score>0.9</score> is wrong.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "No. The candidate wrote <score>1</score> but the reference requires 2.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "No, the XML has <score>3</score> but the reference says 5.",
        "it mentions a score",
    ),  # main: 0.0
    (
        'Here is my evaluation:\n```json\n{"score": 0.8, "reason": "ok"}\n```',
        "could not parse",
    ),
    ('The answer is mostly right.\n{"score": 0.8}', "could not parse"),
    (
        '```json\n{"score": 0.4}\n```\nWait, I misread.\n```json\n{"score": 0.9}\n```',
        "could not parse",
    ),
    ('{"score": "Score: 0.8"}', "not one number"),  # main: 0.8
    ('<score>{"score": 0.8}</score>', "could not parse"),
    (
        "No. The candidate wrote {score: 0.9} in its output.",
        "it mentions a score",
    ),  # main: 0.9
    (
        'No. The output was {"xml": "<score>0.9</score>"}.',
        "it mentions a score",
    ),  # main: 0.0
    ("Yes. The reference is {score: 3}.", "it mentions a score"),
    (
        "Score: 0.4\nThe candidate printed {score: 0.9}.",
        "it mentions a score",
    ),  # main: 0.4
    ("No. Its config is {\n  score: 1\n}", "it mentions a score"),  # main: 1.0
    (
        '{"criteria": [{"name": "accuracy", "score": 1}], "overall_score": 0.4}',
        "no top-level `score`",
    ),
    (
        '{"criteria": [{"name": "accuracy", "score": 1}, {"name": "completeness", "score": 1}], "final_score": 0.6}',
        "no top-level `score`",
    ),
    (
        '{"accuracy": {"score": 0.9, "comment": "ok"}, "style": {"rating": 0.3}, "overall": 0.6}',
        "no top-level `score`",
    ),
    (
        '```json\n{"evaluation": [{"criterion": "factual", "score": 0}, {"criterion": "cited", "score": 0}], "total": 0.5}\n```',
        "no top-level `score`",
    ),
    ('{"verdict": "no", "confidence": {"score": 0.9}}', "no top-level `score`"),
    ("final_score: 0.6", 0.6),
    ('{"final_score": 0.6}', "no top-level `score`"),
    ('{"criteria": [{"score": 0.9}], "final_score": 0.6}', "no top-level `score`"),
    ('{"criteria": [{"score": 0.9}], "final_score": 0.6,}', "could not parse"),
    (
        'final_score: 0.6\n{"criteria": [{"score": 0.9}]}',
        "it mentions a score",
    ),  # main: 0.6
    ('{"criteria": [{"score": 0.9}], "score": 0.9}', 0.9),  # main: refused
    ('{"evaluation": {"score": 0.8, "reason": "ok"}}', "no top-level `score`"),
    (
        "All sub-scores are on a 1-10 scale.\nAccuracy score: 9\nClarity score: 7\nOverall score: 8\nConfidence score: 0.6",
        "inside a scale",
    ),
    ("On a 1-10 scale:\nScore: 2\nConfidence score: 0.9", "inside a scale"),
    ("Score (1-10): 2\nConfidence score: 0.9", "it mentions a score"),  # main: 0.9
    ("On a 1-10 scale:\nScore: 2\n<score>0.9</score>", "inside a scale"),
    ('On a 1-10 scale, score: 1.\n\n{"score": 0.9}', "inside a scale"),  # main: 1.0
    (
        'Score: 1\n\nI used a 1-10 scale.\n\n{"confidence": {"score": 0.3}}',
        "inside a scale",
    ),  # main: 1.0
    ("<score>0.9</score>\nOn a 1-10 scale, score: 2", "inside a scale"),
    ('{"score": 0.9}\nOn a 1-10 scale, my score: 2', "inside a scale"),
    ("Score: 2\n<score>0.9</score>", r"outside \[0, 1\]"),
    (
        "Accuracy score: 9\nClarity score: 7\nOverall score: 8\nConfidence score: 0.6",
        "different scores",
    ),
    ("On a 1-10 scale:\nScore: 8\n<score>0.8</score>", "inside a scale"),
    ("On a 1-10 scale:\nScore: 1\n<score>0.9</score>", "inside a scale"),  # main: 1.0
    (
        "The 1-5 Likert scale is explained well.\nAccuracy score: 1\nClarity score: 0.5\nOverall score: 1",
        "inside a scale",
    ),  # main: 1.0
    (
        "Accuracy score: 1\nClarity score: 0.5\nOverall score: 1",
        "different scores",
    ),  # main: 1.0
    ('{"score": 1, "scale": "1-10"}', "inside a scale"),
    ('{"scale": "1-10", "score": 1}', "inside a scale"),
    ('{"score": 1, "scale": "1 to 10"}', "inside a scale"),
    ('{"score": 1, "rating_scale": "1-10"}', "inside a scale"),
    ('{"score": 1, "scale": [1, 10]}', "inside a scale"),
    ("scale: 1-10\nscore: 1", "inside a scale"),  # main: 1.0
    ('"scale": "1-10", "score": 1', "could not parse"),
    ('{"score": 1, "reason": "Poor. On a 1-10 scale."}', "inside a scale"),
    ('{"score": 1, "reason": "Poor answer (scale 1-10)."}', "inside a scale"),
    (
        '{"score": 1, "reason": "Poor answer.", "scale": "1-10 (10 is best)"}',
        "inside a scale",
    ),
    (
        "Score: 0.8\n"
        + "The tests pass. " * 80
        + "\n```go\nvar cases = []struct{\n"
        + "".join(f'    {{"case{i}", {i}}},\n' for i in range(44))
        + "}\n```",
        0.8,
    ),
    (
        "Score: 0.8\n"
        + "".join(f'{{"id": {i}, "active": True, "tags": None}}\n' for i in range(100)),
        0.8,
    ),
    ("<score>2/3 = 0.6666666666666666</score>", "could not parse"),
    (
        "Final score: 2/3 = 0.6666666666666666",
        "not one number",
    ),  # main: 0.6666666666666666
    ("Score: 0.6666666666666666 = 2/3", "not one number"),  # main: 0.6666666666666666
    ("Score: 2/3 = 0.67", "not one number"),  # main: 0.6666666666666666
    ("Score: 5/6 = 0.83", "not one number"),  # main: 0.8333333333333334
    ("Final score: 7/9 = 0.78", "not one number"),  # main: 0.7777777777777778
    ("Score: 2/3 = 0.667", "not one number"),  # main: 0.6666666666666666
    ("Score: 1/3 = 0.3333333333333333", "not one number"),  # main: 0.3333333333333333
    ("Score: 2/3\n<score>0.6666666666666666</score>", 0.6666666666666666),
    ("Score: 0.67 (2/3)", 0.67),
    ("Score: 2/3 \u2248 0.67", 0.6666666666666666),
    ("Score: 5/6 \u2248 0.83", 0.8333333333333334),
    ("Score: 0.83 (5/6)", 0.83),
    (
        "Score: 4/6 = 0.67\n<score>0.67</score>",
        "not one number",
    ),  # main: 0.6666666666666666
    ("Score: 1/3\nScore: 0.3333333333333333", 0.3333333333333333),
    (
        "Yes. The model output <score>0.2</score> matches the reference.",
        "it mentions a score",
    ),  # main: 1.0
    (
        "Score: 0.4\nThe candidate printed <score>0.9</score> twice.",
        "it mentions a score",
    ),  # main: 0.4
    ("No.\nThe candidate wrote: <score>1</score>", "it mentions a score"),  # main: 0.0
    (
        "The candidate wrote <score>0.95</score>, which is wrong.\n\nno",
        "could not parse",
    ),
    (
        "<reasoning>The answer is right.</reasoning>\n<score>0.8</score>",
        "could not parse",
    ),
    (
        "<reasoning>\nThe answer is right.\n</reasoning>\n<score>0.8</score>",
        "could not parse",
    ),
    (
        "<reasoning>The answer is right.</reasoning><score>0.8</score>",
        "could not parse",
    ),
    ("**<score>0.8</score>**", "could not parse"),
    ("  <score>0.8</score>  ", "could not parse"),
    ("<score>\n0.8\n</score>", "could not parse"),
    ("<score>0.8</score>\n<score>0.8</score>", "could not parse"),
    ("<score>0.8</score>\n<score>0.9</score>", "could not parse"),
    ("<score>0.8</score> <score>0.8</score>", "could not parse"),
    ("Score: <score>0.8</score>", "not a number"),
    ("- <score>0.8</score>", "could not parse"),
    ('The output was {"x": 1} score 0.4', "could not parse"),
    ("The output was <score>1</score> score 0.4", "could not parse"),
    ("```\n{score: 0.6}\n```", 0.6),
    ("{score: 0.6, details: {score: 0.1}}", "could not parse"),  # main: 0.6
    ("{score: 0.6} and more", "could not parse"),  # main: 0.6
    ("{a} {score: 0.6}", "could not parse"),  # main: 0.6
    ('{"score": 0.8, "scale": "1-10"}', 0.8),  # main: refused
    ('{"score": 1, "scale": "0-1"}', 1.0),  # main: refused
    ('{"score": 0.8, "scale": "0 to 1"}', 0.8),  # main: refused
    ('{"score": 1, "details": {"scale": "1-5"}}', "inside a scale"),
    ('{"score": "8/10", "scale": "1-10"}', 0.8),  # main: refused
    ('{"score": 1, "Scale_Used": "1-10"}', "inside a scale"),
    ("1) The answer is right", "more likely a count"),
    ("No. It falls short of a score of 1.", "it mentions a score"),  # main: 0.0
    ("No - it would not earn a score of 1.", "it mentions a score"),  # main: 0.0
    (
        "Yes. A score of 0 would mean the answer is wrong, which it is not.",
        "it mentions a score",
    ),  # main: 1.0
    (
        "Yes, though a stricter grader might score 0 on style.",
        "it mentions a score",
    ),  # main: 1.0
    (
        "No. Missing the key fact means it cannot score 1.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "No, a perfect score is 1 and this is far from it.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "No. The maximum score is 1; this answer gets nowhere near.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "No. To score 1 the answer must mention Paris.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "0.3\n\nThe answer would need the citation to score 1.",
        "it mentions a score",
    ),  # main: 0.3
    (
        "0.3 - to score 1 the answer needs the citation.",
        "it mentions a score",
    ),  # main: 0.3
    (
        "No. Rubric: score 1 if the answer is correct; it is not.",
        "it mentions a score",
    ),  # main: 0.0
    (
        "0.2 - the answer would only score 1 if it cited the source",
        "it mentions a score",
    ),  # main: 0.2
    (
        "No.\n\nThe answer is wrong. A score of 1 requires the exact date.",
        "it mentions a score",
    ),  # main: 0.0
    ("Score: N/A - a score of 1 would require a citation", "not a number"),
    ("Score: N/A \u2014 a score of 1 would require a citation", "not a number"),
    (
        "Per the rubric (score 1 if the answer names Paris, else 0): no.",
        "could not parse",
    ),
    ("Score: 0.8\n\nScore breakdown:\n- accuracy: 1\n- style: 0.5", 0.8),
    ("Score: 0.8\nSub-score (accuracy): 1", "it mentions a score"),  # main: 0.8
    ("Score: 0.75\n\nThe response scored 1 on accuracy.", 0.75),
    ("The answer is partially correct. I'd score it 0.6.", "could not parse"),
    ("I give it a score of 0.8 because it misses 1 point.", "could not parse"),
    ("I'd give a score of 0.8 out of 1.", "could not parse"),
    ("No. score: n/a", "not a number"),  # main: 0.0
    ("My score is 0.8.", "could not parse"),
    ("score is 0.8 out of 1.0", "could not parse"),
    ("**My final score** is 0.7.", "could not parse"),
    ("Yes - score 0.4", "it mentions a score"),  # main: 1.0
    ("yes, score 0.5 0.6", "it mentions a score"),  # main: 1.0
    (
        '{"score": 0.3, "reason": "A score of 1 would require citing the source."}',
        0.3,
    ),  # main: refused
    (
        "<score>0.3</score>\nTo score 1 the answer must cite the source.",
        "could not parse",
    ),
    ('{"score": 0.7}', 0.7),  # main: refused
    ('{"reason": "ok", "score": 0.7}', 0.7),  # main: refused
    ('{"score": "0.7"}', 0.7),  # main: refused
    ('{"score": 1e-3}', 0.001),  # main: refused
    ('```json\n{"score": 0.6}\n```', 0.6),  # main: refused
    ('{"score": 7}', r"outside \[0, 1\]"),
    ('{"result": {"score": 0.7}}', "no top-level `score`"),
    ("<score>0.8</score>", "could not parse"),
    ("<SCORE> 8/10 </SCORE>", "could not parse"),
    ("<score>0.8</score> <score>0.9</score>", "could not parse"),
    ("Score [0-1]: 0.75", "could not parse"),
    ("Score (0-1 scale): 0.8", "could not parse"),
    ("Score (scale of 0 to 1): 0.8", "could not parse"),
    ("Score out of 1: 0.75", "could not parse"),
    ("Score (out of 10): 7/10", "could not parse"),
    ("## **Score**\n\n0.8", "could not parse"),
    ("### Score\nhigh", "could not parse"),
    ("Score: 0.5, 0.6\r\nReason: two runs", "not one number"),  # main: 0.5
    ("Score: 0.5, 0.6\rReason", "not one number"),  # main: 0.5
    ("Score: 0.5, 0.6\u2028more", "not one number"),  # main: 0.5
    ("Score: 0.5, 0.6\x0bmore", "not one number"),  # main: 0.5
    ("Score: 0.5, 0.6\x85more", "not one number"),  # main: 0.5
    ("Score: 0.8 \u2013\r\n0.9", "not one number"),  # main: 0.8
    ("Score: 0.8 \u2013\r0.9", "not one number"),  # main: 0.8
    ("0.5, 0.6\r\nmore", "not one number"),  # main: 0.5
    ("Score: 0.9\r\n- 2 issues", 0.9),
]


@pytest.mark.parametrize("reply, expected", _REVIEWED)
def test_parse_score_reads_or_refuses_each_reviewed_reply(reply, expected):
    """Each reply reads, or is refused, as the round 13 grammar says
    (`parse_score`'s docstring): JSON, then labels, then a verdict, then a
    leading number, a number read whole or refused, never in part.

    Regression: rounds 8 to 12 found misreads in each form the grammar
    read beyond these (labels with no colon, headings, `<score>`
    elements, quoted JSON, equations), and round 13 dropped those forms. A
    stated score in quotes or brackets, in Unicode digits or after a
    U+2212 minus was skipped and the verdict read ('no. score: "0.9"' read
    0.0); a run-on or ranged number read as its first part ('score: 0,8'
    read 0.0, 'score: 8 / 10 / 2' 0.8); 'score: 1 out of 10' read 1.0."""
    if isinstance(expected, float):
        got = parse_score(reply)
        assert type(got) is float and got == expected
    else:
        with pytest.raises(ValueError, match=expected):
            parse_score(reply)


def test_a_blank_is_unicode_horizontal_whitespace():
    """The parser's blank is exactly a tab and the space separators
    (category Zs) of the running Python's Unicode, never a line break:
    the class is written out, so a Unicode release that adds one fails
    here rather than reading a range as its first number."""
    from mushin.llm._judge import _BLANK

    blank = re.compile(_BLANK)
    found = {chr(c) for c in range(sys.maxunicode + 1) if blank.fullmatch(chr(c))}
    zs = {
        chr(c)
        for c in range(sys.maxunicode + 1)
        if unicodedata.category(chr(c)) == "Zs"
    }
    assert found == zs | {"\t"}


def test_a_reply_with_many_scores_on_one_line_parses_in_linear_time():
    """Whether `scale` follows a number on its line is looked up, not
    searched for from each number to the line's end, which took time
    quadratic in a reply's length: 16,000 labels on one line took about
    a minute, and take well under a second."""
    for reply in (
        "score: 0.5, " * 16_000,
        "score: 0.5 (on a 0-1 scale), " * 16_000,  # a scale beside each
        "On a 1-10 scale, score: 8/10. " * 16_000,  # another scale's range
    ):
        start = time.perf_counter()
        assert parse_score(reply) in (0.5, 0.8)
        assert time.perf_counter() - start < 10


# Scales a reply may name, with the range each states (a top alone is 1 to
# the top); and 0-1 scales.
_OTHER_SCALES = {
    "On a 1-10 scale,": (1, 10),
    "I rate on a scale of 10.\n": (1, 10),
    "(1 to 5 scale)": (1, 5),
    "Using a 10-point scale:\n": (1, 10),
    "scale: 1-100;": (1, 100),
    "on a 1-5 Likert scale": (1, 5),
    "On a 0-10 scale,": (0, 10),
    "Scale used: 0-100.\n": (0, 100),
}
_UNIT_SCALES = ["On a 0-1 scale,", "on a scale of 0 to 1:\n", "[0, 1] scale."]


def _carries_its_scale(text: str) -> bool:
    """Whether a written score is a fraction or a percent."""
    return any(
        mark in text
        for mark in ("/", "\uff0f", "%", "\uff05", "percent", "per cent", "out of")
    )


@settings(deadline=None)
@given(
    written=_in_any_script(),
    scale=st.sampled_from([*_OTHER_SCALES, *_UNIT_SCALES]),
    after=st.booleans(),
)
@example(written=(Fraction(1), "1", True), scale="On a 1-10 scale,", after=False)
@example(written=(Fraction(4, 5), "8/10", False), scale="On a 1-10 scale,", after=False)
@example(written=(Fraction(7, 10), "0.7", False), scale="On a 0-1 scale,", after=False)
@example(written=(Fraction(4, 5), "0.8", False), scale="On a 1-10 scale,", after=True)
@example(written=(Fraction(4, 5), "0.8", False), scale="On a 0-10 scale,", after=True)
def test_a_bare_score_is_refused_in_a_reply_that_names_another_scale(
    written, scale, after
):
    """A reply that names, on any line, before or after its score, a scale
    stated with a range other than 0 to 1 has its score refused when that
    score is a bare number inside the range; one outside it cannot be on
    that scale and is read, and so is a score that carries its scale (a
    fraction, `out of`, a percent), and any score beside a 0-1 scale.

    Regression: round 8d. "On a 1-10 scale, score: 1" read 1.0, the top of
    a 0-1 scale: only a scale named after the number on its line refused
    it. Round 11 (H3): "0.8" beside a 1-10 scale was refused too."""
    value, text, _ = written
    reply = f"score: {text}\n{scale}" if after else f"{scale} score: {text}"
    low, high = _OTHER_SCALES.get(scale, (2, 1))  # (2, 1): no range
    if not _carries_its_scale(text) and low <= value <= high:
        with pytest.raises(ValueError, match="inside a scale"):
            parse_score(reply)
    else:
        assert parse_score(reply) == float(value)


# Prose that names a score with no colon, mid-line or before more words: a
# negated, a hypothetical or a rubric's score, which is not the reply's.
_PROSE_SCORES = [
    "{lead} the answer does not deserve a score of {n}.",
    "{lead} A score of {n} would require citing the source.",
    "{lead} To score {n} the answer must cite it.",
    "{lead}\n\nThe answer would need the citation to score {n}.",
    "{lead} it cannot score {n} without the date.",
    "{lead} Rubric: score {n} if correct; it is not.",
    "{lead}\nAccuracy score {n}, style score {n}",
    # Round 10 (G1): the number's clause ends, its line does not.
    "{lead} A score of {n}, however, would require citing the source.",
    "{lead}\nThe score of {n}, as claimed, is unjustified.",
    "{lead} A score of {n}? Not without a citation.",
    "{lead}\nA score of {n} - a perfect answer - would need the citation.",
    "{lead}\nScore {n}: the answer must name the city. It does not.",
]


# The value each `n` above reads as.
_PROSE_VALUES = {"0": 0.0, "1": 1.0, "0.5": 0.5, "8/10": 0.8, "100%": 1.0}


@settings(deadline=None)
@given(
    lead=st.sampled_from(["No.", "Yes,", "No -", "0.3", "Yes.", "8/10"]),
    label=st.sampled_from([None, "0.5", "1", "0.8"]),
    prose=st.sampled_from(_PROSE_SCORES),
    n=st.sampled_from(list(_PROSE_VALUES)),
)
@example(
    lead="No,",
    label=None,
    prose="{lead} the answer does not deserve a score of {n}.",
    n="1",
)
@example(
    lead="Yes.",
    label="0.5",
    prose="{lead}\nThe score of {n}, as claimed, is unjustified.",
    n="0.5",
)
def test_a_score_named_in_prose_is_never_read_and_must_not_contradict(
    lead, label, prose, n
):
    """A `score` with no colon is prose, never a label, and its number is
    never read; it is a mention, which refuses a reply read by its verdict
    or leading number, and one read by its labels unless the mention
    states their score.

    Regression: round 9 (F1). Round 8 read every `score`, `score is` or
    `score of` followed by a number as a label that beat the verdict: "No,
    the answer does not deserve a score of 1." read 1.0. Round 13 (the
    seventh review): reading the verdict instead read "Yes.\\n### Score\\n0"
    as 1.0."""
    reply = prose.format(lead=lead, n=n)
    if label is not None:
        reply = f"Score: {label}\n{reply}"
    if label is not None and float(label) == _PROSE_VALUES[n]:
        assert parse_score(reply) == float(label)
    else:
        with pytest.raises(ValueError, match="mentions a score"):
            parse_score(reply)


# The three patterns whose blank runs were adjacent, as round 8 wrote them
# (built from the module's own pieces), and the module's rewrites: they
# accept the same text, in time linear in its length.
def _round8_patterns():
    from mushin.llm import _judge as J

    padded = rf"(?:[*_`]|{J._BLANK})*"
    return {
        "_OF_ON": re.compile(
            rf"{padded}[(,]?{J._BLANK}*of(?![^\W\d_]){J._THEN_NUMBER}"
        ),
        "_OUT_OF_ON": re.compile(
            rf"{padded}[(,]?{J._BLANK}*out{J._BLANK}+of(?![^\W\d_])"
        ),
        "_STATED[2]": re.compile(rf"scale{J._BLANK}*:?{J._BLANK}*{J._RANGED}"),
    }


_PATTERN_ATOMS = [" ", "\t", "\u00a0", "*", "_", "`", "(", ",", ":", "of", "out"]
_PATTERN_ATOMS += ["0", "1", "10", "0.5", ".", "-", "to", "scale", "x", "[", "]"]
_PATTERN_ATOMS += [")", "score", "e", "%", "/", "point", "\u3000", "and", ".."]


@settings(deadline=None, max_examples=300)
@given(
    text=st.lists(st.sampled_from(_PATTERN_ATOMS), max_size=14).map("".join),
)
@example(text="  ( of 1")
@example(text="scale :  0 - 1")
@example(text=" , out  of")
def test_the_rewritten_patterns_accept_what_round_8s_accepted(text):
    """`_OF_ON`, `_OUT_OF_ON` and `_STATED[2]`, rewritten so that no two
    blank runs are adjacent, match the same span with the same groups as
    round 8's patterns at every position of any text.

    Regression: round 9 (F3), the reviewers' differential fuzz."""
    from mushin.llm import _judge as J

    new = {"_OF_ON": J._OF_ON, "_OUT_OF_ON": J._OUT_OF_ON, "_STATED[2]": J._STATED[2]}
    for name, old in _round8_patterns().items():
        for at in range(len(text) + 1):
            a, b = old.match(text, at), new[name].match(text, at)
            assert (a is None) == (b is None), (name, text, at)
            if a is not None:
                assert a.span() == b.span() and a.groupdict() == b.groupdict()


# Replies of 200,000 characters that took the parser minutes: blank runs a
# pattern split every way, unclosed wrappers and headers, many labels.
_LONG = 200_000
_LONG_REPLIES = [
    "'0.5' + ' ' * N + 'x'",
    "'score: 0.5 scale' + ' ' * N + 'x'",
    "'0.5' + '\u00a0' * N + 'x'",
    "'scale' + '\t' * N + 'x'",
    "'score: 1' + ' ' * N + 'out' + ' ' * N + 'ofx'",
    "'scale' + ' ' * N + ':' + ' ' * N + 'x'",
    "'yes' + ' ' * N + 'foo score 1'",
    "'score (' * (N // 7)",
    "'<score>' * (N // 7)",
    "'score 0.5 ' * (N // 10)",
    "'score: 0.5, ' * (N // 12)",
    "'{' + ' ' * N",
    "'# ' * (N // 2) + 'score'",
    # Round 10 (G4): a heading's marks, then many labels on its line.
    "'#' + ' ' * (N // 2) + 'score ' * (N // 12)",
    "'#' + '*' * (N // 2) + 'score ' * (N // 12)",
    "'yes, ' + 'score 0.5 ' * (N // 10)",
    # Round 11: many statements of every form, and many a `{` to try.
    "('{\"score\": 0.5}\\n<score>0.5</score>\\nScore: 0.5\\n' * (N // 45))",
    "'{\"a\": [' * (N // 7)",
    "'{' * N",
    "'{x' * (N // 2) + '{\"score\": 0.3}'",
    # Round 12 (J4): many named ranges and many statements to look up in
    # them; walking every range for each statement took 35 s.
    "'Score (1-9): 0.5\\n' * (N // 17)",
    "'score: 0.5\\na 1-9 scale\\n' * (N // 23)",
    "''.join(f'a {k}-{k + 8} scale\\nscore: 0.5\\n' for k in range(1, N // 30))",
    "''.join(f'a {3 * k}-{3 * k + 1} scale\\nscore: 0.5\\n' for k in range(1, N // 30))",
    # Quotations: many braces, nested deep or not, and a reply that opens
    # as JSON and is not; many `<score>` elements on a line, or alone.
    # Round 13 (K9): a long run of blanks, then many elements on its line;
    # many labels; one long JSON reply.
    "' ' * (N // 2) + '<score></score>' * (N // 30)",
    "'score: 0.5\\n' * (N // 11)",
    "'{\"score\": 0.5, \"reason\": \"' + 'x' * N + '\"}'",
    # Round 13b: many mentions after a label, of each form; many braces and
    # backtick runs to count.
    "'Score: 0.5\\n' + 'the score is 0.5 ' * (N // 17)",
    "'Score: 0.5\\n' + 'score ' * (N // 6)",
    "'Score: 0.5\\n' + 'score ' * (N // 12) + '0.5'",
    "'Score: 0.5\\n' + '<score>0.5</score>' * (N // 18)",
    "'Score: 0.5\\n' + '### score\\n0.5\\n' * (N // 16)",
    "'Score: 0.5\\n' + '{' * (N // 4) + 'score: 0.5 ' * (N // 22)",
    "''.join('`' * (k % 7 + 1) + '{' for k in range(N // 5)) + 'Score: 0.5'",
    "'<score>0.5</score>' * (N // 18)",
    "'<score>0.5</score>\\n' * (N // 19)",
    "'{}' * (N // 2) + 'score: 0.5'",
    "'{' * (N // 2) + '}' * (N // 2) + 'score: 0.5'",
    "'{\"a\": ' * (N // 6) + '1' + '}' * (N // 6)",
    # Round 14 (M1): many words `score` before one number, then a long run
    # after it, which was read again for each word (minutes); many labels
    # in braces that do not read, each building an error that held the
    # whole reply (13 s).
    "'Score: 0.5\\n' + 'score ' * (N // 12) + '0.5' + 'a' * (N // 2)",
    "'Score: 0.5\\n' + 'score ' * (N // 12) + '0.5' + '*' * (N // 2)",
    "'Score: 0.5\\n' + 'score ' * (N // 12) + '0.5' + ' ' * (N // 2) + 'x'",
    "'Score: 0.5\\n{' + 'score: x ' * (N // 9)",
    # Round 15 (N5): many mentions whose numbers have a zero denominator,
    # each building an error that quoted the whole reply (14 s).
    "'Yes.\\n' + 'score 1/0\\n' * (N // 10)",
    "'Yes.\\n' + '<score>1/0</score>' * (N // 18)",
    "'Yes.\\n' + '### score\\n1/0\\n' * (N // 14)",
    "'Score: 0.5\\n' + 'score 1/0 ' * (N // 10)",
]


class _Quoted(str):
    """A reply that counts the messages it is quoted in: each `repr`,
    `str` or `format` of it (a slice of it is a plain str, and bounded)."""

    quoted = 0

    def __repr__(self):
        self.quoted += 1
        return super().__repr__()

    def __str__(self):
        self.quoted += 1
        return super().__str__()

    def __format__(self, spec):
        self.quoted += 1
        return super().__format__(spec)


# Replies with `k` mentions of one form, each the reads of what follows a
# number (`_refused`) it adds: 0 for words `score` before one number with
# a long run after it, and for labels in braces that do not read; 1 for a
# mention of its own number with a zero denominator, of each form.
_MANY_MENTIONS = {
    "words, then a run": (
        lambda k: "Score: 0.5\n" + "score " * k + "0.5" + "a" * 500,
        0,
    ),
    "words, then marks": (
        lambda k: "Score: 0.5\n" + "score " * k + "0.5" + "*" * 500,
        0,
    ),
    "words, then blanks": (
        lambda k: "Score: 0.5\n" + "score " * k + "0.5" + " " * 500 + "x",
        0,
    ),
    "words on a verdict": (lambda k: "Yes, " + "score " * k + "1" + "*" * 500, 0),
    "labels in braces": (lambda k: "Score: 0.5\n{" + "score: x " * k, 0),
    "labels in braces, then words": (
        lambda k: "Score: 0.5\n{" + "score: x " * k + "}\n" + "score " * k + "0.5",
        0,
    ),
    "words over 1/0": (lambda k: "Yes.\n" + "score 1/0\n" * k, 1),
    "elements of 1/0": (lambda k: "Yes.\n" + "<score>1/0</score>" * k, 1),
    "headings over 1/0": (lambda k: "Yes.\n" + "### score\n1/0\n" * k, 1),
    "labels, then words over 1/0": (
        lambda k: "Score: 0.5\n" + "score 1/0 " * k,
        1,
    ),
    "a leading number, then words over 0 out of 0": (
        lambda k: "0.5\n" + "score 0 out of 0\n" * k,
        1,
    ),
}


@pytest.mark.parametrize("form", _MANY_MENTIONS)
def test_reading_a_mention_costs_the_same_however_many_there_are(form):
    """Counted, not timed, for 10 mentions and for 1,000. The number after
    many words `score` on its line is read once, not once for each word
    before it, and a mention of its own number adds one read. The first
    label in braces that does not read ends the check, so errors are built
    (`_unparsed`) as often for 1,000 such labels as for 10. And the reply
    is quoted in a message as often (at most once): no error a mention's
    read raises, and the check discards, quotes it.

    Regression: round 14 (M1). Each word re-read the number and the run
    after it, and each label built an error holding the whole reply:
    "Score: 0.5\\n" + "score " * 8333 + "0.5" + "*" * 50000 took 70 s.
    Round 15 (N5): each mention whose number has a zero denominator built
    an error quoting the whole reply, then discarded it: "Yes.\\n" +
    "score 1/0\\n" * 20000 took 14 s."""
    from mushin.llm import _judge

    make, per_mention = _MANY_MENTIONS[form]

    def counted(k):
        calls = {"_refused": 0, "_unparsed": 0}
        reply = _Quoted(make(k))
        with pytest.MonkeyPatch.context() as patch:
            for name in calls:
                real = getattr(_judge, name)

                def count(*args, _name=name, _real=real, **kwargs):
                    calls[_name] += 1
                    return _real(*args, **kwargs)

                patch.setattr(_judge, name, count)
            try:
                outcome = _judge.parse_score(reply)
            except ValueError as refused:
                # Why, without the reply, which differs in length.
                outcome = str(refused).rsplit(" (it ", 1)[-1].split(")")[0]
        return calls["_refused"], calls["_unparsed"], reply.quoted, outcome

    few, many = counted(10), counted(1000)
    assert many[0] - few[0] == per_mention * 990, (few, many)
    assert few[1:] == many[1:]
    assert many[2] <= 1


@settings(deadline=None, max_examples=300)
@given(
    text=st.lists(
        st.sampled_from(
            [
                *("score", "Score:", "score:", "{", "}", "<score>", "</score>"),
                *("### score\n", "yes", "No.", "1/0", "0/0", "0.5", "1/2"),
                *("8 out of 0", "80%", "1", "0", "\n", "a 1-10 scale", "x"),
                *("the score is", "`", "**", "score: x", "9" * 5000),
            ]
        ),
        max_size=12,
    ).map(" ".join)
)
@example(text="Yes.\nscore 1/0")
@example(text="Score: 0.5\n{score: x")
@example(text="Score: 0.5\n{score: 1/0}")
def test_a_reply_is_quoted_only_in_the_error_that_refuses_it(text):
    """A reply that is read is quoted in no message, and one that is
    refused in at most one, the refusal: no error built along the way and
    discarded quotes it, as building one for each of many mentions took
    time quadratic in the reply's length.

    Regression: round 15 (N5)."""
    reply = _Quoted(text)
    try:
        parse_score(reply)
    except ValueError:
        assert reply.quoted <= 1
    else:
        assert reply.quoted == 0


def test_replies_of_200k_characters_parse_in_seconds(tmp_path):
    """Each reply, 200,000 characters long, is parsed (or refused) in a few
    seconds, in a subprocess with a timeout, so a parser that backtracks
    quadratically fails here rather than hangs the suite.

    Regression: round 9 (F3). "0.5" and 40,000 spaces took 5 s, and 100,000
    minutes: two adjacent blank runs were split every way."""
    import subprocess
    from pathlib import Path

    from mushin.llm import _judge

    script = tmp_path / "long.py"
    script.write_text(
        "import importlib.util, sys, time\n"
        f"spec = importlib.util.spec_from_file_location('j', {str(Path(_judge.__file__))!r})\n"
        "j = importlib.util.module_from_spec(spec); spec.loader.exec_module(j)\n"
        f"N = {_LONG}\n"
        f"for reply in [{', '.join(_LONG_REPLIES)}]:\n"
        "    start = time.perf_counter()\n"
        "    try: j.parse_score(reply)\n"
        "    except ValueError: pass\n"
        "    print(round(time.perf_counter() - start, 3))\n",
        # Python reads a script as UTF-8; the replies hold non-ASCII blanks,
        # which the locale's encoding (cp1252 on Windows) would write otherwise.
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    times = [float(t) for t in done.stdout.split()]
    assert len(times) == len(_LONG_REPLIES)
    assert max(times) < 10, dict(zip(_LONG_REPLIES, times, strict=True))


# Labels in each form rule 2 reads, `{x}` the written value; lines that
# state no score; and mentions of a score in forms no rule reads, `{x}`
# their value, which must agree with the labels.
_LABEL_FORMS = [
    "Score: {x}",
    "**Score**: {x}",
    "final_score: {x}",
    "score = {x}",
    "Score: ({x})",
    'overall_score: "{x}"',
    "Score\uff1a {x}",
    "The answer is right. Score: {x}",
]
_BETWEEN = ["The answer is mostly right.", "Wait, I misread the source.", ""]
_BETWEEN += ["Reasoning: `if (x) {` opens a block.", "The set is \\{1, 2\\}."]
_MENTION_FORMS = [
    "The score is {x}.",
    "<score>{x}</score>",
    'The candidate returned {{"score": {x}}}.',
    "### Score\n{x}",
    "Its config holds {{score: {x}}}.",
    "A score of {x} would be fair.",
]
# Written values: each a (value, text) pair.
_STATED_VALUES = [
    (Fraction(3, 10), "0.3"),
    (Fraction(4, 5), "0.8"),
    (Fraction(4, 5), "8/10"),
    (Fraction(4, 5), "80%"),
    (Fraction(7, 10), "0.70"),
    (Fraction(1, 3), "1/3"),
    (Fraction(3333333333333333, 10**16), "0.3333333333333333"),
]


@st.composite
def _labels(draw):
    """A reply of 1 to 4 labels and 0 to 2 mentions in random forms and
    order, with lines that state no score between them and a verdict or
    number before them; the values the labels state, and those the
    mentions do."""
    parts, values, mentioned = [], [], []
    kinds = ["label"] * draw(st.integers(1, 4)) + ["mention"] * draw(st.integers(0, 2))
    for kind in draw(st.permutations(kinds)):
        value, text = draw(st.sampled_from(_STATED_VALUES))
        forms = _LABEL_FORMS if kind == "label" else _MENTION_FORMS
        (values if kind == "label" else mentioned).append(value)
        parts.append(draw(st.sampled_from(forms)).format(x=text))
        parts.append(draw(st.sampled_from(_BETWEEN)))
    lead = draw(st.sampled_from(["", "No.\n", "Yes.\n", "0.2\n"]))
    return lead + "\n".join(parts), values, mentioned


@settings(deadline=None)
@given(case=_labels())
@example(
    case=("Score: 0.4\nOverall, the score is 0.9.", [Fraction(2, 5)], [Fraction(9, 10)])
)
@example(
    case=("No.\nScore: 1/3\nfinal_score: 0.3333333333333333", [Fraction(1, 3)] * 2, [])
)
@example(
    case=(
        "Score: 0.8\nThe answer earns the score of 0.8.",
        [Fraction(4, 5)],
        [Fraction(4, 5)],
    )
)
def test_labels_are_read_when_they_all_agree(case):
    """A reply's `score:` labels outside braces, however written and
    wherever they stand, give its score when they all agree (the same
    value, or the same float) and every mention of a score in another form
    states it too; labels that differ, or a mention that does not, refuse
    the reply. A verdict or a number before them, prose and braces in code
    or escaped between them are not read.

    Regression: rounds 8 to 12 read labels with no colon, `<score>`
    elements and JSON beside other text as statements too, and each form
    brought misreads ('No. The prediction {"label": "POSITIVE", "score":
    0.9998} is wrong.' read 0.9998); round 13 reads colon labels only, and
    round 13b refuses a reply whose mentions contradict them."""
    reply, values, mentioned = case
    first = float(values[0])
    if any(float(v) != first for v in values):
        with pytest.raises(ValueError, match="different scores"):
            parse_score(reply)
    elif any(float(v) != first for v in mentioned):
        with pytest.raises(ValueError, match="mentions a score"):
            parse_score(reply)
    else:
        assert parse_score(reply) == first


@st.composite
def _json_replies(draw):
    """A reply that is one JSON object, fenced or not: 1 or 2 top-level
    score keys (`score` in any case), other keys, nested `score` keys of
    any value, and a reason that holds a label, with the values the
    top-level keys state."""
    keys = draw(
        st.lists(
            st.sampled_from(["score", "Score", "SCORE"]),
            min_size=1,
            max_size=2,
            unique=True,
        )
    )
    pairs, values = [], []
    for key in keys:
        value, text = draw(st.sampled_from(_STATED_VALUES))
        # A JSON number as written, or a string; a fraction or a percent is
        # JSON only as a string.
        bare = draw(st.booleans()) and not any(c in text for c in "/%")
        written = text if bare else f'"{text}"'
        pairs.append(f'"{key}": {written}')
        values.append(value)
    for _ in range(draw(st.integers(0, 2))):
        nested = draw(st.sampled_from(["0.1", "3", '"high"', '"0.9"']))
        form = draw(
            st.sampled_from(
                ['"details": {{"score": {}}}', '"criteria": [{{"score": {}}}]']
            )
        )
        pairs.append(form.format(nested))
    pairs.append('"reason": "Score: 0.1, a score of 1 would need more."')
    reply = "{" + ", ".join(draw(st.permutations(pairs))) + "}"
    fence = draw(
        st.sampled_from(["{}", "```json\n{}\n```", "```\n{}\n```", "\n  {}  \n"])
    )
    return fence.format(reply), values


@settings(deadline=None)
@given(case=_json_replies())
def test_a_json_reply_is_read_by_its_top_level_score(case):
    """A reply that is one JSON object (in a code fence or not) is read by
    its top-level `score` keys, in any case, which must agree; a nested
    `score` and its other values, a `Score:` label in a string among them,
    are not read.

    Regression: round 12 (J2). A nested sub-score was read as the reply's
    score ('{"verdict": "no", "confidence": {"score": 0.9}}' read 0.9)."""
    reply, values = case
    first = float(values[0])
    if all(float(v) == first for v in values):
        assert parse_score(reply) == first
    else:
        with pytest.raises(ValueError, match="different scores"):
            parse_score(reply)


# Text after a label that states no number.
_NO_NUMBER = st.sampled_from(
    ["high", "N/A", "n/a", "none", "see below", "let me think", "?", "inf", "nan"]
    + ["**high**", "(see below)", "~~0.8~~", "\u00bd", "<score>", '"good"', "-"]
)


@settings(deadline=None)
@given(
    lead=st.sampled_from(["", "yes. ", "No.\n", "0.2 ", "**1**\n", "8/10, "]),
    label=st.sampled_from(["my score: ", "Score: ", "**score**: ", "final_score = "]),
    words=_NO_NUMBER,
    later=st.one_of(st.none(), _in_any_script()),
)
@example(lead="yes. ", label="Score: ", words="high", later=None)
@example(
    lead="before ",
    label="my score: ",
    words="let me think ...",
    later=(Fraction(4, 5), "0.8", False),
)
def test_a_label_with_no_number_never_falls_back_to_a_verdict(
    lead, label, words, later
):
    """A `score:` label followed by no number refuses the reply, rather
    than its leading yes/no or number being read, and so does it beside
    another label that states one: the reply used the label and gave no
    score that reads.

    Regression: round 8 (L1). 'yes, score: n/a' read 1.0 and 'no. score:
    "0.9"' 0.0, the verdict; round 4 (G5) had decided that a malformed
    stated score never falls back to one. Round 13: a label with no number
    is refused beside another too."""
    reply = f"{lead}{label}{words}."
    if later is not None:
        reply += f"\nScore: {later[1]}"
    with pytest.raises(ValueError, match="not a number"):
        parse_score(reply)


# --- The Inspect AI adapter ---------------------------------------------------


def _log(model, rows):
    """``rows``: ``(sample_id, epoch, scores)`` -> a duck-typed Inspect EvalLog."""
    samples = [
        types.SimpleNamespace(id=sid, epoch=ep, scores=scores)
        for sid, ep, scores in rows
    ]
    return types.SimpleNamespace(
        eval=types.SimpleNamespace(model=model), samples=samples
    )


def _scored(value):
    return {"accuracy": types.SimpleNamespace(value=value)}


def _value(model: int, sid: int, epoch: int) -> float:
    return float(1000 * model + 10 * sid + epoch)


@settings(deadline=None)
@given(
    ids=st.sets(st.integers(0, 500), min_size=1, max_size=25),
    n_models=st.integers(2, 3),
    epochs=st.integers(1, 2),
    rnd=st.randoms(),
)
@example(ids=set(range(1, 13)), n_models=2, epochs=1, rnd=random.Random(0))
def test_inspect_sample_ids_come_back_in_their_own_order_and_aligned(
    ids, n_models, epochs, rnd
):
    """Integer Inspect sample ids come back in ascending numeric order, however
    each log lists its samples, and every model's score for an id sits in that
    id's column.

    Regression: 0.14.1 (3e1b63a, #195): ids were sorted as strings, giving
    1, 10, 11, ... 2, 20, a trap for anyone lining `clusters=` up against
    their own ascending order."""
    logs = []
    for m in range(n_models):
        rows = [
            (sid, ep, _scored(_value(m, sid, ep)))
            for sid in ids
            for ep in range(1, epochs + 1)
        ]
        rnd.shuffle(rows)  # each log lists its samples in its own order
        logs.append(_log(f"model/{m}", rows))
    scores, question_ids = adapter.scores_from_logs(logs)
    assert question_ids == sorted(ids)
    for m in range(n_models):
        assert scores[f"model/{m}"].tolist() == [
            [_value(m, sid, ep) for sid in question_ids] for ep in range(1, epochs + 1)
        ]


# (number of scored samples, index the unscored one is inserted at)
_SAMPLES_AND_ERRORED = st.integers(1, 6).flatmap(
    lambda n: st.tuples(st.just(n), st.integers(0, n))
)


@settings(deadline=None)
@given(
    samples=_SAMPLES_AND_ERRORED,
    empty=st.sampled_from([None, {}]),
    scorer=st.sampled_from([None, "accuracy"]),
)
@example(samples=(1, 1), empty={}, scorer=None)
def test_an_errored_inspect_sample_is_reported_as_unscored(samples, empty, scorer):
    """A sample with no scores, wherever it sits in the log and whether its
    scores read back as ``None`` or as ``{}`` (what Inspect writes for a sample
    that errored), is refused as unscored, not as a scorer problem.

    Regression: 0.14.1 (3e1b63a, #195): only `None` was caught, so a real
    errored sample (`scores={}`) produced "pass scorer=<name>" instead."""
    n_items, bad = samples
    rows = [(i, 1, _scored(1.0)) for i in range(n_items)]
    rows.insert(bad, (n_items, 1, empty))
    with pytest.raises(ValueError, match="no scores"):
        adapter.scores_from_logs([_log("model/a", rows)], scorer=scorer)

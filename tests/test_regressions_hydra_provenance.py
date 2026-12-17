# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for fixed bugs in the config record of a cell's
``mushin_provenance.json``: it holds the config as written (interpolations as
their text, an Enum by its name, a Path as its text), with secrets redacted,
whatever interpolation, key or value type holds them, and whichever wrapper
ran the task.

Each test names the release and change that fixed its bug; the bug is the
property's counterexample.
"""

from __future__ import annotations

import enum
import itertools
import json
import re
import string
import tempfile
from pathlib import Path

import hypothesis.strategies as st
import pytest
from hypothesis import HealthCheck, example, given, settings
from omegaconf import OmegaConf

from mushin import MultiRunMetricsWorkflow, multirun
from mushin._hydra import load_yaml
from mushin._provenance import _REDACTED, write_provenance

# --- strategies ---------------------------------------------------------------

# Text that can be neither a secret-named key nor a credential-shaped value:
# the key pattern's words all hold an `a`, `e` or `o` but `pwd`, which keys
# are made without a `w` to miss; every token prefix holds `-`, `_` or upper
# case, and a URL `:`. So a mismatch below is the redaction's doing, never a
# coincidence of the generated text.
_PLAIN = "bcdfghjklmnpqrstuvwxyz0123456789"
_plain_text = st.text(_PLAIN, min_size=1, max_size=8)
_plain_keys = st.text("bcdfghjklmnpqrstvxyz", min_size=1, max_size=6)

_SECRET_WORDS = (
    "api_key",
    "apikey",
    "api-key",
    "secret",
    "password",
    "passwd",
    "credential",
    "auth",
)


def _any_case(word: str) -> st.SearchStrategy[str]:
    return st.lists(st.booleans(), min_size=len(word), max_size=len(word)).map(
        lambda up: "".join(c.upper() if u else c for c, u in zip(word, up))
    )


_plain_words = st.lists(st.text("bcdfg", min_size=1, max_size=3), max_size=1)

# A key the record redacts: a secret word, or `token`, in any case, a whole
# word of the key between plain ones.
_secret_keys = st.one_of(
    st.builds(
        lambda pre, sep, word, suf: sep.join([*pre, word, *suf]),
        _plain_words,
        st.sampled_from("_-"),
        st.sampled_from(_SECRET_WORDS).flatmap(_any_case),
        _plain_words,
    ),
    st.builds(
        lambda pre, sep, word, suf: sep.join([*pre, word, *suf]),
        _plain_words,
        st.sampled_from("_-"),
        _any_case("token"),
        _plain_words,
    ),
)

_TOKEN_PREFIXES = (
    "sk-",
    "hf_",
    "ghp_",
    "gho_",
    "ghs_",
    "github_pat_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "xoxs-",
    "sk_live_",
    "rk_test_",
    "AKIA",
    "AIza",
)
# A provider-token-shaped value, alone or inside other text.
_tokens = st.builds(
    lambda pre, prefix, body, suf: f"{pre}{prefix}{body}{suf}",
    st.sampled_from(["", "x ", "url=", "/data/"]),
    st.sampled_from(_TOKEN_PREFIXES),
    st.text(string.ascii_letters + string.digits + "_-", min_size=8, max_size=16),
    st.sampled_from(["", " y", "/z"]),
)

# A secret plain enough to pass every value check: only its key hides it.
# Its own shape, so no other text in a tree can be (or hold) one.
_SECRET_VALUE = re.compile(r"pw[a-z]{12,16}")
_secret_values = st.text(string.ascii_lowercase, min_size=12, max_size=16).map(
    lambda s: f"pw{s}"
)
# A URL with a user, and perhaps a password, which the record keeps without
# them; but the bare user of an ssh URL, which names an account, is kept.
_urls = st.builds(
    lambda scheme, user, password, host: f"{scheme}://{user}{password}@{host}/db",
    st.sampled_from(["postgresql", "https", "git+https", "git+ssh"]),
    _secret_values,
    st.one_of(st.just(""), _secret_values.map(lambda s: f":{s}")),
    st.text(_PLAIN, min_size=1, max_size=8),
)
# What an environment variable holds: of a shape no text in a tree has, so
# finding it in the record means an interpolation was resolved.
_env_secrets = st.text(string.digits, min_size=12, max_size=16).map(
    lambda s: f"envpw{s}"
)


class Color(enum.Enum):
    RED = 1
    GREEN = 2


#: The environment variables the tests set, numbered by example.
_ENV_PREFIX = "MUSHIN_REGRESS_SECRET_"


def _tree(env_names: list[str]):
    """Config trees whose leaves include every kind of value the record must
    write as written or redact; ``env_names`` are variables holding secrets."""
    env = st.sampled_from(env_names).flatmap(
        lambda name: st.sampled_from(
            [
                f"${{oc.env:{name}}}",
                f"/root/${{oc.env:{name}}}/x",
                f"${{oc.env:{name},fallback}}",
                f"${{oc.select:nowhere,${{oc.env:{name}}}}}",
            ]
        )
    )
    leaves = st.one_of(
        st.none(),
        st.booleans(),
        st.integers(-5, 5),
        st.floats(allow_nan=False, width=32),
        _plain_text,
        _tokens,
        _urls,
        env,
        st.sampled_from(list(Color)),
        _plain_text.map(Path),
        _tokens.map(lambda t: Path(t.replace("/", ""))),
    )
    return st.recursive(
        leaves,
        lambda inner: st.one_of(
            st.lists(inner, max_size=3),
            # A secret value only under a secret-named key, as a config
            # holds one; any value under either.
            st.lists(
                st.one_of(
                    st.tuples(_plain_keys, inner),
                    st.tuples(_secret_keys, st.one_of(inner, _secret_values)),
                ),
                max_size=4,
                unique_by=lambda kv: kv[0],
            ).map(dict),
        ),
        max_leaves=10,
    ).map(lambda tree: {"root": tree})


def _secret_key(key) -> str | None:
    """How a key the generators build (words between `_` and `-`) names a
    secret: ``"credential"``, whose value is redacted whatever it is;
    ``"text"`` (`token`, `secret`, `auth`, which name hyperparameters too:
    `token_budget`), whose value is redacted unless it is a number or a
    boolean; else None."""
    words = [w for w in re.split(r"[_-]+", str(key).lower()) if w]
    if any(w in {"apikey", "password", "passwd", "credential"} for w in words) or (
        ("api", "key") in itertools.pairwise(words)
    ):
        return "credential"
    # Plain words are never a special token's name (`eos_token`).
    if any(w in {"secret", "auth", "token"} for w in words):
        return "text"
    return None


def _redacted_under(key, value) -> bool:
    """Whether ``value`` under ``key`` is redacted by its key."""
    named = _secret_key(key)
    return named == "credential" or (
        named == "text" and not isinstance(value, (bool, int, float))
    )


# The credential shapes the provenance docs describe, as a spec of its own:
# a provider token at the start of a word, AWS's temporary key id whole, a
# private key's block.
_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"(?:sk-|hf_|gh[pousr]_|github_pat_|glpat-|xox[baprs]-|(?:sk|rk)_(?:live|test)_"
    r"|AKIA|AIza)[A-Za-z0-9_-]{8,}"
    r"|ASIA[A-Z0-9]{16}(?![A-Za-z0-9])"
    r"|-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----"
    r")"
)
# A URL's user and password, up to the last `@` before its host.
_USERINFO = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*)://(?P<info>[^/?#\s]*)@")


def _token_shaped(text: str) -> bool:
    return _TOKEN.search(text) is not None


def _credentials(url: re.Match) -> bool:
    """Whether a URL's userinfo is a credential: not the bare user of ssh."""
    return ":" in url["info"] or not url["scheme"].lower().endswith("ssh")


def _without_credentials(text: str) -> str:
    return _USERINFO.sub(
        lambda url: f"{url['scheme']}://{_REDACTED}@" if _credentials(url) else url[0],
        text,
    )


def _as_recorded(node):
    """The record a tree must get, by the rules the provenance docs give: as
    written, a secret-named key's value and a token-shaped text redacted, a
    URL's user and password redacted from it."""
    if isinstance(node, dict):
        return {
            k: _REDACTED if _redacted_under(k, v) else _as_recorded(v)
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [_as_recorded(v) for v in node]
    if isinstance(node, Color):
        return node.name
    if isinstance(node, Path):
        node = str(node)
    if isinstance(node, str):
        return _REDACTED if _token_shaped(node) else _without_credentials(node)
    return node


def _secrets_in(node, under_secret_key=False) -> list[str]:
    """Every text in ``node`` that must not reach the record."""
    if isinstance(node, dict):
        return [
            s
            for k, v in node.items()
            for s in _secrets_in(v, under_secret_key or _redacted_under(k, v))
        ]
    if isinstance(node, list):
        return [s for v in node for s in _secrets_in(v, under_secret_key)]
    text = str(node) if isinstance(node, (str, Path)) else None
    if text is None:
        return []
    if _token_shaped(text):
        return [_TOKEN.search(text).group()]
    if under_secret_key and _SECRET_VALUE.fullmatch(text):
        return [text]
    return [
        part
        for url in _USERINFO.finditer(text)
        if _credentials(url)
        for part in url["info"].split(":")
    ]


#: The environment variables a tree may read, each set to a secret.
_ENV_NAMES = [f"{_ENV_PREFIX}{i}" for i in range(3)]


@settings(deadline=None)
@given(
    tree=_tree(_ENV_NAMES),
    env_values=st.lists(_env_secrets | _tokens, min_size=3, max_size=3, unique=True),
)
@example(
    tree={"root": {"db": f"${{oc.env:{_ENV_NAMES[0]}}}", "lr": 0.1}},
    env_values=["envpw000000000001", "envpw000000000002", "envpw000000000003"],
).via("#116: an env interpolation under an innocent key was written resolved")
@example(
    tree={
        "root": {"api_key": "pwliteralsecretx", "nested": [{"note": "sk-ABCDEFGHIJ"}]}
    },
    env_values=["envpw000000000001", "envpw000000000002", "envpw000000000003"],
).via("#116: a literal secret, by its key or by its shape, passed through")
@example(
    tree={"root": {"data": Path("hf_123456789abcdef"), "color": Color.RED}},
    env_values=["envpw000000000001", "envpw000000000002", "envpw000000000003"],
).via("#398: a token-shaped Path was written unredacted, an Enum lost the record")
@example(
    tree={"root": Path("datask-00000000")},
    env_values=["envpw000000000000", "envpw0000000000000", "sk-00000000"],
).via("#520: a text the tree holds, written as written, holds an env value")
def test_the_record_is_the_config_as_written_with_its_secrets_redacted(
    tree, env_values
):
    """For any config tree, the record's config is the tree as written (an
    interpolation as its text, an Enum by name, a Path as text), with every
    value under a secret-named key and every token-shaped text, a Path's
    included, redacted; no secret the tree holds or reads reaches the file.

    Regression: 0.10.0 (fb22d87, #116): the record resolved the config, so
    `${oc.env:SECRET}` was written resolved, and literal secrets passed
    through verbatim. Regression: 0.20.0 (4120a51, #398): a Path holding a
    token was written as its text unredacted, and an Enum or a Path cost
    the cell its record. The property itself (#520): it looked for each
    secret in the whole file, config included, where a text the tree holds
    and the record writes as written may hold one (`datask-00000000`, not
    token-shaped, holds an environment value `sk-00000000` that no
    interpolation reads).
    """
    with pytest.MonkeyPatch.context() as mp:
        for name, value in zip(_ENV_NAMES, env_values):
            mp.setenv(name, value)
        d = tempfile.mkdtemp()
        write_provenance(d, OmegaConf.create(tree))
        text = (Path(d) / "mushin_provenance.json").read_text(encoding="utf-8")
    record = json.loads(text)
    # The config, exactly: no interpolation resolved, every secret redacted.
    assert record["config"] == _as_recorded(tree)
    # The rest of the record holds no secret at all, as json writes it.
    rest = json.dumps({k: v for k, v in record.items() if k != "config"})
    for secret in [*env_values, *_secrets_in(tree)]:
        assert json.dumps(secret)[1:-1] not in rest, secret


# --- through the runner --------------------------------------------------------


class _Recorded(MultiRunMetricsWorkflow):
    """A task that takes any key, so a sweep can hold any fixed value."""

    @staticmethod
    def task(x, **kwargs):
        return dict(v=float(x))


class _PreTask(MultiRunMetricsWorkflow):
    """A pre_task that reads the config, as a seeding hook does: hydra-zen's
    and mushin's `zen` resolve the job's config in place before calling it."""

    @staticmethod
    def pre_task(x):
        pass

    @staticmethod
    def task(x, **kwargs):
        return dict(v=float(x))


# Interpolation texts whose value is read from the environment, and the plain
# `${key}` and escaped forms, which the record keeps as written too.
_interpolations = st.sampled_from(
    [
        "${oc.env:MUSHIN_REGRESS_DB}",
        "postgres/${oc.env:MUSHIN_REGRESS_DB}/db",
        "${oc.env:MUSHIN_REGRESS_DB,fallback}",
        "${base}",
        "\\${base}",
    ]
)


@settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    fixed=st.dictionaries(
        st.sampled_from(["db", "url", "conn", "dsn"]),
        _interpolations,
        min_size=1,
        max_size=3,
    ),
    swept=st.lists(_interpolations, min_size=0, max_size=2, unique=True),
    workflow=st.sampled_from([_Recorded, _PreTask]),
    raw=st.booleans(),
    secret=st.text(string.ascii_lowercase, min_size=10, max_size=14),
)
@example(
    fixed={"db": "${oc.env:MUSHIN_REGRESS_DB}"},
    swept=[],
    workflow=_PreTask,
    raw=False,
    secret="userpwathost",
).via("#383's report: an env URL under `db`, the default zen wrappers")
def test_a_cells_record_holds_its_config_as_written_whatever_wrapper_runs(
    tmp_path, fixed, swept, workflow, raw, secret
):
    """For any fixed and swept values that interpolate (an environment
    variable, another key, an escaped one), under the default `zen`
    wrappers or none, each cell's record holds every value as its text, and
    no cell's file holds what the environment variable resolves to.

    Regression: 0.20.0 (4120a51, #398; issue #383): `zen` resolves a job's
    config in place before calling pre_task and the task, and the record was
    taken after that, so every value an interpolation read was written.
    """
    secret = f"envsecret{secret}"
    base = Path(tempfile.mkdtemp(dir=tmp_path))
    wrappers = dict(task_fn_wrapper=None, pre_task_fn_wrapper=None) if raw else {}
    if raw:
        # A raw task is called with the whole config, a raw pre_task too.
        # (Named `x`, a key the config has: run() refuses a parameter no
        # key provides, unwrapped or not.)
        class Raw(MultiRunMetricsWorkflow):
            @staticmethod
            def pre_task(x):
                pass

            @staticmethod
            def task(x):
                return dict(v=1.0)

        wf = Raw()
    else:
        wf = workflow()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MUSHIN_REGRESS_DB", secret)
        wf.run(
            x=multirun([0, 1]),
            base="b",
            **fixed,
            **({"y": multirun(swept)} if swept else {}),
            working_dir=str(base),
            **wrappers,
        )
    cells = sorted(p.parent for p in base.glob("*/mushin_provenance.json"))
    assert len(cells) == 2 * max(len(swept), 1)
    for cell in cells:
        text = (cell / "mushin_provenance.json").read_text(encoding="utf-8")
        assert secret not in text
        # The job's config as Hydra composed it, which it saves before the
        # task runs: what "as written" means. (run() writes a keyword's
        # backslash before `${` as a path separator, not OmegaConf's escape,
        # so the job's text is not always the keyword's.)
        written = OmegaConf.to_container(
            load_yaml(cell / ".hydra" / "config.yaml"), resolve=False
        )
        assert json.loads(text)["config"] == written
        for key in [*fixed, *(["y"] if swept else [])]:
            assert "${" in written[key], key

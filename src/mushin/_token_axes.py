# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""SPIKE: swept values passed to jobs as data, not as Hydra override text.

A design spike (docs/superpowers/specs/2026-11-29-swept-values-as-data.md),
off unless ``MUSHIN_TOKEN_AXES=1``. With it on, a keyword ``multirun`` axis
holding a value Hydra's override text cannot carry as itself (None, a list,
a dict, a string Hydra would read back as another value or not parse) is
written as a *token axis*: one ``choice(...)`` sweep, in the axis's place,
under a reserved untyped key, each value a token ``mushin_<hex of tagged
JSON>``. Hydra's basic sweeper enumerates the cells as before (one axis per
parameter, in order, so job numbers keep their combos), and each job's
override carries its token as plain text that Hydra reads back unchanged.

The values reach the job's config at composition: mushin's sweeper
(`hydra_plugins.mushin_sweeper`) hands every launcher a config loader that,
after Hydra composes a job's config, decodes the tokens, applies each value
with Hydra's own override applier (`mushin._hydra.apply_value_overrides`)
and deletes the reserved key. So ``.hydra/config.yaml``, callbacks, the
``hydra.*`` interpolations and the task all see the values themselves.

Readers of override text (`decode_override`) turn a reserved key's token
back into the parameter's name and value, whatever the flag says.
"""

from __future__ import annotations

import json
import os
from collections import UserList
from collections.abc import Mapping
from typing import Any

#: The spike's switch.
ENV_FLAG = "MUSHIN_TOKEN_AXES"

#: The token's prefix: what Hydra reads unquoted as a plain string.
TOKEN_PREFIX = "mushin_"

#: The reserved keys a token axis is written under: ``<root>.<param>``. Two,
#: for the prefix `run()` would give the parameter's own override: ``+``
#: where the config lacks the key (or holds None), none where it holds it.
ROOT_SET = "_mushin_set"
ROOT_ADD = "_mushin_add"
_ROOTS = {ROOT_SET: False, ROOT_ADD: True}

#: The `hydra/sweeper` option of mushin's sweeper.
SWEEPER_CHOICE = "mushin_basic"


def enabled() -> bool:
    """Whether `run()` writes token axes (the spike's flag)."""
    return os.environ.get(ENV_FLAG, "") == "1"


class _NotTokenizable(Exception):
    """A value with no token form: its axis stays override text."""


# --- the codec --------------------------------------------------------------


def plain_value(item: Any) -> Any:
    """``item`` as the job would receive it through override text, as plain
    Python (None, bool, int, float, str, list, dict): the conversions
    `_to_override_element` makes before writing it, made here on the value.
    A NumPy/torch 0-d scalar is unwrapped, an array becomes lists, a tuple, a
    range or a `UserList` a list, a str subclass its str, an object of
    another type its ``str()``. A dict key must be a scalar."""
    from .workflows import _job_read, _to_override_element

    if hasattr(item, "item") and getattr(item, "ndim", None) == 0:
        item = item.item()
    if item is None or isinstance(item, bool):
        return item
    if isinstance(item, (int, float)):
        if type(item) in (int, float):
            return item
        # A subclass (an IntEnum): what Hydra reads back from its text.
        return _job_read(_to_override_element(item))
    if isinstance(item, str):
        return str.__str__(item)
    if hasattr(item, "tolist") and getattr(item, "ndim", 0) >= 1:
        return plain_value(item.tolist())
    from omegaconf import DictConfig, ListConfig, OmegaConf

    if isinstance(item, (ListConfig, DictConfig)):
        return plain_value(OmegaConf.to_container(item, resolve=False))
    if isinstance(item, (list, tuple, range, UserList)):
        return [plain_value(x) for x in item]
    if isinstance(item, Mapping):
        out = {}
        for k, v in item.items():
            key = plain_value(k)
            # A scalar key, as JSON's tags hold one; not None, which
            # OmegaConf takes as no key (the text path refuses it before
            # launch, where a token would fail only in Hydra's validation).
            if not isinstance(key, (bool, int, float, str)):
                raise _NotTokenizable(f"dict key {k!r}")
            out[key] = plain_value(v)
        return out
    return str(item)


def _tag(value: Any) -> Any:
    """``value`` (`plain_value`'s) as JSON can hold it exactly: a scalar as
    itself, a list as ``{"l": [...]}``, a dict as ``{"d": [[key, value],
    ...]}`` (so a key keeps its type: JSON's object keys are strings). A JSON
    object appears only as a tag, so nothing is ambiguous."""
    if isinstance(value, list):
        return {"l": [_tag(v) for v in value]}
    if isinstance(value, dict):
        return {"d": [[_tag(k), _tag(v)] for k, v in value.items()]}
    return value


def _untag(value: Any) -> Any:
    if isinstance(value, dict):
        if "l" in value:
            return [_untag(v) for v in value["l"]]
        return {_untag(k): _untag(v) for k, v in value["d"]}
    return value


def encode(value: Any) -> str:
    """The token of the plain value ``value``: ``mushin_`` and the hex of
    its tagged JSON (UTF-8). Hex, so the token is letters, digits and ``_``,
    which Hydra's grammar reads unquoted as the same string; JSON, which
    gives back every float (NaN and infinities as Python's json writes them)
    and every string exactly."""
    text = json.dumps(_tag(value), ensure_ascii=False, separators=(",", ":"))
    return TOKEN_PREFIX + text.encode("utf-8").hex()


def is_token(text: Any) -> bool:
    return isinstance(text, str) and text.startswith(TOKEN_PREFIX)


def decode(token: str) -> Any:
    """The value ``token`` (`encode`'s) holds."""
    raw = bytes.fromhex(token[len(TOKEN_PREFIX) :]).decode("utf-8")
    return _untag(json.loads(raw))


def decode_override(name: str, value: Any) -> tuple[str, Any]:
    """A parsed override's name (``+`` dropped) and value, a token axis's
    turned back into its parameter's name and value(s): a ``multirun`` of
    tokens, or one token (a job's own override). Any other override is
    returned as it is."""
    root, dot, param = name.partition(".")
    if not dot or root not in _ROOTS or not param:
        return name, value
    from hydra_zen import multirun

    if isinstance(value, multirun):
        return param, multirun([decode(v) if is_token(v) else v for v in value])
    return param, decode(value) if is_token(value) else value


# --- which axes become token axes ------------------------------------------


def _holds_interpolation(value: Any) -> bool:
    if isinstance(value, str):
        return "${" in value
    if isinstance(value, list):
        return any(_holds_interpolation(v) for v in value)
    if isinstance(value, dict):
        return any(
            _holds_interpolation(k) or _holds_interpolation(v) for k, v in value.items()
        )
    return False


def _is_group(key: str) -> bool:
    """Whether ``key`` names a config group in Hydra's ConfigStore: its
    override must name an option, so it stays text. A cheap look-up, not a
    compose; a group from a config search path is not seen (the spike's
    sweeps use none)."""
    from hydra.core.config_store import ConfigStore
    from hydra.core.object_type import ObjectType

    try:
        return (
            ConfigStore.instance().get_type(key.replace(".", "/")) == ObjectType.GROUP
        )
    except Exception:  # noqa: BLE001 - not found
        return False


def token_values(key: str, items: Any) -> list[Any] | None:
    """The plain values of the ``multirun`` axis ``key`` when it is to be a
    token axis, else None (the axis is written as override text, as today).

    A token axis is one holding a value outside the whitelist: a bool, an
    int, a float, and a string Hydra reads back unquoted as itself, as the
    basic sweeper writes it into each job's override. An axis is left as
    text when any value holds ``${`` (an interpolation keeps its documented
    text form and escapes), when one has no token form, and when ``key`` is
    a config group or a ``hydra.`` key."""
    from .workflows import _swept_strings_read, _to_override_element

    if key.startswith(("hydra.", "hydra/")) or key.partition(".")[0] in _ROOTS:
        return None
    try:
        values = [plain_value(item) for item in items]
    except _NotTokenizable:
        return None
    if any(_holds_interpolation(v) for v in values):
        return None
    strings = [v for v in values if isinstance(v, str)]
    others = [v for v in values if not isinstance(v, str)]
    whitelisted = all(isinstance(v, (int, float)) for v in others)  # bool is an int
    if whitelisted and strings:
        reads = _swept_strings_read([_to_override_element(s) for s in strings])
        whitelisted = all(
            type(read) is str and read == s
            for s, (_, read) in zip(strings, reads, strict=True)
        )
    if whitelisted or _is_group(key):
        return None
    return values


def config_chooses_sweeper(cfg: Any) -> bool:
    """Whether the task config's own defaults list chooses a sweeper
    (``override hydra/sweeper: ...``), which mushin's sweeper choice would
    silently replace: such a sweep keeps its axes as text. Read from the
    config's ``defaults`` without composing it; unreadable counts as yes."""
    try:
        from omegaconf import OmegaConf

        node = cfg if OmegaConf.is_config(cfg) else OmegaConf.structured(cfg)
        defaults = OmegaConf.to_container(node, resolve=False).get("defaults") or []
    except Exception:  # noqa: BLE001 - not readable: leave the sweep as text
        return True
    return any(
        isinstance(item, dict) and any("hydra/sweeper" in str(k) for k in item)
        for item in defaults
    )


def axis_override(key: str, add: bool, values: list[Any]) -> str:
    """The override of a token axis: a ``choice(...)`` of the tokens, in the
    values' order, under the reserved key for ``add`` (the ``+`` its own
    override would carry)."""
    root = ROOT_ADD if add else ROOT_SET
    return f"+{root}.{key}=choice({','.join(encode(v) for v in values)})"


# --- applying tokens at composition ----------------------------------------


def _token_leaves(node: Any, path: str) -> list[tuple[str, str]]:
    """``(dotted key, token)`` for each leaf under a reserved key: a dotted
    parameter (``model.width``) was written as nested keys."""
    from omegaconf import DictConfig

    if isinstance(node, DictConfig):
        out = []
        for k in node.keys():
            out.extend(_token_leaves(node[k], f"{path}.{k}" if path else str(k)))
        return out
    return [(path, node)]


def apply_tokens(cfg: Any) -> None:
    """Replace the reserved keys of a composed job config by the values
    their tokens hold, applied as Hydra applies an override's value, then
    delete the reserved keys. A config without them is left as it is."""
    from omegaconf import open_dict

    from ._hydra import apply_value_overrides

    entries = []
    for root, add in _ROOTS.items():
        if root not in cfg:
            continue
        for key, token in _token_leaves(cfg[root], ""):
            if not is_token(token):
                raise ValueError(f"{root}.{key} holds {token!r}, not a mushin token")
            entries.append((key, decode(token), add))
        with open_dict(cfg):
            del cfg[root]
    if entries:
        apply_value_overrides(entries, cfg)


def token_context(hydra_context: Any) -> Any:
    """``hydra_context`` with its config loader wrapped by `TokenLoader`,
    for mushin's sweeper to set its launcher up with: every launcher composes
    each job through ``hydra_context.config_loader.load_sweep_config``."""
    from hydra.types import HydraContext

    loader = hydra_context.config_loader
    if not isinstance(loader, TokenLoader):
        loader = TokenLoader(loader)
    return HydraContext(config_loader=loader, callbacks=hydra_context.callbacks)


def _loader_base() -> type:
    from hydra.core.config_loader import ConfigLoader

    return ConfigLoader


class TokenLoader(_loader_base()):  # type: ignore[misc]
    """Hydra's config loader, but each job's config gets its tokens'
    values (`apply_tokens`). Pickled with the hydra context the launchers
    send their jobs (submitit, joblib): it holds only the loader it wraps."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def load_sweep_config(self, master_config: Any, sweep_overrides: Any) -> Any:
        cfg = self._inner.load_sweep_config(master_config, sweep_overrides)
        apply_tokens(cfg)
        return cfg

    def load_configuration(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.load_configuration(*args, **kwargs)

    def get_search_path(self) -> Any:
        return self._inner.get_search_path()

    def get_sources(self) -> Any:
        return self._inner.get_sources()

    def list_groups(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.list_groups(*args, **kwargs)

    def get_group_options(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.get_group_options(*args, **kwargs)

    def compute_defaults_list(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.compute_defaults_list(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        # Anything else of the wrapped loader. Never during unpickling, when
        # `_inner` is not set yet (pickle asks for `__setstate__` first).
        if name.startswith("__") or name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)

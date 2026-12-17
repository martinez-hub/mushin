# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""mushin's own versions of what it took from hydra-zen at run time: the
sweep markers `multirun` and `hydra_list`, the wrapper ``run()`` applies to
``task`` and ``pre_task`` by default (`zen`), and the error ``validate()``
raises (`ConfigValidationError`).

mushin launches each sweep through Hydra itself (`mushin._hydra.launch`),
and with these it no longer imports hydra-zen: hydra-zen stays installed
with mushin for a release, for the configs users build with it (``builds``,
``make_config``), and then becomes the ``zen`` extra. Each piece behaves as
hydra-zen's did for mushin (hydra-zen 0.17; the tests compare `zen` with
hydra-zen's while it is installed), but for the two differences `Zen`
names. Code written against hydra-zen's keeps working for a release:
``run()`` takes hydra-zen's markers, with a DeprecationWarning
(`as_mushin_marker`), and hydra-zen's ``zen`` as a wrapper
(``_hydra.zen_resolves``); and while hydra-zen is imported, the error
``validate()`` raises is hydra-zen's too (`validation_error`).

Imports nothing heavy at module level: `import mushin` loads it.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import sys
from collections import UserList, UserString
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TypeVar

from ._hydra import instantiate, resolve_in_place

T = TypeVar("T")


class multirun(UserList[T]):
    """A sweep axis: ``run(lr=multirun([0.01, 0.1]))`` runs a cell per value,
    and the values become a dimension of the result. A ``UserList``, so it
    behaves as a list. It takes a list (or a tuple, a range, an array, any
    iterable of the values in order), not a str, bytes, a dict or a set,
    which it would take apart into what was not meant (`_refuse_taken_apart`)."""

    def __init__(self, initlist: Iterable[T] | None = None) -> None:
        _refuse_taken_apart(type(self), initlist)
        super().__init__(initlist)


class hydra_list(UserList[T]):
    """A list passed to each cell as one value, not swept:
    ``run(widths=hydra_list([64, 64]))``. A ``UserList``, so it behaves as a
    list. It takes what `multirun` does."""

    def __init__(self, initlist: Iterable[T] | None = None) -> None:
        _refuse_taken_apart(type(self), initlist)
        super().__init__(initlist)


def _refuse_taken_apart(marker: type, values: Any) -> None:
    """Refuse ``values`` that ``marker`` (`multirun` or `hydra_list`, or a
    subclass) would take apart into what its caller did not mean, as a
    ``UserList`` takes any iterable: a str or bytes character by character
    (``multirun("relu")`` swept ``'r'``, ``'e'``, ``'l'``, ``'u'``), a dict
    by its keys alone, and a set in its hash order, which for strings
    changes from one process to the next (and a sweep's order is its
    coordinates', its jobs' numbering and what ``sample=`` picks from).
    Raised from the constructor, so the error points at the caller's line.
    A dict view or another ``UserList`` (hydra-zen's markers, which run()
    converts) keeps its order, and passes."""
    sweeps = issubclass(marker, multirun)
    name = "multirun" if sweeps else "hydra_list"
    takes = f"{name}() takes a list of the values to {'sweep' if sweeps else 'pass'}"
    apart = "sweep" if sweeps else "hold"

    def some(items: Iterable[Any]) -> str:
        shown = [repr(item) for item in list(items)[:5]]
        return ", ".join(shown) + (", ..." if len(list(items)) > 5 else "")

    if isinstance(values, (str, UserString)):
        tail = (
            f"Pass {name}([{values!r}])."
            if sweeps
            else f"Pass {name}([{values!r}]), or pass the string itself without {name}."
        )
        raise TypeError(
            f"{takes}, not the string {values!r}, which it would {apart} "
            f"character by character ({some(values)}). {tail}"
        )
    if isinstance(values, (bytes, bytearray)):
        raise TypeError(
            f"{takes}, not bytes {values!r}, which it would {apart} as the "
            f"integers ({some(values)}). Pass a list of the values."
        )
    if isinstance(values, Mapping):
        tail = (
            f"Pass {name}(list(d)) to sweep the keys, "
            f"{name}(list(d.values())) for the values, or {name}([d]) to "
            "sweep the dict as one value."
            if sweeps
            else f"Pass {name}(list(d)) for the keys, or "
            f"{name}(list(d.values())) for the values."
        )
        raise TypeError(
            f"{takes}, not the dict {values!r}, which it would {apart} by its "
            f"keys only ({some(values)}). {tail}"
        )
    if isinstance(values, (set, frozenset)):
        order = (
            "the axis's order is its coordinate order, its jobs' numbering "
            "and what `sample=` picks from"
            if sweeps
            else "the list's order is the order its cells receive"
        )
        raise TypeError(
            f"{takes}, not a {type(values).__name__} ({values!r}): a set's "
            "order is its hash order, which for strings changes from one "
            f"Python process to the next, and {order}. Pass a list in the "
            f"order you want: {name}(sorted(values))."
        )


def as_mushin_marker(name: str, value: Any) -> Any:
    """``value``; or, for hydra-zen's ``multirun`` or ``hydra_list`` (what
    ``mushin.multirun`` and ``mushin.hydra_list`` were until mushin had its
    own), mushin's marker of that name holding its values, with a
    DeprecationWarning. ``name`` is the ``run()`` keyword it was passed to.
    Looked up in ``sys.modules``, not imported: a caller who holds one has
    imported hydra-zen, and this way mushin does not."""
    module = sys.modules.get("hydra_zen")
    if module is None or not isinstance(value, UserList):
        return value
    for ours in (multirun, hydra_list):
        theirs = getattr(module, ours.__name__, None)
        if isinstance(theirs, type) and isinstance(value, theirs):
            _warn_from_caller(
                f"`{name}` was given hydra-zen's `{ours.__name__}`; pass "
                f"`mushin.{ours.__name__}` instead. run() takes hydra-zen's "
                "markers as mushin's own for now, and will stop in a future "
                "release.",
                DeprecationWarning,
            )
            return ours(value)
    return value


def _warn_from_caller(message: str, category: type[Warning]) -> None:
    """``warnings.warn`` as from the first frame outside mushin: the user's
    call, however many of mushin's frames lie between (a ``sweep`` handle's
    ``run`` calls the workflow's, which calls ``BaseWorkflow.run``). Python
    shows a DeprecationWarning by default only when it is attributed to
    ``__main__``, so a fixed ``stacklevel`` would hide it from a script."""
    import warnings

    package = os.path.dirname(os.path.abspath(__file__)) + os.sep
    frame, level = sys._getframe(0), 1
    while frame.f_back is not None and frame.f_code.co_filename.startswith(package):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, category, stacklevel=level)


class ConfigValidationError(ValueError):
    """A config a task cannot be called with: one that lacks a field the
    task requires, or a task whose signature cannot be read.
    ``BaseWorkflow.validate()`` raises it.

    A ``ValueError``, as is the error ``run()`` raises before it launches
    for a parameter no config field or override provides. While hydra-zen
    is imported, the error raised is also hydra-zen's
    ``HydraZenValidationError``, which ``validate()`` raised before mushin
    had a ``zen`` of its own, so an ``except`` written for that one still
    catches it. Catch this one: hydra-zen leaves mushin's dependencies in
    the next release.
    """


def validation_error(*args: Any) -> ConfigValidationError:
    """A `ConfigValidationError` of ``args`` (its message), which is also
    hydra-zen's ``HydraZenValidationError`` when hydra-zen's errors are
    loaded. Code that catches that one has imported it before the error is
    raised (an ``except`` names the class), so the check imports nothing."""
    errors = sys.modules.get("hydra_zen.errors")
    theirs = getattr(errors, "HydraZenValidationError", None)
    if isinstance(theirs, type) and issubclass(theirs, Exception):
        return _also(theirs)(*args)
    return ConfigValidationError(*args)


def _by_message(error: ConfigValidationError) -> tuple:
    """How the `ConfigValidationError` made to be hydra-zen's error too
    (`_also`) pickles: by its arguments, not its class, since the process
    that unpickles it may not have imported hydra-zen, and its state
    (notes) as an exception's. Only that class: a subclass of the user's,
    or this one, pickles as itself, as any exception does. On the class
    itself, every subclass came back as this class, and an error of no
    argument, or of two, could not be copied or unpickled."""
    return (validation_error, error.args, error.__dict__ or None)


@functools.cache
def _also(theirs: type[Exception]) -> type[ConfigValidationError]:
    """`ConfigValidationError` that is also ``theirs``, named as it is, so a
    traceback reads the same with hydra-zen imported or not."""
    return type(
        ConfigValidationError.__name__,
        (ConfigValidationError, theirs),
        {
            "__module__": __name__,
            "__qualname__": ConfigValidationError.__qualname__,
            "__reduce__": _by_message,
        },
    )


class Zen:
    """``func`` wrapped to be called with a Hydra config. A call resolves
    the config's interpolations in place (``resolve_pre_call``), calls each
    ``pre_call`` with it, and then ``func`` with the config's fields its
    signature names, a parameter's default standing in for a field the
    config lacks. A field that is itself a config (a dict, list, dataclass,
    ``DictConfig`` or ``ListConfig``) is instantiated first
    (`mushin._hydra.instantiate`), and one that stays a config after that
    arrives as a plain dict or list, or as a dataclass instance for a
    structured node. A parameter named ``zen_cfg`` receives the whole
    config, and a config's ``_args_`` are passed by position. ``run()``
    wraps ``task`` and ``pre_task`` in one by default (`zen`).

    An escaped interpolation (``\\${x}``) reaches the task as the text
    ``${x}``, as OmegaConf documents and as a plain Hydra task reads it
    (`mushin._hydra.resolve_in_place`); hydra-zen's ``zen``, which resolves
    with ``OmegaConf.resolve``, gave the value of ``x``. So does any value
    that resolves to text holding ``${``, such as a string that writes out
    a dict holding an interpolation (``x${c}y``): the task gets that text,
    as ``OmegaConf.resolve`` writes it, where hydra-zen's ``zen`` read it
    again as an interpolation, or raised "Recursive interpolation detected"
    where the text named the node it was read from. Inside a field
    that is a config, Hydra's ``instantiate`` decides. In a node with
    ``_target_``, Hydra 1.4's keeps the text, except under ``_isolate_:
    true``, and Hydra 1.3's, which resolves the node with
    ``OmegaConf.resolve``, turns it into the value (an upstream bug). A
    dict or list without ``_target_`` gets the value on both:
    ``instantiate`` rebuilds it from what it reads, which on Hydra 1.4
    makes the escape a live interpolation again
    (``tests/test_upstream_internals.py`` pins each).

    A field is read by key (`config_field`), so a parameter named like one
    of ``DictConfig``'s own attributes (``items``, ``keys``, ``values``,
    ``get``, ``pop``, ``copy``, ``update``, ...) receives the config's
    value; hydra-zen's ``zen`` reads each by attribute, and hands such a
    parameter ``DictConfig``'s method of that name.

    hydra-zen's ``zen`` did this for mushin before (hydra-zen 0.17,
    ``hydra_zen.wrapper.Zen``), and this one behaves the same, but for
    text holding ``${`` and fields named like ``DictConfig``'s
    attributes. hydra-zen's options that mushin never used
    (``exclude``, ``unpack_kwargs``, ``run_in_context``,
    ``instantiation_wrapper``, ``hydra_main``) are not here: pass
    hydra-zen's ``zen`` as ``task_fn_wrapper`` for those.

    Attributes
    ----------
    func : Callable
        The wrapped callable.
    resolve_pre_call : bool
        Whether a call resolves the config's interpolations in place before
        anything reads it (the default), each string written back as the
        text it resolved to, or leaves each to resolve where it is read,
        after ``pre_call``. ``run()`` reads it
        (``mushin._hydra.zen_resolves``): a wrapper that resolves the job's
        config in place leaves it holding the values the task ran with,
        which a reload then reads (#392).
    """

    #: The parameter that receives the whole config.
    CFG_NAME = "zen_cfg"

    def __init__(
        self,
        func: Any,
        /,
        *,
        pre_call: Any = None,
        resolve_pre_call: bool = True,
    ) -> None:
        import inspect

        if not isinstance(resolve_pre_call, bool):
            raise TypeError(
                f"`resolve_pre_call` must be type `bool` got {resolve_pre_call}"
            )
        try:
            parameters = inspect.signature(func).parameters
        except (TypeError, ValueError) as error:
            raise validation_error(
                "zen can only wrap callables that possess inspectable "
                f"signatures; got {func!r}."
            ) from error
        self.func = func
        self.resolve_pre_call = resolve_pre_call
        if pre_call is None:
            self._pre_calls: tuple[Any, ...] = ()
        elif isinstance(pre_call, Iterable):
            self._pre_calls = tuple(f for f in pre_call if f is not None)
        else:
            self._pre_calls = (pre_call,)
        # As hydra-zen's zen does: a pre_call that cannot take the config
        # fails here, in the driver, not in each job.
        for f in self._pre_calls:
            pre_params = inspect.signature(f).parameters  # TypeError: not callable
            if not pre_params or (
                sum(p.default is p.empty for p in pre_params.values()) > 1
            ):
                raise validation_error(
                    f"pre_call function {f} must be able to accept a single "
                    "positional argument"
                )
        self._takes_cfg = self.CFG_NAME in parameters
        kept = [p for name, p in parameters.items() if name != self.CFG_NAME]
        self._names = tuple(p.name for p in kept)
        self._positional_only = sum(p.kind is p.POSITIONAL_ONLY for p in kept)
        self._fields: dict[str, Any] | None = self._fields_of(parameters)

    def _fields_of(self, parameters: Any) -> dict[str, Any]:
        """Each parameter of ``parameters`` (``func``'s) that a config field
        fills, by name, with its default (`Parameter.empty` for none)."""
        import inspect

        skipped = (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        )
        return {
            name: p.default
            for name, p in parameters.items()
            if name != self.CFG_NAME and p.kind not in skipped
        }

    def _defaults(self) -> dict[str, Any]:
        """`_fields_of` ``func``'s parameters, read again once unpickled."""
        if self._fields is None:
            import inspect

            self._fields = self._fields_of(inspect.signature(self.func).parameters)
        return self._fields

    def __getstate__(self) -> dict[str, Any]:
        # Not the defaults: the wrapper is pickled with the run's runner,
        # and a default pickles by value, so one that does not pickle (a
        # lock, a lambda) kept a task that does (a module's function, by
        # reference) from a parallel launcher's workers. Nor the
        # `Parameter`s: an annotation that is a `ForwardRef` pickles its
        # module's globals, which cannot be sent when they hold a module
        # (#330). A worker reads them from `func`, as the driver did.
        return {**self.__dict__, "_fields": None}

    def __repr__(self) -> str:
        name = getattr(self.func, "__name__", repr(self.func))
        return f"zen[{name}({', '.join(self._names)})](cfg, /)"

    def __call__(self, cfg: Any, /) -> Any:
        import inspect

        cfg = _as_dictconfig(cfg)
        if self.resolve_pre_call:
            # In place: the job's config is this one. Not OmegaConf.resolve,
            # which turns an escaped `\${x}` into a live interpolation.
            resolve_in_place(cfg)
        for pre_call in self._pre_calls:
            pre_call(cfg)
        args = list(config_field(cfg, "_args_", []))
        # Every field read before any is instantiated, as hydra-zen's does:
        # with `resolve_pre_call=False` a field resolves as it is read, and
        # instantiating an earlier one could change what it reads. By key
        # (`config_field`), not by attribute as hydra-zen's reads them.
        kwargs = {}
        for name, default in self._defaults().items():
            if default is not inspect.Parameter.empty:
                kwargs[name] = config_field(cfg, name, default)
            elif name in cfg.keys():
                kwargs[name] = config_field(cfg, name)
            else:
                raise self._missing(name)
        args = [_instantiated(value) for value in args]
        kwargs = {name: _instantiated(value) for name, value in kwargs.items()}
        if self._takes_cfg:
            kwargs[self.CFG_NAME] = cfg
        return self.func(*args, **kwargs)

    def _missing(self, name: str) -> Exception:
        """The error of a call whose config lacks a field for the required
        parameter ``name``: the ``ConfigAttributeError`` attribute access
        raises, as hydra-zen's ``zen`` raises it, but saying what is
        missing and where it comes from. OmegaConf's own named the config's
        class (``Key 'x' not in '_EmptyConfig'``, run()'s default config),
        and nothing of the parameter it was for. run() refuses such a
        parameter before launch unless a pre_task or ``pre_call`` that can
        write any field runs before the task, which it trusts to write it:
        this is the error of each cell where none did."""
        from omegaconf.errors import ConfigAttributeError

        func = getattr(self.func, "__qualname__", None) or repr(self.func)
        return ConfigAttributeError(
            f"{func}() requires `{name}`, which its config does not hold: no "
            "config field or override gave it, and no pre_task or pre_call "
            f"wrote it. Pass `{name}=...` to run(), set it in the workflow's "
            "eval_task_cfg, or have the pre_task or pre_call that should "
            f"write it do so (`cfg.{name} = ...` under `open_dict(cfg)`)."
        )

    def validate(self, cfg: Any, /) -> None:
        """Raise `ConfigValidationError` if ``cfg`` cannot be passed to a
        call: it lacks a field for a parameter that has no default, or its
        ``_args_`` do not match the positional-only parameters. Each
        ``pre_call`` that is a `Zen` validates it too. Calls nothing."""
        import inspect

        # hydra-zen's own Zen as a pre_call validates too, as it did; looked
        # up, not imported, as everywhere in mushin.
        theirs = getattr(sys.modules.get("hydra_zen.wrapper"), "Zen", None)
        for pre_call in self._pre_calls:
            if isinstance(pre_call, Zen) or (
                isinstance(theirs, type) and isinstance(pre_call, theirs)
            ):
                pre_call.validate(cfg)
        cfg = _as_dictconfig(cfg)
        args = config_field(cfg, "_args_", [])
        if not isinstance(args, Sequence):
            raise validation_error(
                f"`cfg._args_` must be a sequence type (e.g. a list), got {args}"
            )
        if self._positional_only and len(args) != self._positional_only:
            raise validation_error(
                f"{self.func} has {self._positional_only} positional-only "
                f"arguments, but `cfg` specifies {len(args)} positional "
                "arguments via `_args_`."
            )
        # The field is read first, whatever the default: reading it raises
        # for a `???` or an interpolation that cannot resolve, as hydra-zen's
        # validate() and the call itself do. Checking the default first
        # skipped the read, so such a field passed here and failed in every job.
        missing = [
            name
            for name, default in self._defaults().items()
            if not has_config_field(cfg, name) and default is inspect.Parameter.empty
        ]
        if missing:
            raise validation_error(
                f"`cfg` is missing the following fields: {', '.join(missing)}"
            )


def zen(
    func: Any = None,
    /,
    *,
    pre_call: Any = None,
    resolve_pre_call: bool = True,
) -> Any:
    """``Zen(func, ...)``, the wrapper ``run()`` applies to ``task`` and
    ``pre_task`` by default. Without ``func``, a wrapper that makes one with
    the options given, as hydra-zen's ``zen`` takes them:
    ``run(task_fn_wrapper=zen(resolve_pre_call=False))``."""
    if func is None:
        return functools.partial(
            Zen, pre_call=pre_call, resolve_pre_call=resolve_pre_call
        )
    return Zen(func, pre_call=pre_call, resolve_pre_call=resolve_pre_call)


def _as_dictconfig(cfg: Any) -> Any:
    """``cfg`` as the ``DictConfig`` a `Zen` reads: a job's config as it
    is; a dataclass (type or instance) as a structured config; a dict, or
    the YAML text of one, created."""
    from omegaconf import DictConfig, OmegaConf

    if dataclasses.is_dataclass(cfg):
        cfg = OmegaConf.structured(cfg)
    elif not OmegaConf.is_config(cfg):
        if not isinstance(cfg, (dict, str)):
            raise validation_error(
                "`cfg` must be a dataclass, dict/DictConfig, or dict-style "
                f"yaml-string. Got {cfg}"
            )
        cfg = OmegaConf.create(cfg)
    if not isinstance(cfg, DictConfig):
        raise validation_error(
            "`cfg` must be a dataclass, dict/DictConfig, or dict-style "
            f"yaml-string. Got {cfg}"
        )
    return cfg


def config_field(cfg: Any, name: str, *default: Any) -> Any:
    """``getattr(cfg, name, *default)`` for the ``DictConfig`` ``cfg``, but
    by key: a field named like one of ``DictConfig``'s own attributes
    (``items``, ``keys``, ``values``, ``get``, ``pop``, ``copy``,
    ``update``, ``_content``, ...) is the config's value. Attribute access
    finds the class's attributes before the config's keys, so a task's
    parameter ``items`` was handed the bound method ``DictConfig.items``,
    as hydra-zen's ``zen`` still hands it.

    Otherwise as ``getattr``. A field the config holds is ``cfg[name]``,
    which resolves an interpolation, and raises for a ``???`` or an
    interpolation that cannot resolve, default or not. Whether it holds
    one is asked of ``cfg.keys()``: ``name in cfg`` is False for a
    ``???``, and resolves the value to say, which would call a resolver
    twice. A field it lacks is ``default``; with none, the
    ``ConfigAttributeError`` attribute access raises for it (``Missing key
    x``, or ``Key 'x' is not in struct`` in a job), from
    ``DictConfig.__getattr__``: OmegaConf's lookup of a key by attribute
    name, which Python calls only once the class has no attribute of that
    name, so it reads none of the class's."""
    if name in cfg.keys():
        return cfg[name]
    if default:
        return default[0]
    from omegaconf import DictConfig

    return DictConfig.__getattr__(cfg, name)


def has_config_field(cfg: Any, name: str) -> bool:
    """``hasattr(cfg, name)`` for the ``DictConfig`` ``cfg``, by key, as
    `config_field` reads it. A field the config holds is read, so a ``???``
    or an interpolation that cannot resolve raises, as ``hasattr`` lets
    any error but an ``AttributeError`` raise."""
    if name not in cfg.keys():
        return False
    config_field(cfg, name)
    return True


def _instantiated(value: Any) -> Any:
    """``value`` instantiated if it is a config, and converted from
    OmegaConf's containers if it stays one (a node without ``_target_``);
    any other value as it is."""
    from omegaconf import DictConfig, ListConfig, OmegaConf

    if not (
        dataclasses.is_dataclass(value)
        or isinstance(value, (dict, list, DictConfig, ListConfig))
    ):
        return value
    value = instantiate(value)
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_object(value)
    return value

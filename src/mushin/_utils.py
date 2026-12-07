# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omegaconf import DictConfig, ListConfig

from ._extras import require_lightning
from ._hydra import load_yaml as load_from_yaml
from ._sweep_io import SNAPSHOT_CONFIG, SNAPSHOT_DIR

if TYPE_CHECKING:
    from torch import nn

log = logging.getLogger(__name__)


def _hydra_original_cwd() -> str | None:
    """Return Hydra's launch cwd if a run is active, else None.

    Isolated for monkeypatching in tests. Inside a run, any error reading the
    launch dir propagates, and a launch dir that is no string raises: falling
    back to the process cwd there would give the job's own output dir, the
    wrong place ``original_cwd`` exists to avoid. (Hydra's
    ``get_original_cwd`` asserted the type, a check ``python -O`` strips.)
    """
    from ._hydra import job_context

    job = job_context()
    if job is None:
        return None
    cwd = job.original_cwd
    if not isinstance(cwd, str):
        raise ValueError(
            f"Hydra records the run's launch directory (hydra.runtime.cwd) as "
            f"{cwd!r}, not a path"
        )
    return cwd


def original_cwd() -> Path:
    """Directory the experiment was launched from.

    Inside a Hydra job the process cwd is the per-job output directory, so relative
    paths in a ``task()`` silently resolve against the wrong place. Use this to
    anchor paths against the launch directory instead::

        data = load(mushin.original_cwd() / "data" / "train.csv")

    Outside a Hydra run this is just the current working directory.

    Raises
    ------
    Exception
        Inside a Hydra run whose config cannot give the launch directory:
        what reading its ``hydra.runtime.cwd`` raises (OmegaConf's
        ``MissingMandatoryValue`` when it is missing, say), or a
        ``ValueError`` when it is no string. The process's working directory
        there is the job's own output directory, the wrong place to anchor a
        path.
    """
    launch = _hydra_original_cwd()
    return Path(launch) if launch is not None else Path.cwd()


def load_from_checkpoint(
    model: nn.Module,
    *,
    ckpt: str | Path | None = None,
    weights_key: str | None = None,
    weights_key_strip: str | None = None,
    model_attr: str | None = None,
) -> nn.Module:
    """Load model weights.

    The file is read with ``torch.load(..., weights_only=False)``, which
    unpickles it and can run code in it: load only checkpoints you trust.

    Parameters
    ----------
    model : Module
        The PyTorch Module

    ckpt : Optional[Union[str, Path]]
        The path to the file containing the model weights. A path that does
        not exist is looked for under ``~/.torch/models`` too. If no path is
        provided the model will not be updated.

    weights_key : Optional[str] (default: None)
        The key from the checkpoint file containing the model weights. When
        None, the checkpoint dict is loaded into ``model`` directly.

    weights_key_strip : Optional[str] (default: None)
        A prefix such as ``"model"`` (or ``"model."``, the same): only the
        weights whose key starts with ``model.`` are loaded, with ``model.``
        removed from their key, and every other weight is left out. When
        None, every weight is loaded under its own key.

    model_attr : Optional[str] (default: None)
        The attribute of ``model`` to load the weights into. When None, they
        are loaded into ``model`` itself.

    Returns
    -------
    model : Module
        The same ``model`` instance, with its weights loaded.

    Raises
    ------
    ImportError
        When ``ckpt`` is given and torch is not installed: the `lightning`
        extra installs it (``pip install "mushin-py[lightning]"``).
    FileNotFoundError
        When ``ckpt`` exists neither as given nor under ``~/.torch/models``.
    KeyError
        When ``weights_key`` is not a key of the checkpoint.
    AttributeError
        When ``model`` has no attribute ``model_attr``.
    RuntimeError
        From ``load_state_dict``, when the weights loaded and the module's do
        not match: a weight missing from either, or of another shape.
    """
    if ckpt is None:
        return model

    require_lightning("load_from_checkpoint", ("torch",))
    import torch

    ckpt = Path(str(ckpt))
    if not ckpt.exists():
        fallback = Path.home() / ".torch" / "models" / ckpt
        if not fallback.exists():
            # Said here, naming both places: torch.load would name only the
            # fallback, a path the caller never gave.
            raise FileNotFoundError(
                f"checkpoint {str(ckpt)!r} not found, nor under ~/.torch/models "
                f"({fallback})"
            )
        ckpt = fallback
    log.info(f"Loading model checkpoint from {ckpt}")

    # weights_only=False: these are trusted, self-produced checkpoints that may
    # hold more than tensors. torch 2.6 flipped this default to True.
    ckpt_data: dict[str, Any] = torch.load(ckpt, map_location="cpu", weights_only=False)

    if weights_key is not None:
        if weights_key not in ckpt_data:
            raise KeyError(
                f"weights_key {weights_key!r} not in checkpoint {ckpt}; "
                f"available keys: {sorted(map(str, ckpt_data))}"
            )
        ckpt_data = ckpt_data[weights_key]

    if weights_key_strip:
        if not weights_key_strip.endswith("."):
            weights_key_strip = weights_key_strip + "."

        ckpt_data = {
            k[len(weights_key_strip) :]: v
            for k, v in ckpt_data.items()
            if k.startswith(weights_key_strip)
        }

    if model_attr is None:
        # The weights can be loaded in directly
        model.load_state_dict(ckpt_data)

    else:
        if not hasattr(model, model_attr):
            raise AttributeError(
                f"model {type(model).__name__} has no attribute "
                f"{model_attr!r} to load the checkpoint weights into"
            )
        getattr(model, model_attr).load_state_dict(ckpt_data)

    return model


@dataclass
class Experiment:
    """One run of an experiment directory, as `load_experiment` and the MCP
    server read it.

    Attributes
    ----------
    working_dir : str
        The run's directory.
    cfg : dict | ListConfig | DictConfig | None
        Its ``.hydra/config.yaml``; None when it has none, or (from the MCP
        server) when it could not be read, which ``errors`` then names.
    ckpts : list[str]
        Its checkpoint files.
    metrics : dict
        Its metrics files, by name.
    errors : dict[str, str]
        The files of the run that could not be read, by their path in the
        run's directory, each with why. The MCP server serves a run without
        such a file and says so; `load_experiment` raises instead.
    """

    working_dir: str
    cfg: dict | ListConfig | DictConfig | None
    ckpts: list[str]
    metrics: dict
    errors: dict[str, str] = field(default_factory=dict)


def load_experiment(
    exp_path: str | Path, search_path: str | Path | None = None
) -> Experiment | list[Experiment]:
    """Loads the config, ``*.pt`` files and checkpoints of each run under a
    directory.

    Each directory holding a ``.hydra`` snapshot is a run. Its ``metrics``
    holds every ``*.pt`` file directly in it (`MetricsCallback`'s
    ``fit_metrics.pt``, and any other, model weights included), by name,
    loaded with ``torch.load(..., weights_only=False)``, which unpickles the
    file and can run code in it: use this only on directories you trust. A
    sweep's ``mushin_metrics.json`` (what a task returns) is not read here:
    `mushin.collect`, `mushin.show` or
    ``MultiRunMetricsWorkflow().load_from_dir(...)`` read a sweep. The MCP
    server serves a run's ``*metrics*.pt`` files and its
    ``mushin_metrics.json``, and unpickles neither.

    Parameters
    ----------
    exp_path: Union[str, Path]
        The directory to search for runs, at any depth.

    Returns
    ----------
    exps: Union[Experiment, List[Experiment]]

    Raises
    ------
    FileNotFoundError
        ``exp_path`` does not exist.
    OSError
        A run's ``config.yaml`` cannot be read.
    ValueError
        A run's ``config.yaml`` holds no config (cut short, damaged); the
        error names the file. The experiment is not loaded with that run's
        config left out, which would read as a run that has none.
    ImportError
        A run has ``*.pt`` metrics files and torch is not installed: the
        `lightning` extra installs it (``pip install "mushin-py[lightning]"``).
    """
    if not Path(exp_path).exists():
        raise FileNotFoundError(f"{exp_path} not found")

    # first find all .hydra directories
    if search_path is None:
        search_path = SNAPSHOT_DIR
    hydra_dirs = sorted(Path(exp_path).absolute().glob(f"**/{str(search_path)}"))

    # For each file load metrics data
    exps = []
    for path in hydra_dirs:
        # Save experiment configuration — load directly from the canonical
        # .hydra/config.yaml so that DDP rank configs (e.g. .pl_hydra_rank_*/
        # config.yaml) do not cause a silent cfg=None.
        config_path = path / SNAPSHOT_CONFIG
        cfg = load_from_yaml(config_path) if config_path.exists() else None

        # Load metrics files. torch only where there is one to read: a run
        # of JSON sidecars needs no `lightning` extra.
        files = list(path.parent.glob("*.pt"))
        if files:
            require_lightning(
                "load_experiment, reading a *.pt metrics file", ("torch",)
            )
            import torch
        metrics = dict()
        for f in files:
            name = f.name
            metrics[name[:-3]] = torch.load(f, weights_only=False)

        # Load path to checkpoints
        ckpts = [str(ckpt.resolve()) for ckpt in path.parent.glob("**/*.ckpt")]

        # Append experiment to list; working_dir is the per-job directory
        # (path.parent), not its parent (path.parent.parent) which collapses
        # every multirun job to the shared root.
        exps.append(Experiment(str(path.parent), cfg, ckpts, metrics))

    if len(exps) == 1:
        return exps[0]

    return exps

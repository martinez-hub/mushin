# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""SPIKE: tasks for tests/test_token_axes.py that a job in another process
(submitit_local, joblib) imports by name."""

from __future__ import annotations

import json
import os
from pathlib import Path

from hydra.experimental.callback import Callback

import mushin


def _count_call(**values) -> None:
    """Append the call to the file ``MUSHIN_TOKEN_TEST_CALLS`` names, so a
    test counts task calls across processes."""
    path = os.environ.get("MUSHIN_TOKEN_TEST_CALLS")
    if path:
        with Path(path).open("a", encoding="utf-8") as f:
            f.write(json.dumps({k: repr(v) for k, v in values.items()}) + "\n")


@mushin.sweep
def echo(x, tag=None):
    from omegaconf import OmegaConf

    tag = OmegaConf.to_container(tag) if OmegaConf.is_config(tag) else tag
    _count_call(x=x, tag=tag)
    return dict(v=float(x), rep=repr(tag), pid=float(os.getpid()))


@mushin.sweep
def lists(x, d):
    from omegaconf import OmegaConf

    x = OmegaConf.to_container(x) if OmegaConf.is_config(x) else x
    d = OmegaConf.to_container(d) if OmegaConf.is_config(d) else d
    _count_call(x=x, d=d)
    return dict(v=float(len(x)), rep=repr((x, d)))


def calls() -> list[dict]:
    path = os.environ.get("MUSHIN_TOKEN_TEST_CALLS")
    if not path or not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


class ConfigProbe(Callback):
    """A Hydra callback: records what each job's config holds at
    ``on_job_start`` (before the task), as JSON lines in the file
    ``MUSHIN_TOKEN_TEST_PROBE`` names."""

    def on_job_start(self, config, **kwargs) -> None:
        from omegaconf import OmegaConf

        path = os.environ["MUSHIN_TOKEN_TEST_PROBE"]
        task = {k: v for k, v in config.items() if k != "hydra"}
        with Path(path).open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "cfg": repr(OmegaConf.to_container(OmegaConf.create(task))),
                        "subdir": str(config.hydra.sweep.subdir),
                    }
                )
                + "\n"
            )

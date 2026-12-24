# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What 0.22 deprecates warns where it is used, says what to use instead, and
keeps working until 0.23 removes it: the MCP server and `Study`.

Each warning is a DeprecationWarning attributed to the caller's own line,
which Python shows by default in a script or notebook."""

from __future__ import annotations

import inspect
import pydoc
import warnings

import pytest

REMOVAL = "will be removed in mushin 0.23"


def _ours(record) -> list[warnings.WarningMessage]:
    """The warnings in ``record`` that announce a 0.22 deprecation."""
    return [w for w in record if REMOVAL in str(w.message)]


# --- the top-level namespace --------------------------------------------------


def test_reading_the_namespace_whole_says_nothing_deprecated():
    """help(mushin), inspect and a star-import read every listed name: none of
    them is a deprecated one, so none warns."""
    import mushin

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        pydoc.render_doc(mushin)
        inspect.getmembers(mushin)
        exec("from mushin import *", {})
    assert not _ours(rec), [str(w.message) for w in _ours(rec)]


# --- the MCP server ----------------------------------------------------------------


def test_create_server_warns_and_tells_the_client(tmp_path):
    from mushin.mcp.server import create_server

    with pytest.warns(DeprecationWarning, match=r"^mushin's MCP server") as rec:
        server = create_server(root=tmp_path)
    assert rec[0].filename == __file__
    assert REMOVAL in str(rec[0].message)
    # An MCP client reads no Python warning: the server's instructions say it.
    assert "deprecated and will be removed in mushin 0.23" in server.instructions


def test_the_console_script_says_it_once_on_stderr(monkeypatch, capsys):
    """`mushin-mcp` prints one DEPRECATION line on stderr (stdout carries the
    protocol) and silences create_server's own warning."""
    from mushin.mcp import __main__ as cli
    from mushin.mcp import server

    class _Built:
        def run(self):
            pass

    def create_server(root):
        server.create_server(root=root)  # the real one, which warns
        return _Built()

    monkeypatch.setattr(cli, "create_server", create_server)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        cli.main([])
    assert not _ours(rec), [str(w.message) for w in _ours(rec)]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("DEPRECATION: mushin's MCP server") == 1
    assert REMOVAL in captured.err


# --- Study ---------------------------------------------------------------------


def test_study_warns_once_when_made_and_says_what_to_use():
    import torch

    import mushin
    from _study_checkpoints import loader, save_models
    from mushin import Study

    def load(path):
        return torch.load(path, weights_only=False)

    with pytest.warns(DeprecationWarning, match=r"^Study is deprecated") as rec:
        Study({"m": lambda seed: "x"}, load, [0], loader(), num_classes=3)
    assert len(_ours(rec)) == 1
    assert rec[0].filename == __file__
    message = str(rec[0].message)
    assert REMOVAL in message
    assert "then call mushin.compare on the saved models" in message
    assert "mushin.compare({method: [load_fn(path), ...]}" in message
    # from_checkpoints makes its Study through the constructor: one warning,
    # from the line that called from_checkpoints.
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        Study.from_checkpoints(
            save_models(_tmp(), ["a", "b"]), load, loader(), num_classes=3
        )
    ours = _ours(rec)
    assert len(ours) == 1, [str(w.message) for w in ours]
    assert ours[0].filename == __file__
    # Deprecated, not moved: still listed, and reading the name says nothing.
    assert "Study" in mushin.__all__
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        assert mushin.Study is Study
    assert not _ours(rec)


def _tmp():
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp())


def test_compare_on_the_loaded_checkpoints_is_what_from_checkpoints_gave(tmp_path):
    """The message's advice for checkpoints already trained: compare on the
    loaded models gives the result Study.from_checkpoints(...).run() gave."""
    import pandas as pd
    import torch
    import xarray as xr

    from _study_checkpoints import loader, save_models
    from mushin import Study
    from mushin.benchmark import compare

    def load(path):
        return torch.load(path, weights_only=False)

    checkpoints = save_models(tmp_path, ["a", "b"], n_seeds=3)
    with pytest.warns(DeprecationWarning):
        old = Study.from_checkpoints(checkpoints, load, loader(), num_classes=3)
    expected = old.run()
    got = compare(
        {m: [load(p) for p in paths] for m, paths in checkpoints.items()},
        loader(),
        num_classes=3,
    )
    xr.testing.assert_equal(got.data, expected.data)
    pd.testing.assert_frame_equal(got.comparisons, expected.comparisons)

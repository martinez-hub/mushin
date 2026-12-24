# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What 0.22 deprecates warns where it is used, says what to use instead, and
keeps working until 0.23 removes it: the MCP server.

The warning is a DeprecationWarning attributed to the caller's own line,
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

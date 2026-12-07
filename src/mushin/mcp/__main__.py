# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""Console entry point: ``mushin-mcp`` runs the stdio MCP server."""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Sequence

from mushin.mcp.server import DEPRECATION, create_server

#: What to install when the `mcp` package, which `create_server` imports, is
#: missing: it ships in the optional `mcp` extra.
_HINT = 'the MCP server requires the optional `mcp` extra: pip install "mushin-py[mcp]"'


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="mushin-mcp",
        description=(
            "Read-only MCP server for analyzing mushin experiments (deprecated: "
            "removed in mushin 0.23)."
        ),
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Restrict experiment access to this directory (recommended).",
    )
    args = parser.parse_args(argv)
    # A console script's user is an MCP client's log, not Python code, so the
    # notice is a line on stderr (stdout carries the protocol), said once:
    # `create_server`'s own warning, which a script would also show, is
    # silenced here.
    print(f"DEPRECATION: {DEPRECATION}", file=sys.stderr)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r"mushin's MCP server", category=DeprecationWarning
            )
            server = create_server(root=args.root)
    except ModuleNotFoundError as error:
        # Only the `mcp` package itself (or one of its modules) missing is
        # the extra not installed; any other missing module is its own
        # error, raised as it is.
        if error.name == "mcp" or (error.name or "").startswith("mcp."):
            raise SystemExit(_HINT) from error
        raise
    server.run()  # MCPServer defaults to stdio transport


if __name__ == "__main__":
    main()

# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""Console entry point: ``mushin-mcp`` runs the stdio MCP server."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from mushin.mcp.server import create_server

#: What to install when the `mcp` package, which `create_server` imports, is
#: missing: it ships in the optional `mcp` extra.
_HINT = 'the MCP server requires the optional `mcp` extra: pip install "mushin-py[mcp]"'


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="mushin-mcp",
        description="Read-only MCP server for analyzing mushin experiments.",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Restrict experiment access to this directory (recommended).",
    )
    args = parser.parse_args(argv)
    try:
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

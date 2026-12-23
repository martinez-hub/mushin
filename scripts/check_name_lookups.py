# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Fail where this Python waits on the lookup of a name or loopback address.

The macOS legs of .github/workflows/ci.yml and macos.yml run this before the
suite. On those runners the python.org build waits 35 s on each such lookup,
and torch.distributed makes several as each process group forms, so a leg
whose Python waits again (a runner image or a uv release changing which
Python it gets, say) fails here rather than taking hours over the DDP tests.

Usage: python scripts/check_name_lookups.py
"""

import socket
import sys
import time

LOOKUPS = {
    "the machine's name": lambda: socket.getaddrinfo(socket.gethostname(), None),
    "127.0.0.1": lambda: socket.getnameinfo(("127.0.0.1", 0), socket.NI_NUMERICSERV),
}

if __name__ == "__main__":
    for what, lookup in LOOKUPS.items():
        start = time.monotonic()
        lookup()
        took = time.monotonic() - start
        print(f"{sys.executable} looks up {what} in {took:.1f} s")
        if took > 5:
            sys.exit(
                f"Looking up {what} took {took:.0f} s, and torch.distributed"
                " makes such lookups as each process group forms, so every"
                " DDP test would wait on them: see `Use uv's own Python` in"
                " ci.yml."
            )

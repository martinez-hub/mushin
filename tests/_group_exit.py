# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Two ranks over gloo, for tests/test_group_destroy_contract.py, with no
mushin: rank 1 exits as a thread of its group needs the GIL.

Rank 1 starts an all_reduce and drops its input, which the collective still
holds, so C++ takes over the input's Python object. Its main thread then
keeps the GIL (a 1000 s switch interval, and waits that read a shared byte,
which never let the GIL go) while rank 0 completes the collective, so
rank 1's gloo worker, done with it, waits for the GIL to free that object.
An object's ``__del__`` lets the GIL go as the interpreter shuts down. With
``destroy`` rank 1 destroys its group before it exits; with ``atexit`` it
destroys it from an ``atexit`` hook, as the process exits; with ``keep`` it
leaves the group to the interpreter's shutdown. Rank 0 prints
``CODE <rank 1's exit code>``, or ``CODE HUNG`` when rank 1 has not exited
within ``EXIT_WITHIN`` seconds (it is then killed).

Run as: python _group_exit.py {destroy,atexit,keep} DIR
"""

import atexit
import mmap
import os
import subprocess
import sys
import time

import torch
import torch.distributed as dist

EXIT_WITHIN = 30.0
# Past rank 0's all_reduce: time for rank 1's worker, which ends the
# collective as rank 0 does, to reach its wait for the GIL.
WORKER_MARGIN = 2.0

variant, folder = sys.argv[1], sys.argv[2]
rank = int(os.environ.get("_GROUP_EXIT_RANK", "0"))
flag_path = os.path.join(folder, "flag")
if rank == 0:
    with open(flag_path, "wb") as f:
        f.write(b"\0")
    child = subprocess.Popen(
        [sys.executable, __file__, variant, folder],
        env=dict(os.environ, _GROUP_EXIT_RANK="1"),
    )
with open(flag_path, "r+b") as f:
    # A byte both ranks map: rank 1 reads it without letting the GIL go,
    # which a file's or the store's read would.
    flag = mmap.mmap(f.fileno(), 1)
store = "file://" + os.path.join(folder, "store").replace(os.sep, "/")
dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)

if rank == 1:
    sys.setswitchinterval(1000.0)
    tensor = torch.ones(1)
    work = dist.all_reduce(tensor, async_op=True)
    del tensor, work  # the collective holds the input: C++ owns its object
    while flag[0] != 1:  # rank 0's all_reduce has returned
        pass
    margin = time.monotonic() + WORKER_MARGIN
    while time.monotonic() < margin:
        pass

    class _LetsGoOfTheGil:
        def __del__(self):
            time.sleep(0.5)

    # Freed as the interpreter shuts down, which hands the GIL to the worker.
    lets_go = _LetsGoOfTheGil()
    if variant == "destroy":
        dist.destroy_process_group()
    elif variant == "atexit":
        # Run by the interpreter's exit before it begins to shut down.
        atexit.register(dist.destroy_process_group)
    sys.exit(0)

dist.all_reduce(torch.ones(1))
flag[0] = 1
try:
    code = child.wait(timeout=EXIT_WITHIN)
except subprocess.TimeoutExpired:
    child.kill()
    child.wait()
    code = "HUNG"
dist.destroy_process_group()
print("CODE", code, flush=True)

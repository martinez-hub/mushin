# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The controller each `submitit_local` job of mushin's launcher runs:
submitit's own, which first makes the folder its job's log files go in.

submitit starts a local job's controller and only then makes that folder:
its executor submits a job (`_submit_command`, which starts the controller)
and then moves the job's pickle into the folder, its only `mkdir` of it.
The controller opens its log files there at once (`Controller.start_tasks`
makes only the folder's template, `.submitit/%j`, as a literal directory).
So a controller that gets there first dies of FileNotFoundError before its
task starts, and the job's cell fails; on a loaded machine it does
(submitit 1.5.4). Made here first, the folder is there whoever comes second
(`exist_ok`). The launcher starts this module only where the installed
submitit's code is the code it was compared with
(`launcher._COPIED_CONTROLLER_CODE`), so on a release that changes it, as
one that makes the folder first would, submitit's own controller runs.

The launcher runs this file by its path (`launcher._CONTROLLER`), so a job's
process needs only submitit importable, as submitit's own controller does,
and imports nothing of mushin's. Hydra's plugin scan, which imports the
modules under `hydra_plugins` in every Hydra application, skips one whose
name starts with an underscore, as this one's does.
"""

import os
import sys


def main(argv: list[str]) -> None:
    """Run submitit's local controller on the executor's folder,
    ``argv[1]``, as submitit's own entry does, once its job's folder is
    made."""
    from pathlib import Path

    from submitit.core.utils import JobPaths
    from submitit.local.local import Controller

    assert len(argv) == 2, "Usage: python _controller.py <submitit_folder>"
    controller = Controller(Path(argv[1]))
    # The folders `start_tasks` opens each task's logs in, by its own paths:
    # the job's id is the controller's (its pid, or its shell's where a
    # `setup` runs it in one), and a folder may name the task (`%t`).
    for task in range(controller.ntasks):
        JobPaths(controller.folder, controller.pid, task).folder.mkdir(
            parents=True, exist_ok=True
        )
    controller.run()


if __name__ == "__main__":
    # Run by its path, its own folder leads `sys.path`, where this package's
    # modules (`launcher`) would stand in for top-level ones of their names.
    here = os.path.dirname(os.path.realpath(__file__))
    if sys.path and os.path.realpath(sys.path[0]) == here:
        del sys.path[0]
    main(sys.argv)

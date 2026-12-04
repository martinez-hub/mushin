A sweep whose `hydra.sweep.subdir` puts its cells more than one directory below `working_dir` now works throughout. That covers `a_${a}/b_${b}`, and also `${hydra:job.override_dirname}` over a value holding `/`, which Hydra splits into a directory per part. Before:
- `run()` raised once every cell had run, because it looked for the sweep's `multirun.yaml` in the first cell's parent.
- `show`, `best`, `diff`, the export and their progress listed no cells.
- The sweep manifest named two cells by one directory when their last parts matched (`a_1/b_2`, `a_2/b_2`).
- A resume ran every cell again and then warned that each completed result it had set aside might be the only copy.
- On SLURM, `show` listed no cell of such a sweep as `queued`.

Each reader now finds a cell's directory at any depth below `working_dir` and names it by its path there. At one level that is its name, as before, so existing manifests read the same. A reload no longer takes the `.hydra` snapshot of a Hydra app a task ran inside its cell's directory for another cell, and the MCP server no longer serves twice a cell copied under another parent. A cell whose directory lies inside another cell's, as `data=/x` and `data=/x/y` under `override_dirname` give, is read by no reader, and `run()` now warns of it.

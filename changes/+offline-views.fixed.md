The offline views now read a sweep alike and say what is true of it:

- **One-value lists.** `best` and `diff` read a metric holding one value (a one-epoch fit's `MetricsCallback` series) as that value, as `show`, the export and the dataset do. `best` said no cell had such a metric, and `diff` left it out.
- **`diff(metrics=...)`** raises a `ValueError` for a name that is no metric of either sweep, as `show` and the export do, instead of returning every row with no deltas. The deltas follow the order you give, and the parameter is documented.
- **The export** writes a per-epoch series as its JSON text, which `json.loads` and pandas read back, instead of `[3 values]`. So it writes any value that is not a scalar, a swept dict or list included: a dict param reads `{"lr": 0.1}` where it read `{'lr': 0.1}`.
- **The progress line** counts both cells of an interpolated axis whose values resolve alike (`lr=multirun(["${base_lr}", 0.1])` with `base_lr=0.1`), as the table and the dataset list both, each by its own status: it read `1 of 1 cells done`, or gave both the outcome of whichever the run recorded last.
- **`diff` and a nested one-value list.** `diff` raised `TypeError` on a metric such as `[[0.1]]`; it now leaves it out, as `best` does, and compares the other metrics.
- **`diff`'s order.** Rows and the cells of one sweep only are sorted as `show` sorts them, numbers in numeric order: seeds read `1, 10, 2`.
- **`best(over=...)`** on a finished `sample=` sweep says that cells were left out, not that the sweep has not finished.
- **Warnings** from reading a sweep's dirs (a cell held by two dirs, an unreadable `multirun.yaml`) name the line that called `show`, `best`, `diff`, the export or `run()`, not one of mushin's.
- **`show`'s docstring** says its rows are sorted by the swept params' values, not kept in grid order.

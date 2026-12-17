`to_xarray(metrics_filename=...)` on the workflow that ran the sweep builds the dataset from the files it names, as `wf.metrics` and a reload do, rather than from what the tasks returned.

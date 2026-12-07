`mushin.workflows.RobustnessCurve` is deprecated and will be removed in 0.23; making one (a subclass's instance too) warns with a `DeprecationWarning`, and it still works until then. Its `epsilon` axis is any swept parameter, and its `plot` is xarray's.

Migration: subclass `MultiRunMetricsWorkflow` instead, sweep `epsilon` like any other parameter (`wf.run(epsilon=multirun([0.0, 0.1, 0.2]))`), and plot the dataset `wf.to_xarray()` returns (`ds["accuracy"].sortby("epsilon").plot()`).

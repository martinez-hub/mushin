`mushin.workflows.RobustnessCurve`, deprecated in 0.22, is removed.

  Migration: subclass `MultiRunMetricsWorkflow`, sweep `epsilon` like any other parameter (`wf.run(epsilon=multirun([0.0, 0.1, 0.2]))`, with `multirun` around the list, which `RobustnessCurve.run` added for you), and plot the dataset `wf.to_xarray()` returns (`ds["accuracy"].sortby("epsilon").plot()`, with the `viz` extra). To get the dims in the order `RobustnessCurve` gave them, pass `epsilon` last.

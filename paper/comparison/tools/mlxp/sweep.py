import mlxp
from model import train
from probe import report  # probe

DIMS = ["method", "n_train", "seed"]


@mlxp.launch()
def cell(ctx):
    query = " & ".join(f"config.{k} == {v!r}" for k, v in ctx.config.items())
    # Each run keeps its own database: cells in parallel would break a shared one.
    reader = mlxp.Reader(ctx.logger.parent_log_dir, dst_dir=ctx.logger.log_dir)
    if not reader.filter(f"info.status == 'COMPLETE' & {query}"):
        ctx.logger.log_metrics({"accuracy": train(**ctx.config)}, log_name="test")


if __name__ == "__main__":
    cell()
    runs = mlxp.Reader("logs").filter("info.status == 'COMPLETE'", "pandas")
    scores = runs.set_index([f"config.{dim}" for dim in DIMS])["test.accuracy"]
    # A metric is the list of values a run logged; a skipped run logged none.
    scores = scores.str[0].dropna().rename_axis(DIMS)
    ds = scores.to_xarray().to_dataset(name="accuracy")
    report(ds)  # probe

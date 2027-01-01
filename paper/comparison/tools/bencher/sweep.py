import bencher as bn
from model import train
from probe import report  # probe


class Study(bn.ParametrizedSweep):
    method = bn.StringSweep(["logistic", "forest"])
    n_train = bn.IntSweep(sample_values=[100, 400])
    seed = bn.IntSweep(sample_values=[0, 1, 2])
    accuracy = bn.ResultFloat()

    def benchmark(self):
        self.accuracy = train(self.method, self.n_train, self.seed)


if __name__ == "__main__":
    bench = Study().to_bench(bn.BenchRunCfg(cache_samples=True, catch=Exception))
    ds = bench.collect().to_xarray().squeeze("repeat")
    report(ds)  # probe

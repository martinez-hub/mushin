# Batch size and learning rate

PyTorch Lightning's `Tuner` finds the largest **device** batch that fits
(`scale_batch_size`) and a learning rate (`lr_find`). Run inside each job of a
sweep, they hurt reproducibility: the largest device batch depends on the GPU,
so the same config gives different results on a 24 GB and an 80 GB card, and
the sweep silently compares methods at different batch sizes.

Run the `Tuner` once instead, outside the sweep, and set the values it finds
in your config, so every run of the sweep uses the same ones (Lightning comes
with the `lightning` extra, `pip install "mushin-py[lightning]"`):

```python
from pytorch_lightning.tuner import Tuner

tuner = Tuner(trainer)
# The largest batch that fits; reads and sets a `batch_size` attribute
# on the module or the datamodule.
batch_size = tuner.scale_batch_size(module, datamodule=datamodule)
lr = tuner.lr_find(module, datamodule=datamodule).suggestion()
print(batch_size, lr)  # put both in the config the sweep runs
```

`scale_batch_size` finds the largest device batch on the hardware it runs on.
To compare runs at one effective batch on any hardware, choose the effective
batch yourself and set `accumulate_grad_batches` in the config too (effective
batch = device batch x `accumulate_grad_batches` x devices).

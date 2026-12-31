import json
import sys

from model import train

method, n_train, seed = sys.argv[1:]
cell = dict(method=method, n_train=int(n_train), seed=int(seed))
print(json.dumps({**cell, "accuracy": train(**cell)}))

import json
import sys
from pathlib import Path

from model import train

method, n_train, seed, path = sys.argv[1:]
cell = dict(method=method, n_train=int(n_train), seed=int(seed))
cell["accuracy"] = train(**cell)
Path(path).parent.mkdir(exist_ok=True)
Path(path).write_text(json.dumps(cell))

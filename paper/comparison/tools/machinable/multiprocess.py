from multiprocessing import Pool

from machinable import Execution, get
from pydantic import BaseModel


class Multiprocess(Execution):
    class Config(BaseModel):
        processes: int = 4

    def __call__(self):
        with Pool(self.config.processes) as pool:
            pool.map(self.dispatch_by_id, [run.uuid for run in self.interfaces], 1)

    def dispatch_by_id(self, uuid):
        self.dispatch_interface(get.by_id(uuid))

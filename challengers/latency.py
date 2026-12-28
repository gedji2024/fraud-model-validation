"""Model-only prediction time on this machine (no HTTP). The service is measured in serving/loadtest.py."""
import os
import platform
import time

import numpy as np
import torch

from fraudval.data import split

from . import config as A
from .data import save
from .evaluate import artifact


def hardware() -> dict[str, object]:
    info = open("/proc/cpuinfo").read() if os.path.exists("/proc/cpuinfo") else ""
    cpu = next((line.split(":")[1].strip() for line in info.splitlines() if line.startswith("model name")),
               platform.processor())
    return dict(cpu=cpu, logical_cpus=os.cpu_count(), gpu="none used", python=platform.python_version())


def latency() -> None:
    rows, out = split("cal").sample(4096, random_state=1).reset_index(drop=True), {}
    for name in A.MODELS + [A.CHAMPION]:
        m = artifact(name, A.PRIMARY)
        t = time.perf_counter()
        m.predict(rows.iloc[:1])                       # first call: TabICL reads its context here
        first = time.perf_counter() - t
        single = []
        for i in range(200):
            t = time.perf_counter()
            m.predict(rows.iloc[i:i + 1])
            single.append(1000 * (time.perf_counter() - t))
        t = time.perf_counter()
        m.predict(rows)
        batch = time.perf_counter() - t
        out[name] = dict(first_call_s=first, single_ms={f"p{q}": float(np.percentile(single, q)) for q in (50, 95, 99)},
                         batch_rows_per_s=len(rows) / batch)
        print(name, out[name], flush=True)
        del m
    save(dict(hardware=hardware(), torch_threads=torch.get_num_threads(), single_calls=200, batch_rows=len(rows),
              models=out), "latency_models.json")

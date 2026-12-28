"""Training subsamples (months 0-3) and small result-file helpers."""
import json
from typing import Any

import numpy as np
import pandas as pd

from fraudval import config as C

from . import config as A


def subsample(train: pd.DataFrame, size: int, fraud_share: float | None, seed: int) -> pd.DataFrame:
    """Random rows without replacement. fraud_share=None keeps the natural rate, otherwise frauds are over-sampled."""
    rng = np.random.default_rng(seed)
    if fraud_share is None:
        idx = rng.choice(len(train), size, replace=False)
    else:
        y = train[C.TARGET].to_numpy()
        n_fraud = round(size * fraud_share)
        idx = np.r_[rng.choice(np.flatnonzero(y == 1), n_fraud, replace=False),
                    rng.choice(np.flatnonzero(y == 0), size - n_fraud, replace=False)]
        rng.shuffle(idx)
    return train.iloc[idx].reset_index(drop=True)


def save(obj: Any, name: str) -> None:
    A.RESULTS.mkdir(exist_ok=True)
    (A.RESULTS / name).write_text(json.dumps(obj, indent=1, default=float) + "\n")


def load(name: str) -> Any:
    return json.loads((A.RESULTS / name).read_text())

"""FT-Transformer and TabICL behind the fit / predict interface of fraudval.models."""
import random
from typing import Any

import numpy as np
import pandas as pd
import torch
from rtdl_revisiting_models import FTTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch import nn

from fraudval import config as C
from fraudval.models import FAMILIES, Base, encoder, sample_configs
from fraudval.train import Calibrated, logit

from . import config as A


class Platt(Calibrated):
    """Same Platt scaling as the first study, fitted on scores already computed (a TabICL pass takes minutes)."""

    def __init__(self, model: Base, raw: np.ndarray, y: np.ndarray):
        self.model = model
        self.platt = LogisticRegression(alpha=1e-6).fit(logit(raw), y)

    def rescale(self, raw: np.ndarray) -> np.ndarray:
        return self.platt.predict_proba(logit(raw))[:, 1]


class FTT(Base):
    """FT-Transformer (Gorishniy et al., 2021): one token per input, then self-attention between tokens."""

    def tensors(self, df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.enc.transform(df).astype(np.float32)
        cat = np.stack([df[c].map(self.codes[c]).fillna(0) for c in C.CATEGORICAL], 1).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(cat)

    def fit(self, tr: pd.DataFrame, ytr: np.ndarray, va: pd.DataFrame, yva: np.ndarray) -> "FTT":
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        # Numeric part of the existing encoder: median + missing flag, normal quantiles, scaling.
        self.enc = encoder("quantile", self.numeric).set_params(cat="drop").fit(tr)
        self.codes = {c: {v: i + 1 for i, v in enumerate(sorted(tr[c].unique()))} for c in C.CATEGORICAL}  # 0 = unseen
        (x, cat), y = self.tensors(tr), torch.from_numpy(np.asarray(ytr, np.float32))
        kw = FTTransformer.get_default_kwargs(self.p["blocks"])
        kw.update(d_out=1, attention_dropout=self.p["dropout"], ffn_dropout=self.p["dropout"])
        self.m = FTTransformer(n_cont_features=x.shape[1], cat_cardinalities=[len(v) + 1 for v in self.codes.values()],
                               **kw)
        opt = torch.optim.AdamW(self.m.make_parameter_groups(), lr=self.p["lr"], weight_decay=self.p["weight_decay"])
        loss_fn, best, best_epoch, state = nn.BCEWithLogitsLoss(), -1.0, 0, None
        for epoch in range(1, 31):
            self.m.train()
            for idx in torch.randperm(len(x)).split(256 if len(x) < 100_000 else 1024):
                opt.zero_grad()
                loss_fn(self.m(x[idx], cat[idx]).squeeze(1), y[idx]).backward()
                opt.step()
            ap = average_precision_score(yva, self.predict(va))
            if ap > best:
                best, best_epoch = ap, epoch
                state = {k: v.clone() for k, v in self.m.state_dict().items()}
            elif epoch - best_epoch >= 4:
                break
        self.m.load_state_dict(state)
        self.info = {"best_epoch": best_epoch, "parameters": sum(p.numel() for p in self.m.parameters())}
        return self

    @torch.no_grad()
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        self.m.eval()
        x, cat = self.tensors(df)
        return torch.cat([torch.sigmoid(self.m(a, b).squeeze(1)) for a, b in
                          zip(x.split(4096), cat.split(4096))]).double().numpy()


class TabICL(Base):
    """Pretrained foundation model: no training here, the subsample is read as context at prediction time."""

    def fit(self, tr: pd.DataFrame, ytr: np.ndarray, va: pd.DataFrame | None = None,
            yva: np.ndarray | None = None) -> "TabICL":
        self.x, self.y, self.m = tr[C.FEATURES], np.asarray(ytr), None
        self.info = {"context_rows": len(tr), "context_frauds": int(self.y.sum())}
        return self

    def load(self) -> None:
        """Reads the context once and keeps the attention keys and values, which takes several GB."""
        from tabicl import TabICLClassifier   # heavy import, only needed here
        self.m = TabICLClassifier(n_estimators=self.p["members"], kv_cache="kv", device="cpu", batch_size=1,
                                  checkpoint_version=A.TABICL_CHECKPOINT, random_state=self.seed,
                                  n_jobs=torch.get_num_threads()).fit(self.x, self.y)

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "m": None}   # save the context rows, not the cache or the weights

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.m is None:
            self.load()
        x = df[C.FEATURES]
        return np.concatenate([self.m.predict_proba(x.iloc[i:i + 4096])[:, 1]
                               for i in range(0, len(x), 4096)]).astype(float)


def configs(name: str) -> list[dict[str, Any]]:
    """Candidate settings: the first study's grids for the baselines, 8 random settings for the FT-Transformer."""
    if name == "tabicl":
        return [{"members": A.TABICL_MEMBERS}]
    if name != "ft_transformer":
        return sample_configs(name.removesuffix("_sub"))
    rng, out = random.Random(2024), []
    while len(out) < A.N_CONFIGS:
        cfg = {"blocks": rng.choice([1, 2, 3]), "dropout": rng.choice([0.0, 0.1, 0.3]),
               "lr": rng.choice([1e-4, 3e-4, 1e-3]), "weight_decay": rng.choice([1e-5, 1e-3])}
        if cfg not in out:
            out.append(cfg)
    return out


def build(name: str, cfg: dict[str, Any], seed: int) -> Base:
    cls = {"ft_transformer": FTT, A.FT_FULL: FTT, "tabicl": TabICL}.get(name) or FAMILIES[name.removesuffix("_sub")]
    return cls(cfg, seed)

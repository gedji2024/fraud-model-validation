"""Three model families behind the same fit / predict interface."""
import random
import warnings

import lightgbm as lgb
import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, QuantileTransformer, StandardScaler
from torch import nn

from . import config as C

torch.set_num_threads(C.THREADS)
warnings.filterwarnings("ignore", message=".*[Bb]ins whose width.*")


def encoder(kind, numeric):
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    impute = SimpleImputer(strategy="median", add_indicator=True)
    num = {
        "standard": lambda: make_pipeline(impute, StandardScaler()),
        "quantile": lambda: make_pipeline(
            impute, QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=100_000,
                                        random_state=0), StandardScaler()),
        "bins": lambda: make_pipeline(
            impute, KBinsDiscretizer(n_bins=10, encode="onehot-dense", strategy="quantile", subsample=100_000,
                                     quantile_method="averaged_inverted_cdf", random_state=0,
                                     dtype=np.float32)),
    }[kind]()
    return ColumnTransformer([("num", num, numeric), ("cat", onehot, C.CATEGORICAL)])


class Base:
    def __init__(self, params, seed=0, numeric=None):
        self.p, self.seed = dict(params), seed
        self.numeric = list(numeric or C.NUMERIC)


class LogReg(Base):
    def fit(self, tr, ytr, va, yva):
        self.enc = encoder(self.p["encoding"], self.numeric)
        X = self.enc.fit_transform(tr).astype(np.float32)
        self.m = LogisticRegression(alpha=1 / self.p["C"], class_weight=self.p["class_weight"],
                                    max_iter=500, tol=1e-6).fit(X, ytr)
        self.info = {"iterations": int(self.m.n_iter_[0])}
        return self

    def predict(self, df):
        return self.m.predict_proba(self.enc.transform(df).astype(np.float32))[:, 1]


class LightGBM(Base):
    def matrix(self, df):
        X = df[self.numeric].astype(np.float32).copy()
        for c in C.CATEGORICAL:
            X[c] = df[c].map(self.codes[c]).fillna(-1).astype(np.int32)
        return X

    def fit(self, tr, ytr, va, yva):
        self.codes = {c: {v: i for i, v in enumerate(sorted(tr[c].unique()))} for c in C.CATEGORICAL}
        params = dict(objective="binary", metric="average_precision", verbosity=-1, bagging_freq=1,
                      num_threads=C.THREADS, seed=self.seed, deterministic=True, force_row_wise=True,
                      **self.p)
        d = lgb.Dataset(self.matrix(tr), ytr, categorical_feature=C.CATEGORICAL)
        v = lgb.Dataset(self.matrix(va), yva, reference=d)
        self.m = lgb.train(params, d, 1500, valid_sets=[v],
                           callbacks=[lgb.early_stopping(75, verbose=False)])
        self.info = {"trees": self.m.best_iteration}
        return self

    def predict(self, df):
        return self.m.predict(self.matrix(df), num_iteration=self.m.best_iteration)

    def shap(self, df):
        """Exact TreeSHAP values (log-odds), LightGBM's own implementation."""
        X = self.matrix(df)
        return self.m.predict(X, pred_contrib=True, num_iteration=self.m.best_iteration)[:, :-1], X


class Block(nn.Module):
    def __init__(self, d, hidden, drop):
        super().__init__()
        self.f = nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(drop),
                               nn.Linear(hidden, d), nn.Dropout(drop))

    def forward(self, x):
        return x + self.f(x)


class ResNetMLP(Base):
    """Residual MLP for tabular data, in the spirit of Gorishniy et al. (NeurIPS 2021)."""

    def fit(self, tr, ytr, va, yva):
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        self.enc = encoder("quantile", self.numeric)
        X = torch.from_numpy(self.enc.fit_transform(tr).astype(np.float32))
        y = torch.from_numpy(np.asarray(ytr, dtype=np.float32))
        Xv = torch.from_numpy(self.enc.transform(va).astype(np.float32))
        d, p = self.p["width"], self.p
        self.m = nn.Sequential(nn.Linear(X.shape[1], d),
                               *[Block(d, 2 * d, p["dropout"]) for _ in range(p["blocks"])],
                               nn.BatchNorm1d(d), nn.ReLU(), nn.Linear(d, 1))
        opt = torch.optim.AdamW(self.m.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        loss_fn, bs = nn.BCEWithLogitsLoss(), 2048
        best, best_state, best_epoch = -1.0, None, 0
        for epoch in range(1, 16):
            self.m.train()
            for idx in torch.randperm(len(X)).split(bs):
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                loss_fn(self.m(X[idx]).squeeze(1), y[idx]).backward()
                opt.step()
            ap = average_precision_score(yva, self._forward(Xv))
            if ap > best:
                best, best_epoch = ap, epoch
                best_state = {k: v.clone() for k, v in self.m.state_dict().items()}
            elif epoch - best_epoch >= 3:
                break
        self.m.load_state_dict(best_state)
        self.info = {"best_epoch": best_epoch, "parameters": sum(t.numel() for t in self.m.parameters())}
        return self

    @torch.no_grad()
    def _forward(self, X):
        self.m.eval()
        return torch.cat([torch.sigmoid(self.m(b).squeeze(1)) for b in X.split(16384)]).numpy()

    def predict(self, df):
        return self._forward(torch.from_numpy(self.enc.transform(df).astype(np.float32)))


FAMILIES = {"logreg": LogReg, "lightgbm": LightGBM, "resnet_mlp": ResNetMLP}


def sample_configs(name, n=C.N_TRIALS, seed=2024):
    """n distinct random configurations; same n for every family."""
    space = {
        "logreg": dict(encoding=["standard", "quantile", "bins"], C=[0.001, 0.01, 0.1, 1.0],
                       class_weight=[None, "balanced"]),
        "lightgbm": dict(learning_rate=[0.02, 0.05, 0.1], num_leaves=[7, 15, 31, 63],
                         min_data_in_leaf=[50, 200, 1000], feature_fraction=[0.5, 0.8],
                         bagging_fraction=[0.7, 1.0], lambda_l2=[0.0, 1.0, 10.0]),
        "resnet_mlp": dict(width=[64, 128], blocks=[1, 2, 3], dropout=[0.0, 0.1, 0.3],
                           lr=[3e-4, 1e-3, 3e-3], weight_decay=[1e-5, 1e-3]),
    }[name]
    rng, out = random.Random(seed), []
    while len(out) < n:
        cfg = {k: rng.choice(v) for k, v in space.items()}
        if cfg not in out:
            out.append(cfg)
    return out

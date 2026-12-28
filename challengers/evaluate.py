"""Later, exploratory evaluation on months 6-7 (see docs/ADDENDUM_PROTOCOL.md)."""
import datetime as dt
import pickle
import time

import numpy as np
import pandas as pd

from fraudval import config as C
from fraudval import metrics as M
from fraudval.data import load_json, sha256, split

from . import config as A
from .data import load, save

KEYS = ["pr_auc", "recall_at_5fpr", "roc_auc", "brier", "ece", "calibration_ratio", "fpr_ratio_young_over_old"]


def log_access(reproduce: bool) -> None:
    """Same guard as the first study: a second read of the test months must be explicit, and it is logged."""
    path = A.RESULTS / "test_access_log.json"
    log = load(path.name) if path.exists() else []
    if log and not reproduce:
        raise SystemExit("Addendum evaluation already done. To reproduce it: --reproduce")
    log.append(dict(utc=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                    purpose="reproduction" if log else "addendum evaluation (test months already known)",
                    protocol_sha256=sha256(A.PROTOCOL), config_sha256=sha256(A.Path(A.__file__)),
                    training_sha256=sha256(A.RESULTS / "training.json")))
    save(log, path.name)


def artifact(name: str, draw: int):
    folder, stem = (C.ARTIFACTS, "lightgbm") if name == A.CHAMPION else (A.ARTIFACTS, name)
    return pickle.load(open(folder / f"{stem}_{draw}.pkl", "rb"))


def measures(y: np.ndarray, p: np.ndarray, old: np.ndarray, threshold: float, ranker: M.Ranker,
             w: np.ndarray | None = None) -> dict[str, float]:
    """All interval-bearing metrics for one set of row weights."""
    w = np.ones(len(y)) if w is None else w
    fpr = lambda group: (w * (p >= threshold))[group].sum() / w[group].sum()
    return dict(**ranker(w), brier=M.brier(y, p, w), ece=M.ece(y, p, w),
                calibration_ratio=float((w * p).sum() / (w * y).sum()),
                fpr_ratio_young_over_old=float(fpr((y == 0) & ~old) / fpr((y == 0) & old)))


def evaluate(reproduce: bool = False) -> None:
    training = load("training.json")["models"]
    log_access(reproduce)
    te = split("test")
    y, old = te[C.TARGET].to_numpy(), te[C.AGE].to_numpy() >= 50
    runs = {(n, d): training[n]["draws"][str(d)]["threshold_5fpr"] for n in A.MODELS for d in A.DRAWS}
    runs[A.FT_FULL, A.PRIMARY] = training[A.FT_FULL]["draws"][str(A.PRIMARY)]["threshold_5fpr"]
    runs[A.CHAMPION, A.PRIMARY] = load_json("selection.json")["models"]["lightgbm"]["seeds"][0]["threshold_5fpr"]

    scores: dict[tuple[str, int], np.ndarray] = {}
    for name, draw in runs:
        t = time.time()
        scores[name, draw] = artifact(name, draw).predict(te)
        print(name, draw, f"{time.time() - t:.0f} s", flush=True)
    pd.DataFrame({f"{n}__{d}": p for (n, d), p in scores.items()}).to_parquet(A.ARTIFACTS / "test_scores.parquet")

    rankers = {k: M.Ranker(y, p) for k, p in scores.items()}
    point = {k: measures(y, scores[k], old, runs[k], rankers[k]) for k in runs}
    primary = [k for k in runs if k[1] == A.PRIMARY]
    boot = {k: [] for k in runs}
    for w in M.boot_weights(len(y), C.N_BOOT):
        for k in runs:   # the other draws only need PR-AUC
            boot[k].append(measures(y, scores[k], old, runs[k], rankers[k], w) if k in primary
                           else {"pr_auc": rankers[k](w)["pr_auc"]})
    B = {k: pd.DataFrame(v) for k, v in boot.items()}

    models = {}
    for name, draw in primary:
        k, alert = (name, draw), scores[name, draw] >= runs[name, draw]
        models[name] = dict(
            metrics={m: dict(value=point[k][m], ci95=M.ci(B[k][m])) for m in KEYS},
            frozen=dict(threshold=runs[k], fpr=float(alert[y == 0].mean()), recall=float(alert[y == 1].mean()),
                        alert_rate=float(alert.mean())),
            fairness={g: dict(fpr=float(alert[(y == 0) & s].mean()), recall=float(alert[(y == 1) & s].mean()))
                      for g, s in (("under_50", ~old), ("from_50", old))},
            draws={str(d): point[name, d]["pr_auc"] for n, d in runs if n == name})
    paired = {}
    for a, b in A.PAIRS:
        ka, kb = (a, A.PRIMARY), (b, A.PRIMARY)
        d = {m: dict(value=point[ka][m] - point[kb][m], ci95=M.ci(B[ka][m] - B[kb][m]))
             for m in ("pr_auc", "recall_at_5fpr", "roc_auc")}
        if a in A.MODELS and b in A.MODELS:
            ma, mb = (sum(B[n, s]["pr_auc"] for s in A.DRAWS) / len(A.DRAWS) for n in (a, b))
            va, vb = (np.mean([point[n, s]["pr_auc"] for s in A.DRAWS]) for n in (a, b))
            d["pr_auc_mean_of_draws"] = dict(value=va - vb, ci95=M.ci(ma - mb))
        paired[f"{a} - {b}"] = d
    published = load_json("test_metrics.json")["models"]["lightgbm"]["candidate"]["pr_auc"]["value"]
    save(dict(n_test=len(y), frauds_test=int(y.sum()), n_boot=C.N_BOOT, models=models, paired=paired,
              champion_check=dict(published_pr_auc=published, refitted_pr_auc=point[A.CHAMPION, A.PRIMARY]["pr_auc"])),
         "test_metrics.json")
    for n, m in models.items():
        print(n, {k: round(v["value"], 4) for k, v in m["metrics"].items()})
    for n, d in paired.items():
        print(n, d["pr_auc"])

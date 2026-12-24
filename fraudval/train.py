"""Tuning (month 4), seeds, calibration + thresholds + champion choice (month 5). Never reads test."""
import pickle
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import config as C
from . import metrics as M
from .data import save_json, split
from .models import FAMILIES, sample_configs


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Calibrated:
    """Platt scaling on the logit, fitted on month 5."""

    def __init__(self, model, df, y):
        self.model = model
        self.platt = LogisticRegression(alpha=1e-6).fit(logit(model.predict(df)), y)

    def predict(self, df):
        return self.platt.predict_proba(logit(self.model.predict(df)))[:, 1]


def fit(name, cfg, seed, tr, tu, numeric=None):
    return FAMILIES[name](cfg, seed, numeric).fit(tr, tr[C.TARGET].values, tu, tu[C.TARGET].values)


def train():
    C.ARTIFACTS.mkdir(exist_ok=True)
    tr, tu, cal = split("train"), split("tune"), split("cal")
    ytu, yc = tu[C.TARGET].values, cal[C.TARGET].values
    trials, summary, cal_scores = [], {}, {}
    for name in C.MODELS:
        for i, cfg in enumerate(sample_configs(name)):
            t = time.time()
            m = fit(name, cfg, 0, tr, tu)
            r = M.Ranker(ytu, m.predict(tu))()
            trials.append(dict(model=name, trial=i, config=cfg, info=m.info,
                               seconds=round(time.time() - t, 1), **r))
            print(name, i, cfg, m.info, round(r["pr_auc"], 4), trials[-1]["seconds"], flush=True)
        best = max((t for t in trials if t["model"] == name), key=lambda t: t["pr_auc"])
        seeds, cal_scores[name] = [], []
        for s in C.SEEDS:
            m = Calibrated(fit(name, best["config"], s, tr, tu), cal, yc)
            pickle.dump(m, open(C.ARTIFACTS / f"{name}_{s}.pkl", "wb"))
            p = m.predict(cal)
            cal_scores[name].append(p)
            seeds.append(dict(seed=s, info=m.model.info, tune_pr_auc=M.Ranker(ytu, m.predict(tu))()["pr_auc"],
                              cal=M.Ranker(yc, p)(), threshold_5fpr=M.threshold_at_fpr(yc, p, C.TARGET_FPR),
                              threshold_cost=M.best_cost_threshold(yc, p, C.COST_MISSED_FRAUD, C.COST_REVIEW)))
            print(name, "seed", s, seeds[-1], flush=True)
        summary[name] = dict(config=best["config"], tuning_pr_auc=best["pr_auc"], seeds=seeds)
    save_json(trials, "tuning_trials.json")

    # Champion: best mean PR-AUC on month 5, unless a simpler model is not significantly worse.
    ranks = {n: [M.Ranker(yc, p) for p in ps] for n, ps in cal_scores.items()}
    boot = {n: [] for n in C.MODELS}
    for w in M.boot_weights(len(yc), C.N_BOOT):
        for n in C.MODELS:
            boot[n].append(np.mean([r(w)["pr_auc"] for r in ranks[n]]))
    mean = {n: float(np.mean([r()["pr_auc"] for r in ranks[n]])) for n in C.MODELS}
    top = max(C.MODELS, key=mean.get)
    comparisons, champion = {}, top
    for n in C.MODELS[:C.MODELS.index(top)][::-1]:
        lo, hi = M.ci(np.array(boot[top]) - np.array(boot[n]))
        comparisons[f"{top} - {n}"] = [lo, hi]
        if lo <= 0:
            champion = n
    save_json(dict(models=summary, month5_mean_pr_auc=mean, best_mean=top,
                   paired_ci_vs_simpler=comparisons, champion=champion), "selection.json")
    print("champion:", champion, mean, comparisons)

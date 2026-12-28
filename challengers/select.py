"""Development steps: champion refit, choice of subsample, tuning, calibration. Reads months 0-5 only."""
import pickle
import time

import numpy as np
import torch

from fraudval import config as C
from fraudval import metrics as M
from fraudval.data import load_json, split
from fraudval.train import Calibrated, fit

from . import config as A
from .data import load, save, subsample
from .models import Platt, build, configs


def refit_champion() -> None:
    """Rebuilds the published LightGBM (seed 11) from its saved configuration if the artefact is absent."""
    path = C.ARTIFACTS / f"lightgbm_{C.CANDIDATE_SEED}.pkl"
    C.ARTIFACTS.mkdir(exist_ok=True)
    published = load_json("selection.json")["models"]["lightgbm"]
    cal = split("cal")
    if not path.exists():
        model = fit("lightgbm", published["config"], C.CANDIDATE_SEED, split("train"), split("tune"))
        pickle.dump(Calibrated(model, cal, cal[C.TARGET].values), open(path, "wb"))
    p = pickle.load(open(path, "rb")).predict(cal)
    got, want = M.Ranker(cal[C.TARGET], p)()["pr_auc"], published["seeds"][0]["cal"]["pr_auc"]
    print(f"champion month 5 PR-AUC {got:.6f}, published {want:.6f}")
    assert abs(got - want) < 1e-4, "the refitted champion differs from the published one"


def choose_subsample() -> None:
    """Size and fraud share with the best TabICL PR-AUC on month 4 (one member). Baselines shown for information."""
    train, tune = split("train"), split("tune")
    y, rows = tune[C.TARGET].values, []
    first = load_json("selection.json")["models"]
    for share_name, share in A.FRAUD_SHARES.items():
        for size in A.SIZES:
            sub = subsample(train, size, share, A.PRIMARY)
            row = dict(size=size, fraud_share=share_name, frauds=int(sub[C.TARGET].sum()))
            for name, cfg in (("tabicl", {"members": 1}), ("lightgbm_sub", first["lightgbm"]["config"]),
                              ("logreg_sub", first["logreg"]["config"])):
                t = time.time()
                m = build(name, cfg, A.PRIMARY).fit(sub, sub[C.TARGET].values, tune, y)
                row[name] = M.Ranker(y, m.predict(tune))()["pr_auc"]
                row[f"{name}_seconds"] = round(time.time() - t, 1)
                del m
            rows.append(row)
            print(row, flush=True)
    best = max(rows, key=lambda r: r["tabicl"])
    save(dict(grid=rows, chosen={k: best[k] for k in ("size", "fraud_share", "frauds")}), "subsample_selection.json")


def train_all() -> None:
    """Tunes each family on the primary draw (month 4), refits on three draws, calibrates on month 5."""
    A.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    chosen = load("subsample_selection.json")["chosen"]
    train, tune, cal = split("train"), split("tune"), split("cal")
    yt, yc = tune[C.TARGET].values, cal[C.TARGET].values
    stop = tune.sample(A.STOPPING_ROWS, random_state=0)
    draws = {s: subsample(train, chosen["size"], A.FRAUD_SHARES[chosen["fraud_share"]], s) for s in A.DRAWS}
    trials, summary = [], {}
    for name in A.MODELS:
        va = stop if name == "ft_transformer" else tune

        def fit_one(cfg: dict, draw: int):
            d = draws[draw]
            return build(name, cfg, draw).fit(d, d[C.TARGET].values, va, va[C.TARGET].values)

        grid = configs(name)
        if len(grid) > 1:
            for cfg in grid:
                t = time.time()
                m = fit_one(cfg, A.PRIMARY)
                trials.append(dict(model=name, config=cfg, info=m.info, seconds=round(time.time() - t, 1),
                                   tune_pr_auc=M.Ranker(yt, m.predict(tune))()["pr_auc"]))
                print(trials[-1], flush=True)
            grid = [max((t for t in trials if t["model"] == name), key=lambda t: t["tune_pr_auc"])["config"]]
        summary[name] = dict(config=grid[0], draws={})
        for s in A.DRAWS:
            t = time.time()
            model = fit_one(grid[0], s)
            raw = model.predict(cal)
            m = Platt(model, raw, yc)
            p = m.rescale(raw)
            pickle.dump(m, open(A.ARTIFACTS / f"{name}_{s}.pkl", "wb"))
            summary[name]["draws"][s] = dict(info=m.model.info, seconds=round(time.time() - t, 1),
                                             cal_pr_auc=M.Ranker(yc, p)()["pr_auc"],
                                             threshold_5fpr=M.threshold_at_fpr(yc, p, C.TARGET_FPR))
            print(name, s, summary[name]["draws"][s], flush=True)
            del m, model
    save(dict(trials=trials, models=summary, threads=torch.get_num_threads()), "training.json")


def train_ft_full() -> None:
    """Secondary run: the chosen FT-Transformer settings on all of months 0-3 (about 548,000 rows)."""
    log = load("training.json")
    train, stop, cal = split("train"), split("tune").sample(A.STOPPING_ROWS, random_state=0), split("cal")
    yc, t = cal[C.TARGET].values, time.time()
    cfg = log["models"]["ft_transformer"]["config"]
    model = build(A.FT_FULL, cfg, A.PRIMARY).fit(train, train[C.TARGET].values, stop, stop[C.TARGET].values)
    raw = model.predict(cal)
    m = Platt(model, raw, yc)
    p = m.rescale(raw)
    pickle.dump(m, open(A.ARTIFACTS / f"{A.FT_FULL}_{A.PRIMARY}.pkl", "wb"))
    log["models"][A.FT_FULL] = dict(config=cfg, draws={str(A.PRIMARY): dict(
        info=model.info, seconds=round(time.time() - t, 1), cal_pr_auc=M.Ranker(yc, p)()["pr_auc"],
        threshold_5fpr=M.threshold_at_fpr(yc, p, C.TARGET_FPR))})
    save(log, "training.json")
    print(log["models"][A.FT_FULL], flush=True)

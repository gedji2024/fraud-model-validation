"""Stress tests of the champion on month 5 (development data, so the test set stays untouched)."""
import pickle

import numpy as np

from . import config as C
from . import metrics as M
from .data import load_json, save_json, split
from .train import fit


def sensitivity():
    sel = load_json("selection.json")
    champ = sel["champion"]
    model = pickle.load(open(C.ARTIFACTS / f"{champ}_{C.CANDIDATE_SEED}.pkl", "rb"))
    cal = split("cal")
    y, rng = cal[C.TARGET].values, np.random.default_rng(0)
    thr = M.threshold_at_fpr(y, model.predict(cal), C.TARGET_FPR)

    def score(df):
        p = model.predict(df)
        return dict(**M.Ranker(y, p)(), fpr_at_frozen_threshold=float((p[y == 0] >= thr).mean()))

    out = {"baseline": score(cal)}

    # Permutation importance on month 5 for each family (drop in PR-AUC, 3 shuffles).
    perm = {}
    for name in C.MODELS:
        m = pickle.load(open(C.ARTIFACTS / f"{name}_{C.CANDIDATE_SEED}.pkl", "rb"))
        base = M.Ranker(y, m.predict(cal))()["pr_auc"]
        drops = {}
        for f in C.FEATURES:
            d = []
            for _ in range(3):
                x = cal.copy(deep=False)
                x[f] = cal[f].values[rng.permutation(len(cal))]
                d.append(base - M.Ranker(y, m.predict(x))()["pr_auc"])
            drops[f] = float(np.mean(d))
        perm[name] = dict(sorted(drops.items(), key=lambda kv: -kv[1]))
        print(name, list(perm[name].items())[:5], flush=True)

    # Noise on continuous inputs; loss of the most important inputs; upstream unit change.
    cont = [f for f in C.NUMERIC if cal[f].nunique() > 2]
    for sd in (0.05, 0.2):
        x = cal.copy()
        for f in cont:
            x[f] = x[f] + rng.normal(0, sd * cal[f].std(), len(x))
        out[f"gaussian_noise_{sd}_sd"] = score(x)
    top_num = [f for f in perm[champ] if f in C.NUMERIC][:3]
    for f in top_num:
        x = cal.copy()
        x[f] = np.nan
        out[f"missing_{f}"] = score(x)
    x = cal.copy()
    for f in ("velocity_6h", "velocity_24h", "velocity_4w"):
        x[f] = x[f] * 0.7
    out["velocity_counts_minus_30pct"] = score(x)

    # Ablations, retrained with the champion's configuration.
    tr, tu, cfg = split("train"), split("tune"), sel["models"][champ]["config"]
    velocity = {"velocity_6h", "velocity_24h", "velocity_4w", "velocity_ratio_6h_4w", "velocity_ratio_24h_4w"}
    abl = {}
    for label, cols in {"reference_same_inputs": C.NUMERIC, "without_velocity_features": [f for f in C.NUMERIC if f not in velocity],
                        "with_customer_age": C.NUMERIC + [C.AGE]}.items():
        p = fit(champ, cfg, C.CANDIDATE_SEED, tr, tu, cols).predict(cal)
        t = M.threshold_at_fpr(y, p, C.TARGET_FPR)
        neg, old = y == 0, cal[C.AGE].values >= 50
        abl[label] = dict(**M.Ranker(y, p)(), fpr_under_50=float((p[neg & ~old] >= t).mean()),
                          fpr_50_plus=float((p[neg & old] >= t).mean()))
        print(label, abl[label], flush=True)
    save_json(dict(model=champ, month=5, stress=out, ablations=abl, permutation_importance=perm),
              "sensitivity.json")
    print(out)

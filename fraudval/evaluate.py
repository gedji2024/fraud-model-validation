"""The single test evaluation. Everything that needs months 6-7 is computed in this one pass."""
import datetime as dt
import pickle

import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M
from .data import connect, load_json, save_json, sha256, split, sql


def open_test_set(reproduce):
    """Refuses a second look at the test set unless it is an explicit, logged reproduction."""
    path = C.RESULTS / "test_access_log.json"
    log = load_json(path.name) if path.exists() else []
    if log and not reproduce:
        raise SystemExit("Test set already used (results/test_access_log.json). "
                         "To reproduce the published run: --reproduce")
    log.append(dict(utc=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                    purpose="reproduction" if log else "first and only evaluation",
                    protocol_sha256=sha256(C.ROOT / "docs" / "PROTOCOL.md"),
                    config_sha256=sha256(C.ROOT / "fraudval" / "config.py"),
                    selection_sha256=sha256(C.RESULTS / "selection.json")))
    save_json(log, path.name)


def rates(y, alert):
    return dict(n=len(y), frauds=int(y.sum()), fraud_rate=float(y.mean()), alert_rate=float(alert.mean()),
                fpr=float(alert[y == 0].mean()), recall=float(alert[y == 1].mean()))


def evaluate(reproduce=False):
    sel = load_json("selection.json")
    champ = sel["champion"]
    open_test_set(reproduce)
    te = split("test")
    y, month, age = te[C.TARGET].values, te[C.MONTH].values, te[C.AGE].values
    preds = {n: {s: pickle.load(open(C.ARTIFACTS / f"{n}_{s}.pkl", "rb")).predict(te) for s in C.SEEDS}
             for n in C.MODELS}
    seedinfo = {n: {r["seed"]: r for r in sel["models"][n]["seeds"]} for n in C.MODELS}

    # 1. Metrics with bootstrap CIs; paired differences use the same resamples.
    def point(n, s, w=None):
        r = rankers[n][s](w)
        if s == C.CANDIDATE_SEED:
            r.update(brier=M.brier(y, preds[n][s], w), ece=M.ece(y, preds[n][s], w))
        return r

    rankers = {n: {s: M.Ranker(y, preds[n][s]) for s in C.SEEDS} for n in C.MODELS}
    s0 = C.CANDIDATE_SEED
    pt = {n: {s: point(n, s) for s in C.SEEDS} for n in C.MODELS}
    boot = {n: {s: [] for s in C.SEEDS} for n in C.MODELS}
    boot_prev = []
    for w in M.boot_weights(len(y), C.N_BOOT):
        boot_prev.append((w * y).sum() / w.sum())
        for n in C.MODELS:
            for s in C.SEEDS:
                boot[n][s].append(point(n, s, w))
    B = {n: {s: pd.DataFrame(boot[n][s]) for s in C.SEEDS} for n in C.MODELS}
    models = {}
    for n in C.MODELS:
        thr = seedinfo[n][s0]["threshold_5fpr"]
        models[n] = dict(
            candidate={k: dict(value=v, ci95=M.ci(B[n][s0][k])) for k, v in pt[n][s0].items()},
            seeds={str(s): pt[n][s] for s in C.SEEDS},
            seed_mean_pr_auc=float(np.mean([pt[n][s]["pr_auc"] for s in C.SEEDS])),
            seed_sd_pr_auc=float(np.std([pt[n][s]["pr_auc"] for s in C.SEEDS], ddof=1)),
            brier_skill=1 - pt[n][s0]["brier"] / M.brier(y, np.full(len(y), y.mean())),
            frozen_5fpr_threshold=rates(y, preds[n][s0] >= thr))
    pairs = {}
    for a, b in (("lightgbm", "logreg"), ("resnet_mlp", "logreg"), ("lightgbm", "resnet_mlp")):
        d = {}
        for k in ("pr_auc", "roc_auc", "recall_at_5fpr", "brier"):
            d[k] = dict(value=pt[a][s0][k] - pt[b][s0][k], ci95=M.ci(B[a][s0][k] - B[b][s0][k]))
        ma, mb = (sum(B[n][s]["pr_auc"] for s in C.SEEDS) / len(C.SEEDS) for n in (a, b))
        d["pr_auc_seed_mean"] = dict(value=models[a]["seed_mean_pr_auc"] - models[b]["seed_mean_pr_auc"],
                                     ci95=M.ci(ma - mb))
        pairs[f"{a} - {b}"] = d

    # 2. Costs (assumed), thresholds from month 5 only.
    cal = split("cal")
    yc = cal[C.TARGET].values
    cp = {n: pickle.load(open(C.ARTIFACTS / f"{n}_{s0}.pkl", "rb")).predict(cal) for n in C.MODELS}
    costs = []
    for r in C.COST_RATIOS:
        fn = r * C.COST_REVIEW
        row = dict(ratio=r, review_none=M.cost_per_1000(y, np.zeros(len(y), bool), fn, C.COST_REVIEW),
                   review_all=M.cost_per_1000(y, np.ones(len(y), bool), fn, C.COST_REVIEW), models={})
        for n in C.MODELS:
            t = M.best_cost_threshold(yc, cp[n], fn, C.COST_REVIEW)
            row["models"][n] = dict(threshold=t, theoretical_threshold=1 / r,
                                    cost_per_1000=M.cost_per_1000(y, preds[n][s0] >= t, fn, C.COST_REVIEW),
                                    **rates(y, preds[n][s0] >= t))
        costs.append(row)

    # 3. Champion: calibration table, fairness, drift.
    p, t5 = preds[champ][s0], seedinfo[champ][s0]["threshold_5fpr"]
    order = np.argsort(p, kind="stable")
    calib = [dict(mean_predicted=float(p[i].mean()), observed=float(y[i].mean()), n=len(i))
             for i in np.array_split(order, 10)]
    alert, old = p >= t5, age >= 50
    fair = {"<50": rates(y[~old], alert[~old]), ">=50": rates(y[old], alert[old])}
    for lab, g in (("<50", ~old), (">=50", old)):
        fair[lab].update(mean_predicted=float(p[g].mean()), pr_auc=M.Ranker(y[g], p[g])()["pr_auc"])
    decades = {str(a): rates(y[age == a], alert[age == a]) for a in np.unique(age)}
    fr, tr_, neg = [], [], y == 0
    for w in M.boot_weights(len(y), C.N_BOOT, seed=8):
        f = lambda m: (w * alert)[m].sum() / w[m].sum()
        fr.append(f(neg & ~old) / f(neg & old))
        tr_.append(f(~neg & ~old) / f(~neg & old))
    fairness = dict(threshold=t5, groups=fair, by_age_value=decades,
                    fpr_ratio_young_over_old=dict(value=fair["<50"]["fpr"] / fair[">=50"]["fpr"], ci95=M.ci(fr)),
                    recall_ratio_young_over_old=dict(value=fair["<50"]["recall"] / fair[">=50"]["recall"],
                                                     ci95=M.ci(tr_)))

    con = connect()
    dev = split("train"), split("tune"), cal
    champion = pickle.load(open(C.ARTIFACTS / f"{champ}_{s0}.pkl", "rb"))
    everything = pd.concat([*dev, te], ignore_index=True)
    everything["score"] = np.concatenate([*(champion.predict(d) for d in dev), p])
    con.register("everything", everything)
    psi = {f: {int(m): float(v) for m, v in con.execute(sql("psi.sql").format(col=f, table="everything")).fetchall()}
           for f in C.NUMERIC + ["score"]}
    scores = everything.loc[everything[C.MONTH] >= C.TUNE_MONTH, [C.MONTH, C.TARGET, "score"]].set_axis(
        ["month", "y", "p"], axis=1)
    con.register("scores", scores)
    monthly = con.execute(sql("monitoring.sql"), [t5]).df()
    for k in ("pr_auc", "roc_auc", "recall_at_5fpr"):
        monthly[k] = [M.Ranker(g.y, g.p)()[k] for _, g in scores.groupby("month")]
    monthly.to_csv(C.RESULTS / "monthly_monitoring.csv", index=False)
    save_json(psi, "psi.json")

    # 4. TreeSHAP on a fixed test sample (LightGBM; also useful when it is not the champion).
    idx = np.random.default_rng(0).choice(len(te), 20_000, replace=False)
    lgbm = pickle.load(open(C.ARTIFACTS / f"lightgbm_{s0}.pkl", "rb")).model
    sv, X = lgbm.shap(te.iloc[idx])
    shap = pd.DataFrame(dict(feature=X.columns, mean_abs_shap=np.abs(sv).mean(0))).sort_values(
        "mean_abs_shap", ascending=False)
    shap.to_csv(C.RESULTS / "shap_lightgbm.csv", index=False)

    # 5. Pre-registered criteria.
    K, c = C.CRITERIA, models[champ]
    prev = float(y.mean())
    lift_ci = M.ci(np.array(B[champ][s0]["pr_auc"]) / np.array(boot_prev))
    pr5 = seedinfo[champ][s0]["cal"]["pr_auc"]
    ratio = fairness["fpr_ratio_young_over_old"]["value"]
    test_psi = {(f, m): v for f, d in psi.items() for m, v in d.items() if m in C.TEST_MONTHS}
    worst = max(test_psi, key=test_psi.get)
    vals = {"C1": (lift_ci[0], lift_ci[0] >= K["pr_auc_lift_min"]),
            "C2": (1 - c["candidate"]["pr_auc"]["value"] / pr5,
                   1 - c["candidate"]["pr_auc"]["value"] / pr5 <= K["pr_auc_drop_max"]),
            "C3": (float(p.mean() / prev), K["calibration_ratio"][0] <= p.mean() / prev <= K["calibration_ratio"][1]),
            "C4": (c["frozen_5fpr_threshold"]["fpr"],
                   K["fpr_band"][0] <= c["frozen_5fpr_threshold"]["fpr"] <= K["fpr_band"][1]),
            "C5": (c["seed_sd_pr_auc"], c["seed_sd_pr_auc"] <= K["seed_sd_max"]),
            "C6": (test_psi[worst], test_psi[worst] <= K["psi_max"]),
            "C7": (min(ratio, 1 / ratio), min(ratio, 1 / ratio) >= K["fpr_parity_min"])}
    criteria = {k: dict(value=float(v), passed=bool(ok)) for k, (v, ok) in vals.items()}
    failed = [k for k, v in criteria.items() if not v["passed"]]
    decision = ("reject" if "C1" in failed or len(failed) >= 4 else
                "approve with conditions" if failed else "approve")
    save_json(dict(champion=champ, candidate_seed=s0, n_test=len(y), frauds_test=int(y.sum()), prevalence=prev,
                   n_boot=C.N_BOOT, month5_pr_auc_champion=pr5, models=models, paired=pairs, costs=costs,
                   calibration_deciles=calib, fairness=fairness, worst_psi=dict(feature=worst[0], month=worst[1]),
                   criteria=criteria, failed=failed, decision=decision), "test_metrics.json")
    print("decision:", decision, criteria)

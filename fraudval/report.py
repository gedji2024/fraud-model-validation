"""Builds README, validation report and figures from the saved result files only.

Templates hold the wording; every {{key}} is filled from results/. No figure is typed by hand.
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C
from .data import load_json

LABEL = {"logreg": "Logistic regression", "lightgbm": "LightGBM", "resnet_mlp": "Residual MLP (PyTorch)"}


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def civ(d, k=3):
    return f"{d['value']:.{k}f} [{d['ci95'][0]:.{k}f}, {d['ci95'][1]:.{k}f}]"


def pct(x, k=1):
    return "n/a" if x != x else f"{100 * x:.{k}f}%"


def values():
    T, S, X = load_json("test_metrics.json"), load_json("selection.json"), load_json("sensitivity.json")
    psi, mon = load_json("psi.json"), pd.read_csv(C.RESULTS / "monthly_monitoring.csv")
    dq, shap = pd.read_csv(C.RESULTS / "data_quality_dev.csv"), pd.read_csv(C.RESULTS / "shap_lightgbm.csv")
    trials, ch = load_json("tuning_trials.json"), T["champion"]
    f, c, v = T["fairness"], T["models"][ch], {}
    v.update(champion=LABEL[ch], n_test=f"{T['n_test']:,}", frauds_test=f"{T['frauds_test']:,}",
             prevalence=pct(T["prevalence"], 2), n_boot=f"{T['n_boot']:,}", decision=T["decision"].upper(),
             failed=", ".join(T["failed"]) or "none", n_failed=len(T["failed"]), n_passed=7 - len(T["failed"]),
             n_dev=f"{int(dq.applications.sum()):,}", n_total=f"{int(dq.applications.sum()) + T['n_test']:,}",
             n_accesses=len(load_json("test_access_log.json")))
    for n in C.MODELS:
        m = T["models"][n]
        for k in ("pr_auc", "roc_auc"):
            v[f"{n}_{k}"] = civ(m["candidate"][k])
            v[f"{n}_{k}_v"] = f"{m['candidate'][k]['value']:.3f}"
        r = m["candidate"]["recall_at_5fpr"]
        v[f"{n}_recall"] = f"{pct(r['value'])} [{pct(r['ci95'][0])}, {pct(r['ci95'][1])}]"
        v[f"{n}_recall_v"] = pct(r["value"])
        z = m["frozen_5fpr_threshold"]
        v.update({f"{n}_frozen_fpr": pct(z["fpr"], 2), f"{n}_frozen_recall": pct(z["recall"]),
                  f"{n}_seed_sd": f"{m['seed_sd_pr_auc']:.4f}", f"{n}_seed_mean": f"{m['seed_mean_pr_auc']:.3f}",
                  f"{n}_ece": civ(m["candidate"]["ece"], 4), f"{n}_brier": civ(m["candidate"]["brier"], 5)})
    v["ch_precision"] = pct(c["frozen_5fpr_threshold"]["recall"] * T["frauds_test"]
                            / (c["frozen_5fpr_threshold"]["alert_rate"] * T["n_test"]))
    v["metrics_table"] = table(
        ["Model", "PR-AUC", "ROC-AUC", "Recall at 5% FPR"],
        [[LABEL[n], v[f"{n}_pr_auc"], v[f"{n}_roc_auc"], v[f"{n}_recall"]] for n in C.MODELS])
    v["calibration_table"] = table(
        ["Model", "Brier", "ECE", "Brier skill vs constant"],
        [[LABEL[n], v[f"{n}_brier"], v[f"{n}_ece"], f"{T['models'][n]['brier_skill']:.3f}"] for n in C.MODELS])
    v["frozen_table"] = table(
        ["Model", "Realised FPR", "Recall", "Alert rate"],
        [[LABEL[n]] + [pct(T["models"][n]["frozen_5fpr_threshold"][k], 2) for k in ("fpr", "recall", "alert_rate")]
         for n in C.MODELS])
    name = lambda s: " minus ".join(LABEL[x] for x in s.split(" - "))
    v["paired_table"] = table(
        ["Paired difference", "PR-AUC", "PR-AUC, mean of 5 seeds", "ROC-AUC", "Recall at 5% FPR (points)"],
        [[name(k), civ(d["pr_auc"], 4), civ(d["pr_auc_seed_mean"], 4), civ(d["roc_auc"], 4),
          f"{100 * d['recall_at_5fpr']['value']:.1f} [{100 * d['recall_at_5fpr']['ci95'][0]:.1f}, "
          f"{100 * d['recall_at_5fpr']['ci95'][1]:.1f}]"] for k, d in T["paired"].items()])
    for k, d in T["paired"].items():
        key = k.replace(" - ", "_vs_")
        v[f"diff_{key}"], v[f"diffseed_{key}"] = civ(d["pr_auc"], 4), civ(d["pr_auc_seed_mean"], 4)
    v["seed_table"] = table(
        ["Model"] + [f"Seed {s}" for s in C.SEEDS] + ["Mean", "SD"],
        [[LABEL[n]] + [f"{T['models'][n]['seeds'][str(s)]['pr_auc']:.4f}" for s in C.SEEDS]
         + [f"{T['models'][n]['seed_mean_pr_auc']:.4f}", f"{T['models'][n]['seed_sd_pr_auc']:.4f}"] for n in C.MODELS])
    v["tuning_table"] = table(
        ["Model", "Configurations", "Best PR-AUC, month 4", "Mean PR-AUC, month 5", "Chosen configuration"],
        [[LABEL[n], sum(t["model"] == n for t in trials), f"{S['models'][n]['tuning_pr_auc']:.4f}",
          f"{S['month5_mean_pr_auc'][n]:.4f}", ", ".join(f"{a}={b}" for a, b in S["models"][n]["config"].items())]
         for n in C.MODELS])
    v["selection_ci"] = "; ".join(f"{name(k)}: [{lo:.4f}, {hi:.4f}]"
                                  for k, (lo, hi) in S["paired_ci_vs_simpler"].items()) or "not needed"
    v["best_mean"] = LABEL[S["best_mean"]]
    v["dq_table"] = table(["Month", "Applications", "Fraud rate", "Age >= 50", "Mean velocity_4w"],
                          [[int(r.month), f"{int(r.applications):,}", pct(r.fraud_rate, 2), pct(r.share_age_50_plus),
                            f"{r.mean_velocity_4w:,.0f}"] for r in dq.itertuples()])
    v["cost_table"] = table(
        ["Cost ratio", "Review nobody", "Review everybody"] + [LABEL[n] for n in C.MODELS]
        + ["Champion: alert rate", "Champion: recall"],
        [[f"{r['ratio']}:1", f"{r['review_none']:,.0f}", f"{r['review_all']:,.0f}"]
         + [f"{r['models'][n]['cost_per_1000']:,.0f}" for n in C.MODELS]
         + [pct(r["models"][ch]["alert_rate"]), pct(r["models"][ch]["recall"])] for r in T["costs"]])
    base = next(r for r in T["costs"] if r["ratio"] == C.COST_MISSED_FRAUD / C.COST_REVIEW)
    b = base["models"][ch]
    v.update(cost_champion=f"{b['cost_per_1000']:,.0f}", cost_none=f"{base['review_none']:,.0f}",
             cost_saving=pct(1 - b["cost_per_1000"] / base["review_none"]), cost_threshold=f"{b['threshold']:.4f}",
             cost_theory=f"{b['theoretical_threshold']:.4f}", cost_alert=pct(b["alert_rate"]), cost_recall=pct(b["recall"]))
    v["calib_table"] = table(["Score decile", "Mean predicted", "Observed"],
                             [[i + 1, pct(r["mean_predicted"], 2), pct(r["observed"], 2)]
                              for i, r in enumerate(T["calibration_deciles"])])
    v["fair_table"] = table(
        ["Age group", "Applications", "Fraud rate", "Mean predicted", "FPR", "Recall", "Alert rate", "PR-AUC"],
        [[g, f"{d['n']:,}", pct(d["fraud_rate"], 2), pct(d["mean_predicted"], 2), pct(d["fpr"], 2), pct(d["recall"]),
          pct(d["alert_rate"], 2), f"{d['pr_auc']:.3f}"] for g, d in f["groups"].items()])
    v["age_table"] = table(["Age value", "Applications", "Frauds", "FPR", "Recall"],
                           [[a, f"{d['n']:,}", d["frauds"], pct(d["fpr"], 2), pct(d["recall"])]
                            for a, d in f["by_age_value"].items()])
    v.update(fpr_ratio=civ(f["fpr_ratio_young_over_old"], 2), recall_ratio=civ(f["recall_ratio_young_over_old"], 2),
             fpr_young=pct(f["groups"]["<50"]["fpr"]), fpr_old=pct(f["groups"][">=50"]["fpr"]),
             fpr_times=f"{1 / f['fpr_ratio_young_over_old']['value']:.1f}")
    v["month_table"] = table(
        ["Month", "Role", "Fraud rate", "Mean score", "FPR", "Recall", "Precision", "PR-AUC", "ROC-AUC", "Score PSI"],
        [[int(r.month), {4: "tune", 5: "calibrate"}.get(int(r.month), "test"), pct(r.fraud_rate, 2), pct(r.mean_score, 2),
          pct(r.fpr, 2), pct(r.recall), pct(r.precision), f"{r.pr_auc:.3f}", f"{r.roc_auc:.3f}",
          f"{psi['score'][str(int(r.month))]:.3f}"] for r in mon.itertuples()])
    top = sorted((k for k in psi if k != "score"), key=lambda k: -max(psi[k]["6"], psi[k]["7"]))
    v["psi_table"] = table(["Input", "Month 4", "Month 5", "Month 6", "Month 7"],
                           [[k] + [f"{psi[k][m]:.3f}" for m in "4567"] for k in top[:8]])
    v.update(worst_psi=T["worst_psi"]["feature"], worst_psi_month=T["worst_psi"]["month"],
             worst_psi_v=f"{T['criteria']['C6']['value']:.2f}",
             score_psi_max=f"{max(psi['score']['6'], psi['score']['7']):.3f}",
             n_psi_over=sum(max(psi[k]["6"], psi[k]["7"]) > .25 for k in top))
    v["shap_table"] = table(["Input", "Mean absolute SHAP (log-odds)"],
                            [[r.feature, f"{r.mean_abs_shap:.3f}"] for r in shap.head(10).itertuples()])
    perm = X["permutation_importance"]
    v["perm_table"] = table(["Rank"] + [LABEL[n] for n in C.MODELS],
                            [[i + 1] + [f"{list(perm[n])[i]} ({list(perm[n].values())[i]:.4f})" for n in C.MODELS]
                             for i in range(6)])
    v["top_perm"], v["top_shap"] = ", ".join(list(perm[ch])[:3]), ", ".join(shap.feature.head(3))
    v["stress_table"] = table(["Scenario (month 5)", "PR-AUC", "Recall at 5% FPR", "FPR at frozen threshold"],
                              [[k.replace("_", " ") if not k.startswith("missing_") else f"`{k[8:]}` missing",
                                f"{d['pr_auc']:.4f}", pct(d["recall_at_5fpr"]), pct(d["fpr_at_frozen_threshold"], 2)]
                               for k, d in X["stress"].items()])
    v["ablation_table"] = table(["Retrained without calibration (month 5)", "PR-AUC", "FPR, age <50", "FPR, age >=50"],
                                [[k.replace("_", " "), f"{d['pr_auc']:.4f}", pct(d["fpr_under_50"], 2), pct(d["fpr_50_plus"], 2)]
                                 for k, d in X["ablations"].items()])
    K, desc = C.CRITERIA, {
        "C1": ("PR-AUC lift, lower CI bound", ">= {pr_auc_lift_min}", "{:.1f}"),
        "C2": ("Relative PR-AUC drop, month 5 to test", "<= {pr_auc_drop_max}", "{:.3f}"),
        "C3": ("Predicted / observed fraud rate", "{calibration_ratio}", "{:.3f}"),
        "C4": ("Realised FPR, 5% target", "{fpr_band}", "{:.4f}"),
        "C5": ("Seed SD of PR-AUC", "<= {seed_sd_max}", "{:.4f}"),
        "C6": ("Largest PSI, months 6-7", "<= {psi_max}", "{:.3f}"),
        "C7": ("FPR parity between age groups", ">= {fpr_parity_min}", "{:.3f}")}
    v["criteria_table"] = table(["#", "Criterion", "Threshold", "Result", "Outcome"],
                                [[k, desc[k][0], desc[k][1].format(**K), desc[k][2].format(r["value"]),
                                  "pass" if r["passed"] else "**FAIL**"] for k, r in T["criteria"].items()])
    for k, r in T["criteria"].items():
        v[k] = desc[k][2].format(r["value"])
    v.update(ch_frozen_fpr=v[f"{ch}_frozen_fpr"], ch_frozen_recall=v[f"{ch}_frozen_recall"],
             acc_none=pct(1 - T["prevalence"]), lr_cw=S["models"]["logreg"]["config"]["class_weight"])
    by = {r["ratio"]: r["models"] for r in T["costs"]}
    v.update(cost_gap_lr=pct(1 - b["cost_per_1000"] / base["models"]["logreg"]["cost_per_1000"]),
             cost_alert_10=pct(by[10][ch]["alert_rate"]), cost_alert_160=pct(by[160][ch]["alert_rate"]))
    worst = max((k for k in X["stress"] if k.startswith("missing_")), key=lambda k: X["stress"][k]["fpr_at_frozen_threshold"])
    v.update(stress_worst=worst[8:], stress_worst_fpr=pct(X["stress"][worst]["fpr_at_frozen_threshold"]))
    v["C2"], v["C4"] = pct(T["criteria"]["C2"]["value"]), pct(T["criteria"]["C4"]["value"], 2)
    v["addendum"] = (C.ROOT / "results_addendum" / "readme_section.md").read_text().strip()   # see challengers/report.py
    v["log_first"] = load_json("test_access_log.json")[0]["utc"]
    return v, T, mon


def render(text, v):
    missing = set(re.findall(r"\{\{(\w+)\}\}", text)) - set(v)
    assert not missing, f"unknown keys: {missing}"
    return re.sub(r"\{\{(\w+)\}\}", lambda m: str(v[m[1]]), text)


def document(src, v):
    text = (C.ROOT / "docs" / "templates" / src).read_text()
    return render(text, v)


TARGETS = {"README.md": "README.md", "VALIDATION_REPORT.md": "docs/VALIDATION_REPORT.md"}


def figures(T, mon):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    d = T["calibration_deciles"]
    x, y = [100 * r["mean_predicted"] for r in d], [100 * r["observed"] for r in d]
    ax[0].plot([.005, 20], [.005, 20], "--", color="grey", label="perfect")
    ax[0].plot(x, y, "o-", color="#1f5fa8", label=LABEL[T["champion"]])
    ax[0].set(xscale="log", yscale="log", xlabel="Mean predicted fraud rate (%)", ylabel="Observed fraud rate (%)",
              title="Calibration by score decile, test months")
    ax[0].legend()
    ax[1].plot(mon.month, 100 * mon.recall, "o-", color="#1f5fa8", label="Recall (%)")
    ax[1].plot(mon.month, 100 * mon.fpr, "s-", color="#c0561f", label="FPR (%)")
    ax[1].set(xticks=mon.month, xlabel="Month (4-5 development, 6-7 test)", ylim=(0, None),
              title="Frozen threshold, by month")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(C.ROOT / "docs" / "calibration_and_drift.png", dpi=130, metadata={"Software": None})


def report():
    v, T, mon = values()
    for src, dst in TARGETS.items():
        (C.ROOT / dst).write_text(document(src, v))
    figures(T, mon)
    print("written:", ", ".join(TARGETS.values()))

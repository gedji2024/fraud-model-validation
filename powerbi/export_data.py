"""Turns results/*.json and *.csv into small tidy CSV files in powerbi/data/. Standard library only.

    python powerbi/export_data.py

Counts (alerts, true and false positives) are not stored in results/. They are recovered from the published rates and
row counts, and the script stops if a recovered count does not reproduce the published rate.
"""
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fraudval import config as C  # noqa: E402

LABEL = {"logreg": "Logistic regression", "lightgbm": "LightGBM", "resnet_mlp": "Residual MLP (PyTorch)"}
METRIC = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "recall_at_5fpr": "Recall at 5% FPR", "brier": "Brier score",
          "ece": "Calibration error (ECE)"}
ROLE = {C.TUNE_MONTH: "tune", C.CAL_MONTH: "calibrate", **{m: "test" for m in C.TEST_MONTHS}}
PSI_MAX = C.CRITERIA["psi_max"]


def load(name):
    path = C.ROOT / "results" / name
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def counts(n, frauds, d):
    """Integer alerts, true positives and false positives behind the published rates."""
    alert, fpr, recall = float(d["alert_rate"]), float(d["fpr"]), float(d["recall"])
    alerts, fp = round(alert * n), round(fpr * (n - frauds))
    tp = 0 if math.isnan(recall) else round(recall * frauds)
    assert alerts == tp + fp, "alerts must be true plus false positives"
    assert abs(alerts / n - alert) < 1e-9 and abs(fp / (n - frauds) - fpr) < 1e-9
    assert frauds == 0 or abs(tp / frauds - recall) < 1e-9
    return alerts, tp, fp


def criteria(T):
    K = C.CRITERIA
    text = {
        "C1": ("PR-AUC lift over prevalence, lower CI bound", f"≥ {K['pr_auc_lift_min']}", "{:.1f}"),
        "C2": ("Relative PR-AUC drop, month 5 to test", f"≤ {K['pr_auc_drop_max']}", "{:.3f}"),
        "C3": ("Predicted / observed fraud rate", "{} to {}".format(*K["calibration_ratio"]), "{:.3f}"),
        "C4": ("Realised FPR, 5% target", "{} to {}".format(*K["fpr_band"]), "{:.4f}"),
        "C5": ("Seed standard deviation of PR-AUC", f"≤ {K['seed_sd_max']}", "{:.4f}"),
        "C6": ("Largest input PSI, months 6-7", f"≤ {K['psi_max']}", "{:.3f}"),
        "C7": ("FPR parity between age groups", f"≥ {K['fpr_parity_min']}", "{:.3f}")}
    return [[k, *text[k][:2], r["value"], text[k][2].format(r["value"]), "Pass" if r["passed"] else "Fail"]
            for k, r in T["criteria"].items()]


def tables():
    """{file name: (header, rows)}"""
    T, psi, shap, mon = (load(f) for f in ("test_metrics.json", "psi.json", "shap_lightgbm.csv", "monthly_monitoring.csv"))
    out = {}
    out["evaluation"] = (["champion", "decision", "test_applications", "test_frauds", "bootstrap_resamples"],
                         [[LABEL[T["champion"]], T["decision"].capitalize(), T["n_test"], T["frauds_test"], T["n_boot"]]])
    out["models"] = (["model_key", "model", "sort_order", "is_champion"],
                     [[k, LABEL[k], i + 1, k == T["champion"]] for i, k in enumerate(C.MODELS)])
    out["model_metrics"] = (["model_key", "metric", "value", "ci_low", "ci_high"],
                            [[k, METRIC[m], d["value"], *d["ci95"]] for k in C.MODELS
                             for m, d in T["models"][k]["candidate"].items()])
    out["criteria"] = (["criterion_id", "criterion", "threshold", "result", "result_text", "outcome"], criteria(T))
    out["months"] = (["month", "month_label", "role"],
                     [[int(r["month"]), f"M{r['month']} {'test' if int(r['month']) in C.TEST_MONTHS else 'dev'}", ROLE[int(r["month"])]] for r in mon])
    rows = []
    for r in mon:
        n = int(r["applications"])
        frauds = round(float(r["fraud_rate"]) * n)
        assert abs(frauds / n - float(r["fraud_rate"])) < 1e-9
        rows.append([int(r["month"]), n, frauds, *counts(n, frauds, r)])
    out["monthly_monitoring"] = (["month", "applications", "frauds", "alerts", "true_positives", "false_positives"], rows)

    peak = {k: max(v[str(m)] for m in C.TEST_MONTHS) for k, v in psi.items() if k != "score"}
    order = sorted(peak, key=lambda k: -peak[k])
    rank = {r["feature"]: i + 1 for i, r in enumerate(shap)}
    names = order + [r["feature"] for r in shap if r["feature"] not in peak]   # categorical inputs have no PSI
    yes = lambda b: "Yes" if b else "No"
    out["inputs"] = (["input", "kind", "drift_order", "psi_above_limit", "top_10_shap"],
                     [["Model score", "score", 0, yes(max(psi["score"][str(m)] for m in C.TEST_MONTHS) > PSI_MAX), "No"]]
                     + [[k, "input", i + 1, yes(peak.get(k, 0) > PSI_MAX), yes(rank.get(k, 99) <= 10)]
                        for i, k in enumerate(names)])
    out["input_drift"] = (["input", "month", "psi"],
                          [["Model score" if k == "score" else k, int(m), v] for k, d in psi.items() for m, v in d.items()])
    out["input_importance"] = (["input", "mean_abs_shap"], [[r["feature"], float(r["mean_abs_shap"])] for r in shap])

    rows = []
    for age, d in T["fairness"]["by_age_value"].items():
        rows.append([int(age), "50 and over" if int(age) >= 50 else "Under 50", 2 if int(age) >= 50 else 1,
                     d["n"], d["frauds"], *counts(d["n"], d["frauds"], d)])
    out["fairness_by_age"] = (["age_value", "age_group", "age_group_order", "applications", "frauds", "alerts",
                               "true_positives", "false_positives"], rows)
    out["cost_ratios"] = (["cost_ratio", "cost_ratio_label", "cost_review_nobody", "cost_review_everybody"],
                          [[r["ratio"], f"{r['ratio']}:1", r["review_none"], r["review_all"]] for r in T["costs"]])
    out["cost_sensitivity"] = (["cost_ratio", "model_key", "cost_per_1000", "alert_rate", "recall"],
                               [[r["ratio"], k, *(r["models"][k][x] for x in ("cost_per_1000", "alert_rate", "recall"))]
                                for r in T["costs"] for k in C.MODELS])
    return out


def write(folder=HERE / "data"):
    folder.mkdir(parents=True, exist_ok=True)
    result = tables()
    for name, (head, rows) in result.items():
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([head, *rows])
    return result


if __name__ == "__main__":
    print("written:", ", ".join(f"{k} ({len(v[1])})" for k, v in write().items()))

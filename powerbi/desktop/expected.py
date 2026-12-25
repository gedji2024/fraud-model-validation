"""Expected answers of Power BI Desktop, computed from results/ only. Standard library.

Independent on purpose: it uses neither powerbi/data/ nor the code that builds the model. Each check holds a DAX query with the
grouping columns, filters and measures of one visual (tests/test_powerbi.py compares them with the report files).
"""
import csv
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"logreg": "Logistic regression", "lightgbm": "LightGBM", "resnet_mlp": "Residual MLP (PyTorch)"}
BLUE, GREY, RED, GREEN, PALE_RED = "#1F5FA8", "#6B7785", "#B5432A", "#2E7D4F", "#F8DDD6"
MONTH = {4: "M4 dev", 5: "M5 dev", 6: "M6 test", 7: "M7 test"}
CRITERIA = {   # wording and limits of docs/PROTOCOL.md
    "C1": ("PR-AUC lift over prevalence, lower CI bound", "≥ 5.0", 1), "C2": ("Relative PR-AUC drop, month 5 to test", "≤ 0.2", 3),
    "C3": ("Predicted / observed fraud rate", "0.8 to 1.25", 3), "C4": ("Realised FPR, 5% target", "0.04 to 0.06", 4),
    "C5": ("Seed standard deviation of PR-AUC", "≤ 0.01", 4), "C6": ("Largest input PSI, months 6-7", "≤ 0.25", 3),
    "C7": ("FPR parity between age groups", "≥ 0.8", 3)}


def read(name):
    with (ROOT / "results" / name).open(encoding="utf-8", newline="") as f:
        return json.load(f) if name.endswith(".json") else list(csv.DictReader(f))


def group(columns, measures, filters=(), order=""):
    """SUMMARIZECOLUMNS, the form of query Desktop sends for a visual."""
    parts = [*columns, *filters, *(f'"{m}", [{m}]' for m in measures)]
    return f"EVALUATE SUMMARIZECOLUMNS({', '.join(parts)}){order}"


def checks():
    """[{id, dax, keys: number of leading key columns, rows, ordered}]; the id is the visual name when there is one."""
    T, psi, shap, mon = read("test_metrics.json"), read("psi.json"), read("shap_lightgbm.csv"), read("monthly_monitoring.csv")
    out = []

    def add(name, dax, keys, rows, **extra):
        out.append({"id": name, "dax": dax, "keys": keys, "rows": rows, **extra})

    def card(name, measure, value):
        add(name, f'EVALUATE ROW("{measure}", [{measure}])', 0, [[value]])

    def interval(model, metric, digits, percent=False):
        d = T["models"][model]["candidate"][metric]
        a, b, c = (f"{100 * v:.{digits}f}%" if percent else f"{v:.{digits}f}" for v in (d["value"], *d["ci95"]))
        return f"{a} [{b}, {c}]"

    champion, model, month = T["champion"], "'Fraud Model'[Model]", "'Month'[Month Label]"
    passed = [r["passed"] for r in T["criteria"].values()]

    # page 1
    card("card_champion", "Champion Name", NAMES[champion])
    card("card_prauc", "Champion PR-AUC with CI", interval(champion, "pr_auc", 3))
    card("card_criteria", "Criteria Summary", f"{sum(passed)} of {len(passed)}")
    card("card_decision", "Recommendation", T["decision"][0].upper() + T["decision"][1:])
    add("prauc_by_model", group([model], ["PR-AUC", "PR-AUC CI Low", "PR-AUC CI High", "Model Colour"]), 1,
        [[NAMES[k], T["models"][k]["candidate"]["pr_auc"]["value"], *T["models"][k]["candidate"]["pr_auc"]["ci95"],
          BLUE if k == champion else GREY] for k in NAMES])
    add("criteria_table", group([f"Criteria[{c}]" for c in ("ID", "Criterion", "Threshold", "Result", "Outcome")],
                                ["Outcome Colour"]), 1,
        [[k, CRITERIA[k][0], CRITERIA[k][1], f"{r['value']:.{CRITERIA[k][2]}f}", "Pass" if r["passed"] else "Fail",
          GREEN if r["passed"] else RED] for k, r in T["criteria"].items()])
    add("metrics_table", group([model], ["PR-AUC with CI", "ROC-AUC with CI", "Recall at 5% FPR with CI", "Brier with CI",
                                         "ECE with CI"]), 1,
        [[NAMES[k], interval(k, "pr_auc", 3), interval(k, "roc_auc", 3), interval(k, "recall_at_5fpr", 1, True),
          interval(k, "brier", 5), interval(k, "ece", 4)] for k in NAMES])

    # page 2
    for name, measure, key in (("recall", "Recall", "recall"), ("fpr", "False Positive Rate", "fpr"),
                               ("alert_rate", "Alert Rate", "alert_rate"), ("precision", "Precision", "precision")):
        add(name, group([month], [measure]), 1, [[MONTH[int(r["month"])], float(r[key])] for r in mon])
    drifted = [k for k, v in psi.items() if k != "score" and max(v["6"], v["7"]) > .25]
    add("psi_matrix", group(["'Input'[Input]", month], ["PSI", "PSI Colour"], ["TREATAS({\"Yes\"}, 'Input'[PSI Above Limit])"]), 2,
        [[k, MONTH[int(m)], v, PALE_RED if v > .25 else "#FFFFFF"] for k in drifted for m, v in psi[k].items()])

    # page 3
    ages, groups = T["fairness"]["by_age_value"], T["fairness"]["groups"]
    add("fpr_by_age", group(["'Fairness by Age'[Age]"], ["Age False Positive Rate", "Age Colour"]), 1,
        [[int(a), d["fpr"], RED if int(a) >= 50 else GREY] for a, d in ages.items()])
    add("age_group_table", group(["'Fairness by Age'[Age Group]"], ["Age Applications", "Age Fraud Rate", "Age False Positive Rate",
                                                                      "Age Recall", "Age Alert Rate"]), 1,
        [[label, *(groups[k][c] for c in ("n", "fraud_rate", "fpr", "recall", "alert_rate"))]
         for label, k in (("Under 50", "<50"), ("50 and over", ">=50"))])
    ratio = "'Cost Ratio'[Cost Ratio Label]"
    add("cost_policy", group([ratio], ["Champion Recall by Cost", "Champion Alert Rate by Cost"]), 1,
        [[f"{r['ratio']}:1", r["models"][champion]["recall"], r["models"][champion]["alert_rate"]] for r in T["costs"]])
    add("cost_table", group([ratio, model], ["Cost per 1,000"]), 2,
        [[f"{r['ratio']}:1", NAMES[k], r["models"][k]["cost_per_1000"]] for r in T["costs"] for k in NAMES])
    top = sorted(((r["feature"], float(r["mean_abs_shap"])) for r in shap), key=lambda r: -r[1])[:10]
    add("shap", group(["'Input'[Input]"], ["Mean Absolute SHAP"], ["TREATAS({\"Yes\"}, 'Input'[Top 10 SHAP])"],
                      " ORDER BY [Mean Absolute SHAP] DESC"), 1, [list(r) for r in top], ordered=True)

    # measures that no visual shows, and totals of the validation report
    frauds = {int(r["month"]): round(float(r["fraud_rate"]) * int(r["applications"])) for r in mon}
    add("extra: monthly counts", group([month], ["Applications", "Frauds", "Alerts", "Fraud Rate"]), 1,
        [[MONTH[int(r["month"])], int(r["applications"]), frauds[int(r["month"])],
          round(float(r["alert_rate"]) * int(r["applications"])), float(r["fraud_rate"])] for r in mon])
    f = T["models"][champion]["frozen_5fpr_threshold"]
    add("extra: test months together", 'EVALUATE CALCULATETABLE(ROW("n", [Applications], "frauds", [Frauds], "alert", [Alert Rate], '
        '"fpr", [False Positive Rate], "recall", [Recall]), \'Month\'[Role] = "test")', 0,
        [[T["n_test"], T["frauds_test"], f["alert_rate"], f["fpr"], f["recall"]]])
    add("extra: criteria and parity", 'EVALUATE ROW("count", [Criteria Count], "passed", [Criteria Passed], '
        '"parity", [FPR Parity Ratio])', 0, [[len(passed), sum(passed), T["fairness"]["fpr_ratio_young_over_old"]["value"]]])
    add("extra: PR-AUC is blank for several models", 'EVALUATE ROW("v", [PR-AUC], "ci", [PR-AUC with CI])', 0, [[None, None]])
    add("extra: recall without fraud is blank", "EVALUATE CALCULATETABLE(ROW(\"v\", [Age Recall]), 'Fairness by Age'[Age] = 90)", 0,
        [[None if math.isnan(ages["90"]["recall"]) else ages["90"]["recall"]]])
    add("extra: PSI, all inputs and score", group(["'Input'[Input]", month], ["PSI"]), 2,
        [["Model score" if k == "score" else k, MONTH[int(m)], v] for k, d in psi.items() for m, v in d.items()])

    metrics = sum(len(m["candidate"]) for m in T["models"].values())
    inputs = {r["feature"] for r in shap} | set(psi) - {"score"}
    size = {"Evaluation": 1, "Fraud Model": len(T["models"]), "Model Metrics": metrics, "Criteria": len(passed), "Month": len(mon),
            "Monthly Monitoring": len(mon), "Input": len(inputs) + 1, "Input Drift": sum(map(len, psi.values())),
            "Input Importance": len(shap), "Fairness by Age": len(ages), "Cost Ratio": len(T["costs"]),
            "Cost Sensitivity": sum(len(r["models"]) for r in T["costs"])}
    add("row counts", "EVALUATE UNION(" + ", ".join(f"ROW(\"t\", \"{t}\", \"n\", COUNTROWS('{t}'))" for t in size) + ")", 1,
        [[t, n] for t, n in size.items()])
    return out


def shown(v, digits, percent=False):
    """Number as Power BI writes it: ties are rounded away from zero."""
    d = (Decimal(repr(v)) * (100 if percent else 1)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)
    return f"{d:,}" + ("%" if percent else "")


def displayed():
    """{visual: texts that must be readable in it}, from the same expected rows, formatted as in the report."""
    rows = {c["id"]: c["rows"] for c in checks()}
    pct, cells = (lambda v: shown(v, 1, True)), (lambda name, n: [str(v) for r in rows[name] for v in r[:n]])
    out = {k: cells(k, 1) for k in ("card_champion", "card_prauc", "card_criteria", "card_decision")}
    out["prauc_by_model"] = [t for r in rows["prauc_by_model"] for t in (r[0], shown(r[1], 3))]
    out["criteria_table"], out["metrics_table"] = cells("criteria_table", 5), cells("metrics_table", 6)
    for k in ("recall", "fpr", "alert_rate", "precision", "cost_policy"):
        out[k] = [t for r in rows[k] for t in (r[0], *map(pct, r[1:]))]
    out["psi_matrix"] = [*{r[0] for r in rows["psi_matrix"]}, *MONTH.values(), *(shown(r[2], 3) for r in rows["psi_matrix"])]
    out["fpr_by_age"] = [t for r in rows["fpr_by_age"] for t in (str(r[0]), pct(r[1]))]
    out["age_group_table"] = [t for r in rows["age_group_table"] for t in (r[0], f"{r[1]:,}", *map(pct, r[2:]))]
    out["cost_table"] = [*{r[0] for r in rows["cost_table"]}, *NAMES.values(), *(shown(r[2], 0) for r in rows["cost_table"])]
    out["shap"] = [t for r in rows["shap"] for t in (r[0], shown(r[1], 3))]
    return out


def controls():
    """Deliberate faults: the first must be reported as a difference, the second as a DAX error."""
    right = next(c for c in checks() if c["id"] == "recall")
    wrong = "DEFINE MEASURE 'Monthly Monitoring'[Recall] = DIVIDE(SUM('Monthly Monitoring'[True Positives]), [Alerts]) "
    return [{**right, "id": "control: wrong recall formula", "dax": wrong + right["dax"]},
            {**right, "id": "control: unknown measure", "dax": 'EVALUATE ROW("v", [No Such Measure])'}]


def same(want, got):
    """Text, booleans and blanks must be identical; counts exact; other numbers within 1e-9 relative."""
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return want == got if isinstance(want, int) else math.isclose(want, got, rel_tol=1e-9, abs_tol=1e-12)
    return want == got


def differences(check, rows):
    """Readable list of differences between the expected rows and the rows answered by Desktop."""
    k, want = check["keys"], check["rows"]
    if not check.get("ordered"):
        want, rows = (sorted(r, key=lambda x: [str(v) for v in x[:k]]) for r in (want, rows))
    if len(want) != len(rows):
        return [f"{len(want)} rows expected, {len(rows)} received"]
    return [f"{a[:k]} column {i + 1}: expected {x!r}, received {y!r}" for a, b in zip(want, rows)
            for i, (x, y) in enumerate(zip(a, b)) if not same(x, y)] + [
            f"{a[:k]}: {len(a)} columns expected, {len(b)} received" for a, b in zip(want, rows) if len(a) != len(b)]

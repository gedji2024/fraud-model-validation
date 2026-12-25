"""Generates the Power BI project (TMDL semantic model and PBIR report) from the result files. Standard library only.

    python powerbi/build_project.py

It overwrites powerbi/data/, FraudModelValidation.SemanticModel/ and FraudModelValidation.Report/, including any change
saved from Power BI Desktop. Every number in a title comes from results/, and the claims made in titles are asserted.
"""
import csv
import json
import shutil
import uuid

import export_data as X
from export_data import C, HERE

NAME = "FraudModelValidation"
MODEL, REPORT = HERE / f"{NAME}.SemanticModel", HERE / f"{NAME}.Report"
SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/"
BLUE, GREY, RED, GREEN, INK, MUTED = "#1F5FA8", "#6B7785", "#B5432A", "#2E7D4F", "#1F2933", "#52606D"
PALE_RED, LINE = "#F8DDD6", "#D9DEE4"


def uid(*parts):
    """Stable identifiers, so that rebuilding does not create noise in git."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "/".join(("fraud-model-validation/powerbi", *parts))))


# ---------------------------------------------------------------- semantic model
# table: (csv file, [(csv column, model column, type, options)], [(measure, DAX, format, description)])
# options: h hidden, s:<column> sort by
TXT, INT, DEC, BOO = "string", "int64", "double", "boolean"
M_TYPE = {TXT: "text", INT: "Int64.Type", DEC: "number", BOO: "logical"}


def metric(name, column="Value"):
    return f"CALCULATE(SELECTEDVALUE('Model Metrics'[{column}]), 'Model Metrics'[Metric] = \"{name}\")"


def interval(name, fmt):
    part = lambda c: f"FORMAT({metric(name, c)}, \"{fmt}\", \"en-US\")"
    return (f"IF(NOT ISBLANK({metric(name)}), {part('Value')} & \" [\" & {part('CI Low')} & \", \" & "
            f"{part('CI High')} & \"]\")")


PCT1, PCT2 = "0.0%", "0.00%"
TABLES = {
    "Evaluation": ("evaluation", [
        ("champion", "Champion", TXT, "h"), ("decision", "Decision", TXT, "h"),
        ("test_applications", "Test Applications", INT, "h"), ("test_frauds", "Test Frauds", INT, "h"),
        ("bootstrap_resamples", "Bootstrap Resamples", INT, "h")], [
        ("Champion Name", "SELECTEDVALUE(Evaluation[Champion])", None, "Model chosen on month 5, before the test."),
        ("Recommendation", "SELECTEDVALUE(Evaluation[Decision])", None, "Outcome under the criteria written beforehand."),
    ]),
    "Fraud Model": ("models", [
        ("model_key", "Model Key", TXT, "h"), ("model", "Model", TXT, "s:Model Order"),
        ("sort_order", "Model Order", INT, "h"), ("is_champion", "Is Champion", BOO, "h")], [
        ("Model Colour", f"IF(SELECTEDVALUE('Fraud Model'[Is Champion]), \"{BLUE}\", \"{GREY}\")", None,
         "Highlights the champion in charts."),
    ]),
    "Model Metrics": ("model_metrics", [
        ("model_key", "Model Key", TXT, "h"), ("metric", "Metric", TXT, ""), ("value", "Value", DEC, "h"),
        ("ci_low", "CI Low", DEC, "h"), ("ci_high", "CI High", DEC, "h")], [
        ("PR-AUC", metric("PR-AUC"), "0.000", "Test months 6-7. Blank when several models are selected: not additive."),
        ("PR-AUC CI Low", metric("PR-AUC", "CI Low"), "0.000", "Lower bound of the 95% bootstrap interval."),
        ("PR-AUC CI High", metric("PR-AUC", "CI High"), "0.000", "Upper bound of the 95% bootstrap interval."),
        ("PR-AUC with CI", interval("PR-AUC", "0.000"), None, "Value and 95% bootstrap interval."),
        ("ROC-AUC with CI", interval("ROC-AUC", "0.000"), None, "Value and 95% bootstrap interval."),
        ("Recall at 5% FPR with CI", interval("Recall at 5% FPR", "0.0%"), None, "Value and 95% bootstrap interval."),
        ("Brier with CI", interval("Brier score", "0.00000"), None, "Value and 95% bootstrap interval. Lower is better."),
        ("ECE with CI", interval("Calibration error (ECE)", "0.0000"), None,
         "Value and 95% bootstrap interval. Lower is better."),
        ("Champion PR-AUC with CI",
         "CALCULATE([PR-AUC with CI], REMOVEFILTERS('Fraud Model'), 'Fraud Model'[Is Champion] = TRUE())", None,
         "Champion value, whatever model is selected."),
    ]),
    "Criteria": ("criteria", [
        ("criterion_id", "ID", TXT, ""), ("criterion", "Criterion", TXT, ""), ("threshold", "Threshold", TXT, ""),
        ("result", "Result Value", DEC, "h"), ("result_text", "Result", TXT, ""), ("outcome", "Outcome", TXT, "")], [
        ("Criteria Count", "COUNTROWS(Criteria)", "0", "Number of acceptance criteria."),
        ("Criteria Passed", "COUNTROWS(FILTER(Criteria, Criteria[Outcome] = \"Pass\")) + 0", "0", "Criteria that passed."),
        ("Criteria Summary", "[Criteria Passed] & \" of \" & [Criteria Count]", None, "Passed criteria out of all criteria."),
        ("Outcome Colour", f"IF(SELECTEDVALUE(Criteria[Outcome]) = \"Fail\", \"{RED}\", \"{GREEN}\")", None,
         "Text colour of the outcome."),
    ]),
    "Month": ("months", [
        ("month", "Month", INT, "h"), ("month_label", "Month Label", TXT, "s:Month"), ("role", "Role", TXT, "")], []),
    "Monthly Monitoring": ("monthly_monitoring", [
        ("month", "Month", INT, "h"), ("applications", "Applications Count", INT, "h"), ("frauds", "Frauds Count", INT, "h"),
        ("alerts", "Alerts Count", INT, "h"), ("true_positives", "True Positives", INT, "h"),
        ("false_positives", "False Positives", INT, "h")], [
        ("Applications", "SUM('Monthly Monitoring'[Applications Count])", "#,0", "Applications scored."),
        ("Frauds", "SUM('Monthly Monitoring'[Frauds Count])", "#,0", "Observed frauds."),
        ("Alerts", "SUM('Monthly Monitoring'[Alerts Count])", "#,0", "Applications above the threshold frozen on month 5."),
        ("Fraud Rate", "DIVIDE([Frauds], [Applications])", PCT2, "Observed frauds / applications."),
        ("Alert Rate", "DIVIDE([Alerts], [Applications])", PCT1, "Alerts / applications."),
        ("Recall", "DIVIDE(SUM('Monthly Monitoring'[True Positives]), [Frauds])", PCT1, "Frauds caught / frauds."),
        ("False Positive Rate", "DIVIDE(SUM('Monthly Monitoring'[False Positives]), [Applications] - [Frauds])", PCT1,
         "Honest applications flagged / honest applications."),
        ("Precision", "DIVIDE(SUM('Monthly Monitoring'[True Positives]), [Alerts])", PCT1, "Frauds / alerts."),
    ]),
    "Input": ("inputs", [
        ("input", "Input", TXT, "s:Drift Order"), ("kind", "Kind", TXT, "h"), ("drift_order", "Drift Order", INT, "h"),
        ("psi_above_limit", "PSI Above Limit", TXT, ""), ("top_10_shap", "Top 10 SHAP", TXT, "")], []),
    "Input Drift": ("input_drift", [
        ("input", "Input", TXT, "h"), ("month", "Month", INT, "h"), ("psi", "PSI Value", DEC, "h")], [
        ("PSI", "MAX('Input Drift'[PSI Value])", "0.000",
         "Largest population stability index in the selection, against months 0-3."),
        ("PSI Colour", f"IF([PSI] > {C.CRITERIA['psi_max']}, \"{PALE_RED}\", \"#FFFFFF\")", None,
         "Background of cells above the acceptance limit."),
    ]),
    "Input Importance": ("input_importance", [
        ("input", "Input", TXT, "h"), ("mean_abs_shap", "SHAP Value", DEC, "h")], [
        ("Mean Absolute SHAP", "SUM('Input Importance'[SHAP Value])", "0.000",
         "TreeSHAP for LightGBM on 20,000 test applications, in log-odds."),
    ]),
    "Fairness by Age": ("fairness_by_age", [
        ("age_value", "Age", INT, ""), ("age_group", "Age Group", TXT, "s:Age Group Order"),
        ("age_group_order", "Age Group Order", INT, "h"), ("applications", "Age Applications Count", INT, "h"),
        ("frauds", "Age Frauds Count", INT, "h"), ("alerts", "Age Alerts Count", INT, "h"),
        ("true_positives", "Age True Positives", INT, "h"), ("false_positives", "Age False Positives", INT, "h")], [
        ("Age Applications", "SUM('Fairness by Age'[Age Applications Count])", "#,0", "Test applications."),
        ("Age Fraud Rate", "DIVIDE(SUM('Fairness by Age'[Age Frauds Count]), [Age Applications])", PCT1,
         "Observed frauds / applications."),
        ("Age False Positive Rate", "DIVIDE(SUM('Fairness by Age'[Age False Positives]), "
         "[Age Applications] - SUM('Fairness by Age'[Age Frauds Count]))", PCT1,
         "Honest applications flagged / honest applications."),
        ("Age Recall", "DIVIDE(SUM('Fairness by Age'[Age True Positives]), SUM('Fairness by Age'[Age Frauds Count]))",
         PCT1, "Frauds caught / frauds. Blank when the group has no fraud."),
        ("Age Alert Rate", "DIVIDE(SUM('Fairness by Age'[Age Alerts Count]), [Age Applications])", PCT1,
         "Alerts / applications."),
        ("FPR Parity Ratio",
         "DIVIDE(CALCULATE([Age False Positive Rate], REMOVEFILTERS('Fairness by Age'), "
         "'Fairness by Age'[Age Group Order] = 1), CALCULATE([Age False Positive Rate], "
         "REMOVEFILTERS('Fairness by Age'), 'Fairness by Age'[Age Group Order] = 2))", "0.000",
         "FPR under 50 / FPR 50 and over. Criterion C7 requires at least 0.8."),
        ("Age Colour", f"IF(SELECTEDVALUE('Fairness by Age'[Age Group Order]) = 2, \"{RED}\", \"{GREY}\")", None,
         "Highlights applicants aged 50 and over."),
    ]),
    "Cost Ratio": ("cost_ratios", [
        ("cost_ratio", "Cost Ratio", INT, "h"), ("cost_ratio_label", "Cost Ratio Label", TXT, "s:Cost Ratio"),
        ("cost_review_nobody", "Cost Review Nobody", DEC, "h"),
        ("cost_review_everybody", "Cost Review Everybody", DEC, "h")], []),
    "Cost Sensitivity": ("cost_sensitivity", [
        ("cost_ratio", "Cost Ratio", INT, "h"), ("model_key", "Model Key", TXT, "h"),
        ("cost_per_1000", "Cost Value", DEC, "h"), ("alert_rate", "Alert Rate Value", DEC, "h"),
        ("recall", "Recall Value", DEC, "h")], [
        ("Cost per 1,000", "SELECTEDVALUE('Cost Sensitivity'[Cost Value])", "#,0",
         "Assumed cost per 1,000 test applications, arbitrary units. Needs one model and one ratio."),
        ("Champion Alert Rate by Cost", "CALCULATE(SELECTEDVALUE('Cost Sensitivity'[Alert Rate Value]), "
         "REMOVEFILTERS('Fraud Model'), 'Fraud Model'[Is Champion] = TRUE())", PCT1,
         "Champion alert rate with the threshold re-optimised on month 5 for each ratio."),
        ("Champion Recall by Cost", "CALCULATE(SELECTEDVALUE('Cost Sensitivity'[Recall Value]), "
         "REMOVEFILTERS('Fraud Model'), 'Fraud Model'[Is Champion] = TRUE())", PCT1,
         "Champion recall with the threshold re-optimised on month 5 for each ratio."),
    ]),
}
RELATIONSHIPS = [  # many side, one side
    ("Model Metrics", "Model Key", "Fraud Model", "Model Key"), ("Cost Sensitivity", "Model Key", "Fraud Model", "Model Key"),
    ("Cost Sensitivity", "Cost Ratio", "Cost Ratio", "Cost Ratio"), ("Monthly Monitoring", "Month", "Month", "Month"),
    ("Input Drift", "Month", "Month", "Month"), ("Input Drift", "Input", "Input", "Input"),
    ("Input Importance", "Input", "Input", "Input")]


def q(name):
    return name if name.replace("_", "").isalnum() else "'" + name.replace("'", "''") + "'"


def m_value(text, kind):
    if text == "":
        return "null"
    return '"' + text.replace('"', '""') + '"' if kind == TXT else text.lower() if kind == BOO else text


def table_tmdl(name, spec):
    source, columns, measures = spec
    with (HERE / "data" / f"{source}.csv").open(encoding="utf-8", newline="") as f:
        head, *rows = csv.reader(f)
    assert head == [c[0] for c in columns], source
    out = [f"table {q(name)}", f"\tlineageTag: {uid('table', name)}", ""]
    for measure, dax, fmt, note in measures:
        out += [f"\t/// {note}", f"\tmeasure {q(measure)} = {dax}"]
        out += [f"\t\tformatString: {fmt}"] if fmt else []
        out += [f"\t\tlineageTag: {uid('measure', measure)}", ""]
    for src, column, kind, opts in columns:
        sort = opts[2:] if opts.startswith("s:") else None
        out += [f"\tcolumn {q(column)}", f"\t\tdataType: {kind}"]
        out += ["\t\tisHidden"] if opts == "h" else []
        out += [f"\t\tformatString: {'#,0' if kind == INT and 'Count' in column else '0'}"] if kind == INT else []
        out += [f"\t\tlineageTag: {uid('column', name, column)}", "\t\tsummarizeBy: none", f"\t\tsourceColumn: {src}"]
        out += [f"\t\tsortByColumn: {q(sort)}"] if sort else []
        out += ["", "\t\tannotation SummarizationSetBy = User", ""]
    kinds = [c[2] for c in columns]
    types = ", ".join(f"{c[0]} = {M_TYPE[c[2]]}" for c in columns)
    body = ",\n".join("\t\t\t\t\t{" + ", ".join(m_value(v, k) for v, k in zip(r, kinds)) + "}" for r in rows)
    out += [f"\tpartition {q(name)} = m", "\t\tmode: import", "\t\tsource =", "\t\t\t\tlet",
            f"\t\t\t\t\t// Generated from powerbi/data/{source}.csv by powerbi/build_project.py",
            f"\t\t\t\t\tSource = #table(type table [{types}], {{", body.replace("\t\t\t\t\t{", "\t\t\t\t\t\t{"),
            "\t\t\t\t\t})", "\t\t\t\tin", "\t\t\t\t\tSource", "", "\tannotation PBI_ResultType = Table", ""]
    return "\n".join(out)


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = content if isinstance(content, str) else json.dumps(content, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def platform(kind):
    return {"$schema": SCHEMA + "gitIntegration/platformProperties/2.0.0/schema.json",
            "metadata": {"type": kind, "displayName": NAME}, "config": {"version": "2.0", "logicalId": uid(kind)}}


def build_model():
    d = MODEL / "definition"
    save(MODEL / ".platform", platform("SemanticModel"))
    save(MODEL / "definition.pbism", {"$schema": SCHEMA + "item/semanticModel/definitionProperties/1.0.0/schema.json",
                                      "version": "4.2", "settings": {}})
    save(d / "database.tmdl", "database\n\tcompatibilityLevel: 1600\n\n")
    order = json.dumps(list(TABLES))
    save(d / "model.tmdl", "model Model\n\tculture: en-US\n\tdefaultPowerBIDataSourceVersion: powerBI_V3\n"
         "\tdiscourageImplicitMeasures\n\tsourceQueryCulture: en-US\n\tdataAccessOptions\n\t\tlegacyRedirects\n"
         "\t\treturnErrorValuesAsNull\n\nannotation __PBI_TimeIntelligenceEnabled = 0\n\n"
         f"annotation PBI_QueryOrder = {order}\n\n" + "".join(f"ref table {q(t)}\n" for t in TABLES) + "\n")
    save(d / "relationships.tmdl", "".join(
        f"relationship {uid('relationship', a, b, c)}\n\tfromColumn: {q(a)}.{q(b)}\n\ttoColumn: {q(c)}.{q(e)}\n\n"
        for a, b, c, e in RELATIONSHIPS))
    for name, spec in TABLES.items():
        save(d / "tables" / f"{name}.tmdl", table_tmdl(name, spec))


# ---------------------------------------------------------------- report
MEASURES = {m[0]: t for t, s in TABLES.items() for m in s[2]}


def lit(v):
    text = str(v).lower() if isinstance(v, bool) else f"{v}D" if isinstance(v, (int, float)) else "'" + v.replace("'", "''") + "'"
    return {"expr": {"Literal": {"Value": text}}}


def fill(v):
    return {"solid": {"color": v if isinstance(v, dict) else lit(v)}}


def field(ref):
    """'Table[Column]' or a measure name."""
    if ref in MEASURES:
        return {"Measure": {"Expression": {"SourceRef": {"Entity": MEASURES[ref]}}, "Property": ref}}
    table, column = ref[:-1].split("[")
    return {"Column": {"Expression": {"SourceRef": {"Entity": table}}, "Property": column}}


def query_ref(ref):
    return f"{MEASURES[ref]}.{ref}" if ref in MEASURES else ref[:-1].replace("[", ".")


def bucket(refs, active=False):
    out = []
    for r in refs:
        ref, label = r if isinstance(r, tuple) else (r, None)
        p = {"field": field(ref), "queryRef": query_ref(ref), "nativeQueryRef": label or query_ref(ref).split(".", 1)[1]}
        p.update({"displayName": label} if label else {}, **({"active": True} if active else {}))
        out.append(p)
    return {"projections": out}


def props(selector=None, **p):
    return {"properties": {k: v if isinstance(v, dict) else fill(v) if "olor" in k and k != "borderColorMatchFill" else lit(v)
                           for k, v in p.items()}, **({"selector": selector} if selector else {})}


def by_measure(prop, colour, on=None):
    """Colour each data point or cell with the value of a measure."""
    sel = {"data": [{"dataViewWildcard": {"matchingOption": 1}}], **({"metadata": query_ref(on)} if on else {})}
    return props(sel, **{prop: fill({"expr": field(colour)})})


def flag_filter(ref):
    table = ref.split("[")[0]
    column = {"Column": {"Expression": {"SourceRef": {"Source": "i"}}, "Property": ref[:-1].split("[")[1]}}
    return {"filters": [{"name": uid("filter", ref)[:18].replace("-", ""), "field": field(ref), "type": "Categorical",
                         "filter": {"Version": 2, "From": [{"Name": "i", "Entity": table, "Type": 0}], "Where": [
                             {"Condition": {"In": {"Expressions": [column], "Values": [[{"Literal": {"Value": "'Yes'"}}]]}}}]}}]}


def visual(name, kind, box, title=None, sub=None, alt=None, roles=None, objects=None, sort=None, filters=None):
    x, y, w, h = box
    v = {"visualType": kind}
    if roles:
        v["query"] = {"queryState": {r: bucket(f, active=r in ("Category", "Series", "Rows", "Columns"))
                                     for r, f in roles.items()}}
        if sort:
            v["query"]["sortDefinition"] = {"sort": [{"field": field(sort[0]), "direction": sort[1]}], "isDefaultSort": False}
    v["objects"] = objects or {}
    v["visualContainerObjects"] = {
        "title": [props(show=bool(title), **({"text": title, "titleWrap": True} if title else {}))],
        "subTitle": [props(show=bool(sub), **({"text": sub, "titleWrap": True} if sub else {}))],
        "general": [props(altText=alt or title)],
        **({} if title else {"background": [props(show=False)], "border": [props(show=False)],
                             "padding": [props(top=0, bottom=0, left=0, right=0)]})}
    v["drillFilterOtherVisuals"] = True
    return {"$schema": SCHEMA + "item/report/definition/visualContainer/2.4.0/schema.json", "name": name,
            "position": {"x": x, "y": y, "z": 0, "height": h, "width": w, "tabOrder": 0}, "visual": v,
            **({"filterConfig": filters} if filters else {})}


def text(name, box, paragraphs, alt):
    runs = [{"textRuns": [{"value": t, "textStyle": {"fontSize": f"{size}pt", "color": colour,
                                                     **({"fontWeight": "bold"} if bold else {})}}]}
            for t, size, colour, bold in paragraphs]
    return visual(name, "textbox", box, alt=alt, objects={"general": [{"properties": {"paragraphs": runs}}]})


def card(name, box, label, measure, size=20, colour=INK):
    return visual(name, "card", box, label, roles={"Values": [measure]}, objects={
        "labels": [props(fontSize=size, color=colour, labelDisplayUnits=1)], "categoryLabels": [props(show=False)]})


def axes(category=None, **value):
    return {"categoryAxis": [props(showAxisTitle=False, gridlineShow=False, **(category or {}))],
            "valueAxis": [props(show=False, showAxisTitle=False, gridlineShow=False, **{"start": 0, **value})]}


def line(name, box, title, sub, category, series, limits=(), top=1, start=0, names=None, position=None):
    """series: {measure: colour}; limits: reference lines; names: {measure: legend label}."""
    return visual(name, "lineChart", box, title, sub, roles={"Category": [category], "Y": [(m, names[m]) if names else m for m in series]}, objects={
        **axes(start=start, end=top),
        "dataPoint": [props({"metadata": query_ref(m)}, fill=fill(c)) for m, c in series.items()],
        "lineStyles": [props(showMarker=True, markerSize=7, strokeWidth=3)],
        "labels": [props(show=True, fontSize=10, color=INK, labelDisplayUnits=1, **({"labelPosition": position} if position else {}),
                         **({"enableBackground": True, "backgroundColor": "#FFFFFF", "backgroundTransparency": 0} if limits else {}))],
        "legend": [props(show=len(series) > 1, position="Top", showTitle=False)],
        **({"y1AxisReferenceLine": [
            props({"id": str(i + 1)}, show=True, displayName=label, value=v, lineColor=RED, style="dashed", width=1,
                  position="back", dataLabelShow=False)
            for i, (label, v) in enumerate(limits)]} if limits else {})}, sort=(category, "Ascending"))


def grid_style(size=10, padding=3):
    return {"grid": [props(gridVertical=False, gridHorizontal=True, gridHorizontalColor=LINE, rowPadding=padding, textSize=size)],
            "columnHeaders": [props(fontSize=size, bold=True, fontColor=INK, backColor="#F2F5F8", wordWrap=True)],
            "values": [props(fontSize=size, fontColorPrimary=INK, fontColorSecondary=INK, backColorPrimary="#FFFFFF",
                             backColorSecondary="#FFFFFF", wordWrap=True)]}


def widths(**w):
    return [props({"metadata": k}, value=v) for k, v in w.items()]


def pages():
    T, psi, D = X.load("test_metrics.json"), X.load("psi.json"), X.tables()
    ch, F = T["champion"], T["fairness"]
    pc = lambda x, k=1: f"{100 * x:.{k}f}%"
    ci = lambda d, k: f"{d['value']:.{k}f} [{d['ci95'][0]:.{k}f}, {d['ci95'][1]:.{k}f}]"
    label = X.LABEL[ch]
    auc = {k: m["candidate"]["pr_auc"]["value"] for k, m in T["models"].items()}
    gap = T["paired"]["lightgbm - logreg"]["pr_auc"]
    mon = {r[0]: dict(zip(D["monthly_monitoring"][0], r)) for r in D["monthly_monitoring"][1]}
    rate = lambda m, a, b: mon[m][a] / (mon[m][b] if b != "honest" else mon[m]["applications"] - mon[m]["frauds"])
    fpr = {m: rate(m, "false_positives", "honest") for m in mon}
    recall = {m: rate(m, "true_positives", "frauds") for m in mon}
    precision = {m: rate(m, "true_positives", "alerts") for m in mon}
    alert = {m: rate(m, "alerts", "applications") for m in mon}
    low, high = C.CRITERIA["fpr_band"]
    over = [r for r in D["inputs"][1] if r[3] == "Yes"]
    young, old = F["groups"]["<50"], F["groups"][">=50"]
    costs = {r["ratio"]: r["models"] for r in T["costs"]}
    first, last = min(costs), max(costs)
    shap = [r[0] for r in D["input_importance"][1]]
    passed = sum(r["passed"] for r in T["criteria"].values())

    # The titles below state findings. These assertions stop the build if the results no longer support them.
    assert ch == "lightgbm" == max(auc, key=auc.get) and gap["ci95"][0] > 0 and T["failed"] == ["C6", "C7"]
    assert T["decision"] == "approve with conditions" and list(mon) == [4, 5, 6, 7]
    assert fpr[6] > high and low <= fpr[7] <= high and low <= T["criteria"]["C4"]["value"] <= high
    assert min(recall[6], recall[7]) > recall[5] and precision[7] > precision[6] and alert[7] < alert[6]
    assert old["fpr"] > young["fpr"] and max(psi["score"].values()) < .01
    assert all(min(m, key=lambda k: m[k]["cost_per_1000"]) == ch for m in costs.values())
    assert costs[first][ch]["alert_rate"] < costs[last][ch]["alert_rate"]

    foot = ("Synthetic public data (Bank Account Fraud, Base file). Personal project, not production, bank or regulatory "
            "work. Source: results/ in the repository.")
    frame = lambda head, sub: [
        text("header", (24, 14, 1232, 64), [(head, 20, INK, True), (sub, 11, MUTED, False)], head),
        text("footer", (24, 690, 1232, 22), [(foot, 9, MUTED, False)], "Data source and scope")]

    one = frame(f"{label} is approved with conditions: {passed} of {len(T['criteria'])} pre-registered criteria pass",
                f"Held-out test months 6-7: {T['n_test']:,} applications, {T['frauds_test']:,} frauds "
                f"({pc(T['prevalence'], 2)}). \"Approved\" refers to this exercise only.") + [
        card("card_champion", (24, 88, 299, 84), "Champion model", "Champion Name", colour=BLUE),
        card("card_prauc", (335, 88, 299, 84), "Champion PR-AUC, 95% interval", "Champion PR-AUC with CI"),
        card("card_criteria", (646, 88, 299, 84), "Criteria passed", "Criteria Summary"),
        card("card_decision", (957, 88, 299, 84), "Recommendation", "Recommendation", 18),
        visual("prauc_by_model", "clusteredBarChart", (24, 184, 560, 290),
               f"{label} has the highest PR-AUC, by a modest margin",
               f"Whiskers: 95% CI. Paired gap to logistic regression: {ci(gap, 4)}.",
               roles={"Category": ["Fraud Model[Model]"], "Y": ["PR-AUC"]}, sort=("Fraud Model[Model]", "Ascending"),
               objects={**axes(end=.25), "labels": [props(show=True, fontSize=11, color="#FFFFFF", labelPosition="InsideBase")],
                        "dataPoint": [props(defaultColor=GREY), by_measure("fill", "Model Colour")],
                        "error": [{"properties": {"errorRange": {"kind": "ErrorRange", "explicit": {
                            "isRelative": lit(False), "lowerBound": {"expr": field("PR-AUC CI Low")},
                            "upperBound": {"expr": field("PR-AUC CI High")}}}},
                            "selector": {"data": [{"dataViewWildcard": {"matchingOption": 0}}],
                                         "metadata": query_ref("PR-AUC"), "highlightMatching": 1}},
                            props({"metadata": query_ref("PR-AUC")}, enabled=True, barShow=True, barColor=INK, barWidth=2,
                                  barMatchSeriesColor=False)]}),
        visual("criteria_table", "tableEx", (596, 184, 660, 290), "Input drift (C6) and fairness by age (C7) fail",
               "Thresholds were fixed before the single test evaluation.",
               roles={"Values": [f"Criteria[{c}]" for c in ("ID", "Criterion", "Threshold", "Result", "Outcome")]},
               sort=("Criteria[ID]", "Ascending"), objects={
                   **grid_style(), "total": [props(totals=False)],
                   "columnWidth": widths(**{"Criteria.ID": 44, "Criteria.Criterion": 290, "Criteria.Threshold": 110,
                                            "Criteria.Result": 80, "Criteria.Outcome": 80})}),
        visual("metrics_table", "tableEx", (24, 486, 1232, 192), "The neural network does not beat logistic regression",
               "Test months 6-7, value [95% bootstrap interval]. Lower is better for Brier score and calibration error.",
               roles={"Values": ["Fraud Model[Model]", "PR-AUC with CI", "ROC-AUC with CI", "Recall at 5% FPR with CI",
                                 "Brier with CI", ("ECE with CI", "Calibration error with CI")]},
               sort=("Fraud Model[Model]", "Ascending"), objects={
                   **grid_style(11), "total": [props(totals=False)],
                   "columnWidth": widths(**{"Fraud Model.Model": 200, "Model Metrics.PR-AUC with CI": 180,
                                            "Model Metrics.ROC-AUC with CI": 180,
                                            "Model Metrics.Recall at 5% FPR with CI": 200,
                                            "Model Metrics.Brier with CI": 220, "Model Metrics.ECE with CI": 210})})]
    one[7]["visual"]["objects"]["values"].append(by_measure("fontColor", "Outcome Colour", "Criteria[Outcome]"))
    assert max(auc["resnet_mlp"], auc["logreg"]) == auc["logreg"]

    m = "Month[Month Label]"
    two = frame("Test recall stayed above its month 5 level, but the inputs drifted strongly",
                f"{label} with the threshold frozen on month 5 for a 5% FPR. Months 4-5 were used in development, "
                "months 6-7 are the test.") + [
        line("recall", (24, 88, 370, 290), f"Recall: {pc(recall[6])} then {pc(recall[7])} on test",
             "Share of frauds caught.", m, {"Recall": BLUE}, top=.8),
        line("fpr", (406, 88, 370, 290), f"FPR: test month 6 exceeds the {pc(high, 0)} limit",
             f"Dashed: {pc(low, 0)}-{pc(high, 0)} band. Months 6-7 together: {pc(T['criteria']['C4']['value'], 2)}.", m,
             {"False Positive Rate": BLUE},
             [(f"Upper limit {pc(high, 0)}", high), (f"Lower limit {pc(low, 0)}", low)], top=.09),
        line("alert_rate", (24, 390, 370, 290), f"Alert rate: {pc(alert[6])} then {pc(alert[7])} on test",
             "Share of applications sent to review.", m, {"Alert Rate": BLUE}, top=.1),
        line("precision", (406, 390, 370, 290), f"Precision: {pc(precision[6])} then {pc(precision[7])} on test",
             "Share of alerts that are fraud.", m, {"Precision": BLUE}, top=.18),
        visual("psi_matrix", "pivotTable", (788, 88, 468, 410), f"{len(over)} inputs exceed the {C.CRITERIA['psi_max']} PSI limit",
               "PSI against months 0-3. Shaded: above the limit. Listed: inputs above it in month 6 or 7.",
               roles={"Rows": ["Input[Input]"], "Columns": [m], "Values": ["PSI"]}, filters=flag_filter("Input[PSI Above Limit]"),
               objects={**grid_style(padding=6), "rowHeaders": [props(fontSize=10, fontColor=INK, stepped=False)],
                        "subTotals": [props(rowSubtotals=False, columnSubtotals=False)],
                        "columnWidth": widths(**{"Input.Input": 202, "Input Drift.PSI": 58})}),
        text("notes", (788, 510, 468, 170), [
            ("How to read this page", 12, INK, True),
            (f"The PSI of the model score stays at or below {max(psi['score'].values()):.3f} while the FPR moves by more than a "
             "point. Score PSI alone would miss the change, so monitor FPR and alert rate directly.", 11, MUTED, False),
            (f"The fraud rate rose from {pc(mon[5]['frauds'] / mon[5]['applications'], 2)} in month 5 to "
             f"{pc(mon[7]['frauds'] / mon[7]['applications'], 2)} in month 7, which helps precision. Two test months do not "
             "prove stability.", 11, MUTED, False)], "Reading notes")]
    two[6]["visual"]["objects"]["values"].append(by_measure("backColor", "PSI Colour", "PSI"))
    assert max(fpr.values()) - min(fpr.values()) > .01 and mon[7]["frauds"] / mon[7]["applications"] > .0118

    small = [(r[0], r[3]) for r in D["fairness_by_age"][1] if r[3] < 500]
    three = frame(f"From age 50, honest applicants are flagged {old['fpr'] / young['fpr']:.1f} times as often",
                  f"{label}, test months 6-7. Age was never a model input. Costs are assumptions in arbitrary units.") + [
        visual("fpr_by_age", "clusteredColumnChart", (24, 88, 400, 312),
               f"FPR is {pc(old['fpr'])} from age 50, {pc(young['fpr'])} below",
               "By age value; red: 50 and over. Few applications at "
               + " and ".join(f"{a} ({n})" for a, n in small) + ".",
               roles={"Category": ["Fairness by Age[Age]"], "Y": ["Age False Positive Rate"]},
               sort=("Fairness by Age[Age]", "Ascending"),
               objects={**axes({"axisType": "Categorical"}), "labels": [props(show=True, fontSize=9, color=INK, labelPosition="OutsideEnd")],
                        "dataPoint": [props(defaultColor=GREY), by_measure("fill", "Age Colour")]}),
        visual("age_group_table", "tableEx", (24, 412, 400, 268),
               f"FPR parity is {F['fpr_ratio_young_over_old']['value']:.2f}; the limit is {C.CRITERIA['fpr_parity_min']}",
               "The older group also has more fraud and a higher recall.",
               roles={"Values": ["Fairness by Age[Age Group]", ("Age Applications", "Applications"),
                                 ("Age Fraud Rate", "Fraud rate"), ("Age False Positive Rate", "FPR"),
                                 ("Age Recall", "Recall"), ("Age Alert Rate", "Alert rate")]},
               sort=("Fairness by Age[Age Group]", "Ascending"), objects={
                   **grid_style(padding=6), "total": [props(totals=False)],
                   "columnWidth": widths(**{"Fairness by Age.Age Group": 82, "Fairness by Age.Age Applications": 94,
                                            "Fairness by Age.Age Fraud Rate": 46, "Fairness by Age.Age False Positive Rate": 48,
                                            "Fairness by Age.Age Recall": 48, "Fairness by Age.Age Alert Rate": 46})}),
        line("cost_policy", (436, 88, 400, 312),
             f"Alert rate goes from {pc(costs[first][ch]['alert_rate'])} to {pc(costs[last][ch]['alert_rate'])} with the cost ratio",
             "Missed fraud cost : review cost. Threshold re-optimised on month 5 for each ratio.",
             "Cost Ratio[Cost Ratio Label]", {"Champion Recall by Cost": GREY, "Champion Alert Rate by Cost": BLUE}, start=-.05, top=1.08, position="Above",
             names={"Champion Recall by Cost": "Recall", "Champion Alert Rate by Cost": "Alert rate"}),
        visual("cost_table", "pivotTable", (436, 412, 400, 268), f"{label} is cheapest at every ratio",
               "Assumed cost per 1,000 test applications.",
               roles={"Rows": [("Cost Ratio[Cost Ratio Label]", "Cost ratio")], "Columns": ["Fraud Model[Model]"], "Values": ["Cost per 1,000"]},
               objects={**grid_style(padding=6), "rowHeaders": [props(fontSize=10, fontColor=INK, stepped=False)],
                        "subTotals": [props(rowSubtotals=False, columnSubtotals=False)],
                        "columnWidth": widths(**{"Cost Ratio.Cost Ratio Label": 74, "Cost Sensitivity.Cost per 1,000": 94})}),
        visual("shap", "clusteredBarChart", (848, 88, 408, 592),
               f"{shap[0]}, {shap[1]} and {shap[2]} weigh most",
               "Ten largest mean absolute SHAP values (log-odds), 20,000 test applications. What the model uses, not what "
               "causes fraud.",
               roles={"Category": ["Input[Input]"], "Y": ["Mean Absolute SHAP"]}, sort=("Mean Absolute SHAP", "Descending"),
               filters=flag_filter("Input[Top 10 SHAP]"),
               objects={**axes({"maxMarginFactor": 50}), "labels": [props(show=True, fontSize=10, color=INK, labelPosition="OutsideEnd")],
                        "dataPoint": [props(defaultColor=BLUE)]})]
    assert old["fraud_rate"] > young["fraud_rate"] and old["recall"] > young["recall"]
    return [("overview", "1 Overview", one), ("monitoring", "2 Monitoring", two), ("fairness_costs_shap", "3 Fairness, costs, SHAP", three)]


def theme():
    box = {"show": True, "color": {"solid": {"color": LINE}}, "radius": 6}
    return {"name": "FraudValidation.json", "dataColors": [BLUE, GREY, RED, GREEN, "#7A5BA6", "#C99A2E"], "background": "#FFFFFF",
            "foreground": INK, "tableAccent": BLUE, "good": GREEN, "bad": RED, "neutral": GREY,
            "visualStyles": {"*": {"*": {
                "title": [{"fontSize": 13, "bold": True, "fontColor": {"solid": {"color": INK}}, "titleWrap": True}],
                "subTitle": [{"fontSize": 10, "fontColor": {"solid": {"color": MUTED}}, "titleWrap": True}],
                "background": [{"show": True, "color": {"solid": {"color": "#FFFFFF"}}, "transparency": 0}],
                "border": [box], "padding": [{"top": 8, "bottom": 8, "left": 12, "right": 12}],
                "visualHeader": [{"show": False}]}},
                "page": {"*": {"background": [{"color": {"solid": {"color": "#F5F7FA"}}, "transparency": 0}]}}}}


def build_report():
    d, res = REPORT / "definition", REPORT / "StaticResources"
    save(REPORT / ".platform", platform("Report"))
    save(REPORT / "definition.pbir", {"$schema": SCHEMA + "item/report/definitionProperties/2.0.0/schema.json", "version": "4.0",
                                      "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}})
    save(d / "version.json", {"$schema": SCHEMA + "item/report/definition/versionMetadata/1.0.0/schema.json", "version": "2.0.0"})
    at = {"visual": "1.8.97", "report": "2.0.97", "page": "1.3.97"}
    save(d / "report.json", {
        "$schema": SCHEMA + "item/report/definition/report/3.0.0/schema.json",
        "themeCollection": {"baseTheme": {"name": "CY24SU10", "reportVersionAtImport": at, "type": "SharedResources"},
                            "customTheme": {"name": "FraudValidation.json", "reportVersionAtImport": at, "type": "RegisteredResources"}},
        "resourcePackages": [
            {"name": "SharedResources", "type": "SharedResources",
             "items": [{"name": "CY24SU10", "path": "BaseThemes/CY24SU10.json", "type": "BaseTheme"}]},
            {"name": "RegisteredResources", "type": "RegisteredResources",
             "items": [{"name": "FraudValidation.json", "path": "FraudValidation.json", "type": "CustomTheme"}]}],
        "settings": {"useStylableVisualContainerHeader": True, "defaultDrillFilterOtherVisuals": True,
                     "allowChangeFilterTypes": True, "useEnhancedTooltips": True}})
    save(res / "RegisteredResources" / "FraudValidation.json", theme())
    (res / "SharedResources" / "BaseThemes").mkdir(parents=True)
    shutil.copy(HERE / "theme" / "CY24SU10.json", res / "SharedResources" / "BaseThemes" / "CY24SU10.json")
    built = pages()
    save(d / "pages" / "pages.json", {"$schema": SCHEMA + "item/report/definition/pagesMetadata/1.0.0/schema.json",
                                      "pageOrder": [p[0] for p in built], "activePageName": built[0][0]})
    for name, title, visuals in built:
        save(d / "pages" / name / "page.json", {
            "$schema": SCHEMA + "item/report/definition/page/2.0.0/schema.json", "name": name, "displayName": title,
            "displayOption": "FitToPage", "height": 720, "width": 1280})
        for i, v in enumerate(visuals):
            v["position"].update(z=1000 * i, tabOrder=1000 * i)
            save(d / "pages" / name / "visuals" / v["name"] / "visual.json", v)


def build():
    for folder in (MODEL, REPORT):
        shutil.rmtree(folder, ignore_errors=True)
    X.write()
    build_model()
    build_report()
    save(HERE / f"{NAME}.pbip", {"$schema": SCHEMA + "pbip/pbipProperties/1.0.0/schema.json", "version": "1.0",
                                 "artifacts": [{"report": {"path": f"{NAME}.Report"}}], "settings": {"enableAutoRecovery": True}})


if __name__ == "__main__":
    build()
    print(f"built powerbi/{NAME}.pbip")

"""Draws an approximate preview of each report page with matplotlib. This is NOT a Power BI rendering.

    python powerbi/preview.py

Positions, titles, fields and colours are read from the PBIR files and values from powerbi/data/. Fonts, wrapping, axis
ticks and spacing will differ in Power BI. The measures are re-implemented here in Python; their DAX is not run.
"""
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import build_project as B
from export_data import HERE

plt.rcParams.update({"font.family": ["Segoe UI", "Liberation Sans", "Arial", "DejaVu Sans"], "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": B.LINE})
D = {p.stem: pd.read_csv(p, dtype={"result_text": str}) for p in (HERE / "data").glob("*.csv")}
E1, MM, MO, FA, CS, DR = (D[k] for k in ("evaluation", "models", "monthly_monitoring", "fairness_by_age",
                                         "cost_sensitivity", "input_drift"))
CHAMPION = MM[MM.is_champion].model_key.iloc[0]
NAME = dict(zip(MM.model_key, MM.model))


def interval(key, metric, k, pct=False):
    r = D["model_metrics"].query("model_key == @key and metric == @metric").iloc[0]
    f = lambda v: f"{100 * v:.{k}f}%" if pct else f"{v:.{k}f}"
    return f"{f(r.value)} [{f(r.ci_low)}, {f(r.ci_high)}]"


def rates(d):
    s = d.sum(numeric_only=True)
    return {"Applications": s.applications, "Fraud Rate": s.frauds / s.applications, "Alert Rate": s.alerts / s.applications,
            "Recall": s.true_positives / s.frauds if s.frauds else float("nan"),
            "False Positive Rate": s.false_positives / (s.applications - s.frauds), "Precision": s.true_positives / s.alerts}


CARDS = {"Champion Name": E1.champion[0], "Recommendation": E1.decision[0],
         "Champion PR-AUC with CI": interval(CHAMPION, "PR-AUC", 3),
         "Criteria Summary": f"{(D['criteria'].outcome == 'Pass').sum()} of {len(D['criteria'])}"}


def series(measure):
    """(labels, values, format) of a chart measure."""
    pct = lambda v: f"{100 * v + 1e-9:.1f}%"   # half up, as Power BI
    if measure in ("Recall", "False Positive Rate", "Alert Rate", "Precision"):
        return list(D["months"].month_label), [rates(g)[measure] for _, g in MO.groupby("month")], pct
    if measure == "Age False Positive Rate":
        return list(FA.age_value), [rates(g)["False Positive Rate"] for _, g in FA.groupby("age_value")], pct
    if measure.startswith("Champion ") and measure.endswith("by Cost"):
        col = "recall" if "Recall" in measure else "alert_rate"
        return list(D["cost_ratios"].cost_ratio_label), list(CS[CS.model_key == CHAMPION][col]), pct
    if measure == "Mean Absolute SHAP":
        d = D["input_importance"].nlargest(10, "mean_abs_shap")
        return list(d.input), list(d.mean_abs_shap), "{:.3f}".format
    d = D["model_metrics"].query("metric == 'PR-AUC'")
    return [NAME[k] for k in d.model_key], list(d.value), "{:.3f}".format


def grid(name):
    """(header, rows, {(row, column): background}, {(row, column): text colour}, relative widths)"""
    if name == "criteria_table":
        d = D["criteria"]
        rows = d[["criterion_id", "criterion", "threshold", "result_text", "outcome"]].astype(str).values.tolist()
        return ["ID", "Criterion", "Threshold", "Result", "Outcome"], rows, {}, {
            (i, 4): B.RED if r[4] == "Fail" else B.GREEN for i, r in enumerate(rows)}, [44, 290, 110, 80, 80]
    if name == "metrics_table":
        spec = [("PR-AUC", 3, 0), ("ROC-AUC", 3, 0), ("Recall at 5% FPR", 1, 1), ("Brier score", 5, 0), ("Calibration error (ECE)", 4, 0)]
        return ["Model", "PR-AUC with CI", "ROC-AUC with CI", "Recall at 5% FPR with CI", "Brier with CI", "Calibration error with CI"], [
            [NAME[k]] + [interval(k, *s) for s in spec] for k in NAME], {}, {}, [200, 180, 180, 200, 220, 210]
    if name == "psi_matrix":
        d = DR.pivot(index="input", columns="month", values="psi")
        order = D["inputs"].query("psi_above_limit == 'Yes'").input
        v = d.loc[order].values
        return ["Input", *D["months"].month_label], [[k] + [f"{x:.3f}" for x in r] for k, r in zip(order, v)], {
            (i, j + 1): B.PALE_RED for i, r in enumerate(v) for j, x in enumerate(r) if x > B.C.CRITERIA["psi_max"]}, {}, [208, 55, 62, 50, 50]
    if name == "cost_table":
        d = CS.pivot(index="cost_ratio", columns="model_key", values="cost_per_1000")[list(NAME)]
        return ["Cost ratio", *NAME.values()], [[f"{k}:1"] + [f"{x:,.0f}" for x in r] for k, r in zip(d.index, d.values)], {}, {}, [80, 95, 90, 110]
    rows = []
    for g, d in FA.groupby("age_group_order"):
        r = rates(d)
        rows.append([d.age_group.iloc[0], f"{r['Applications']:,.0f}"] + [f"{100 * r[k]:.1f}%" for k in (
            "Fraud Rate", "False Positive Rate", "Recall", "Alert Rate")])
    return ["Age Group", "Applications", "Fraud rate", "FPR", "Recall", "Alert rate"], rows, {}, {}, [82, 94, 50, 48, 52, 48]


def literal(obj, *path):
    for p in path:
        obj = obj.get(p, {}) if isinstance(obj, dict) else obj[p] if obj else {}
    v = obj.get("expr", {}).get("Literal", {}).get("Value", "") if isinstance(obj, dict) else ""
    return v.strip("'").replace("''", "'")


def draw(fig, W, H, v):
    p, vis = v["position"], v["visual"]
    x, y, w, h = p["x"], p["y"], p["width"], p["height"]
    pt = 72 / 100   # font points are drawn at 96 dpi in Power BI and the figure is 100 dpi per canvas pixel
    size = lambda s: s * 96 / 72 * pt
    say = lambda tx, ty, s, z, c, **k: fig.text(tx / W, 1 - ty / H, s, fontsize=size(z), color=c, va=k.pop("va", "top"), **k)
    wrap = lambda s, z: textwrap.wrap(s, max(8, int((w - 24) / (z * 96 / 72 * .50))))
    if vis["visualType"] == "textbox":
        for par in vis["objects"]["general"][0]["properties"]["paragraphs"]:
            r = par["textRuns"][0]
            z, bold = float(r["textStyle"]["fontSize"][:-2]), "fontWeight" in r["textStyle"]
            for ln in wrap(r["value"], z * (1.08 if bold else 1)):
                say(x + 6, y, ln, z, r["textStyle"]["color"], weight="bold" if bold else "normal")
                y += z * 96 / 72 * 1.35
            y += 4 if h > 100 else 0
        assert y <= p["y"] + h + 4, f"text too long in {v['name']}"
        return
    fig.patches.append(plt.Rectangle((x / W, 1 - (y + h) / H), w / W, h / H, transform=fig.transFigure, fc="white", ec=B.LINE, lw=.8, zorder=-3))
    box, top = vis["visualContainerObjects"], y + 8
    for key, z, c, weight in (("title", 13, B.INK, "bold"), ("subTitle", 10, B.MUTED, "normal")):
        for ln in wrap(literal(box, key, 0, "properties", "text"), z * (1.06 if weight == "bold" else 1)):
            say(x + 12, top, ln, z, c, weight=weight)
            top += z * 96 / 72 * 1.3
    kind = vis["visualType"]
    if kind == "card":
        m = vis["query"]["queryState"]["Values"]["projections"][0]["nativeQueryRef"]
        z = float(literal(vis, "objects", "labels", 0, "properties", "fontSize")[:-1])
        colour = literal(vis, "objects", "labels", 0, "properties", "color", "solid", "color")
        return say(x + w / 2, (top + y + h - 6) / 2, CARDS[m], z, colour, ha="center", va="center")
    if kind in ("tableEx", "pivotTable"):
        head, rows, back, fore, rel = grid(v["name"])
        left, scale = x + 12, min(1.0, (w - 24) / sum(rel)) if kind == "tableEx" else (w - 24) / sum(rel)
        z = float(literal(vis, "objects", "values", 0, "properties", "fontSize")[:-1])
        rh, top = z * 96 / 72 * 1.35 + 10, top + 6
        for i, row in enumerate([head, *rows]):
            cx, tall = left, rh + (z * 1.7 if i == 0 and v["name"] in ("age_group_table", "cost_table", "psi_matrix") else 0)
            for j, cell in enumerate(row):
                cw, right = rel[j] * scale, j > 0 and v["name"] in ("psi_matrix", "cost_table", "age_group_table")
                bg = "#F2F5F8" if i == 0 else back.get((i - 1, j), "white")
                fig.patches.append(plt.Rectangle((cx / W, 1 - (top + tall) / H), cw / W, tall / H, transform=fig.transFigure, fc=bg, ec="none", zorder=-2))
                s = "\n".join(textwrap.wrap(cell, max(5, int(cw / (z * .78))))) if i == 0 and tall > rh else cell
                say(cx + (cw - 5 if right else 5), top + tall / 2, s, z, fore.get((i - 1, j), B.INK) if i else B.INK, va="center",
                    ha="right" if right else "left", weight="bold" if i == 0 or (i - 1, j) in fore else "normal")
                cx += cw
            top += tall
            fig.lines.append(plt.Line2D([left / W, cx / W], [1 - top / H] * 2, transform=fig.transFigure, color=B.LINE, lw=.6))
        assert top <= y + h, f"table too tall: {v['name']}"
        return
    pad = {"shap": 200, "prauc_by_model": 160}.get(v["name"], 26)
    legend = 24 if literal(vis, "objects", "legend", 0, "properties", "show") == "true" else 0
    ax = fig.add_axes([(x + pad) / W, 1 - (y + h - 34) / H, (w - pad - 26) / W, (y + h - 34 - top - 14 - legend) / H])
    ax.tick_params(length=0, labelsize=size(9.5), colors=B.MUTED)
    measures = [(q["queryRef"].split(".", 1)[1], q["nativeQueryRef"]) for q in vis["query"]["queryState"]["Y"]["projections"]]
    for (m, legend_name), point in zip(measures, vis["objects"]["dataPoint"]):
        labels, values, fmt = series(m)
        pos = range(len(values))
        if kind == "lineChart":
            c = literal(point, "properties", "fill", "solid", "color")
            ax.plot(pos, values, "o-", color=c, lw=2.4, ms=5, label=legend_name)
            for i, val in enumerate(values):
                ax.annotate(fmt(val), (i, val), (0, 7), textcoords="offset points", ha="center", fontsize=size(10), color=B.INK)
            ax.set_xticks(pos, labels)
            ax.set_xlim(-.4, len(values) - .6)
            ax.set_ylim(0, float(literal(vis, "objects", "valueAxis", 0, "properties", "end")[:-1]))
        elif kind == "clusteredBarChart":
            colours = [B.BLUE] * 10 if m != "PR-AUC" else [B.BLUE if k == CHAMPION else B.GREY for k in NAME]
            ax.barh(pos, values, color=colours, height=.62)
            for i, val in enumerate(values):
                inside = m == "PR-AUC"
                ax.annotate(fmt(val), (0 if inside else val, i), (6 if inside else 4, 0), textcoords="offset points", va="center",
                            fontsize=size(11 if inside else 10), color="white" if inside else B.INK)
            ax.set_xlim(0, max(values) * 1.18)
            if m == "PR-AUC":
                d = D["model_metrics"].query("metric == 'PR-AUC'")
                ax.hlines(pos, d.ci_low, d.ci_high, color=B.INK, lw=1.6)
                ax.plot([*d.ci_low, *d.ci_high], [*pos, *pos], "|", color=B.INK, ms=8)
                ax.set_xlim(0, .25)
            ax.set_yticks(pos, labels)
            ax.invert_yaxis()
        else:
            ax.bar(pos, values, color=[B.RED if a >= 50 else B.GREY for a in FA.age_value], width=.72)
            for i, val in enumerate(values):
                ax.annotate(fmt(val), (i, val), (0, 3), textcoords="offset points", ha="center", fontsize=size(9), color=B.INK)
            ax.set_xticks(pos, labels)
    (ax.set_xticks if kind == "clusteredBarChart" else ax.set_yticks)([])
    for ref in vis["objects"].get("y1AxisReferenceLine", []):
        g = ref["properties"]
        ax.axhline(float(literal(g, "value")[:-1]), color=B.RED, ls="--", lw=1, zorder=0)
    if legend:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=size(9))


def main():
    pages = HERE / f"{B.NAME}.Report" / "definition" / "pages"
    for i, name in enumerate(json.loads((pages / "pages.json").read_text())["pageOrder"]):
        W, H, band = 1280, 720, 30
        fig = plt.figure(figsize=(W / 100, (H + band) / 100), facecolor="#F5F7FA")
        fig.patches.append(plt.Rectangle((0, 0), 1, band / (H + band), transform=fig.transFigure, fc="#FFE9A8", ec="none"))
        fig.text(.5, band / 2 / (H + band), "PREVIEW drawn with matplotlib from the project files, outside Power BI. "
                 "The real rendering in Power BI Desktop will differ.", ha="center", va="center", fontsize=9, color=B.INK)
        for path in sorted((pages / name).glob("visuals/*/visual.json")):
            draw(fig, W, H + band, json.loads(path.read_text(encoding="utf-8")))
        (HERE / "preview").mkdir(exist_ok=True)
        fig.savefig(HERE / "preview" / f"{i + 1}_{name}.png", dpi=150, metadata={"Software": None})
        plt.close(fig)


if __name__ == "__main__":
    main()

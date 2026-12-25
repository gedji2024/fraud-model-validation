"""Checks on the committed Power BI project. No Power BI and no network needed."""
import csv
import io
import json
import sys

import pytest

from fraudval import config as C

sys.path.insert(0, str(C.ROOT / "powerbi"))
import export_data as X  # noqa: E402
import validate as V  # noqa: E402


def test_csv_files_match_results():
    for name, (head, rows) in X.tables().items():
        text = io.StringIO()
        csv.writer(text, lineterminator="\n").writerows([head, *rows])
        assert (V.HERE / "data" / f"{name}.csv").read_text(encoding="utf-8") == text.getvalue(), name


def test_references_layout_and_embedded_data():
    assert V.offline()["tables"] == len(X.tables())


def test_recovered_counts_reproduce_published_aggregates():
    """The model sums counts; the totals must give back the figures of the validation report."""
    T, D = X.load("test_metrics.json"), X.tables()
    def rates(rows):   # rows end with applications, frauds, alerts, true positives, false positives
        n, frauds, a, tp, fp = (sum(r[i] for r in rows) for i in range(-5, 0))
        return {"fpr": fp / (n - frauds), "recall": tp / frauds, "alert_rate": a / n}
    test = [r for r in D["monthly_monitoring"][1] if r[0] in C.TEST_MONTHS]
    frozen = T["models"][T["champion"]]["frozen_5fpr_threshold"]
    assert rates(test) == pytest.approx({k: frozen[k] for k in ("fpr", "recall", "alert_rate")})
    young, old = ([r for r in D["fairness_by_age"][1] if r[2] == g] for g in (1, 2))
    for rows, group in ((young, "<50"), (old, ">=50")):
        want = T["fairness"]["groups"][group]
        assert rates(rows) == pytest.approx({k: want[k] for k in ("fpr", "recall", "alert_rate")})
    ratio = rates(young)["fpr"] / rates(old)["fpr"]
    assert ratio == pytest.approx(T["criteria"]["C7"]["value"])


def test_desktop_checks_cover_every_visual_and_measure():
    """The DAX sent to Power BI Desktop uses the fields, colours and filters of each visual, and all measures."""
    sys.path.insert(0, str(V.HERE / "desktop"))
    import expected as E
    sent = {c["id"]: c["dax"] for c in E.checks()}
    for path in (V.REPORT / "definition").glob("pages/*/visuals/*/visual.json"):
        node = json.loads(path.read_text(encoding="utf-8"))
        used = {f["Property"] for kind in ("Measure", "Column") for f in V.walk(node, kind)}
        assert not used or all(f"[{name}]" in sent[node["name"]] for name in used), node["name"]
    assert all(any(f"[{m}]" in dax for dax in sent.values()) for d in V.model().values() for m in d["measures"])


def test_desktop_comparison_detects_a_wrong_value():
    import expected as E
    for check in E.checks():
        assert not E.differences(check, check["rows"])
        wrong = [list(r) for r in check["rows"]]
        v = wrong[0][-1]
        wrong[0][-1] = v + 1 if isinstance(v, int) else v * 1.000001 if isinstance(v, float) else f"{v}x"
        assert E.differences(check, wrong) and E.differences(check, check["rows"][1:]), check["id"]

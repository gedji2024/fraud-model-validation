"""Checks on the committed Power BI project. No Power BI and no network needed."""
import csv
import io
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

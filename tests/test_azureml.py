"""Azure ML scoring script, tested without Azure."""
import json

import pytest

from azure_ml import score
from azure_ml.check_endpoint import applications
from serving.scoring import Scorer


@pytest.fixture()
def run(toy, monkeypatch):
    monkeypatch.setenv("AZUREML_MODEL_DIR", str(toy["dir"]))
    score.init()
    return lambda body: score.run(json.dumps(body))


def test_same_scores_as_the_local_service(run, toy):
    import pandas as pd
    rows = applications(20)
    r = run({"applications": rows})
    expected = Scorer(toy["folder"]).score(pd.DataFrame(rows))
    assert [s["fraud_probability"] for s in r["scores"]] == pytest.approx(list(expected), abs=1e-12)
    assert all(s["alert"] == (s["fraud_probability"] >= r["threshold"]) for s in r["scores"])
    json.dumps(r)


def test_bad_inputs_are_explained(run):
    row = applications(1)[0]
    assert run({"applications": [dict(row, customer_age=40)]})["error"][0]["field"] == "customer_age"
    assert run({"applications": [dict(row, device_os="ios")]})["error"][0]["field"] == "device_os"
    assert "error" in run({"applications": []}) and "error" in run({"rows": 1}) and "error" in run([])

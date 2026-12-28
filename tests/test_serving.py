"""Scoring service: same scores everywhere, strict inputs, drift equal to the SQL version."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraudval import config as C
from fraudval import data as D
from serving import batch, drift
from serving.schema import Application
from serving.scoring import Scorer, features

RAW = list(Application.model_fields)


@pytest.fixture()
def client(toy, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(toy["folder"]))
    from serving import api
    monkeypatch.setattr(api, "scorer", Scorer(toy["folder"]))
    api.recent.clear()
    return TestClient(api.app)


@pytest.fixture(scope="session", autouse=True)
def model_dir_for_import(toy):
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_DIR", str(toy["folder"]))   # serving.api loads its model at import
    yield
    mp.undo()


def test_contract_covers_exactly_the_model_inputs():
    derived = {"velocity_ratio_6h_4w", "velocity_ratio_24h_4w", "credit_limit_per_income"}
    assert set(RAW) == set(C.FEATURES) - derived and C.AGE not in RAW


def test_python_features_equal_sql_features(toy):
    got = features(toy["raw"][RAW])
    for c in C.NUMERIC:
        np.testing.assert_array_equal(got[c].to_numpy(float), toy["features"][c].to_numpy(float), err_msg=c)


def test_api_batch_and_pipeline_give_the_same_score(toy, client):
    want = toy["pipeline"].predict(toy["features"])
    source, target = toy["dir"] / "in.csv", toy["dir"] / "out.csv"
    toy["raw"].to_csv(source, index=False)
    summary = batch.run(source, target, toy["folder"])
    assert summary["scored"] == len(want) and summary["rejected"] == 0
    np.testing.assert_allclose(pd.read_csv(target).fraud_probability, want, atol=1e-12)
    for i, row in enumerate(toy["raw"][RAW].head(50).to_dict("records")):
        r = client.post("/score", json=row).json()
        assert r["fraud_probability"] == pytest.approx(want[i], abs=1e-12)
        assert r["alert"] == (want[i] >= .1)


def test_contributions_add_up_to_the_score_and_reasons_raise_risk(toy):
    s, raw = Scorer(toy["folder"]), toy["raw"][RAW].head(200)
    c, base = s.contributions(raw)
    p = s.score(raw)
    np.testing.assert_allclose(base + c.sum(axis=1), np.log(p / (1 - p)), atol=1e-6)
    for i, reasons in enumerate(s.reasons(raw)):
        v = [r["log_odds"] for r in reasons]
        assert v == sorted(v, reverse=True) and all(x > 0 for x in v)
        assert not v or v[0] == pytest.approx(c.iloc[i].max())


@pytest.mark.parametrize("change", [{"income": 0}, {"income": "abc"}, {"device_os": "beos"}, {"phone_home_valid": 2},
                                    {"velocity_4w": 0}, {"customer_age": 40}, {"income": None}])
def test_api_rejects_invalid_input(toy, client, change):
    assert client.post("/score", json={**toy["raw"][RAW].iloc[0].to_dict(), **change}).status_code == 422


def test_api_rejects_a_missing_field(toy, client):
    row = toy["raw"][RAW].iloc[0].to_dict()
    row.pop("income")
    assert client.post("/score", json=row).status_code == 422


def test_batch_reports_bad_rows_and_keeps_the_others(toy, tmp_path):
    df = toy["raw"][RAW].head(5).copy()
    df.loc[2, "income"] = 7
    df.to_csv(tmp_path / "in.csv", index=False)
    summary = batch.run(tmp_path / "in.csv", tmp_path / "out.csv", toy["folder"])
    assert (summary["scored"], summary["rejected"]) == (4, 1)
    bad = pd.read_csv(tmp_path / "out.rejected.csv")
    assert bad.row.tolist() == [2] and "income" in bad.error[0]
    assert pd.read_csv(tmp_path / "out.csv").row.tolist() == [0, 1, 3, 4]


def test_batch_with_only_bad_rows_does_not_crash(toy, tmp_path):
    toy["raw"][RAW].head(2).assign(income=7).to_csv(tmp_path / "in.csv", index=False)
    assert batch.run(tmp_path / "in.csv", tmp_path / "out.csv", toy["folder"]) == {"scored": 0, "rejected": 2}


def test_psi_equals_the_sql_version(toy):
    df = toy["features"].copy()
    df.loc[df.month == 6, "credit_risk_score"] += 60
    con = D.connect()
    con.register("t", df)
    ref = drift.reference(df[df.month <= 3][C.NUMERIC])
    for month in (4, 6):
        got = drift.psi(df[df.month == month], ref)
        for c in C.NUMERIC:
            sql = dict(con.execute(D.sql("psi.sql").format(col=c, table="t")).fetchall())
            assert got[c] == pytest.approx(sql[month], abs=1e-9), c
    assert got["credit_risk_score"] > .25


def test_drift_endpoint_needs_enough_rows(toy, client, monkeypatch):
    from serving import api
    assert client.get("/drift").status_code == 409
    monkeypatch.setattr(api, "MIN_ROWS", 20)
    for row in toy["raw"][RAW].head(20).to_dict("records"):
        client.post("/score", json=row)
    body = client.get("/drift").json()
    assert body["rows"] == 20 and set(body["psi"]) == set(C.NUMERIC)


def test_example_application_is_valid(client):
    row = json.loads((C.ROOT / "tests" / "application.json").read_text())
    assert client.post("/score", json=row).status_code == 200

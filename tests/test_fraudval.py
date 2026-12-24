"""Fast tests on small generated data: no download needed."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from fraudval import config as C
from fraudval import data as D
from fraudval import evaluate as E
from fraudval import metrics as M
from fraudval import models as Mo
from fraudval.train import Calibrated


@pytest.fixture(scope="module")
def raw():
    rng, n = np.random.default_rng(0), 4000
    df = pd.DataFrame({c: rng.normal(size=n) for c in C.NUMERIC if not c.startswith(("velocity_ratio", "credit_limit"))})
    for c in ("email_is_free", "phone_home_valid", "phone_mobile_valid", "has_other_cards",
              "foreign_request", "keep_alive_session"):
        df[c] = rng.integers(0, 2, n)
    df["income"] = rng.integers(1, 10, n) / 10
    df["prev_address_months_count"] = np.where(rng.random(n) < .5, -1, rng.integers(0, 99, n))
    for c in C.CATEGORICAL:
        df[c] = rng.choice(["A", "B", "C"], n)
    df["customer_age"], df["month"] = rng.integers(2, 8, n) * 10, rng.integers(0, 8, n)
    df["fraud_bool"] = (rng.random(n) < 1 / (1 + np.exp(3 - 1.5 * df.credit_risk_score))).astype(int)
    return df


@pytest.fixture(scope="module")
def prepared(raw, tmp_path_factory):
    d = tmp_path_factory.mktemp("d")
    raw.to_csv(d / "Base.csv", index=False)
    mp = pytest.MonkeyPatch()
    mp.setattr(C, "DATA", d); mp.setattr(C, "RESULTS", d)
    D.prepare()
    yield {s: D.split(s) for s in ("train", "tune", "cal", "test")}
    mp.undo()


def test_splits_are_ordered_and_disjoint(prepared):
    ids = [set(prepared[s].application_id) for s in prepared]
    assert sum(map(len, ids)) == len(set.union(*ids)) == 4000
    order = [prepared[s].month for s in ("train", "tune", "cal", "test")]
    assert all(a.max() < b.min() for a, b in zip(order, order[1:]))


def test_sentinels_become_null_and_age_is_not_a_feature(prepared):
    x = prepared["train"].prev_address_months_count
    assert x.isna().any() and x.min() >= 0
    assert C.AGE not in C.FEATURES and C.TARGET not in C.FEATURES and C.MONTH not in C.FEATURES


def test_rankers_match_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 2, 500), np.round(rng.random(500), 2)
    w = rng.integers(0, 4, 500).astype(float)
    for ww in (None, w):
        r = M.Ranker(y, s)(ww)
        assert r["pr_auc"] == pytest.approx(average_precision_score(y, s, sample_weight=ww))
        assert r["roc_auc"] == pytest.approx(roc_auc_score(y, s, sample_weight=ww))
        f, t, _ = roc_curve(y, s, sample_weight=ww, drop_intermediate=False)
        assert r["recall_at_5fpr"] == pytest.approx(np.interp(0.05, f, t))


def test_ece_is_zero_when_calibrated_and_detects_bias():
    y, p = np.tile([0, 0, 0, 1], 500), np.full(2000, 0.25)
    assert M.ece(y, p) == pytest.approx(0, abs=1e-9)
    assert M.ece(y, p + 0.1) == pytest.approx(0.1)


def test_cost_threshold_is_optimal():
    rng = np.random.default_rng(2)
    p = np.round(rng.random(300), 2)
    y = (rng.random(300) < p * .3).astype(int)
    t = M.best_cost_threshold(y, p, 400, 50)
    brute = min(M.cost_per_1000(y, p >= c, 400, 50) for c in np.r_[np.unique(p), np.inf])
    assert M.cost_per_1000(y, p >= t, 400, 50) == pytest.approx(brute)


def test_fpr_threshold():
    y, p = np.zeros(10_000, int), np.random.default_rng(3).random(10_000)
    assert (p >= M.threshold_at_fpr(y, p, .05)).mean() == pytest.approx(.05, abs=.001)


def test_psi_sql_zero_without_drift_and_large_with_shift():
    x = np.random.default_rng(4).normal(size=60_000)
    df = pd.DataFrame({"month": np.repeat([0, 4, 5], 20_000), "v": x})
    df.loc[df.month == 5, "v"] += 1
    con = D.connect(); con.register("t", df)
    psi = dict(con.execute(D.sql("psi.sql").format(col="v", table="t")).fetchall())
    assert psi[4] < .01 and psi[5] > .25


@pytest.mark.parametrize("name", C.MODELS)
def test_models_learn_and_are_reproducible(prepared, name):
    tr, tu, te = prepared["train"], prepared["tune"], prepared["test"]
    cfg = Mo.sample_configs(name)[0]
    if name == "lightgbm":
        cfg = {**cfg, "min_data_in_leaf": 20}   # tiny fixture

    def run():
        return Mo.FAMILIES[name](cfg, 1).fit(tr, tr.fraud_bool.values, tu, tu.fraud_bool.values)
    a, b = run(), run()
    pa = a.predict(te)
    np.testing.assert_allclose(pa, b.predict(te))
    assert roc_auc_score(te.fraud_bool, pa) > .7
    p = Calibrated(a, prepared["cal"], prepared["cal"].fraud_bool.values).predict(prepared["cal"])
    assert p.mean() == pytest.approx(prepared["cal"].fraud_bool.mean(), rel=.02)


def test_same_tuning_budget():
    for n in C.MODELS:
        cfgs = Mo.sample_configs(n)
        assert len(cfgs) == C.N_TRIALS == len({json.dumps(c, sort_keys=True) for c in cfgs})


def test_test_set_opens_only_once(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    (tmp_path / "selection.json").write_text("{}")
    E.open_test_set(False)
    with pytest.raises(SystemExit):
        E.open_test_set(False)
    E.open_test_set(True)
    assert [r["purpose"] for r in D.load_json("test_access_log.json")] == ["first and only evaluation", "reproduction"]

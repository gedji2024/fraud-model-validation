"""Addendum models: fair subsamples, FT-Transformer learning, exact attributions, guarded test access."""
import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from challengers import config as A
from challengers import evaluate as E
from challengers import explain as X
from challengers import models as Mo
from challengers import report as R
from challengers.data import load, subsample
from fraudval import config as C
from fraudval.data import sha256


@pytest.fixture(scope="module")
def ftt(toy):
    f = toy["features"]
    tr, va = f[f.month <= 4], f[f.month == 5]
    cfg = {"blocks": 1, "dropout": 0.0, "lr": 1e-3, "weight_decay": 1e-5}
    return Mo.build("ft_transformer", cfg, 1).fit(tr, tr.fraud_bool.values, va, va.fraud_bool.values)


def test_subsample_is_reproducible_without_duplicates_and_has_the_requested_share(toy):
    tr = toy["features"][toy["features"].month <= 3]
    a, b, other = (subsample(tr, 500, .1, s) for s in (1, 1, 2))
    assert a.equals(b) and not a.equals(other)
    assert a.application_id.is_unique and a.fraud_bool.sum() == 50 and a.month.max() <= 3
    natural = subsample(tr, 1000, None, 1)
    assert natural.application_id.is_unique and natural.fraud_bool.mean() == pytest.approx(tr.fraud_bool.mean(), abs=.04)


def test_ft_transformer_learns(toy, ftt):
    te = toy["features"][toy["features"].month >= 6]
    assert roc_auc_score(te.fraud_bool, ftt.predict(te)) > .7


def test_ft_transformer_accepts_an_unseen_category(toy, ftt):
    row = toy["features"].head(1).assign(device_os="never seen")
    assert 0 < ftt.predict(row)[0] < 1


def test_token_path_equals_model_output(toy, ftt):
    """The attributions explain the real model: embeddings + rest must equal the normal forward pass."""
    rows = toy["features"].head(100)
    with torch.no_grad():
        logit = X.token_logit(ftt.m.eval(), X.tokens_of(ftt, rows))
    np.testing.assert_allclose(torch.sigmoid(logit).numpy(), ftt.predict(rows), atol=1e-5)


def test_integrated_gradients_are_complete_and_find_the_true_inputs(toy, ftt):
    rows = toy["features"].head(300)
    att, gap = X.integrated_gradients(ftt, rows, X.tokens_of(ftt, rows).mean(0))
    assert list(att) == C.FEATURES and gap < .05 * att.sum(axis=1).abs().mean()
    assert {"credit_risk_score", "device_os"} <= set(att.abs().mean().nlargest(4).index)


def test_every_same_sample_model_has_the_same_budget():
    for name in ("logreg_sub", "lightgbm_sub", "ft_transformer"):
        assert len(Mo.configs(name)) == A.N_CONFIGS


def test_addendum_evaluation_opens_the_test_months_once(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "RESULTS", tmp_path)
    (tmp_path / "training.json").write_text("{}")
    E.log_access(False)
    with pytest.raises(SystemExit):
        E.log_access(False)
    E.log_access(True)


def test_addendum_documents_match_saved_results():
    v = R.values()
    for name, target in R.DOCUMENTS.items():
        assert target.read_text() == R.document(name, v)


def test_addendum_protocol_is_the_one_logged_before_the_evaluation():
    log = load("test_access_log.json")
    first, last = log[0], log[-1]   # last differs from first after a reproduction: training.json holds run times
    assert first["protocol_sha256"] == sha256(A.PROTOCOL)
    assert first["config_sha256"] == sha256(A.Path(A.__file__))
    assert last["training_sha256"] == sha256(A.RESULTS / "training.json")

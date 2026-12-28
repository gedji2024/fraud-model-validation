"""Generated data shared by the addendum tests: no download, no foundation-model weights."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudval import config as C
from fraudval import data as D
from fraudval.models import LightGBM
from fraudval.train import Calibrated
from serving import drift
from serving.schema import Application

N = 6000


def make_raw(n: int = N, seed: int = 0) -> pd.DataFrame:
    """Random rows with the BAF columns and value ranges. The label depends on three inputs."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 2, n) for c in (
        "email_is_free", "phone_home_valid", "phone_mobile_valid", "has_other_cards", "foreign_request",
        "keep_alive_session")})
    df["income"], df["name_email_similarity"] = rng.integers(1, 10, n) / 10, rng.random(n)
    for c, high in (("prev_address_months_count", 300), ("current_address_months_count", 400),
                    ("bank_months_count", 32), ("session_length_in_minutes", 80), ("device_distinct_emails_8w", 3)):
        df[c] = np.where(rng.random(n) < .3, -1, rng.integers(0, high, n))
    df["intended_balcon_amount"] = rng.normal(5, 15, n)
    df["days_since_request"], df["velocity_6h"] = rng.exponential(1, n), rng.normal(5000, 2500, n).clip(-150)
    df["velocity_24h"], df["velocity_4w"] = rng.normal(4700, 900, n).clip(1), rng.normal(5000, 500, n).clip(1)
    for c, high in (("zip_count_4w", 6000), ("bank_branch_count_8w", 2000), ("date_of_birth_distinct_emails_4w", 39)):
        df[c] = rng.integers(0, high, n)
    df["credit_risk_score"], df["proposed_credit_limit"] = rng.normal(130, 70, n).round(), rng.choice([200., 1500.], n)
    for c in C.CATEGORICAL:
        df[c] = rng.choice(Application.model_fields[c].annotation.__args__, n)
    df["customer_age"], df["month"] = rng.integers(2, 8, n) * 10, rng.integers(0, 8, n)
    z = -4 + (df.credit_risk_score - 130) / 70 + 2 * (df.device_os == "windows") - 1.5 * df.phone_home_valid
    df["fraud_bool"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return df


@pytest.fixture(scope="session")
def toy(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Raw rows, SQL features, a small calibrated LightGBM and its exported service files."""
    d: Path = tmp_path_factory.mktemp("toy")
    raw = make_raw()
    raw.to_csv(d / "Base.csv", index=False)
    con = D.connect()
    con.execute(D.sql("features.sql").format(csv=d / "Base.csv"))
    feats = con.execute("SELECT * FROM features ORDER BY application_id").df()
    tr, va = feats[feats.month <= 4], feats[feats.month == 5]
    cfg = dict(learning_rate=.1, num_leaves=7, min_data_in_leaf=20, feature_fraction=.8, bagging_fraction=1.0, lambda_l2=1.)
    m = Calibrated(LightGBM(cfg, 1).fit(tr, tr.fraud_bool, va, va.fraud_bool), va, va.fraud_bool)
    folder = d / "model"
    folder.mkdir()
    m.model.m.save_model(folder / "model.txt", num_iteration=m.model.m.best_iteration)
    meta = dict(version="toy", threshold=.1, slope=float(m.platt.coef_[0, 0]), intercept=float(m.platt.intercept_[0]),
                numeric=C.NUMERIC, categories=m.model.codes,
                psi_reference=drift.reference(feats[feats.month <= 3][C.NUMERIC]))
    (folder / "meta.json").write_text(json.dumps(meta))
    return dict(raw=raw, features=feats, pipeline=m, folder=folder, dir=d)

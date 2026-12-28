"""Turns the pickled champion into two plain files that the service can read without PyTorch or pickle."""
import json
import pickle

from fraudval import config as C
from fraudval.data import load_json, sha256, split

from .drift import reference

FOLDER = C.ARTIFACTS / "serving"


def export() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    m = pickle.load(open(C.ARTIFACTS / f"lightgbm_{C.CANDIDATE_SEED}.pkl", "rb"))
    m.model.m.save_model(FOLDER / "model.txt", num_iteration=m.model.m.best_iteration)
    train = split("train")
    ref = reference(train[C.NUMERIC].assign(score=m.predict(train)))
    seed = load_json("selection.json")["models"]["lightgbm"]["seeds"][0]
    meta = dict(version="lightgbm-seed11-" + sha256(FOLDER / "model.txt")[:12], threshold=seed["threshold_5fpr"],
                slope=float(m.platt.coef_[0, 0]), intercept=float(m.platt.intercept_[0]), numeric=C.NUMERIC,
                categories=m.model.codes, psi_reference=ref)
    (FOLDER / "meta.json").write_text(json.dumps(meta, indent=1))
    print("exported", meta["version"], "to", FOLDER)

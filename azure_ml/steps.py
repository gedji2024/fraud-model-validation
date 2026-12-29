"""The three pipeline steps. They call the code of the original study and add MLflow tracking and a quality gate."""
import argparse
import json
from pathlib import Path

import mlflow
import numpy as np

from fraudval import config as C
from fraudval import data as D
from fraudval import metrics as M
from fraudval.models import sample_configs
from fraudval.train import Calibrated, fit
from serving.drift import reference

GATE = 0.005   # largest accepted gap with the published test PR-AUC


def prepare(out: Path) -> None:
    C.DATA = Path("/tmp/baf")
    D.download()
    out.mkdir(parents=True, exist_ok=True)
    D.prepare(out=out)


def trial(data: Path, index: int, out: Path) -> None:
    C.DATA = data
    cfg = sample_configs("lightgbm")[index]
    tr, tu = D.split("train"), D.split("tune")
    m = fit("lightgbm", cfg, 0, tr, tu)
    score = M.Ranker(tu[C.TARGET].values, m.predict(tu))()["pr_auc"]
    mlflow.log_params(cfg)
    mlflow.log_metrics({"tune_pr_auc": score, "trees": m.info["trees"]})
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(trial=index, config=cfg, tune_pr_auc=score)))
    print(index, cfg, score)


def finalize(data: Path, best: Path, out: Path) -> None:
    """Refit with the frozen seed, calibrate on month 5, reproduce the test figures, then export."""
    C.DATA = data
    chosen = json.loads((best / "config.json").read_text())
    tr, tu, cal, te = (D.split(s) for s in ("train", "tune", "cal", "test"))
    m = Calibrated(fit("lightgbm", chosen["config"], C.CANDIDATE_SEED, tr, tu), cal, cal[C.TARGET].values)
    threshold = M.threshold_at_fpr(cal[C.TARGET].values, m.predict(cal), C.TARGET_FPR)

    y, p, age = te[C.TARGET].values, m.predict(te), te[C.AGE].values
    ranker, alert = M.Ranker(y, p), p >= threshold
    boot = [ranker(w)["pr_auc"] for w in M.boot_weights(len(y), C.N_BOOT)]
    low, high = M.ci(np.array(boot))
    published = D.load_json("test_metrics.json")["models"]["lightgbm"]["candidate"]["pr_auc"]["value"]
    result = {f"test_{k}": v for k, v in ranker().items()} | dict(
        test_pr_auc_low=low, test_pr_auc_high=high, test_fpr=float(alert[y == 0].mean()),
        test_recall=float(alert[y == 1].mean()), test_fpr_age_50_plus=float(alert[(y == 0) & (age >= 50)].mean()),
        test_fpr_under_50=float(alert[(y == 0) & (age < 50)].mean()), published_pr_auc=published)
    result["gap_with_published"] = result["test_pr_auc"] - published
    mlflow.log_params(dict(chosen["config"], trial=chosen["trial"], seed=C.CANDIDATE_SEED))
    mlflow.log_metrics(result)
    print(json.dumps(result, indent=1))
    if abs(result["gap_with_published"]) > GATE:
        raise SystemExit("quality gate failed: the published result was not reproduced, no model is exported")

    out.mkdir(parents=True, exist_ok=True)
    m.model.m.save_model(out / "model.txt", num_iteration=m.model.m.best_iteration)
    meta = dict(version="azureml-" + D.sha256(out / "model.txt")[:12], threshold=threshold,
                slope=float(m.platt.coef_[0, 0]), intercept=float(m.platt.intercept_[0]), numeric=C.NUMERIC,
                categories=m.model.codes, psi_reference=reference(tr[C.NUMERIC].assign(score=m.predict(tr))))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "metrics.json").write_text(json.dumps(dict(chosen, **result), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "trial", "finalize"])
    ap.add_argument("--data", type=Path)
    ap.add_argument("--best", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trial", type=int)
    a = ap.parse_args()
    if a.step == "prepare":
        prepare(a.out)
    elif a.step == "trial":
        trial(a.data, a.trial, a.out)
    else:
        finalize(a.data, a.best, a.out)

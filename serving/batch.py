"""Batch scoring of a CSV or Parquet file, with the same validation and scoring code as the API."""
import json
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from .drift import psi
from .schema import Application
from .scoring import Scorer, features

COLUMNS = list(Application.model_fields)


def read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits rows into valid and rejected. A bad row is reported with its reason, it does not stop the file."""
    absent = set(COLUMNS) - set(df)
    if absent:
        raise SystemExit(f"missing columns: {sorted(absent)}")
    good, bad = [], []
    for i, row in enumerate(df[COLUMNS].to_dict("records")):
        try:
            Application.model_validate(row)
            good.append(i)
        except ValidationError as e:
            bad.append((i, "; ".join(f"{'.'.join(map(str, d['loc']))}: {d['msg']}" for d in e.errors())))
    return df.iloc[good], pd.DataFrame(bad, columns=["row", "error"])


def run(source: Path, target: Path, model_dir: Path, threads: int = 4) -> dict[str, object]:
    scorer = Scorer(model_dir)
    valid, rejected = validate(read(source))
    raw, out = valid[COLUMNS].reset_index(drop=True), pd.DataFrame({"row": valid.index})
    out["fraud_probability"] = scorer.score(raw, threads) if len(raw) else []
    out["alert"] = out.fraud_probability >= scorer.threshold
    reasons = scorer.reasons(raw, threads=threads) if len(raw) else []
    for k in range(3):
        out[f"reason_{k + 1}"] = [r[k]["input"] if len(r) > k else "" for r in reasons]
    out["model_version"] = scorer.version
    out.to_csv(target, index=False)
    rejected.to_csv(target.with_suffix(".rejected.csv"), index=False)
    summary: dict[str, object] = dict(scored=len(out), rejected=len(rejected))
    if len(out):   # drift is only defined once something was scored
        summary.update(alert_rate=float(out.alert.mean()),
                       psi=psi(features(raw).assign(score=out.fraud_probability), scorer.meta["psi_reference"]))
    target.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary

"""Scoring script of the managed online endpoint. Same input checks and same scores as the local service."""
import json
import os
import sys
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the server starts outside the repository folder
from serving.schema import Application      # noqa: E402
from serving.scoring import Scorer          # noqa: E402

MAX_ROWS = 100
scorer: Scorer


def init() -> None:
    global scorer
    root = Path(os.environ["AZUREML_MODEL_DIR"])
    scorer = Scorer(next(root.rglob("meta.json")).parent)


def run(raw: str) -> dict:
    try:
        items = json.loads(raw)["applications"]
        if not 1 <= len(items) <= MAX_ROWS:
            return {"error": f"send 1 to {MAX_ROWS} applications"}
        rows = pd.DataFrame([Application(**x).model_dump() for x in items])
    except ValidationError as e:
        return {"error": [dict(field=".".join(map(str, x["loc"])), problem=x["msg"]) for x in e.errors()]}
    except (KeyError, TypeError, ValueError):
        return {"error": 'expected {"applications": [...]}'}
    p, why = scorer.score(rows), scorer.reasons(rows)
    return {"model_version": scorer.version, "threshold": scorer.threshold,
            "scores": [dict(fraud_probability=float(a), alert=bool(a >= scorer.threshold), reasons=b)
                       for a, b in zip(p, why)]}

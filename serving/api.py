"""HTTP service. Start: uvicorn serving.api:app --port 8000   (MODEL_DIR points to the exported model)."""
import os
from collections import deque
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from .drift import psi
from .schema import Application, Score
from .scoring import Scorer, features

MIN_ROWS, WINDOW = 500, 5_000   # PSI on a few rows is noise, so it is refused below 500

app = FastAPI(title="Fraud score demo", description="Personal project on synthetic data. Not for real applicants.")
scorer = Scorer(Path(os.environ.get("MODEL_DIR", "artifacts/serving")))
recent: deque[dict] = deque(maxlen=WINDOW)   # in memory, one process: lost on restart, not shared between workers


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_version": scorer.version}


@app.post("/score")
def score(application: Application) -> Score:
    row = application.model_dump()
    raw = pd.DataFrame([row])
    p = float(scorer.score(raw)[0])
    recent.append({**row, "score": p})
    return Score(fraud_probability=p, alert=p >= scorer.threshold, threshold=scorer.threshold,
                 reasons=scorer.reasons(raw)[0], model_version=scorer.version)


@app.get("/drift")
def drift() -> dict[str, object]:
    """PSI of the last scored applications against months 0-3, and the alert rate, which PSI can miss."""
    rows = list(recent)
    if len(rows) < MIN_ROWS:
        raise HTTPException(409, f"{len(rows)} applications scored, {MIN_ROWS} needed for a usable PSI")
    df = features(pd.DataFrame(rows))
    values = psi(df, scorer.meta["psi_reference"])
    return dict(rows=len(rows), alert_rate=float((df.score >= scorer.threshold).mean()),
                psi=dict(sorted(values.items(), key=lambda kv: -kv[1])))

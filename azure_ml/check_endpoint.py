"""Calls the endpoint: same scores as the registered model read locally, rejected inputs, client-side latency."""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serving.schema import Application      # noqa: E402
from serving.scoring import Scorer          # noqa: E402


def call(url: str, key: str, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        out = json.loads(r.read())
    return json.loads(out) if isinstance(out, str) else out


def applications(n: int, seed: int = 0) -> list[dict]:
    """Random variations of tests/application.json, inside the input contract."""
    base = json.loads((Path(__file__).parents[1] / "tests" / "application.json").read_text())
    rng, rows = np.random.default_rng(seed), []
    for _ in range(n):
        x = dict(base, income=float(rng.integers(1, 10) / 10), credit_risk_score=float(rng.integers(-100, 350)),
                 name_email_similarity=float(rng.random()), velocity_6h=float(rng.integers(500, 12000)),
                 phone_home_valid=int(rng.integers(2)), has_other_cards=int(rng.integers(2)),
                 device_os=str(rng.choice(["linux", "macintosh", "other", "windows", "x11"])),
                 housing_status=str(rng.choice(["BA", "BB", "BC", "BD", "BE"])))
        rows.append(Application(**x).model_dump())
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    key = os.environ["ENDPOINT_KEY"]
    rows = applications(300)
    remote, answers = [], []
    for i in range(0, 300, 100):
        r = call(a.url, key, {"applications": rows[i:i + 100]})
        answers.append(r)
        remote += [s["fraud_probability"] for s in r["scores"]]
    scorer = Scorer(next(a.model.rglob("meta.json")).parent)
    local = scorer.score(pd.DataFrame(rows))
    ms = []
    for x in rows:
        t = time.perf_counter()
        call(a.url, key, {"applications": [x]})
        ms.append(1000 * (time.perf_counter() - t))
    bad = {"extra_field": dict(rows[0], customer_age=40), "bad_category": dict(rows[0], device_os="ios")}
    result = dict(model_version=answers[0]["model_version"], same_version=answers[0]["model_version"] == scorer.version,
                  rows=len(rows), alerts=int(sum(s["alert"] for r in answers for s in r["scores"])),
                  largest_gap_with_local=float(np.abs(np.array(remote) - local).max()),
                  latency_ms=dict(requests=len(ms), p50=float(np.percentile(ms, 50)), p95=float(np.percentile(ms, 95)),
                                  p99=float(np.percentile(ms, 99))),
                  rejected={k: call(a.url, key, {"applications": [v]}).get("error") for k, v in bad.items()})
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))

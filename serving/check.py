"""End-to-end check over real HTTP: score parity, PSI parity, latency and throughput. Month 5 only, no labels used."""
import os
import pickle
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import duckdb
import httpx
import numpy as np
import pandas as pd

from challengers.data import save
from challengers.latency import hardware
from fraudval import config as C
from fraudval.data import load_json, split

from .batch import COLUMNS, run

PORT, WARMUP, CALLS, CLIENTS = 8765, 200, 2_000, 8


@contextmanager
def server(model_dir: Path):
    """One uvicorn worker, as in the Dockerfile."""
    cmd = [sys.executable, "-m", "uvicorn", "serving.api:app", "--port", str(PORT), "--log-level", "warning"]
    proc = subprocess.Popen(cmd, env={**os.environ, "MODEL_DIR": str(model_dir)})
    try:
        for _ in range(100):
            try:
                httpx.get(f"http://127.0.0.1:{PORT}/health").raise_for_status()
                break
            except httpx.TransportError:
                time.sleep(0.2)
        yield f"http://127.0.0.1:{PORT}"
    finally:
        proc.terminate()
        proc.wait()


def timed(client: httpx.Client, url: str, row: dict) -> tuple[float, float]:
    t = time.perf_counter()
    r = client.post(url + "/score", json=row)
    ms = 1000 * (time.perf_counter() - t)
    r.raise_for_status()
    return r.json()["fraud_probability"], ms


def check(model_dir: Path) -> None:
    raw = duckdb.sql(f"SELECT * FROM read_csv_auto('{C.DATA / 'Base.csv'}') WHERE month = {C.CAL_MONTH}").df()
    cal = split("cal")
    assert np.array_equal(raw.velocity_6h, cal.velocity_6h), "row order differs"
    pipeline = pickle.load(open(C.ARTIFACTS / f"lightgbm_{C.CANDIDATE_SEED}.pkl", "rb")).predict(cal)

    with tempfile.TemporaryDirectory() as d:
        source, target = Path(d) / "in.parquet", Path(d) / "out.csv"
        raw.to_parquet(source)
        t = time.perf_counter()
        summary = run(source, target, model_dir)
        seconds = time.perf_counter() - t
        batch = pd.read_csv(target)
    batch_gap = float(np.abs(batch.fraud_probability - pipeline[batch.row]).max())
    published = load_json("psi.json")
    psi_gap = max(abs(v - published[k][str(C.CAL_MONTH)]) for k, v in summary["psi"].items())

    idx = np.random.default_rng(0).choice(len(raw), WARMUP + CALLS, replace=False)
    rows = raw.loc[idx, COLUMNS].to_dict("records")
    with server(model_dir) as url, httpx.Client() as client:
        for r in rows[:WARMUP]:
            timed(client, url, r)
        one = [timed(client, url, r) for r in rows[WARMUP:]]
        with ThreadPoolExecutor(CLIENTS) as pool:
            t = time.perf_counter()
            many = list(pool.map(lambda r: timed(client, url, r), rows[WARMUP:]))
            wall = time.perf_counter() - t
        assert client.get(url + "/drift").json()["rows"] == WARMUP + 2 * CALLS
    api_gap = float(max(np.abs(np.array([p for p, _ in x]) - pipeline[idx[WARMUP:]]).max() for x in (one, many)))

    q = lambda x: {f"p{k}": float(np.percentile([ms for _, ms in x], k)) for k in (50, 95, 99)}
    out = dict(hardware=hardware(), month=C.CAL_MONTH,
               parity=dict(batch_rows=len(batch), rejected=summary["rejected"], batch_max_abs_gap=batch_gap,
                           api_rows=CALLS, api_max_abs_gap=api_gap, psi_max_abs_gap=psi_gap),
               api=dict(workers=1, calls=CALLS, one_client_ms=q(one), eight_clients_ms=q(many),
                        eight_clients_requests_per_s=CALLS / wall),
               batch=dict(rows=len(raw), seconds=seconds, rows_per_s=len(raw) / seconds,
                          includes="read, validation, score, reason codes, PSI, write"))
    save(out, "serving_check.json")
    print(out)
    assert batch_gap < 1e-9 and api_gap < 1e-9, "scores differ between the service and the pipeline"

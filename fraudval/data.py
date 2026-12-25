"""Download, checksum, SQL feature step and time-ordered splits."""
import hashlib
import json
import shutil
import urllib.request
import zipfile

import duckdb
import pandas as pd

from . import config as C


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download():
    C.DATA.mkdir(exist_ok=True)
    csv = C.DATA / "Base.csv"
    if csv.exists() and sha256(csv) == C.CSV_SHA256:
        return print("data already present, checksum OK")
    for url in (C.KAGGLE_URL, C.MIRROR_URL):
        try:
            tmp = C.DATA / "download.tmp"
            req = urllib.request.Request(url, headers={"User-Agent": "fraud-model-validation"})
            with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            if zipfile.is_zipfile(tmp):
                with zipfile.ZipFile(tmp) as z, z.open("Base.csv") as r, open(csv, "wb") as f:
                    shutil.copyfileobj(r, f)
                tmp.unlink()
            else:
                tmp.replace(csv)
            if sha256(csv) == C.CSV_SHA256:
                return print("downloaded, checksum OK:", url)
            print("checksum mismatch:", url)
        except OSError as e:
            print("failed:", url, e)
    raise SystemExit("could not obtain a file with the expected checksum")


def sql(name):
    return (C.ROOT / "sql" / name).read_text()


def connect():
    con = duckdb.connect()
    con.execute(f"SET threads={C.THREADS}; SET memory_limit='1500MB'")
    return con


def prepare(csv=None, out=None):
    out = out or C.DATA
    con = connect()
    con.execute(sql("features.sql").format(csv=csv or C.DATA / "Base.csv"))
    con.execute(f"COPY (SELECT * FROM features WHERE month <= {C.CAL_MONTH}) "
                f"TO '{out / 'dev.parquet'}' (FORMAT parquet)")
    con.execute(f"COPY (SELECT * FROM features WHERE month > {C.CAL_MONTH}) "
                f"TO '{out / 'test.parquet'}' (FORMAT parquet)")
    dq = con.execute(sql("data_quality.sql")).df().round(6)   # parallel sums differ in the last digits
    C.RESULTS.mkdir(exist_ok=True)
    dq.to_csv(C.RESULTS / "data_quality_dev.csv", index=False)
    print(dq.to_string())


def split(name):
    """name: train (0-3), tune (4), cal (5) or test (6-7). Only evaluate.py asks for test."""
    f = "test" if name == "test" else "dev"
    df = pd.read_parquet(C.DATA / f"{f}.parquet")
    months = {"train": C.TRAIN_MONTHS, "tune": [C.TUNE_MONTH], "cal": [C.CAL_MONTH],
              "test": C.TEST_MONTHS}[name]
    df = df[df[C.MONTH].isin(months)].reset_index(drop=True)
    assert set(df[C.MONTH]) == set(months)
    return df


def save_json(obj, name):
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / name).write_text(json.dumps(obj, indent=1, default=float) + "\n")


def load_json(name):
    return json.loads((C.RESULTS / name).read_text())

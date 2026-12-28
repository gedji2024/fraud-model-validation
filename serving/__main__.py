"""python -m serving export | batch INPUT OUTPUT | check"""
import argparse
from pathlib import Path

p = argparse.ArgumentParser(prog="python -m serving")
p.add_argument("--model-dir", type=Path, default=Path("artifacts/serving"))
sub = p.add_subparsers(dest="step", required=True)
sub.add_parser("export", help="write the champion as plain files (needs the training artefacts)")
b = sub.add_parser("batch", help="score a CSV or Parquet file of raw BAF columns")
b.add_argument("input", type=Path)
b.add_argument("output", type=Path)
sub.add_parser("check", help="compare API, batch and pipeline scores, then measure latency over HTTP")
a = p.parse_args()
if a.step == "export":
    from .export import export
    export()
elif a.step == "batch":
    from .batch import run
    s = run(a.input, a.output, a.model_dir)
    print({k: v for k, v in s.items() if k != "psi"})
else:
    from .check import check
    check(a.model_dir)

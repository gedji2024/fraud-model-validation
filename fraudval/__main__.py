import argparse

p = argparse.ArgumentParser(prog="python -m fraudval")
p.add_argument("step", choices=["download", "prepare", "train", "sensitivity", "evaluate", "report"])
p.add_argument("--reproduce", action="store_true", help="evaluate: allow a logged re-run on the test set")
a = p.parse_args()
if a.step in ("download", "prepare"):
    from . import data
    getattr(data, a.step)()
elif a.step == "train":
    from .train import train
    train()
elif a.step == "sensitivity":
    from .sensitivity import sensitivity
    sensitivity()
elif a.step == "evaluate":
    from .evaluate import evaluate
    evaluate(a.reproduce)
else:
    from .report import report
    report()

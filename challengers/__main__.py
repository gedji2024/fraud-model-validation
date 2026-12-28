"""python -m challengers <step>. Steps run in the order listed."""
import argparse

import torch

STEPS = ["champion", "select", "train", "train_full", "explain", "evaluate", "latency", "report"]

p = argparse.ArgumentParser(prog="python -m challengers")
p.add_argument("step", choices=STEPS)
p.add_argument("--reproduce", action="store_true", help="evaluate: allow a logged re-run on the test months")
p.add_argument("--threads", type=int, default=4)
a = p.parse_args()

from . import evaluate, explain, latency, report, select  # noqa: E402

torch.set_num_threads(a.threads)   # after the imports: fraudval.models sets its own default
{"champion": select.refit_champion, "select": select.choose_subsample, "train": select.train_all,
 "train_full": select.train_ft_full, "explain": explain.explain, "latency": latency.latency,
 "evaluate": lambda: evaluate.evaluate(a.reproduce), "report": report.report}[a.step]()

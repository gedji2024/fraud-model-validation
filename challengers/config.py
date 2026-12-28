"""Fixed choices of the addendum. fraudval/config.py stays untouched: its hash is part of the first protocol."""
import os
from pathlib import Path

from fraudval import config as C

RESULTS = Path(os.environ.get("ADDENDUM_RESULTS", C.ROOT / "results_addendum"))
ARTIFACTS = C.ARTIFACTS / "addendum"
PROTOCOL = C.ROOT / "docs" / "ADDENDUM_PROTOCOL.md"

SIZES = [5_000, 10_000, 20_000]                     # 20,000 is the most this 4-core, 8 GB machine handles comfortably
FRAUD_SHARES = {"natural": None, "enriched": 0.10}  # None keeps the observed fraud rate
DRAWS = [11, 22, 33]                                # three independent training subsamples; the first is the primary one
PRIMARY = DRAWS[0]
MODELS = ["logreg_sub", "lightgbm_sub", "ft_transformer", "tabicl"]
CHAMPION = "lightgbm_full"                          # the published model, seed 11
FT_FULL = "ft_transformer_full"                     # secondary: same settings, all of months 0-3, one seed
N_CONFIGS = 8

TABICL_CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"
TABICL_MEMBERS = 2                                  # library default is 8; reduced for CPU time
STOPPING_ROWS = 30_000                              # month 4 rows used for FT-Transformer early stopping

PAIRS = [("tabicl", "lightgbm_sub"), ("ft_transformer", "lightgbm_sub"),            # the two primary comparisons
         ("tabicl", "logreg_sub"), ("ft_transformer", "logreg_sub"), ("lightgbm_sub", "logreg_sub"),
         ("tabicl", "lightgbm_full"), ("ft_transformer", "lightgbm_full"), ("lightgbm_sub", "lightgbm_full"),
         ("ft_transformer_full", "lightgbm_full")]
EXPLAIN_ROWS = 10_000                               # month 5 rows for the explanations

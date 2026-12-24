"""Every fixed choice of the study. Changing one after the test evaluation breaks the protocol."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, ARTIFACTS = ROOT / "data", ROOT / "artifacts"
RESULTS = Path(os.environ.get("FRAUDVAL_RESULTS", ROOT / "results"))
THREADS = 2

KAGGLE_URL = ("https://www.kaggle.com/api/v1/datasets/download/"
              "sgpjesus/bank-account-fraud-dataset-neurips-2022/Base.csv")
MIRROR_URL = ("https://huggingface.co/datasets/jAEhEEkIM/operationbench-baf-raw/resolve/"
              "e2cf74fb5e527a0479dd576f82632824cdd7b9bb/Base.csv")
CSV_SHA256 = "7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809"

TRAIN_MONTHS, TUNE_MONTH, CAL_MONTH, TEST_MONTHS = [0, 1, 2, 3], 4, 5, [6, 7]
SEEDS = [11, 22, 33, 44, 55]
CANDIDATE_SEED = SEEDS[0]          # fixed in advance: no picking of a lucky seed
N_TRIALS = 8                       # same number of configurations for every model family
MODELS = ["logreg", "lightgbm", "resnet_mlp"]   # simplest first (used by the parsimony rule)
N_BOOT = 1000
TARGET_FPR = 0.05

# ASSUMED costs, arbitrary units: not taken from any bank.
COST_MISSED_FRAUD, COST_REVIEW = 2000.0, 50.0
COST_RATIOS = [10, 20, 40, 80, 160]

TARGET, MONTH, AGE = "fraud_bool", "month", "customer_age"
CATEGORICAL = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
NUMERIC = [
    "income", "name_email_similarity", "prev_address_months_count", "current_address_months_count",
    "days_since_request", "intended_balcon_amount", "zip_count_4w", "velocity_6h", "velocity_24h",
    "velocity_4w", "bank_branch_count_8w", "date_of_birth_distinct_emails_4w", "credit_risk_score",
    "email_is_free", "phone_home_valid", "phone_mobile_valid", "bank_months_count",
    "has_other_cards", "proposed_credit_limit", "foreign_request", "session_length_in_minutes",
    "keep_alive_session", "device_distinct_emails_8w",
    "velocity_ratio_6h_4w", "velocity_ratio_24h_4w", "credit_limit_per_income",
]
FEATURES = NUMERIC + CATEGORICAL   # customer_age deliberately excluded (audit only)

CRITERIA = {   # pre-registered acceptance thresholds, see docs/PROTOCOL.md
    "pr_auc_lift_min": 5.0, "pr_auc_drop_max": 0.20, "calibration_ratio": [0.8, 1.25],
    "fpr_band": [0.04, 0.06], "seed_sd_max": 0.01, "psi_max": 0.25, "fpr_parity_min": 0.8,
}

"""Scoring core shared by the API and the batch command. No PyTorch, no pickle: a LightGBM text file and one JSON."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

MISSING_IF_NEGATIVE = ["prev_address_months_count", "current_address_months_count", "intended_balcon_amount",
                       "bank_months_count", "session_length_in_minutes", "device_distinct_emails_8w"]
DESCRIPTIONS = {
    "device_os": "Device operating system", "housing_status": "Housing status", "income": "Declared income level",
    "phone_home_valid": "Validity of the home phone", "phone_mobile_valid": "Validity of the mobile phone",
    "prev_address_months_count": "Time at previous address (or not given)", "email_is_free": "Free email provider",
    "current_address_months_count": "Time at current address", "has_other_cards": "Other cards with the bank",
    "keep_alive_session": "Session kept alive", "name_email_similarity": "Match between name and email",
    "credit_risk_score": "Credit risk score", "proposed_credit_limit": "Proposed credit limit",
    "credit_limit_per_income": "Credit limit relative to income",
    "date_of_birth_distinct_emails_4w": "Emails seen with the same birth date",
}


def features(raw: pd.DataFrame) -> pd.DataFrame:
    """Python twin of sql/features.sql, for rows that arrive one at a time. tests/ checks that both agree."""
    df = raw.copy()
    for c in MISSING_IF_NEGATIVE:
        df[c] = df[c].where(df[c] >= 0)
    df["velocity_ratio_6h_4w"] = df.velocity_6h / df.velocity_4w
    df["velocity_ratio_24h_4w"] = df.velocity_24h / df.velocity_4w
    df["credit_limit_per_income"] = df.proposed_credit_limit / df.income
    return df


class Scorer:
    def __init__(self, folder: Path):
        self.meta = json.loads((folder / "meta.json").read_text())
        self.booster = lgb.Booster(model_file=str(folder / "model.txt"))
        self.threshold, self.version = self.meta["threshold"], self.meta["version"]

    def matrix(self, x: pd.DataFrame) -> np.ndarray:
        """Column order and category codes of the training pipeline (unknown category = -1)."""
        cols = [x[c].to_numpy(np.float32) for c in self.meta["numeric"]]
        cols += [x[c].map(codes).fillna(-1).to_numpy(np.float32) for c, codes in self.meta["categories"].items()]
        return np.column_stack(cols)

    def score(self, raw: pd.DataFrame, threads: int = 1) -> np.ndarray:
        p = np.clip(self.booster.predict(self.matrix(features(raw)), num_threads=threads), 1e-7, 1 - 1e-7)
        return 1 / (1 + np.exp(-(self.meta["slope"] * np.log(p / (1 - p)) + self.meta["intercept"])))

    def contributions(self, raw: pd.DataFrame, threads: int = 1) -> tuple[pd.DataFrame, float]:
        """TreeSHAP on the calibrated log-odds scale: base + sum of a row = logit of its probability."""
        s = self.booster.predict(self.matrix(features(raw)), pred_contrib=True, num_threads=threads)
        slope, names = self.meta["slope"], self.meta["numeric"] + list(self.meta["categories"])
        return pd.DataFrame(slope * s[:, :-1], columns=names), float(slope * s[0, -1] + self.meta["intercept"])

    def reasons(self, raw: pd.DataFrame, top: int = 3, threads: int = 1) -> list[list[dict[str, object]]]:
        """The inputs that raise the risk most, for each row. Fewer than `top` if fewer are positive."""
        c, _ = self.contributions(raw, threads)
        v, names, out = c.to_numpy(), c.columns, []
        for row in v:
            order = [i for i in np.argsort(-row)[:top] if row[i] > 0]
            out.append([dict(input=names[i], description=DESCRIPTIONS.get(names[i], names[i].replace("_", " ")),
                             log_odds=float(row[i])) for i in order])
        return out

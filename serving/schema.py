"""Input contract. Raw BAF columns only: age, month and label are rejected, because the model never uses them."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Flag = Annotated[int, Field(ge=0, le=1)]
Count = Annotated[float, Field(ge=0, le=100_000)]


class Application(BaseModel):
    """One account-opening application. -1 (or any negative balcon amount) means missing, as in the BAF datasheet."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    income: float = Field(gt=0, le=1, description="Income decile, 0.1 to 0.9 in the data")
    name_email_similarity: float = Field(ge=0, le=1)
    prev_address_months_count: float = Field(ge=-1, le=1200)
    current_address_months_count: float = Field(ge=-1, le=1200)
    days_since_request: float = Field(ge=0, le=365)
    intended_balcon_amount: float = Field(ge=-100, le=10_000)
    zip_count_4w: Count
    velocity_6h: float = Field(ge=-1_000, le=100_000, description="Slightly negative values exist in the synthetic data")
    velocity_24h: Count
    velocity_4w: float = Field(gt=0, le=100_000)
    bank_branch_count_8w: Count
    date_of_birth_distinct_emails_4w: Count
    credit_risk_score: float = Field(ge=-1_000, le=1_000)
    email_is_free: Flag
    phone_home_valid: Flag
    phone_mobile_valid: Flag
    bank_months_count: float = Field(ge=-1, le=1200)
    has_other_cards: Flag
    proposed_credit_limit: float = Field(ge=0, le=100_000)
    foreign_request: Flag
    session_length_in_minutes: float = Field(ge=-1, le=1440)
    keep_alive_session: Flag
    device_distinct_emails_8w: float = Field(ge=-1, le=1_000)
    payment_type: Literal["AA", "AB", "AC", "AD", "AE"]
    employment_status: Literal["CA", "CB", "CC", "CD", "CE", "CF", "CG"]
    housing_status: Literal["BA", "BB", "BC", "BD", "BE", "BF", "BG"]
    source: Literal["INTERNET", "TELEAPP"]
    device_os: Literal["linux", "macintosh", "other", "windows", "x11"]


class Reason(BaseModel):
    input: str
    description: str
    log_odds: float = Field(description="SHAP contribution on the calibrated log-odds scale; positive raises the risk")


class Score(BaseModel):
    fraud_probability: float
    alert: bool = Field(description="True when the score reaches the threshold set for 5% FPR on month 5")
    threshold: float
    reasons: list[Reason]
    model_version: str

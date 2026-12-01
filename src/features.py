"""
Feature engineering shared by training (train_model.py) and the app (app.py),
so an application typed into the app is encoded exactly as in training.
"""

import pandas as pd

PURPOSES = sorted(["Business Expansion", "Working Capital", "Equipment", "Trade Finance", "Refinancing"])
SECTORS = sorted(["Manufacturing", "Retail", "Services", "Technology", "Agriculture", "Construction"])

# Alphabetical codes, which is what sklearn's LabelEncoder produced in earlier
# versions of this project, so the encoding is unchanged.
PURPOSE_CODES = {p: i for i, p in enumerate(PURPOSES)}
SECTOR_CODES = {s: i for i, s in enumerate(SECTORS)}

FEATURE_COLS = [
    "annual_income_gbp", "loan_amount_gbp", "loan_to_value", "credit_score",
    "debt_to_income", "employment_years", "num_credit_lines", "delinquencies_2y",
    "has_mortgage", "collateral_coverage", "years_in_business",
    "income_to_loan", "collateral_gap", "risk_composite",
    "purpose_enc", "sector_enc",
]


def _encode(series: pd.Series, codes: dict, name: str) -> pd.Series:
    out = series.map(codes)
    if out.isna().any():
        bad = sorted(series[out.isna()].astype(str).unique())
        raise ValueError(f"Unknown {name} value(s): {bad}")
    return out.astype(int)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model's feature matrix for raw application rows."""
    df = df.copy()
    df["income_to_loan"] = df["annual_income_gbp"] / (df["loan_amount_gbp"] + 1)
    df["collateral_gap"] = df["collateral_coverage"] - df["loan_to_value"]
    df["risk_composite"] = (
        (850 - df["credit_score"]) / 550 * 0.3
        + df["debt_to_income"] * 0.3
        + df["delinquencies_2y"] / 5 * 0.2
        + (1 - df["collateral_coverage"]).clip(0, 1) * 0.2
    ).round(4)
    df["purpose_enc"] = _encode(df["loan_purpose"], PURPOSE_CODES, "loan purpose")
    df["sector_enc"] = _encode(df["business_sector"], SECTOR_CODES, "business sector")
    return df[FEATURE_COLS]

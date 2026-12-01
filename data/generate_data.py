"""Generate the synthetic credit risk dataset (1,500 loan applications, about 14% default).

All values are random draws with a fixed seed; no real applicant data is used.
"""
import pandas as pd, numpy as np, pathlib

def main():
    np.random.seed(99)
    N = 1500

    annual_income = np.round(np.random.lognormal(10.5, 0.6, N), 0)
    loan_amount = np.round(annual_income * np.random.uniform(0.1, 1.5, N), 0)
    ltv = np.round(loan_amount / (annual_income * np.random.uniform(1.5, 5.0, N)), 3)
    credit_score = np.clip(np.random.normal(650, 80, N), 300, 850).astype(int)
    dti_ratio = np.round(np.random.beta(2, 5, N) * 0.6, 3)
    employment_years = np.clip(np.random.exponential(5, N), 0.5, 35).round(1)
    num_credit_lines = np.random.poisson(4, N)
    delinquencies_2y = np.random.poisson(0.3, N)
    has_mortgage = np.random.choice([0, 1], N, p=[0.55, 0.45])
    purpose = np.random.choice(
        ["Business Expansion", "Working Capital", "Equipment", "Trade Finance", "Refinancing"],
        N, p=[0.25, 0.20, 0.20, 0.20, 0.15])
    sector = np.random.choice(
        ["Manufacturing", "Retail", "Services", "Technology", "Agriculture", "Construction"],
        N, p=[0.20, 0.18, 0.22, 0.15, 0.12, 0.13])
    collateral_pct = np.round(np.random.uniform(0, 1.2, N), 2)
    years_in_business = np.clip(np.random.exponential(8, N), 1, 50).round(0).astype(int)

    # Default probability rises with debt, delinquencies and high loan-to-value,
    # and falls with credit score, collateral and track record (about 14% default overall)
    logit = (
        3.5
        - 0.009 * credit_score
        + 5.0 * dti_ratio
        + 1.5 * delinquencies_2y
        - 0.07 * employment_years
        + 1.8 * (ltv > 0.8).astype(float)
        - 1.2 * collateral_pct
        - 0.04 * years_in_business
        + np.random.normal(0, 0.1, N)
    )
    default_prob = 1 / (1 + np.exp(-logit))
    defaulted = (np.random.rand(N) < default_prob).astype(int)

    # Risk rating
    risk = np.where(default_prob > 0.6, "High",
           np.where(default_prob > 0.3, "Medium", "Low"))

    df = pd.DataFrame(dict(
        application_id=[f"LN-{i:05d}" for i in range(1, N+1)],
        annual_income_gbp=annual_income, loan_amount_gbp=loan_amount,
        loan_to_value=ltv, credit_score=credit_score, debt_to_income=dti_ratio,
        employment_years=employment_years, num_credit_lines=num_credit_lines,
        delinquencies_2y=delinquencies_2y, has_mortgage=has_mortgage,
        loan_purpose=purpose, business_sector=sector,
        collateral_coverage=collateral_pct, years_in_business=years_in_business,
        defaulted=defaulted, risk_rating=risk))

    out = pathlib.Path(__file__).parent / "loan_applications.csv"
    df.to_csv(out, index=False)
    print(f"Created {N} records | Default rate: {defaulted.mean():.1%} | {out}")

if __name__ == "__main__":
    main()

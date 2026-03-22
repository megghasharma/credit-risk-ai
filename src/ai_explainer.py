"""
AI Credit Decision Explainer
==============================
Uses Claude API to generate human-readable explanations of credit risk
decisions, suitable for both internal review and client-facing reports.
"""

import json, os

try:
    import anthropic
    HAS_API = True
except ImportError:
    HAS_API = False

SYSTEM = """You are a senior Credit Risk Analyst at a UK bank.
Given a loan application profile and its risk score, provide:
1. A 3-sentence credit decision summary explaining the rating
2. Three key risk factors ordered by severity
3. Recommended conditions or mitigations if the loan is approved
4. A clear APPROVE / APPROVE WITH CONDITIONS / DECLINE recommendation

Use UK English. Respond as JSON with keys: decision_summary, risk_factors
(list of {factor, severity, detail}), conditions (list of strings), recommendation."""


def explain_decision(application: dict, default_prob: float) -> dict:
    risk = "HIGH" if default_prob > 0.6 else "MEDIUM" if default_prob > 0.3 else "LOW"

    prompt = f"""Analyse this loan application:

- Annual Income: £{application.get('annual_income_gbp', 0):,.0f}
- Loan Amount: £{application.get('loan_amount_gbp', 0):,.0f}
- Loan-to-Value: {application.get('loan_to_value', 0):.1%}
- Credit Score: {application.get('credit_score', 0)}
- Debt-to-Income: {application.get('debt_to_income', 0):.1%}
- Employment: {application.get('employment_years', 0)} years
- Delinquencies (2y): {application.get('delinquencies_2y', 0)}
- Collateral Coverage: {application.get('collateral_coverage', 0):.0%}
- Business Sector: {application.get('business_sector', 'Unknown')}
- Loan Purpose: {application.get('loan_purpose', 'Unknown')}
- Years in Business: {application.get('years_in_business', 0)}

Default Probability: {default_prob:.1%} | Risk Rating: {risk}

Respond with JSON only, no markdown."""

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if HAS_API and api_key:
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=800,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}])
        text = msg.content[0].text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        return json.loads(text)

    return _fallback(application, default_prob, risk)


def _fallback(app, prob, risk):
    factors = []
    conditions = []

    if app.get("credit_score", 700) < 600:
        factors.append({"factor": "Low Credit Score", "severity": "High",
            "detail": f"Score of {app['credit_score']} is below the 620 threshold for standard approval."})
    if app.get("debt_to_income", 0) > 0.4:
        factors.append({"factor": "High Debt-to-Income Ratio", "severity": "High",
            "detail": f"DTI of {app['debt_to_income']:.1%} exceeds the 40% guideline, indicating stretched capacity."})
    if app.get("delinquencies_2y", 0) >= 2:
        factors.append({"factor": "Recent Payment Delinquencies", "severity": "High",
            "detail": f"{app['delinquencies_2y']} delinquencies in the past 2 years suggest payment difficulties."})
    if app.get("collateral_coverage", 1) < 0.5:
        factors.append({"factor": "Insufficient Collateral", "severity": "Medium",
            "detail": f"Collateral covers only {app['collateral_coverage']:.0%} of the loan, below the 80% standard."})
        conditions.append("Require additional collateral or personal guarantee to reach 80% coverage.")
    if app.get("years_in_business", 10) < 3:
        factors.append({"factor": "Limited Business Track Record", "severity": "Medium",
            "detail": f"Only {app['years_in_business']} years in operation; limited financial history available."})
        conditions.append("Require quarterly financial reporting for the first 12 months.")

    if not factors:
        factors.append({"factor": "Strong Overall Profile", "severity": "Low",
            "detail": "No significant risk factors identified."})

    if risk == "HIGH":
        rec = "DECLINE"
    elif risk == "MEDIUM":
        rec = "APPROVE WITH CONDITIONS"
        conditions.append("Cap loan at 80% of original request amount.")
        conditions.append("Conduct 6-month portfolio review.")
    else:
        rec = "APPROVE"

    return {
        "decision_summary": (
            f"This application carries a {risk} risk rating with a {prob:.0%} default probability. "
            f"The applicant is requesting £{app.get('loan_amount_gbp', 0):,.0f} for {app.get('loan_purpose', 'general purposes')} "
            f"in the {app.get('business_sector', 'unknown')} sector. "
            f"{'The risk profile warrants careful consideration of mitigating conditions.' if risk != 'LOW' else 'The overall profile supports standard approval.'}"
        ),
        "risk_factors": factors[:3],
        "conditions": conditions[:3] if conditions else ["Standard terms apply."],
        "recommendation": rec,
    }


if __name__ == "__main__":
    sample = {
        "annual_income_gbp": 45000, "loan_amount_gbp": 120000,
        "loan_to_value": 0.85, "credit_score": 580,
        "debt_to_income": 0.45, "employment_years": 3,
        "delinquencies_2y": 2, "collateral_coverage": 0.4,
        "business_sector": "Retail", "loan_purpose": "Business Expansion",
        "years_in_business": 2
    }
    result = explain_decision(sample, 0.72)
    print(json.dumps(result, indent=2))

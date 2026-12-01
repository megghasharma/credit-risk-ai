"""
AI Credit Decision Explainer
============================
Turns a scored loan application into a plain-English explanation, either with
the Anthropic Claude API or, when no API key is set or the call fails, with a
rule-based fallback.

This is a portfolio demo on synthetic data, not a lending decision system.
Default rates quoted in explanations come from src/artifacts/model_info.json,
which train_model.py computes from the synthetic training data.
"""

import json
import os
from pathlib import Path

try:
    import anthropic
    HAS_API = True
except ImportError:
    HAS_API = False

MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
INFO_PATH = Path(__file__).parent / "artifacts" / "model_info.json"

SYSTEM = """You are a credit risk analyst reviewing a loan application for a small UK business.
Given the application, a model's default probability and default rates from the
(synthetic) training data, write:
1. decision_summary: three sentences explaining the risk rating
2. risk_factors: up to three factors, most severe first, each with a severity
   (High, Medium or Low) and a one-sentence detail
3. conditions: mitigations to consider if the loan were approved
4. recommendation: APPROVE, APPROVE WITH CONDITIONS or DECLINE

Only quote figures that appear in the input; do not cite lending rules or
regulations that are not given. Use UK English."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "decision_summary": {"type": "string"},
        "risk_factors": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "factor": {"type": "string"},
                    "severity": {"type": "string", "enum": ["High", "Medium", "Low"]},
                    "detail": {"type": "string"},
                },
                "required": ["factor", "severity", "detail"],
                "additionalProperties": False,
            },
        },
        "conditions": {"type": "array", "items": {"type": "string"}},
        "recommendation": {"type": "string", "enum": ["APPROVE", "APPROVE WITH CONDITIONS", "DECLINE"]},
    },
    "required": ["decision_summary", "risk_factors", "conditions", "recommendation"],
    "additionalProperties": False,
}


def risk_level(prob: float) -> str:
    return "HIGH" if prob > 0.6 else "MEDIUM" if prob > 0.3 else "LOW"


def load_segments() -> dict:
    with open(INFO_PATH) as f:
        return json.load(f)["segments"]


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _compare(seg: dict) -> str:
    return (f"In the training data, applications {seg['label_in']} (n={seg['n_in']}) defaulted at "
            f"{_pct(seg['rate_in'])}, against {_pct(seg['rate_out'])} for {seg['label_out']}.")


def explain_decision(application: dict, default_prob: float) -> dict:
    """
    Explain one scored application.

    Returns decision_summary, risk_factors, conditions, recommendation and
    source ("claude" or "rules"). If the Claude call fails, the rule-based
    result is returned with an "error" message.
    """
    segments = load_segments()
    if HAS_API and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return _call_claude(application, default_prob, segments)
        except Exception as e:  # network, API or parsing problem: fall back to the rules
            result = _fallback(application, default_prob, segments)
            result["error"] = f"Claude call failed ({type(e).__name__}: {e}); showing the rule-based report."
            return result
    return _fallback(application, default_prob, segments)


def _call_claude(application: dict, prob: float, segments: dict) -> dict:
    a = application
    seg_lines = "\n".join(f"- {_compare(s)}" for s in segments.values() if isinstance(s, dict))
    prompt = f"""Loan application:
- Annual income: £{a.get('annual_income_gbp', 0):,.0f}
- Loan amount: £{a.get('loan_amount_gbp', 0):,.0f}
- Loan-to-value: {a.get('loan_to_value', 0):.1%}
- Credit score: {a.get('credit_score', 0)}
- Debt-to-income: {a.get('debt_to_income', 0):.1%}
- Employment: {a.get('employment_years', 0)} years
- Delinquencies (2 years): {a.get('delinquencies_2y', 0)}
- Collateral coverage: {a.get('collateral_coverage', 0):.0%}
- Business sector: {a.get('business_sector', 'Unknown')}
- Loan purpose: {a.get('loan_purpose', 'Unknown')}
- Years in business: {a.get('years_in_business', 0)}

Model default probability: {prob:.1%} ({risk_level(prob)} risk)
Overall default rate in the data: {_pct(segments['overall_rate'])}

Default rates by segment:
{seg_lines}"""

    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_config={"format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        # If the model's safety classifier declines, the API retries on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("the request was declined")
    text = next(b.text for b in response.content if b.type == "text")
    result = json.loads(text)
    result["risk_factors"] = result["risk_factors"][:3]
    result["source"] = "claude"
    return result


def _fallback(app: dict, prob: float, segments: dict) -> dict:
    """Deterministic report when Claude is not available."""
    risk = risk_level(prob)
    factors, conditions = [], []

    if app.get("delinquencies_2y", 0) >= 2:
        factors.append({"factor": "Recent payment delinquencies", "severity": "High",
                        "detail": f"{app['delinquencies_2y']} delinquencies in the past 2 years. "
                                  + _compare(segments["delinquent"])})
    if app.get("credit_score", 700) < 600:
        factors.append({"factor": "Low credit score", "severity": "High",
                        "detail": f"Credit score of {app['credit_score']}. " + _compare(segments["low_score"])})
    if app.get("debt_to_income", 0) > 0.4:
        factors.append({"factor": "High debt-to-income ratio", "severity": "Medium",
                        "detail": f"Debt-to-income of {app['debt_to_income']:.1%}. " + _compare(segments["high_dti"])})
    if app.get("loan_to_value", 0) > 0.8:
        factors.append({"factor": "High loan-to-value", "severity": "Medium",
                        "detail": f"Loan-to-value of {app['loan_to_value']:.1%}. " + _compare(segments["high_ltv"])})
    if app.get("collateral_coverage", 1) < 0.5:
        factors.append({"factor": "Limited collateral", "severity": "Medium",
                        "detail": f"Collateral covers {app['collateral_coverage']:.0%} of the loan. "
                                  + _compare(segments["low_collateral"])})
        conditions.append("Ask for additional collateral or a personal guarantee.")

    if not factors:
        factors.append({"factor": "No flagged risk factors", "severity": "Low",
                        "detail": "None of the higher-risk segments used by these rules applies."})

    if risk == "HIGH":
        rec = "DECLINE"
    elif risk == "MEDIUM":
        rec = "APPROVE WITH CONDITIONS"
        conditions.append("Consider a smaller loan amount.")
        conditions.append("Review the account after six months.")
    else:
        rec = "APPROVE"

    return {
        "decision_summary": (
            f"This application has a {risk} risk rating with a {prob:.0%} predicted default probability, "
            f"against {_pct(segments['overall_rate'])} across the training data. "
            f"The applicant is requesting £{app.get('loan_amount_gbp', 0):,.0f} for "
            f"{str(app.get('loan_purpose', 'general purposes')).lower()} in the "
            f"{str(app.get('business_sector', 'unknown')).lower()} sector. "
            + ("The flagged factors below explain most of the risk." if risk != "LOW"
               else "The overall profile is in line with low-risk applications in the data.")
        ),
        "risk_factors": factors[:3],
        "conditions": conditions[:3] if conditions else ["Standard terms."],
        "recommendation": rec,
        "source": "rules",
    }


if __name__ == "__main__":
    import pickle
    import sys

    import pandas as pd

    sys.path.insert(0, str(Path(__file__).parent))
    from features import engineer

    sample = {
        "annual_income_gbp": 45000, "loan_amount_gbp": 120000,
        "loan_to_value": 0.85, "credit_score": 580,
        "debt_to_income": 0.45, "employment_years": 3,
        "num_credit_lines": 4, "delinquencies_2y": 2, "has_mortgage": 0,
        "collateral_coverage": 0.4, "years_in_business": 2,
        "business_sector": "Retail", "loan_purpose": "Business Expansion",
    }
    with open(INFO_PATH.parent / "model.pkl", "rb") as f:
        model = pickle.load(f)
    prob = float(model.predict_proba(engineer(pd.DataFrame([sample])))[0][1])
    print(json.dumps(explain_decision(sample, prob), indent=2, ensure_ascii=False))

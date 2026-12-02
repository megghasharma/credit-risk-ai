# Credit Risk Scoring

> **[Interactive dashboard](https://megghasharma.github.io/credit-risk-ai/)**: portfolio view, live scoring with the real model, example decision reports and model performance, all computed from the data in this repository.

Scores small-business loan applications for default risk with scikit-learn and turns each score into a plain-English decision report with the Anthropic Claude API.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Claude API](https://img.shields.io/badge/Claude_API-D97757?style=flat-square&logo=anthropic&logoColor=white)
![Data](https://img.shields.io/badge/Data-synthetic-64748b?style=flat-square)
![Licence](https://img.shields.io/badge/Licence-MIT-2ea44f?style=flat-square)

<p align="center">
  <a href="https://megghasharma.github.io/credit-risk-ai/"><img src="docs/images/dashboard-portfolio.png" alt="Portfolio tab of the dashboard: applications, default rate, test ROC-AUC, default rate by credit score band and the model coefficients" width="900"></a>
  <br><sub>The portfolio tab of the <a href="https://megghasharma.github.io/credit-risk-ai/">live dashboard</a>. Every figure comes from the data and code in this repository.</sub>
</p>

## Overview

- **Data:** 1,500 synthetic UK small-business loan applications from `data/generate_data.py` (fixed seed). No real applicant data is used.
- **Models:** logistic regression, random forest and gradient boosting, compared with 5-fold cross-validation and a held-out test set.
- **Decision reports:** the Claude API explains a scored application with risk factors, conditions and a suggested recommendation, quoting default rates from the training data. Without an API key, simple rules do the same.
- **App:** a Streamlit app with a portfolio view, application scoring, decision reports and model comparison.

This is a portfolio project on synthetic data. It is not a lending system and has not been checked against any regulatory standard.

## How it works

```mermaid
flowchart LR
    A["Synthetic applications<br/>data/generate_data.py"] --> B["Feature engineering<br/>src/features.py"]
    B --> C["Three models compared<br/>5-fold CV and held-out test"]
    C --> D["Deployed model<br/>best CV ROC-AUC"]
    D --> E["Default probability<br/>for one application"]
    E --> F["Decision report<br/>Claude API or rules"]
    D --> G["scorer.js<br/>same model in the browser"]
```

## Model performance

Overall default rate is **13.7%** (205 of 1,500). Test figures are on a held-out 20% of applications (300, of which 41 defaulted), so they move a lot with a few cases. The deployed model is the one with the best cross-validated ROC-AUC on the training split.

| Model | Test ROC-AUC | CV ROC-AUC | Defaults in top 10% by risk | Defaults in top 20% by risk |
|-------|-------------|------------|-----------------------------|-----------------------------|
| **Logistic Regression (deployed)** | **0.784** | **0.840 ± 0.031** | **43.9%** | **58.5%** |
| Random Forest | 0.785 | 0.808 ± 0.051 | 36.6% | 58.5% |
| Gradient Boosting | 0.804 | 0.781 ± 0.041 | 34.1% | 56.1% |

With 41 defaults and 30 applications in the top 10%, the most any model could capture there is 73.2%.

<p align="center">
  <img src="docs/images/live-scoring.png" alt="Live scoring tab: an example application scored in the browser by the deployed model" width="900">
  <br><sub>Live scoring: the deployed logistic regression runs in the browser through <code>docs/scorer.js</code>, checked against the Python model by <code>docs/check_scorer_parity.py</code>.</sub>
</p>

## What the data shows

| Segment | Applications | Default rate | Everyone else |
|---------|-------------|-------------|---------------|
| 2 or more delinquencies in 2 years | 62 | 67.7% | 11.3% |
| Credit score below 600 | 392 | 26.0% | 9.3% |
| Debt-to-income above 40% | 27 | 25.9% | 13.4% |
| Loan-to-value above 80% | 19 | 47.4% | 13.2% |
| Collateral under 50% of the loan | 632 | 17.4% | 10.9% |

Default rates fall steadily with credit score, from 31.9% below 550 to 4.1% at 750 and above. In the logistic regression, delinquencies and credit score carry the largest standardised coefficients. Some groups above are small, and all figures describe synthetic data.

## Project structure

```
├── data/
│   ├── generate_data.py          # Synthetic loan application generator
│   └── loan_applications.csv     # 1,500 application records
├── src/
│   ├── features.py               # Feature engineering shared by training and the app
│   ├── train_model.py            # Training, evaluation and model selection
│   ├── ai_explainer.py           # Claude API decision reports with a rule-based fallback
│   ├── app.py                    # Streamlit app (4 pages)
│   └── artifacts/                # Saved model, metrics, feature list, segment statistics
├── docs/
│   ├── index.html                # Static dashboard (GitHub Pages)
│   ├── build_dashboard_data.py   # Computes every figure shown on the dashboard
│   ├── scorer.js                 # Runs the deployed model in the browser
│   ├── check_scorer_parity.py    # Checks scorer.js against the Python model
│   └── images/                   # Screenshots used in this README
├── requirements.txt
└── README.md
```

## Quick start

```bash
git clone https://github.com/megghasharma/credit-risk-ai.git
cd credit-risk-ai
pip install -r requirements.txt

# Optional: regenerate the data and retrain (the results above come from these files)
python data/generate_data.py
python src/train_model.py
python docs/build_dashboard_data.py
python docs/check_scorer_parity.py   # needs Node.js

# Launch the app
streamlit run src/app.py
```

`src/artifacts/model.pkl` is a pickled scikit-learn pipeline saved with scikit-learn 1.9.1, the version pinned in `requirements.txt`. If you use another version, retrain first.

### Claude decision reports (optional)

```bash
export ANTHROPIC_API_KEY=your_key_here
```

The app uses `claude-opus-5-5` by default; set `CLAUDE_MODEL` to use another model. Responses are constrained to a JSON schema, and the prompt tells Claude to quote only figures given to it and not to cite rules or regulations it was not given. Requests use the API's server-side fallback (beta): if the primary model's safety classifier declines a request, the API retries it on a fallback model. To turn this off, remove the `betas` and `fallbacks` arguments in `_call_claude` in `src/ai_explainer.py`. If the call fails, the app shows the rule-based report and says so.

Example rule-based report for a £120,000 retail loan with a credit score of 580, scored by the deployed model (`python src/ai_explainer.py`, shortened):

```json
{
  "decision_summary": "This application has a HIGH risk rating with a 99% predicted default probability, against 13.7% across the training data. ...",
  "risk_factors": [
    {
      "factor": "Recent payment delinquencies",
      "severity": "High",
      "detail": "2 delinquencies in the past 2 years. In the training data, applications with 2 or more delinquencies in 2 years (n=62) defaulted at 67.7%, against 11.3% for those with 0 or 1."
    }
  ],
  "recommendation": "DECLINE",
  "source": "rules"
}
```

## Tech stack

**Data and ML:** Python, pandas, NumPy, scikit-learn
**App and charts:** Streamlit, Plotly, Chart.js
**AI:** Anthropic Claude API

## Author

**Megha Sharma**, MSc Management (Business Analytics), Swansea University
- [Portfolio](https://megghasharma.github.io) · [LinkedIn](https://www.linkedin.com/in/megha-sharma-6a47861a9/)

## Licence

MIT. See [LICENSE](LICENSE).

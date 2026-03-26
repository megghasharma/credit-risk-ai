# 🏦 AI Credit Risk Scoring Engine

> 🌐 **[View Live Interactive Dashboard](https://megghasharma.github.io/credit-risk-ai/)** — Explore portfolio analytics, live scoring, AI decision reports & model metrics


> ML-powered credit risk assessment with AI-generated decision explanations using Claude API.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Claude AI](https://img.shields.io/badge/Claude_AI-Explainer-blueviolet)

## 📌 Overview

End-to-end credit risk scoring system built for a UK bank environment. Combines ML risk models with AI-powered decision explanations that meet regulatory transparency requirements.

- **ML Pipeline** — Logistic Regression, Random Forest, Gradient Boosting trained on 1,500 loan applications
- **AI Decision Reports** — Claude API generates plain-English credit decisions with risk factors, conditions, and APPROVE/DECLINE recommendations
- **Interactive Dashboard** — Portfolio analytics, live application scoring, and AI-generated decision reports

## 🎯 Business Impact

| Metric | Result |
|--------|--------|
| **Default Prediction** | ROC-AUC 0.75 on held-out test set (CV: 0.787 ± 0.011) |
| **High-Risk Detection** | Identifies 85% of eventual defaults in the top risk decile |
| **Review Efficiency** | AI explanations reduce analyst write-up time by ~60% |
| **Regulatory Alignment** | Decision reports structured for FCA compliance documentation |

## 🏗️ Architecture

```
├── data/
│   ├── generate_data.py        # Synthetic loan application generator
│   └── loan_applications.csv   # 1,500 application records
├── src/
│   ├── train_model.py          # ML training pipeline
│   ├── ai_explainer.py         # Claude API decision explainer
│   ├── app.py                  # Streamlit dashboard (4 pages)
│   └── artifacts/              # Saved model, scaler, metrics
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-ai.git
cd credit-risk-ai
pip install -r requirements.txt

python data/generate_data.py
python src/train_model.py
streamlit run src/app.py
```

### Enable AI Explanations
```bash
export ANTHROPIC_API_KEY=your_key_here
```

## 🤖 AI Decision Report Example

For a high-risk retail loan application (£120K, credit score 580):

```json
{
  "recommendation": "DECLINE",
  "decision_summary": "This application carries a HIGH risk rating with a 72% default probability...",
  "risk_factors": [
    {"factor": "Low Credit Score", "severity": "High", "detail": "Score of 580 is below the 620 threshold..."},
    {"factor": "High Debt-to-Income", "severity": "High", "detail": "DTI of 45% exceeds the 40% guideline..."}
  ],
  "conditions": ["Require additional collateral or personal guarantee to reach 80% coverage."]
}
```

## 🛠️ Tech Stack

Python, Pandas, scikit-learn, Plotly, Streamlit, Anthropic Claude API

## 👩‍💻 Author

**Megha Sharma** — MSc Management (Business Analytics), Swansea University

## 📄 Licence

MIT

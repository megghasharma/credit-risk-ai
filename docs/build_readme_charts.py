"""
Build the charts in README.md from the data and model in this repository.

Reads docs/dashboard_data.js (written by docs/build_dashboard_data.py) and
retrains the models with src/train_model.py to rank the held-out test set.
Run from the repository root:

    python docs/build_readme_charts.py

Writes light and dark SVGs to docs/images/charts/.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "docs"))

import train_model  # noqa: E402
from svgcharts import columns, diverging_bars, gains_chart, roc_chart, write_pair  # noqa: E402

OUT = ROOT / "docs" / "images" / "charts"
raw = (ROOT / "docs" / "dashboard_data.js").read_text()
data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
ov = data["overview"]
source = "Source: data/loan_applications.csv (synthetic) and src/train_model.py"

# ROC curves for the three models on the held-out test set.
models = [{
    "name": m["name"], "selected": m["selected"], "roc": m["roc"],
    "auc_text": f"ROC-AUC {m['roc_auc']:.3f} test, {m['cv_mean']:.3f} cross-validated",
} for m in data["models"]]
write_pair(OUT, "roc-curves", roc_chart,
           "ROC curves on the held-out test set",
           f"{ov['test_n']} applications, {ov['test_defaults']} of which defaulted",
           source, models,
           "ROC curves for logistic regression, random forest and gradient boosting on the test set")

# Cumulative gains for the deployed model.
X, y, _ = train_model.load_data(str(ROOT / "data" / "loan_applications.csv"))
results, X_test, y_test = train_model.train(X, y)
best = results[ov["selected_model"]]
probs = best["model"].predict_proba(X_test)[:, 1]
ranked = np.asarray(y_test)[np.argsort(-probs, kind="mergesort")]
n, pos = len(ranked), ranked.sum()
curve = [[p, round(float(ranked[:int(round(n * p / 100))].sum() / pos * 100), 1)] for p in range(101)]
assert curve[10][1] == ov["top10_capture"] and curve[20][1] == ov["top20_capture"], (curve[10], curve[20])
write_pair(OUT, "gains-curve", gains_chart,
           "How many defaults the model finds if you review the riskiest first",
           f"{ov['selected_model']} (deployed), held-out test set of {n} applications",
           source, curve, [(10, curve[10][1]), (20, curve[20][1])],
           f"Cumulative gains: the top 10% by predicted risk include {curve[10][1]}% of defaults "
           f"and the top 20% include {curve[20][1]}%",
           "defaults")

# Default rate by credit score band.
bands = data["score_bands"]
labels = {"<550": "below 550", "750+": "750 and above"}
write_pair(OUT, "score-bands", columns,
           "Default rate by credit score band",
           f"All {ov['applications']:,} applications; overall default rate {ov['default_rate']}%",
           "Source: data/loan_applications.csv (synthetic)",
           [(labels.get(b["label"], b["label"].replace("-", " to ")), b["rate"]) for b in bands],
           "Column chart of default rate falling from 31.9% below 550 to 4.1% at 750 and above",
           35, sublabels=[f"{b['n']} applications" for b in bands], axis_title="Credit score")

# Standardised coefficients of the deployed logistic regression.
names = {
    "delinquencies_2y": "Delinquencies, last 2 years", "credit_score": "Credit score",
    "years_in_business": "Years in business", "loan_to_value": "Loan to value",
    "income_to_loan": "Income to loan ratio", "employment_years": "Years employed",
    "risk_composite": "Risk composite score", "collateral_gap": "Collateral minus loan to value",
    "debt_to_income": "Debt to income", "has_mortgage": "Has a mortgage",
}
rows = [(names.get(w["feature"], w["feature"]), w["value"]) for w in data["weights"]]
write_pair(OUT, "coefficients", diverging_bars,
           "What moves the default score",
           "Ten largest standardised coefficients of the deployed logistic regression",
           "Source: src/artifacts/model.pkl. Correlated features share weight, so read signs together.",
           rows, ("Lower default risk", "Higher default risk"),
           "Diverging bar chart of the ten largest logistic regression coefficients", 1.0)
print("charts written to", OUT.relative_to(ROOT))

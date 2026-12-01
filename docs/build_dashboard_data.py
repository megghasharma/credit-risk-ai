"""
Build the data for the static dashboard (docs/index.html).

Every number on the dashboard is computed here from data/loan_applications.csv
and the training code in src/. The live scoring tab uses the deployed logistic
regression's own parameters (exported below), so it gives the same
probabilities as the Python model; docs/check_scorer_parity.py checks this.
Run from the repository root after retraining:

    python docs/build_dashboard_data.py

Writes docs/dashboard_data.js.
"""

import json
import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import train_model  # noqa: E402
from ai_explainer import _fallback, risk_level  # noqa: E402
from features import FEATURE_COLS, PURPOSE_CODES, SECTOR_CODES  # noqa: E402

ART = ROOT / "src" / "artifacts"
info = json.loads((ART / "model_info.json").read_text())
with open(ART / "model.pkl", "rb") as f:
    deployed = pickle.load(f)

df = pd.read_csv(ROOT / "data" / "loan_applications.csv")
X, y, _ = train_model.load_data(str(ROOT / "data" / "loan_applications.csv"))
results, X_test, y_test = train_model.train(X, y)
selected = info["selected_model"]
best = results[selected]
segs = info["segments"]


def rates(groups):
    g = df.groupby(groups, observed=True)["defaulted"].agg(["mean", "size"])
    return [{"label": str(k), "rate": round(v["mean"] * 100, 1), "n": int(v["size"])} for k, v in g.iterrows()]


score_band = pd.cut(df["credit_score"], bins=[0, 549, 599, 649, 699, 749, 850],
                    labels=["<550", "550-599", "600-649", "650-699", "700-749", "750+"])
bands = df.groupby("risk_rating")["defaulted"].agg(["mean", "size"]).reindex(["Low", "Medium", "High"])

models = []
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r["model"].predict_proba(X_test)[:, 1])
    models.append({
        "name": name, "selected": name == selected,
        "roc_auc": round(r["roc_auc"], 3), "pr_auc": round(r["pr_auc"], 3),
        "cv_mean": round(r["cv_mean"], 3), "cv_std": round(r["cv_std"], 3),
        "top10_capture": round(r["top10_capture"] * 100, 1),
        "top20_capture": round(r["top20_capture"] * 100, 1),
        "roc": [{"x": round(float(a), 4), "y": round(float(b), 4)} for a, b in zip(fpr, tpr)],
    })

# Parameters for in-browser scoring (logistic regression pipeline only)
scorer = None
if isinstance(deployed, Pipeline) and hasattr(deployed.named_steps["model"], "coef_"):
    sc, lr = deployed.named_steps["scaler"], deployed.named_steps["model"]
    scorer = {
        "features": FEATURE_COLS,
        "mean": [float(v) for v in sc.mean_],
        "scale": [float(v) for v in sc.scale_],
        "coef": [float(v) for v in lr.coef_[0]],
        "intercept": float(lr.intercept_[0]),
        "purpose_codes": PURPOSE_CODES,
        "sector_codes": SECTOR_CODES,
    }

# Three real applications from the held-out test set: the highest predicted
# risk, the one closest to 45%, and the one at the median predicted risk.
probs = pd.Series(deployed.predict_proba(X_test)[:, 1], index=X_test.index)
picks = [probs.idxmax(), (probs - 0.45).abs().idxmin(), (probs - probs.median()).abs().idxmin()]
raw_cols = ["annual_income_gbp", "loan_amount_gbp", "loan_to_value", "credit_score", "debt_to_income",
            "employment_years", "num_credit_lines", "delinquencies_2y", "has_mortgage",
            "collateral_coverage", "years_in_business", "loan_purpose", "business_sector"]
examples = []
for idx in picks:
    row = df.loc[idx]
    application = {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in raw_cols}
    p = float(probs[idx])
    examples.append({
        "id": row["application_id"], "prob": round(p * 100, 1), "risk": risk_level(p),
        "actual": "defaulted" if row["defaulted"] == 1 else "repaid",
        "application": application, "report": _fallback(application, p, segs),
    })

data = {
    "overview": {
        "applications": segs["n_applications"], "defaults": segs["n_defaults"],
        "default_rate": round(segs["overall_rate"] * 100, 1),
        "avg_credit_score": round(float(df["credit_score"].mean())),
        "avg_loan": round(float(df["loan_amount_gbp"].mean())),
        "selected_model": selected, "selected_by": info["selected_by"],
        "test_roc_auc": round(best["roc_auc"], 3), "cv_mean": round(best["cv_mean"], 3),
        "cv_std": round(best["cv_std"], 3),
        "top10_capture": round(best["top10_capture"] * 100, 1),
        "top20_capture": round(best["top20_capture"] * 100, 1),
        "test_n": int(len(y_test)), "test_defaults": int(y_test.sum()),
        "max_top10": round(min(1.0, round(len(y_test) * 0.1) / y_test.sum()) * 100, 1),
    },
    "score_bands": rates(score_band),
    "sectors": sorted(rates("business_sector"), key=lambda r: -r["rate"]),
    "purposes": sorted(rates("loan_purpose"), key=lambda r: -r["rate"]),
    "risk_bands": [{"label": k, "n": int(v["size"]), "rate": round(v["mean"] * 100, 1)} for k, v in bands.iterrows()],
    "weights": info["feature_importance"][:10],
    "models": models,
    "scorer": scorer,
    "examples": examples,
}

out = ROOT / "docs" / "dashboard_data.js"
out.write_text(
    "// Generated by docs/build_dashboard_data.py. Do not edit by hand.\n"
    "window.DASHBOARD_DATA = " + json.dumps(data, indent=1, ensure_ascii=False) + ";\n",
    encoding="utf-8",
)
print(f"Wrote {out}")

"""
Credit Risk Scoring Model
==========================
Trains XGBoost + Random Forest on loan application data.
Outputs risk scores, SHAP-style feature contributions, and saves artifacts.
"""

import pandas as pd
import numpy as np
import pickle, json
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import warnings
warnings.filterwarnings("ignore")


def load_data(path="data/loan_applications.csv"):
    df = pd.read_csv(path)

    # Feature engineering
    df["income_to_loan"] = df["annual_income_gbp"] / (df["loan_amount_gbp"] + 1)
    df["collateral_gap"] = df["collateral_coverage"] - df["loan_to_value"]
    df["risk_composite"] = (
        (850 - df["credit_score"]) / 550 * 0.3
        + df["debt_to_income"] * 0.3
        + df["delinquencies_2y"] / 5 * 0.2
        + (1 - df["collateral_coverage"]).clip(0, 1) * 0.2
    ).round(4)

    le_purpose = LabelEncoder()
    le_sector = LabelEncoder()
    df["purpose_enc"] = le_purpose.fit_transform(df["loan_purpose"])
    df["sector_enc"] = le_sector.fit_transform(df["business_sector"])

    features = [
        "annual_income_gbp", "loan_amount_gbp", "loan_to_value", "credit_score",
        "debt_to_income", "employment_years", "num_credit_lines", "delinquencies_2y",
        "has_mortgage", "collateral_coverage", "years_in_business",
        "income_to_loan", "collateral_gap", "risk_composite",
        "purpose_enc", "sector_enc"
    ]
    return df, features, le_purpose, le_sector


def train(df, features):
    X = df[features]
    y = df["defaulted"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42),
    }

    results = {}
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    for name, mdl in models.items():
        d_tr = X_train_sc if "Logistic" in name else X_train
        d_te = X_test_sc if "Logistic" in name else X_test
        mdl.fit(d_tr, y_train)
        y_prob = mdl.predict_proba(d_te)[:, 1]
        y_pred = mdl.predict(d_te)
        roc = roc_auc_score(y_test, y_prob)
        cv_s = cross_val_score(mdl, d_tr, y_train, cv=cv, scoring="roc_auc")
        results[name] = {
            "model": mdl, "roc_auc": roc, "cv_mean": cv_s.mean(), "cv_std": cv_s.std(),
            "report": classification_report(y_test, y_pred, output_dict=True),
            "confusion": confusion_matrix(y_test, y_pred).tolist()
        }
        print(f"{name:25s} | ROC-AUC: {roc:.4f} | CV: {cv_s.mean():.4f} ± {cv_s.std():.4f}")

    return results, scaler, X_test, y_test


def save(results, scaler, features):
    best = max(results, key=lambda k: results[k]["roc_auc"])
    out = Path("src/artifacts")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model.pkl", "wb") as f: pickle.dump(results[best]["model"], f)
    with open(out / "scaler.pkl", "wb") as f: pickle.dump(scaler, f)
    with open(out / "features.json", "w") as f: json.dump(features, f)
    metrics = {k: {kk: vv for kk, vv in v.items() if kk != "model"} for k, v in results.items()}
    with open(out / "metrics.json", "w") as f: json.dump(metrics, f, indent=2, default=str)
    print(f"\nBest: {best} (ROC-AUC: {results[best]['roc_auc']:.4f}) → saved to {out}/")

    # Feature importance
    mdl = results[best]["model"]
    if hasattr(mdl, "feature_importances_"):
        fi = pd.DataFrame({"feature": features, "importance": mdl.feature_importances_})
        fi = fi.sort_values("importance", ascending=False)
        print("\nTop Features:\n" + fi.head(10).to_string(index=False))
        fi.to_csv(out / "feature_importance.csv", index=False)


def main():
    print("=" * 55)
    print("CREDIT RISK SCORING - MODEL TRAINING")
    print("=" * 55)
    df, features, _, _ = load_data()
    print(f"Dataset: {len(df)} | Features: {len(features)} | Default rate: {df['defaulted'].mean():.1%}\n")
    results, scaler, _, _ = train(df, features)
    save(results, scaler, features)

if __name__ == "__main__":
    main()

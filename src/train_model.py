"""
Credit Risk Scoring Model
=========================
Trains and compares logistic regression, random forest and gradient boosting
on the synthetic loan applications (data/loan_applications.csv). The model
with the best 5-fold cross-validated ROC-AUC on the training split is saved
for the Streamlit app.

Run from the repository root: python src/train_model.py
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, classification_report, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURE_COLS, engineer  # noqa: E402

ARTIFACTS = Path("src/artifacts")


def load_data(path: str = "data/loan_applications.csv") -> tuple:
    df = pd.read_csv(path)
    return engineer(df), df["defaulted"], df


def segment_stats(df: pd.DataFrame) -> dict:
    """Default rates for the segments the app's explanations refer to.

    These describe the synthetic data; small groups are noted with their size.
    """
    def pair(mask, label_in, label_out):
        return {
            "label_in": label_in, "label_out": label_out,
            "rate_in": round(float(df.loc[mask, "defaulted"].mean()), 3),
            "rate_out": round(float(df.loc[~mask, "defaulted"].mean()), 3),
            "n_in": int(mask.sum()), "n_out": int((~mask).sum()),
        }

    return {
        "overall_rate": round(float(df["defaulted"].mean()), 3),
        "n_applications": int(len(df)),
        "n_defaults": int(df["defaulted"].sum()),
        "low_score": pair(df["credit_score"] < 600, "with a credit score below 600", "those at 600 or above"),
        "high_dti": pair(df["debt_to_income"] > 0.4, "with debt-to-income above 40%", "those at 40% or below"),
        "delinquent": pair(df["delinquencies_2y"] >= 2, "with 2 or more delinquencies in 2 years", "those with 0 or 1"),
        "low_collateral": pair(df["collateral_coverage"] < 0.5, "with collateral covering under 50% of the loan",
                               "those at 50% or more"),
        "high_ltv": pair(df["loan_to_value"] > 0.8, "with loan-to-value above 80%", "those at 80% or below"),
    }


def build_models() -> dict:
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42
        ),
    }


def capture_at(y_true, y_prob, share: float) -> float:
    """Share of all defaults found in the top `share` of applications by predicted risk."""
    order = np.argsort(-np.asarray(y_prob), kind="stable")
    k = int(round(len(order) * share))
    y = np.asarray(y_true)
    return float(y[order[:k]].sum() / y.sum())


def train(X, y) -> tuple:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, model in build_models().items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        results[name] = {
            "model": model,
            "roc_auc": roc_auc_score(y_test, y_prob),
            "pr_auc": auc(rec, prec),
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "top10_capture": capture_at(y_test, y_prob, 0.10),
            "top20_capture": capture_at(y_test, y_prob, 0.20),
            "report": classification_report(y_test, y_pred, output_dict=True),
            "confusion": confusion_matrix(y_test, y_pred).tolist(),
        }
        r = results[name]
        print(f"{name:20s} | test ROC-AUC {r['roc_auc']:.4f} | PR-AUC {r['pr_auc']:.4f} | "
              f"CV ROC-AUC {r['cv_mean']:.4f} +/- {r['cv_std']:.4f} | "
              f"top 10% {r['top10_capture']:.1%} | top 20% {r['top20_capture']:.1%}")

    return results, X_test, y_test


def feature_importance(model) -> list:
    """Logistic regression: coefficients on standardised features (signed).
    Tree models: impurity-based importances."""
    est = model.named_steps["model"] if isinstance(model, Pipeline) else model
    if hasattr(est, "coef_"):
        values, kind = est.coef_[0], "standardised coefficient"
    else:
        values, kind = est.feature_importances_, "impurity importance"
    order = np.argsort(-np.abs(values))
    return [{"feature": FEATURE_COLS[i], "value": round(float(values[i]), 4), "kind": kind} for i in order]


def save(results, df) -> str:
    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    best = results[best_name]
    print(f"\nSelected: {best_name} (best cross-validated ROC-AUC {best['cv_mean']:.4f}; "
          f"held-out test ROC-AUC {best['roc_auc']:.4f})")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS / "model.pkl", "wb") as f:
        pickle.dump(best["model"], f)
    metrics = {k: {kk: vv for kk, vv in v.items() if kk != "model"} for k, v in results.items()}
    with open(ARTIFACTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    with open(ARTIFACTS / "features.json", "w") as f:
        json.dump(FEATURE_COLS, f)
    info = {
        "selected_model": best_name,
        "selected_by": "highest 5-fold cross-validated ROC-AUC on the training split",
        "test_size": 0.2,
        "random_state": 42,
        "sklearn_version": sklearn.__version__,
        "feature_importance": feature_importance(best["model"]),
        "segments": segment_stats(df),
    }
    with open(ARTIFACTS / "model_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"Saved artifacts to {ARTIFACTS}/")
    print("\nTop 8 features:")
    for row in info["feature_importance"][:8]:
        print(f"  {row['feature']:22s} {row['value']:+.4f}")
    return best_name


def main():
    print("=" * 55)
    print("CREDIT RISK SCORING: MODEL TRAINING")
    print("=" * 55)
    X, y, df = load_data()
    print(f"Dataset: {len(df)} | Features: {len(FEATURE_COLS)} | Default rate: {y.mean():.1%}\n")
    results, _, _ = train(X, y)
    save(results, df)


if __name__ == "__main__":
    main()

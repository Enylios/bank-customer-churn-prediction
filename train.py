"""Train and compare baseline bank customer churn classifiers.

Expected input: data/European_Bank_cleaned.csv
Target: Exited (1 = churned, 0 = retained)

Run:
    python train.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "European_Bank_cleaned.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
TARGET = "Exited"
RANDOM_STATE = 42
TEST_SIZE = 0.20
THRESHOLD = 0.50


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic derived features without using the target."""
    result = frame.copy()
    result["BalanceSalaryRatio"] = (
        result["Balance"] / (result["EstimatedSalary"].abs() + 1.0)
    )
    result["ProductDensity"] = (
        result["NumOfProducts"] / (result["Tenure"] + 1.0)
    )
    result["EngagementProduct"] = (
        result["IsActiveMember"] * result["NumOfProducts"]
    )
    result["AgeTenure"] = result["Age"] * result["Tenure"]
    return result


def build_preprocessor(numeric_columns: list[str], categorical_columns: list[str]):
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Download it and save it as "
            "'data/European_Bank_cleaned.csv'."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Required target column '{TARGET}' is missing.")

    # Remove identifier-like columns; they are not useful predictors here.
    df = df.drop(columns=["RowNumber", "CustomerId", "Surname"], errors="ignore")
    df = df.dropna(subset=[TARGET]).copy()

    if not set(pd.Series(df[TARGET].unique()).dropna()).issubset({0, 1}):
        raise ValueError("Target 'Exited' must contain only 0 and 1.")
    df[TARGET] = df[TARGET].astype(int)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    if y.nunique() != 2:
        raise ValueError("Training requires both target classes (0 and 1).")

    # Validate expected columns used by feature engineering.
    required_for_features = {
        "Balance", "EstimatedSalary", "NumOfProducts",
        "Tenure", "IsActiveMember", "Age",
    }
    missing = required_for_features.difference(X.columns)
    if missing:
        raise ValueError(f"Missing required feature columns: {sorted(missing)}")

    X = add_features(X)
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=10,
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=5,
            class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3,
            random_state=RANDOM_STATE
        ),
    }

    rows = []
    fitted_models = {}

    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessing", build_preprocessor(
                    numeric_columns, categorical_columns
                )),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)

        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= THRESHOLD).astype(int)

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1_Score": f1_score(y_test, predictions, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, probabilities),
        }
        rows.append(metrics)
        fitted_models[name] = pipeline

        print(f"\n{'=' * 60}\n{name}")
        print(pd.Series(metrics).to_string())
        print("\nConfusion matrix:")
        print(confusion_matrix(y_test, predictions))
        print("\nClassification report:")
        print(classification_report(y_test, predictions, zero_division=0))

    comparison = pd.DataFrame(rows).sort_values(
        by="ROC_AUC", ascending=False
    )
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print("\nModel comparison (sorted by ROC-AUC):")
    print(comparison.to_string(index=False))

    best_name = str(comparison.iloc[0]["Model"])
    best_pipeline = fitted_models[best_name]

    # Permutation importance uses the held-out original columns.
    importance = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance_df = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "Importance_Mean": importance.importances_mean,
            "Importance_Std": importance.importances_std,
        }
    ).sort_values("Importance_Mean", ascending=False)
    importance_df.to_csv(REPORT_DIR / "feature_importance.csv", index=False)

    joblib.dump(best_pipeline, MODEL_DIR / "churn_model.joblib")
    metadata = {
        "model_name": best_name,
        "target": TARGET,
        "threshold": THRESHOLD,
        "input_features": X.drop(
            columns=[
                "BalanceSalaryRatio", "ProductDensity",
                "EngagementProduct", "AgeTenure",
            ]
        ).columns.tolist(),
        "engineered_features": [
            "BalanceSalaryRatio", "ProductDensity",
            "EngagementProduct", "AgeTenure",
        ],
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
    }
    with (MODEL_DIR / "model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print(f"\nBest model by held-out ROC-AUC: {best_name}")
    print(f"Saved model to: {MODEL_DIR / 'churn_model.joblib'}")
    print(f"Saved reports to: {REPORT_DIR}")


if __name__ == "__main__":
    main()

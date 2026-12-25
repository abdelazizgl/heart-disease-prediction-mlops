"""
MLOps Pipeline with Prefect (replaces Apache Airflow).
Orchestrates: Ingestion → Preprocessing → Feature Engineering → Training → Evaluation.

Run with:
    pip install prefect
    prefect server start          (in one terminal)
    python pipelines/prefect_pipeline.py   (in another terminal)
"""

import logging
from pathlib import Path

import pandas as pd
import numpy as np
import yaml
import joblib
import mlflow
import mlflow.sklearn
from prefect import flow, task, get_run_logger
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


# ─────────────────────────────────────────
# TASK 1: Ingest Data
# ─────────────────────────────────────────
@task(name="Ingest Raw Data", retries=2, retry_delay_seconds=5)
def ingest_data(raw_path: str = "data/raw/heart.csv") -> pd.DataFrame:
    """Load and validate raw heart disease CSV data."""
    logger = get_run_logger()

    if not Path(raw_path).exists():
        raise FileNotFoundError(
            f"Dataset not found at '{raw_path}'.\n"
            "Download from: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset\n"
            "Place heart.csv in data/raw/"
        )

    df = pd.read_csv(raw_path)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns from '{raw_path}'")

    # Schema validation
    required_cols = {"age", "sex", "cp", "trestbps", "chol", "fbs",
                     "restecg", "thalach", "exang", "oldpeak",
                     "slope", "ca", "thal", "target"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    logger.info(f"Target distribution: {df['target'].value_counts().to_dict()}")
    logger.info(f"Missing values: {df.isnull().sum().sum()}")
    logger.info(f"Duplicates: {df.duplicated().sum()}")

    return df


# ─────────────────────────────────────────
# TASK 2: Preprocess Data
# ─────────────────────────────────────────
@task(name="Preprocess & Clean Data")
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, handle missing values, remove outliers."""
    logger = get_run_logger()

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates()
    logger.info(f"Removed {before - len(df)} duplicates")

    # Handle missing values
    for col in df.select_dtypes(include=np.number).columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # Remove outliers (IQR method) on continuous columns
    continuous = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    before = len(df)
    for col in continuous:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        df = df[(df[col] >= q1 - 1.5 * iqr) & (df[col] <= q3 + 1.5 * iqr)]
    logger.info(f"Removed {before - len(df)} outlier rows")

    # Save cleaned data
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/processed/heart_cleaned.csv", index=False)
    logger.info(f"Cleaned data saved. Final shape: {df.shape}")

    return df


# ─────────────────────────────────────────
# TASK 3: Feature Engineering
# ─────────────────────────────────────────
@task(name="Feature Engineering")
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-informed features for heart disease prediction."""
    logger = get_run_logger()

    df = df.copy()

    # Age risk group (binned)
    df["age_risk_group"] = pd.cut(
        df["age"], bins=[0, 44, 59, 74, 120], labels=[0, 1, 2, 3]
    ).astype(int)

    # Cholesterol / Blood pressure ratio
    df["chol_bp_ratio"] = df["chol"] / df["trestbps"].replace(0, np.nan)
    df["chol_bp_ratio"] = df["chol_bp_ratio"].fillna(df["chol_bp_ratio"].median())

    # Composite heart risk score (0–5)
    df["heart_risk_score"] = (
        (df["thalach"] > 150).astype(int)
        + (df["exang"] == 1).astype(int)
        + (df["oldpeak"] > 2.0).astype(int)
        + (df["cp"] == 0).astype(int)
        + (df["chol"] > 240).astype(int)
    )

    # Max HR as % of age-predicted maximum
    df["max_hr_pct"] = df["thalach"] / (220 - df["age"]).replace(0, np.nan)
    df["max_hr_pct"] = df["max_hr_pct"].fillna(df["max_hr_pct"].median())

    # Save features
    Path("data/features").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/features/heart_features.csv", index=False)
    logger.info(f"Features engineered. Total features: {len(df.columns) - 1}")

    return df


# ─────────────────────────────────────────
# TASK 4: Train & Track Models
# ─────────────────────────────────────────
@task(name="Train Models with MLflow", timeout_seconds=300)
def train_models(df: pd.DataFrame) -> dict:
    """Train 4 classifiers, track all experiments in MLflow, register best model."""
    logger = get_run_logger()

    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment("heart_disease_classification")

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(scaler, "models/scaler.joblib")

    models_to_train = {
        "LogisticRegression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                  random_state=42, eval_metric="logloss"),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=150, max_depth=5,
                                                        learning_rate=0.1, random_state=42),
    }

    results = []

    for name, model in models_to_train.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train_s, y_train)
            y_pred = model.predict(X_val_s)
            y_prob = model.predict_proba(X_val_s)[:, 1] if hasattr(model, "predict_proba") else None

            metrics = {
                "accuracy": round(accuracy_score(y_val, y_pred), 4),
                "precision": round(precision_score(y_val, y_pred, zero_division=0), 4),
                "recall": round(recall_score(y_val, y_pred, zero_division=0), 4),
                "f1_score": round(f1_score(y_val, y_pred, zero_division=0), 4),
                "roc_auc": round(roc_auc_score(y_val, y_prob), 4) if y_prob is not None else 0,
            }

            mlflow.log_params({"model": name})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, artifact_path="model")

            results.append({"name": name, "model": model, "metrics": metrics})
            logger.info(f"{name}: F1={metrics['f1_score']} | AUC={metrics['roc_auc']}")

    # Select best by F1
    best = max(results, key=lambda r: r["metrics"]["f1_score"])
    joblib.dump(best["model"], "models/best_model.joblib")
    logger.info(f"Best model: {best['name']} (F1={best['metrics']['f1_score']})")

    # Print comparison table
    print("\n" + "=" * 70)
    print(f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'AUC':>8}")
    print("=" * 70)
    for r in results:
        m = r["metrics"]
        print(f"{r['name']:<22} {m['accuracy']:>9.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>8.4f} {m['f1_score']:>8.4f} {m['roc_auc']:>8.4f}")
    print("=" * 70)

    return {"best_model": best["name"], "metrics": best["metrics"], "all_results": results}


# ─────────────────────────────────────────
# TASK 5: Evaluate & Validate
# ─────────────────────────────────────────
@task(name="Evaluate Best Model")
def evaluate_model(training_result: dict) -> bool:
    """Validate that best model meets minimum performance thresholds."""
    logger = get_run_logger()

    metrics = training_result["metrics"]
    thresholds = {"f1_score": 0.75, "accuracy": 0.75, "roc_auc": 0.80}

    passed = True
    for metric, threshold in thresholds.items():
        value = metrics.get(metric, 0)
        status = "✅ PASS" if value >= threshold else "❌ FAIL"
        logger.info(f"{status} | {metric}: {value:.4f} (threshold: {threshold})")
        if value < threshold:
            passed = False

    if not passed:
        logger.warning("Model did not meet all thresholds — consider retraining.")
    else:
        logger.info("All thresholds passed. Model is ready for deployment.")

    return passed


# ─────────────────────────────────────────
# MAIN FLOW
# ─────────────────────────────────────────
@flow(
    name="Heart Disease MLOps Pipeline",
    description="End-to-end MLOps: Ingest → Preprocess → Features → Train → Evaluate",
)
def heart_disease_pipeline(raw_data_path: str = "data/raw/heart.csv") -> dict:
    """Full MLOps pipeline for heart disease classification.

    Args:
        raw_data_path: Path to the raw heart.csv dataset.

    Returns:
        Dictionary with best model name and metrics.
    """
    # Run all tasks in sequence
    raw_df = ingest_data(raw_data_path)
    clean_df = preprocess_data(raw_df)
    feature_df = engineer_features(clean_df)
    training_result = train_models(feature_df)
    passed = evaluate_model(training_result)

    return {
        "status": "SUCCESS" if passed else "WARNING",
        "best_model": training_result["best_model"],
        "metrics": training_result["metrics"],
    }


if __name__ == "__main__":
    result = heart_disease_pipeline()
    print(f"\n🎉 Pipeline Complete!")
    print(f"Status     : {result['status']}")
    print(f"Best Model : {result['best_model']}")
    print(f"F1 Score   : {result['metrics']['f1_score']}")
    print(f"AUC        : {result['metrics']['roc_auc']}")

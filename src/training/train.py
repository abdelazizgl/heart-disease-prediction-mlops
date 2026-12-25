"""
Model Training Module with MLflow Experiment Tracking.

Trains multiple classifiers, tracks experiments in MLflow,
performs hyperparameter search, and registers the best model.

Google Style docstrings. PEP 8 compliant. Fully type-hinted.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load YAML configuration.

    Args:
        config_path: Path to config file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_model(name: str, params: Dict[str, Any]) -> Any:
    """Instantiate a scikit-learn compatible model by name.

    Args:
        name: Model class name string.
        params: Hyperparameter dictionary for the model.

    Returns:
        Instantiated model object.

    Raises:
        ValueError: If model name is not recognized.
    """
    model_map = {
        "LogisticRegression": LogisticRegression,
        "RandomForest": RandomForestClassifier,
        "XGBoost": XGBClassifier,
        "GradientBoosting": GradientBoostingClassifier,
    }
    if name not in model_map:
        raise ValueError(f"Unknown model '{name}'. Available: {list(model_map.keys())}")
    return model_map[name](**params)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute classification evaluation metrics.

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels.
        y_prob: Predicted probabilities for positive class (optional).

    Returns:
        Dictionary with accuracy, precision, recall, f1, and optionally roc_auc.
    """
    metrics: Dict[str, float] = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4),
    }
    if y_prob is not None:
        metrics["roc_auc"] = round(roc_auc_score(y_true, y_prob), 4)
    return metrics


def train_single_model(
    model_name: str,
    params: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    experiment_name: str,
) -> Tuple[Any, Dict[str, float], str]:
    """Train a single model and log everything to MLflow.

    Args:
        model_name: Display name for the model.
        params: Model hyperparameters.
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.
        experiment_name: MLflow experiment name.

    Returns:
        Tuple of (trained_model, metrics_dict, mlflow_run_id).
    """
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=model_name) as run:
        logger.info(f"Training {model_name}...")

        model = get_model(model_name, params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        y_prob = (
            model.predict_proba(X_val)[:, 1]
            if hasattr(model, "predict_proba")
            else None
        )

        metrics = compute_metrics(y_val.values, y_pred, y_prob)

        # Cross-validation score on training data
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")
        metrics["cv_f1_mean"] = round(cv_scores.mean(), 4)
        metrics["cv_f1_std"] = round(cv_scores.std(), 4)

        # Log to MLflow
        mlflow.log_params(params)
        mlflow.log_params({"model_name": model_name})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model, name="model", serialization_format="cloudpickle"
        )

        run_id = run.info.run_id
        logger.info(
            f"{model_name} | Val F1: {metrics['f1_score']} | AUC: {metrics.get('roc_auc', 'N/A')}"
        )

    return model, metrics, run_id


def select_best_model(
    results: List[Dict[str, Any]],
    metric: str = "f1_score",
) -> Dict[str, Any]:
    """Select the best model based on a target metric.

    Args:
        results: List of result dicts with keys 'model_name', 'metrics', 'model', 'run_id'.
        metric: Metric name to optimize (higher is better).

    Returns:
        Result dictionary for the best model.
    """
    best = max(results, key=lambda r: r["metrics"].get(metric, 0))
    logger.info(
        f"Best model: {best['model_name']} with {metric}={best['metrics'][metric]:.4f}"
    )
    return best


def register_best_model(
    best_result: Dict[str, Any],
    registered_model_name: str,
) -> None:
    """Register the best model in MLflow Model Registry.

    Args:
        best_result: Result dict containing 'run_id' and 'model_name'.
        registered_model_name: Name for the registered model.
    """
    run_id = best_result["run_id"]
    model_uri = f"runs:/{run_id}/model"

    mlflow.register_model(model_uri=model_uri, name=registered_model_name)
    logger.info(
        f"Registered '{best_result['model_name']}' as '{registered_model_name}'"
    )


def save_best_model(model: Any, save_dir: str = "models/") -> str:
    """Persist the best model as a joblib file.

    Args:
        model: Trained sklearn-compatible model.
        save_dir: Directory to save the model.

    Returns:
        Path to the saved model file.
    """
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "best_model.joblib")
    joblib.dump(model, path)
    logger.info(f"Best model saved to '{path}'")
    return path


def run_training(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Execute the full multi-model training pipeline.

    Args:
        config_path: Path to YAML configuration.

    Returns:
        Dictionary with best model, metrics, and run metadata.
    """
    config = load_config(config_path)
    features_path = config["paths"]["features_data"]
    data_cfg = config["data"]
    mlflow_cfg = config["mlflow"]
    models_cfg = config["models"]["experiments"]

    mlflow.set_tracking_uri(config["paths"]["mlflow_tracking_uri"])

    logger.info("=== Starting Model Training ===")

    df = pd.read_csv(features_path)
    target = data_cfg["target_column"]
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
        stratify=y,
    )

    # The API loads this scaler, so it has to match the features used here
    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
    )
    X_val = pd.DataFrame(scaler.transform(X_val), columns=X.columns, index=X_val.index)
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.joblib")

    results = []
    for model_cfg in models_cfg:
        model, metrics, run_id = train_single_model(
            model_name=model_cfg["name"],
            params=model_cfg["params"],
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            experiment_name=mlflow_cfg["experiment_name"],
        )
        results.append(
            {
                "model_name": model_cfg["name"],
                "model": model,
                "metrics": metrics,
                "run_id": run_id,
            }
        )

    best = select_best_model(results, metric=mlflow_cfg["metric_to_optimize"])
    save_best_model(best["model"])
    register_best_model(best, mlflow_cfg["registered_model_name"])

    # Print comparison table
    print("\n" + "=" * 65)
    print(
        f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'AUC':>8}"
    )
    print("=" * 65)
    for r in results:
        m = r["metrics"]
        print(
            f"{r['model_name']:<22} {m['accuracy']:>9.4f} "
            f"{m['precision']:>10.4f} {m['recall']:>8.4f} "
            f"{m['f1_score']:>8.4f} {m.get('roc_auc', 0):>8.4f}"
        )
    print("=" * 65)

    logger.info("=== Training Complete ===")
    return best


if __name__ == "__main__":
    run_training()

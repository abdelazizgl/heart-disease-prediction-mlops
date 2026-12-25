"""
Feature Engineering Module.

Creates domain-informed features for the heart disease dataset,
including risk scores, binned ages, and interaction terms.

Google Style docstrings. PEP 8 compliant. Fully type-hinted.
"""

import logging
import os
from typing import List

import numpy as np
import pandas as pd
import yaml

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


def create_age_risk_group(df: pd.DataFrame) -> pd.DataFrame:
    """Bin patient age into clinical risk groups.

    Age groups based on cardiovascular risk literature:
    - Young (< 45): lower baseline risk
    - Middle (45-59): moderate risk
    - Senior (60-74): elevated risk
    - Elderly (75+): high risk

    Args:
        df: DataFrame with 'age' column.

    Returns:
        DataFrame with new 'age_risk_group' column.
    """
    bins = [0, 44, 59, 74, 120]
    labels = [0, 1, 2, 3]  # ordinal encoding for ML
    df = df.copy()
    df["age_risk_group"] = pd.cut(
        df["age"], bins=bins, labels=labels, right=True
    ).astype(int)
    logger.info("Created 'age_risk_group' feature.")
    return df


def create_chol_bp_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Create cholesterol-to-blood-pressure ratio feature.

    A high ratio may indicate combined cardiovascular risk.

    Args:
        df: DataFrame with 'chol' and 'trestbps' columns.

    Returns:
        DataFrame with 'chol_bp_ratio' column added.
    """
    df = df.copy()
    # Avoid division by zero
    df["chol_bp_ratio"] = df["chol"] / df["trestbps"].replace(0, np.nan)
    df["chol_bp_ratio"] = df["chol_bp_ratio"].fillna(df["chol_bp_ratio"].median())
    logger.info("Created 'chol_bp_ratio' feature.")
    return df


def create_heart_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a composite heart risk score from multiple indicators.

    The score is a weighted sum of normalized risk factors:
    - High heart rate (thalach > 150): +1
    - Exercise-induced angina (exang == 1): +1
    - ST depression (oldpeak > 2): +1
    - Chest pain type 0 (asymptomatic): +1
    - High cholesterol (chol > 240): +1

    Args:
        df: DataFrame with relevant clinical columns.

    Returns:
        DataFrame with 'heart_risk_score' column added (0-5 scale).
    """
    df = df.copy()
    score = (
        (df["thalach"] > 150).astype(int)
        + (df["exang"] == 1).astype(int)
        + (df["oldpeak"] > 2.0).astype(int)
        + (df["cp"] == 0).astype(int)
        + (df["chol"] > 240).astype(int)
    )
    df["heart_risk_score"] = score
    logger.info("Created 'heart_risk_score' feature (range 0–5).")
    return df


def create_max_hr_pct(df: pd.DataFrame) -> pd.DataFrame:
    """Create max heart rate as percentage of age-predicted maximum.

    Age-predicted max HR = 220 - age (Tanaka formula approximation).
    Values > 1.0 may indicate abnormal response.

    Args:
        df: DataFrame with 'thalach' and 'age' columns.

    Returns:
        DataFrame with 'max_hr_pct' column added.
    """
    df = df.copy()
    predicted_max = 220 - df["age"]
    df["max_hr_pct"] = df["thalach"] / predicted_max.replace(0, np.nan)
    df["max_hr_pct"] = df["max_hr_pct"].fillna(df["max_hr_pct"].median())
    logger.info("Created 'max_hr_pct' feature.")
    return df


def run_feature_engineering(config_path: str = "config/config.yaml") -> pd.DataFrame:
    """Execute the full feature engineering pipeline.

    Reads cleaned data, applies all feature transformations,
    and saves the enriched feature set.

    Args:
        config_path: Path to YAML configuration.

    Returns:
        DataFrame with all engineered features.
    """
    config = load_config(config_path)
    processed_path = config["paths"]["processed_data"]
    features_path = config["paths"]["features_data"]

    logger.info("=== Starting Feature Engineering ===")

    df = pd.read_csv(processed_path)

    df = create_age_risk_group(df)
    df = create_chol_bp_ratio(df)
    df = create_heart_risk_score(df)
    df = create_max_hr_pct(df)

    os.makedirs(os.path.dirname(features_path), exist_ok=True)
    df.to_csv(features_path, index=False)
    logger.info(f"Feature-engineered data saved to '{features_path}'")
    logger.info(f"Total features: {len(df.columns) - 1} (excluding target)")

    logger.info("=== Feature Engineering Complete ===")
    return df


if __name__ == "__main__":
    run_feature_engineering()

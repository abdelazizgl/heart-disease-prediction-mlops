"""
Data Preprocessing Module.

Handles missing values, outlier removal, type casting,
duplicate removal, and feature scaling for the heart disease dataset.

Google Style docstrings. PEP 8 compliant. Type-hinted throughout.
"""

import logging
import os
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load project YAML configuration.

    Args:
        config_path: Path to config file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows from the DataFrame.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with duplicates removed.
    """
    n_before = len(df)
    df = df.drop_duplicates()
    n_removed = n_before - len(df)
    logger.info(f"Removed {n_removed} duplicate rows. Remaining: {len(df)}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values using median for numeric and mode for categorical.

    Args:
        df: DataFrame with potential missing values.

    Returns:
        DataFrame with missing values imputed.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info(f"Imputed '{col}' with median={median_val:.2f}")

    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            logger.info(f"Imputed '{col}' with mode={mode_val}")

    logger.info(f"Missing values after imputation: {df.isnull().sum().sum()}")
    return df


def remove_outliers_iqr(
    df: pd.DataFrame,
    columns: List[str],
    factor: float = 1.5,
) -> pd.DataFrame:
    """Remove outliers using the IQR method.

    Rows where a value falls outside [Q1 - factor*IQR, Q3 + factor*IQR]
    are dropped for the specified columns.

    Args:
        df: Input DataFrame.
        columns: List of numeric columns to check.
        factor: IQR multiplier for bounds. Default is 1.5.

    Returns:
        DataFrame with outliers removed.
    """
    n_before = len(df)
    for col in columns:
        if col in df.columns:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - factor * iqr
            upper = q3 + factor * iqr
            df = df[(df[col] >= lower) & (df[col] <= upper)]

    n_removed = n_before - len(df)
    logger.info(
        f"Removed {n_removed} outlier rows using IQR method. Remaining: {len(df)}"
    )
    return df


def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure correct data types for all columns.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with corrected types.
    """
    int_columns = [
        "sex",
        "cp",
        "fbs",
        "restecg",
        "exang",
        "slope",
        "ca",
        "thal",
        "target",
    ]
    float_columns = ["age", "trestbps", "chol", "thalach", "oldpeak"]

    for col in int_columns:
        if col in df.columns:
            df[col] = df[col].astype(int)

    for col in float_columns:
        if col in df.columns:
            df[col] = df[col].astype(float)

    logger.info("Data types cast successfully.")
    return df


def split_data(
    df: pd.DataFrame,
    target_col: str = "target",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    stratify: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split data into stratified train/validation/test sets.

    Args:
        df: Full preprocessed DataFrame.
        target_col: Name of the target column.
        test_size: Proportion of data for test set.
        val_size: Proportion of training data for validation.
        random_state: Random seed for reproducibility.
        stratify: Whether to stratify splits by target.

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test).

    Raises:
        ValueError: If target column is not in DataFrame.
    """
    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    X = df.drop(columns=[target_col])
    y = df[target_col]

    strat = y if stratify else None

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat
    )

    strat_val = y_temp if stratify else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_size / (1 - test_size),
        random_state=random_state,
        stratify=strat_val,
    )

    logger.info(
        f"Split sizes — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}"
    )
    logger.info(f"Train target balance: {y_train.value_counts().to_dict()}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler_type: str = "StandardScaler",
    save_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit a scaler on training data and transform all splits.

    Scaler is fit ONLY on training data to prevent data leakage.

    Args:
        X_train: Training features.
        X_val: Validation features.
        X_test: Test features.
        scaler_type: Type of scaler ('StandardScaler' or 'MinMaxScaler').
        save_path: Optional path to save the fitted scaler.

    Returns:
        Tuple of (X_train_scaled, X_val_scaled, X_test_scaled) as DataFrames.
    """
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    scaler = StandardScaler() if scaler_type == "StandardScaler" else MinMaxScaler()
    scaler.fit(X_train[numeric_cols])

    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    X_train[numeric_cols] = scaler.transform(X_train[numeric_cols])
    X_val[numeric_cols] = scaler.transform(X_val[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(scaler, save_path)
        logger.info(f"Scaler saved to '{save_path}'")

    logger.info(f"Features scaled using {scaler_type}.")
    return X_train, X_val, X_test


def run_preprocessing(config_path: str = "config/config.yaml") -> dict:
    """Execute the full preprocessing pipeline.

    Args:
        config_path: Path to YAML configuration.

    Returns:
        Dictionary containing all data splits and metadata.
    """
    config = load_config(config_path)

    raw_path = config["paths"]["raw_data"]
    processed_path = config["paths"]["processed_data"]
    data_cfg = config["data"]
    prep_cfg = config["preprocessing"]
    feat_cfg = config["features"]

    logger.info("=== Starting Preprocessing ===")

    df = pd.read_csv(raw_path)
    df = remove_duplicates(df)
    # In the Kaggle file 1 means healthy, so flip it to get 1 = heart disease
    df["target"] = 1 - df["target"]
    df = handle_missing_values(df)
    df = cast_types(df)

    if prep_cfg["handle_outliers"] and prep_cfg["outlier_method"] == "iqr":
        df = remove_outliers_iqr(df, feat_cfg["numeric_features"])

    # Save cleaned data
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)
    logger.info(f"Cleaned data saved to '{processed_path}'")

    # Split
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df,
        target_col=data_cfg["target_column"],
        test_size=data_cfg["test_size"],
        val_size=data_cfg["val_size"],
        random_state=data_cfg["random_state"],
        stratify=data_cfg["stratify"],
    )

    # Scale
    if prep_cfg["scale_features"]:
        X_train, X_val, X_test = scale_features(
            X_train,
            X_val,
            X_test,
            scaler_type=prep_cfg["scaler"],
            save_path="models/scaler.joblib",
        )

    logger.info("=== Preprocessing Complete ===")

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


if __name__ == "__main__":
    run_preprocessing()

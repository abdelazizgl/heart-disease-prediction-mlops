"""
Data Ingestion Module.

Loads raw heart disease data from CSV source, performs initial
schema validation, and saves a copy with metadata.

Google Style docstrings throughout.
"""

import logging
import os
from typing import Optional

import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary containing configuration parameters.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_raw_data(filepath: str) -> pd.DataFrame:
    """Load raw CSV data into a pandas DataFrame.

    Args:
        filepath: Path to the raw CSV file.

    Returns:
        DataFrame containing raw heart disease records.

    Raises:
        FileNotFoundError: If the CSV file is not found.
        ValueError: If the DataFrame is empty after loading.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Raw data not found at '{filepath}'. "
            "Please download heart.csv from Kaggle and place it in data/raw/"
        )

    df = pd.read_csv(filepath)

    if df.empty:
        raise ValueError(f"Loaded DataFrame from '{filepath}' is empty.")

    logger.info(
        f"Loaded {len(df)} rows and {len(df.columns)} columns from '{filepath}'"
    )
    return df


def validate_schema(df: pd.DataFrame) -> bool:
    """Validate that the DataFrame contains the expected columns.

    Args:
        df: Input DataFrame to validate.

    Returns:
        True if schema is valid.

    Raises:
        ValueError: If required columns are missing.
    """
    expected_columns = {
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
        "target",
    }
    actual_columns = set(df.columns)
    missing = expected_columns - actual_columns

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    logger.info("Schema validation passed. All required columns present.")
    return True


def log_data_summary(df: pd.DataFrame) -> None:
    """Log basic statistics and data quality metrics.

    Args:
        df: DataFrame to summarize.
    """
    logger.info(f"Shape: {df.shape}")
    logger.info(f"Target distribution:\n{df['target'].value_counts().to_dict()}")
    logger.info(f"Missing values per column:\n{df.isnull().sum().to_dict()}")
    logger.info(f"Duplicate rows: {df.duplicated().sum()}")
    logger.info(f"Data types:\n{df.dtypes.to_dict()}")


def save_ingested_data(
    df: pd.DataFrame,
    output_path: str,
    source_path: Optional[str] = None,
) -> None:
    """Save the ingested DataFrame and optionally copy source metadata.

    Args:
        df: DataFrame to save.
        output_path: Destination path for processed CSV.
        source_path: Original source file path for backup.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Ingested data saved to '{output_path}'")


def run_ingestion(config_path: str = "config/config.yaml") -> pd.DataFrame:
    """Execute the full ingestion pipeline.

    Loads raw data, validates schema, logs summary, and saves output.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Validated raw DataFrame.
    """
    config = load_config(config_path)
    raw_path = config["paths"]["raw_data"]
    processed_path = config["paths"]["processed_data"]

    logger.info("=== Starting Data Ingestion ===")

    df = load_raw_data(raw_path)
    validate_schema(df)
    log_data_summary(df)

    # Save a raw copy before any preprocessing
    raw_backup = processed_path.replace("processed", "raw_backup")
    save_ingested_data(df, raw_backup)

    logger.info("=== Ingestion Complete ===")
    return df


if __name__ == "__main__":
    run_ingestion()

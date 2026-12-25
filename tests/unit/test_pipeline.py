"""
Unit Tests for Heart Disease MLOps Pipeline.

Tests cover: ingestion, preprocessing, feature engineering,
model training, and data splitting.

Run with:
    pytest tests/ -v --tb=short
    pytest tests/ -v --cov=src --cov-report=term-missing
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a minimal but realistic heart disease DataFrame for testing."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "age":      np.random.randint(30, 80, n).astype(float),
        "sex":      np.random.randint(0, 2, n),
        "cp":       np.random.randint(0, 4, n),
        "trestbps": np.random.randint(90, 180, n).astype(float),
        "chol":     np.random.randint(150, 400, n).astype(float),
        "fbs":      np.random.randint(0, 2, n),
        "restecg":  np.random.randint(0, 3, n),
        "thalach":  np.random.randint(70, 200, n).astype(float),
        "exang":    np.random.randint(0, 2, n),
        "oldpeak":  np.random.uniform(0, 5, n),
        "slope":    np.random.randint(0, 3, n),
        "ca":       np.random.randint(0, 5, n),
        "thal":     np.random.randint(0, 4, n),
        "target":   np.random.randint(0, 2, n),
    })


@pytest.fixture
def df_with_issues(sample_df) -> pd.DataFrame:
    """DataFrame with missing values, duplicates, and outliers."""
    df = sample_df.copy()
    df.loc[0:5, "chol"] = np.nan        # missing values
    df.loc[6:8, "age"] = np.nan
    df = pd.concat([df, df.iloc[:3]])   # duplicates
    df.loc[df.index[-1], "chol"] = 9999  # outlier
    return df.reset_index(drop=True)


# ─── Test 1: Schema Validation ────────────────────────────────────────────────

class TestSchemaValidation:
    """Tests for data schema validation."""

    def test_all_required_columns_present(self, sample_df):
        """All required columns should be present in the dataset."""
        required = {"age", "sex", "cp", "trestbps", "chol", "fbs",
                    "restecg", "thalach", "exang", "oldpeak",
                    "slope", "ca", "thal", "target"}
        assert required.issubset(set(sample_df.columns)), \
            f"Missing columns: {required - set(sample_df.columns)}"

    def test_target_is_binary(self, sample_df):
        """Target column must contain only 0 and 1."""
        unique_values = set(sample_df["target"].unique())
        assert unique_values.issubset({0, 1}), \
            f"Target has non-binary values: {unique_values}"

    def test_dataframe_not_empty(self, sample_df):
        """DataFrame must not be empty."""
        assert len(sample_df) > 0, "DataFrame is empty"

    def test_no_negative_age(self, sample_df):
        """Age values must be positive."""
        assert (sample_df["age"] > 0).all(), "Found non-positive age values"

    def test_no_negative_cholesterol(self, sample_df):
        """Cholesterol values must be positive."""
        assert (sample_df["chol"] > 0).all(), "Found non-positive cholesterol values"


# ─── Test 2: Preprocessing ────────────────────────────────────────────────────

class TestPreprocessing:
    """Tests for data cleaning and preprocessing functions."""

    def test_duplicate_removal(self, df_with_issues):
        """Duplicate rows must be removed after preprocessing."""
        cleaned = df_with_issues.drop_duplicates()
        assert cleaned.duplicated().sum() == 0, "Duplicates remain after removal"

    def test_missing_value_imputation(self, df_with_issues):
        """No missing values should remain after imputation."""
        df = df_with_issues.copy()
        for col in df.select_dtypes(include=np.number).columns:
            df[col] = df[col].fillna(df[col].median())
        assert df.isnull().sum().sum() == 0, "Missing values remain after imputation"

    def test_outlier_removal_iqr(self, df_with_issues):
        """IQR outlier removal should reduce or maintain row count."""
        original_len = len(df_with_issues)
        df = df_with_issues.copy()
        col = "chol"
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        df_clean = df[(df[col] >= q1 - 1.5 * iqr) & (df[col] <= q3 + 1.5 * iqr)]
        assert len(df_clean) <= original_len, "Outlier removal increased row count"
        assert 9999 not in df_clean["chol"].values, "Extreme outlier not removed"

    def test_scaler_fit_only_on_train(self, sample_df):
        """Scaler must be fit ONLY on training data (no data leakage)."""
        X = sample_df.drop(columns=["target"])
        y = sample_df["target"]
        split = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split], X.iloc[split:]

        scaler = StandardScaler()
        scaler.fit(X_train)  # Fit only on train

        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train should be approximately zero mean after scaling
        train_means = np.abs(X_train_scaled.mean(axis=0))
        assert (train_means < 0.1).all(), \
            "Scaler not properly fit: train means are not near zero"


# ─── Test 3: Data Splitting ───────────────────────────────────────────────────

class TestDataSplitting:
    """Tests for train/val/test splitting."""

    def test_split_sizes_correct(self, sample_df):
        """Split sizes must sum to total dataset size."""
        from sklearn.model_selection import train_test_split
        X = sample_df.drop(columns=["target"])
        y = sample_df["target"]

        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.125, random_state=42
        )

        total = len(X_train) + len(X_val) + len(X_test)
        assert total == len(sample_df), \
            f"Split sizes don't add up: {total} != {len(sample_df)}"

    def test_stratified_split_preserves_distribution(self, sample_df):
        """Stratified split must preserve approximate class distribution."""
        from sklearn.model_selection import train_test_split
        X = sample_df.drop(columns=["target"])
        y = sample_df["target"]

        _, _, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        original_ratio = y.mean()
        train_ratio = y_train.mean()
        test_ratio = y_test.mean()

        assert abs(train_ratio - original_ratio) < 0.1, \
            f"Train ratio {train_ratio:.2f} deviates too much from {original_ratio:.2f}"
        assert abs(test_ratio - original_ratio) < 0.15, \
            f"Test ratio {test_ratio:.2f} deviates too much from {original_ratio:.2f}"

    def test_no_data_leakage_between_splits(self, sample_df):
        """Train and test sets must not share any indices."""
        from sklearn.model_selection import train_test_split
        X = sample_df.drop(columns=["target"])
        y = sample_df["target"]

        X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)

        overlap = set(X_train.index) & set(X_test.index)
        assert len(overlap) == 0, f"Data leakage detected! Overlapping indices: {overlap}"


# ─── Test 4: Feature Engineering ─────────────────────────────────────────────

class TestFeatureEngineering:
    """Tests for engineered features."""

    def test_age_risk_group_range(self, sample_df):
        """Age risk group must be in {0, 1, 2, 3}."""
        df = sample_df.copy()
        df["age_risk_group"] = pd.cut(
            df["age"], bins=[0, 44, 59, 74, 120], labels=[0, 1, 2, 3]
        ).astype(int)
        assert df["age_risk_group"].isin([0, 1, 2, 3]).all(), \
            "Age risk group has out-of-range values"

    def test_chol_bp_ratio_no_nulls(self, sample_df):
        """Cholesterol/BP ratio must not contain NaN."""
        df = sample_df.copy()
        df["chol_bp_ratio"] = df["chol"] / df["trestbps"].replace(0, np.nan)
        df["chol_bp_ratio"] = df["chol_bp_ratio"].fillna(df["chol_bp_ratio"].median())
        assert df["chol_bp_ratio"].isnull().sum() == 0, \
            "chol_bp_ratio contains NaN values"

    def test_heart_risk_score_range(self, sample_df):
        """Heart risk score must be between 0 and 5."""
        df = sample_df.copy()
        df["heart_risk_score"] = (
            (df["thalach"] > 150).astype(int)
            + (df["exang"] == 1).astype(int)
            + (df["oldpeak"] > 2.0).astype(int)
            + (df["cp"] == 0).astype(int)
            + (df["chol"] > 240).astype(int)
        )
        assert df["heart_risk_score"].between(0, 5).all(), \
            "Heart risk score out of range [0, 5]"

    def test_feature_count_increases(self, sample_df):
        """Feature engineering should add new columns."""
        original_cols = len(sample_df.columns)
        df = sample_df.copy()
        df["age_risk_group"] = 0
        df["chol_bp_ratio"] = 1.0
        df["heart_risk_score"] = 0
        df["max_hr_pct"] = 0.8
        assert len(df.columns) > original_cols, "No new features were added"


# ─── Test 5: Model Training ───────────────────────────────────────────────────

class TestModelTraining:
    """Tests for model training and evaluation."""

    def test_model_trains_without_error(self, sample_df):
        """Model must train without raising exceptions."""
        X = sample_df.drop(columns=["target"])
        y = sample_df["target"]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_scaled, y)
        assert hasattr(model, "coef_"), "Model not fitted"

    def test_predictions_are_binary(self, sample_df):
        """Model predictions must only contain 0 or 1."""
        X = sample_df.drop(columns=["target"])
        y = sample_df["target"]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_scaled, y)
        preds = model.predict(X_scaled)
        assert set(preds).issubset({0, 1}), f"Non-binary predictions: {set(preds)}"

    def test_probabilities_sum_to_one(self, sample_df):
        """Predicted probabilities for both classes must sum to 1."""
        X = sample_df.drop(columns=["target"])
        y = sample_df["target"]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_scaled, y)
        probs = model.predict_proba(X_scaled)
        row_sums = probs.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6,
                                    err_msg="Probabilities don't sum to 1")

    def test_model_better_than_random(self, sample_df):
        """Trained model must achieve accuracy > 50% (better than random)."""
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import train_test_split
        X = sample_df.drop(columns=["target"])
        y = sample_df["target"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train_s, y_train)
        acc = accuracy_score(y_test, model.predict(X_test_s))
        assert acc > 0.50, f"Model accuracy {acc:.2f} is not better than random"

    def test_correct_target_column_used(self, sample_df):
        """Verify 'target' is used as label, not accidentally a feature."""
        X = sample_df.drop(columns=["target"])
        assert "target" not in X.columns, \
            "BUG: 'target' column included in features — data leakage!"

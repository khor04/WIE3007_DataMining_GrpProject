"""Shared data preparation, evaluation, and result helpers.

Members 3, 4, and 5 use these functions so every model receives the same
train/test rows, feature definitions, metrics, and saved-result format.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "complaints_features.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42
TEST_SIZE = 0.20
TARGET_COLUMN = "escalation_status"
ID_COLUMN = "complaint_id"
TEXT_COLUMN = "complaint_text"

CATEGORICAL_FEATURES = [
    "customer_type",
    "communication_channel",
    "complaint_category",
    "product_type",
    "sentiment",
    "llm_complaint_category",
]

NUMERICAL_FEATURES = [
    "customer_tenure_months",
    "previous_complaints",
    "previous_escalations",
    "purchase_value",
    "days_since_purchase",
    "urgency_level",
    "severity_level",
    "frustration_level",
]

MODEL_NAMES = {
    "Decision Tree",
    "Random Forest",
    "XGBoost",
    "MLP",
    "Logistic Regression",
}


# fixed 80:20 stratified split with seed 42
def load_and_split_data(data_path=DATA_PATH):
    """Load the frozen dataset and return the shared stratified 80:20 split.

    ``complaint_id`` is returned separately for result matching, while
    ``complaint_text`` and the target are excluded from model inputs.
    """
    data = pd.read_csv(data_path)
    model_features = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
    required_columns = {ID_COLUMN, TEXT_COLUMN, TARGET_COLUMN, *model_features}
    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {sorted(missing_columns)}")
    if any(column.startswith("hidden_") for column in data.columns):
        raise ValueError("Hidden simulation columns must not be used for modelling")
    if data[ID_COLUMN].duplicated().any():
        raise ValueError("complaint_id must be unique")
    if data[list(required_columns)].isna().any().any():
        raise ValueError("The frozen modelling dataset contains missing values")
    if not set(data[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("escalation_status must contain only 0 and 1")
    if (data["previous_escalations"] > data["previous_complaints"]).any():
        raise ValueError("previous_escalations cannot exceed previous_complaints")

    for column in ["urgency_level", "severity_level", "frustration_level"]:
        if not data[column].between(1, 5).all():
            raise ValueError(f"{column} must contain values from 1 to 5")

    X = data[model_features].copy()
    y = data[TARGET_COLUMN].copy()
    complaint_ids = data[ID_COLUMN].copy()

    return train_test_split(
        X,
        y,
        complaint_ids,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )


def build_preprocessor(scale_numeric=False):
    """Return an unfitted shared preprocessor for use inside a model pipeline.

    Tree models use ``scale_numeric=False``. MLP and Logistic Regression use
    ``scale_numeric=True``. Keeping this transformer inside each model pipeline
    prevents preprocessing leakage during cross-validation.
    """
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    numerical_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numerical_steps.append(("scaler", StandardScaler()))
    numerical_pipeline = Pipeline(steps=numerical_steps)

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ]
    )


def evaluate_model(y_test, y_pred, y_proba):
    """Return the five metrics required."""
    y_test = np.asarray(y_test).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    y_proba = np.asarray(y_proba).reshape(-1)

    if not (len(y_test) == len(y_pred) == len(y_proba)):
        raise ValueError("y_test, y_pred, and y_proba must have equal lengths")

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def save_results(results, results_dir=RESULTS_DIR):
    """Validate and save one model's predictions as ``results/<model>.pkl``."""
    required_keys = {"model_name", "test_ids", "y_test", "y_pred", "y_proba"}
    missing_keys = required_keys.difference(results)
    if missing_keys:
        raise ValueError(f"Results are missing keys: {sorted(missing_keys)}")

    model_name = results["model_name"]
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"model_name must be one of {sorted(MODEL_NAMES)}, got {model_name!r}"
        )

    saved_results = dict(results)
    for key in ["test_ids", "y_test", "y_pred", "y_proba"]:
        saved_results[key] = np.asarray(saved_results[key]).reshape(-1)

    lengths = {len(saved_results[key]) for key in required_keys - {"model_name"}}
    if len(lengths) != 1:
        raise ValueError("All saved result arrays must have the same length")
    if len(np.unique(saved_results["test_ids"])) != len(saved_results["test_ids"]):
        raise ValueError("test_ids must be unique")
    if not set(np.unique(saved_results["y_test"])).issubset({0, 1}):
        raise ValueError("y_test must contain only 0 and 1")
    if not set(np.unique(saved_results["y_pred"])).issubset({0, 1}):
        raise ValueError("y_pred must contain only 0 and 1")
    if not np.logical_and(
        saved_results["y_proba"] >= 0, saved_results["y_proba"] <= 1
    ).all():
        raise ValueError("y_proba must contain probabilities between 0 and 1")

    saved_results.setdefault("best_params", None)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / f"{model_name}.pkl"
    joblib.dump(saved_results, output_path)
    return output_path


def load_results(model_name, results_dir=RESULTS_DIR):
    """Load one model's saved result."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model name: {model_name!r}")

    result_path = Path(results_dir) / f"{model_name}.pkl"
    if not result_path.is_file():
        raise FileNotFoundError(f"Result file not found: {result_path}")
    return joblib.load(result_path)

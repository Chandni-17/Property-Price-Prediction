"""Reusable model and dataset utilities for the property-price project.

The training sequence intentionally reproduces the notebook baseline. In
particular, bedroom imputation and categorical encoding happen before the
train-test split, so the baseline retains the notebook's preprocessing
leakage for academic comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split


DATA_FILE_NAME = "Data_file.csv"
TARGET_COLUMN = "median_house_value"
CATEGORICAL_COLUMN = "ocean_proximity"
SIMPLE_FEATURE = "median_income"

NUMERIC_INPUT_COLUMNS = (
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
)
INTEGER_INPUT_COLUMNS = frozenset(
    {
        "housing_median_age",
        "total_rooms",
        "total_bedrooms",
        "population",
        "households",
    }
)
REQUIRED_COLUMNS = (
    *NUMERIC_INPUT_COLUMNS,
    TARGET_COLUMN,
    CATEGORICAL_COLUMN,
)
MULTIPLE_INPUT_COLUMNS = (*NUMERIC_INPUT_COLUMNS, CATEGORICAL_COLUMN)

BASELINE_LIMITATIONS = (
    "The total_bedrooms median is calculated over the full dataset before "
    "the train-test split, leaking test-set information into preprocessing.",
    "Categorical levels are also discovered before the split; this exposes "
    "test-set categories to preprocessing.",
    "A random row split does not measure performance on geographically "
    "separate areas, and nearby census blocks may be correlated.",
    "California housing values in this dataset are capped at $500,001, which "
    "limits interpretation and prediction for higher-value properties.",
    "The data describes census-block aggregates, not individual homes, and "
    "several size and population features are correlated.",
)


@dataclass
class ModelSuite:
    """Fitted notebook-baseline models and their input/evaluation metadata."""

    simple_model: LinearRegression
    multiple_model: LinearRegression
    multiple_feature_columns: tuple[str, ...]
    ocean_proximity_options: tuple[str, ...]
    valid_input_ranges: dict[str, tuple[float, float]]
    simple_metrics: dict[str, float]
    multiple_metrics: dict[str, float]


def _project_path(path: str | Path | None) -> Path:
    """Resolve a data path relative to this module's project directory."""
    project_dir = Path(__file__).resolve().parent
    if path is None:
        return project_dir / DATA_FILE_NAME

    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = project_dir / candidate
    return candidate


def validate_dataset(data: pd.DataFrame) -> None:
    """Validate the dataset columns and values used by the notebook models."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Dataset must be a pandas DataFrame.")
    if data.empty:
        raise ValueError("Dataset is empty.")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    for column in (*NUMERIC_INPUT_COLUMNS, TARGET_COLUMN):
        try:
            numeric_values = pd.to_numeric(data[column], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Dataset column {column!r} must contain numeric values."
            ) from error
        if column != "total_bedrooms" and numeric_values.isna().any():
            raise ValueError(
                f"Dataset column {column!r} contains missing values."
            )
        if column == "total_bedrooms" and numeric_values.notna().sum() == 0:
            raise ValueError(
                "Dataset column 'total_bedrooms' has no values to calculate "
                "the notebook's median imputation."
            )
        observed_values = numeric_values.dropna().to_numpy(dtype=float)
        if not np.isfinite(observed_values).all():
            raise ValueError(f"Dataset column {column!r} contains non-finite values.")

    if data[CATEGORICAL_COLUMN].isna().any():
        raise ValueError(
            f"Dataset column {CATEGORICAL_COLUMN!r} contains missing values."
        )
    if not data[CATEGORICAL_COLUMN].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ValueError(
            f"Dataset column {CATEGORICAL_COLUMN!r} must contain non-empty strings."
        )


def load_dataset(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load and validate the CSV, resolving relative paths from the project."""
    path = _project_path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file was not found: {path}")

    try:
        data = pd.read_csv(path)
    except pd.errors.ParserError as error:
        raise ValueError(f"Could not parse dataset CSV at {path}: {error}") from error

    validate_dataset(data)
    return data


def prepare_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Apply the notebook's median imputation and drop-first dummy encoding."""
    validate_dataset(data)
    prepared = data.loc[:, REQUIRED_COLUMNS].copy()

    for column in (*NUMERIC_INPUT_COLUMNS, TARGET_COLUMN):
        prepared[column] = pd.to_numeric(prepared[column], errors="raise")

    bedroom_median = prepared["total_bedrooms"].median()
    if pd.isna(bedroom_median):
        raise ValueError("Cannot impute 'total_bedrooms': its median is missing.")
    prepared["total_bedrooms"] = prepared["total_bedrooms"].fillna(bedroom_median)

    return pd.get_dummies(
        prepared,
        columns=[CATEGORICAL_COLUMN],
        drop_first=True,
    )


def evaluate_regression(
    actual: pd.Series | np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Calculate regression evaluation metrics from actual predictions."""
    mse = float(mean_squared_error(actual, predicted))
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "R2 Score": float(r2_score(actual, predicted)),
    }


def _input_ranges(data: pd.DataFrame) -> dict[str, tuple[float, float]]:
    return {
        column: (
            float(data[column].min()),
            float(data[column].max()),
        )
        for column in NUMERIC_INPUT_COLUMNS
    }


def train_models(data: pd.DataFrame | None = None) -> ModelSuite:
    """Fit both linear regressions using the notebook's split and features."""
    raw_data = load_dataset() if data is None else data.copy()
    prepared = prepare_dataset(raw_data)
    features = prepared.drop(columns=[TARGET_COLUMN])
    target = prepared[TARGET_COLUMN]

    simple_x = prepared[[SIMPLE_FEATURE]]
    simple_x_train, simple_x_test, simple_y_train, simple_y_test = (
        train_test_split(simple_x, target, test_size=0.2, random_state=42)
    )
    simple_model = LinearRegression()
    simple_model.fit(simple_x_train, simple_y_train)
    simple_metrics = evaluate_regression(
        simple_y_test,
        simple_model.predict(simple_x_test),
    )

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )
    multiple_model = LinearRegression()
    multiple_model.fit(x_train, y_train)
    multiple_metrics = evaluate_regression(
        y_test,
        multiple_model.predict(x_test),
    )

    options = tuple(sorted(raw_data[CATEGORICAL_COLUMN].unique().tolist()))
    return ModelSuite(
        simple_model=simple_model,
        multiple_model=multiple_model,
        multiple_feature_columns=tuple(features.columns),
        ocean_proximity_options=options,
        valid_input_ranges=_input_ranges(prepared),
        simple_metrics=simple_metrics,
        multiple_metrics=multiple_metrics,
    )


def _validate_numeric_input(column: str, value: object) -> float | int:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"Input {column!r} must be a numeric value.")

    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError(f"Input {column!r} must be finite.")
    if column in INTEGER_INPUT_COLUMNS:
        if not numeric_value.is_integer():
            raise ValueError(f"Input {column!r} must be a whole number.")
        return int(numeric_value)
    return numeric_value


def predict_simple(models: ModelSuite, median_income: Real) -> float:
    """Predict a house value from the notebook's single selected feature."""
    value = _validate_numeric_input(SIMPLE_FEATURE, median_income)
    input_frame = pd.DataFrame({SIMPLE_FEATURE: [float(value)]})
    return float(models.simple_model.predict(input_frame)[0])


def predict_multiple(
    models: ModelSuite,
    inputs: Mapping[str, object],
) -> float:
    """Predict from all notebook features, validating and aligning inputs."""
    if not isinstance(inputs, Mapping):
        raise TypeError("Multiple-model inputs must be a mapping of feature names.")

    expected = set(MULTIPLE_INPUT_COLUMNS)
    supplied = set(inputs)
    missing = expected - supplied
    extra = supplied - expected
    if missing or extra:
        details = []
        if missing:
            details.append("missing: " + ", ".join(sorted(missing)))
        if extra:
            details.append("unexpected: " + ", ".join(sorted(extra)))
        raise ValueError("Invalid multiple-model inputs (" + "; ".join(details) + ").")

    category = inputs[CATEGORICAL_COLUMN]
    if not isinstance(category, str):
        raise TypeError(f"Input {CATEGORICAL_COLUMN!r} must be a string.")
    if category not in models.ocean_proximity_options:
        choices = ", ".join(models.ocean_proximity_options)
        raise ValueError(
            f"Invalid {CATEGORICAL_COLUMN!r} value {category!r}. "
            f"Choose one of: {choices}."
        )

    row: dict[str, object] = {
        column: _validate_numeric_input(column, inputs[column])
        for column in NUMERIC_INPUT_COLUMNS
    }
    row[CATEGORICAL_COLUMN] = category
    input_frame = pd.DataFrame([row], columns=MULTIPLE_INPUT_COLUMNS)
    encoded = pd.get_dummies(
        input_frame,
        columns=[CATEGORICAL_COLUMN],
        drop_first=True,
    )
    encoded = encoded.reindex(
        columns=models.multiple_feature_columns,
        fill_value=0,
    )
    return float(models.multiple_model.predict(encoded)[0])


def get_dataset_statistics(
    data: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Return descriptive dataset facts for a future dashboard."""
    raw_data = load_dataset() if data is None else data.copy()
    validate_dataset(raw_data)
    relevant_data = raw_data.loc[:, REQUIRED_COLUMNS].copy()
    for column in (*NUMERIC_INPUT_COLUMNS, TARGET_COLUMN):
        relevant_data[column] = pd.to_numeric(relevant_data[column], errors="raise")
    return {
        "row_count": int(len(relevant_data)),
        "column_count": int(len(REQUIRED_COLUMNS)),
        "missing_values": {
            column: int(count)
            for column, count in relevant_data.isna().sum().items()
        },
        "numeric_summary": relevant_data.describe().T,
        "categorical_options": tuple(
            sorted(relevant_data[CATEGORICAL_COLUMN].unique().tolist())
        ),
    }


def get_valid_input_ranges(
    data: pd.DataFrame | None = None,
) -> dict[str, tuple[float, float]]:
    """Return observed numeric feature minima and maxima for dashboard inputs."""
    raw_data = load_dataset() if data is None else data.copy()
    prepared = prepare_dataset(raw_data)
    return _input_ranges(prepared)

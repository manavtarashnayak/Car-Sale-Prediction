"""Data cleaning, feature extraction, and Scikit-learn preprocessing pipeline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Car details v3.csv"

TECH_COLUMNS = ["mileage", "engine", "max_power", "torque", "seats"]
NUMERIC_FEATURES = [
    "year",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
]
LOW_CARD_CATEGORICAL_FEATURES = [
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "brand",
]
HIGH_CARD_CATEGORICAL_FEATURES = ["model"]
CATEGORICAL_FEATURES = LOW_CARD_CATEGORICAL_FEATURES + HIGH_CARD_CATEGORICAL_FEATURES
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "selling_price"

# Brands whose first two space-separated tokens form the full manufacturer name.
MULTI_WORD_BRAND_PREFIXES = {"Land", "Ashok"}


def parse_numeric_value(value: object) -> float:
    """Extract the leading floating-point value from a string like '23.4 kmpl'."""
    if pd.isna(value):
        return np.nan
    match = re.search(r"(\d+(?:\.\d+)?)", str(value).replace(",", ""))
    return float(match.group(1)) if match else np.nan


def parse_torque_nm(value: object) -> float:
    """Convert raw torque strings (Nm or kgm) into Newton-metres (Nm).

    Note: A small subset of CarDekho rows use '(kgm@ rpm)' as a suffix even
    though the numeric prefix is already in Nm (e.g. '145@ 4,100(kgm@ rpm)'
    for a 1.6L petrol car). Genuine kgm values for passenger cars are < 60.
    """
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    match = re.search(r"(\d+(?:\.\d+)?)", text.replace(",", ""))
    if not match:
        return np.nan
    numeric = float(match.group(1))
    if "nm" not in text.lower() and numeric < 60:
        return numeric * 9.80665
    return numeric


def extract_brand_and_model(name: object) -> Tuple[str, str]:
    """Extract car brand and primary model name from the full vehicle title."""
    if pd.isna(name):
        return "Unknown", "Unknown"
    tokens = str(name).strip().split()
    if not tokens:
        return "Unknown", "Unknown"
    if len(tokens) >= 2 and tokens[0] in MULTI_WORD_BRAND_PREFIXES:
        brand = f"{tokens[0]} {tokens[1]}"
        model = tokens[2] if len(tokens) >= 3 else "Unknown"
    else:
        brand = tokens[0]
        model = tokens[1] if len(tokens) >= 2 else "Unknown"
    return brand, model


def clean_car_dataframe(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """Clean raw CarDekho records and engineer brand/model columns.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe containing car listing attributes.
    is_training : bool, default=True
        When True, removes exact duplicate rows and rows where all five
        technical specifications are missing, then resets the index.
    """
    cleaned = df.copy()

    if is_training:
        cleaned = cleaned.drop_duplicates()
        cleaned = cleaned.dropna(subset=TECH_COLUMNS, how="all")
        cleaned = cleaned.reset_index(drop=True)

    for col in ["mileage", "engine", "max_power"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].apply(parse_numeric_value)
            cleaned.loc[cleaned[col] <= 0, col] = np.nan

    if "torque" in cleaned.columns:
        cleaned["torque"] = cleaned["torque"].apply(parse_torque_nm)
        cleaned.loc[cleaned["torque"] <= 0, "torque"] = np.nan

    for col in ["year", "km_driven", "seats"]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if "name" in cleaned.columns:
        brand_model = cleaned["name"].apply(extract_brand_and_model)
        cleaned["brand"] = brand_model.apply(lambda item: item[0])
        cleaned["model"] = brand_model.apply(lambda item: item[1])

    for col in LOW_CARD_CATEGORICAL_FEATURES + HIGH_CARD_CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype("object")
            cleaned[col] = cleaned[col].where(cleaned[col].notna(), np.nan)

    return cleaned


def load_and_clean_data(data_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV file from disk and apply standard training cleanup."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    raw_df = pd.read_csv(path)
    return clean_car_dataframe(raw_df, is_training=True)


def prepare_features_and_target(
    cleaned_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Return model feature matrix X and target vector y."""
    X = cleaned_df[MODEL_FEATURES].copy()
    y = cleaned_df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor(model_min_frequency: int = 5) -> ColumnTransformer:
    """Build a leak-free Scikit-learn ColumnTransformer for car price regression.

    - Numerical features: median imputation + StandardScaler.
    - Low-cardinality categorical features (including brand): mode imputation + OneHotEncoder.
    - High-cardinality model feature: mode imputation + OneHotEncoder grouping
      rare models (< model_min_frequency training samples) into an infrequent bucket.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    low_card_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    model_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=model_min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat_low", low_card_pipeline, LOW_CARD_CATEGORICAL_FEATURES),
            ("cat_model", model_pipeline, HIGH_CARD_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

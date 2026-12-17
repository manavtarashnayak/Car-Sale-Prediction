"""Load the trained pipeline and predict used-car selling prices in INR."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import (
    MODEL_FEATURES,
    PROJECT_ROOT,
    clean_car_dataframe,
    parse_numeric_value,
    parse_torque_nm,
)

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"

REQUIRED_INPUT_KEYS = [
    "name",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
]
OPTIONAL_TECH_KEYS = ["mileage", "engine", "max_power", "torque", "seats"]

VALID_FUEL_TYPES = {"Diesel", "Petrol", "CNG", "LPG"}
VALID_SELLER_TYPES = {"Individual", "Dealer", "Trustmark Dealer"}
VALID_TRANSMISSIONS = {"Manual", "Automatic"}
VALID_OWNERS = {
    "First Owner",
    "Second Owner",
    "Third Owner",
    "Fourth & Above Owner",
    "Test Drive Car",
}


def validate_car_input(car_details: Dict[str, Any]) -> Dict[str, Any]:
    """Validate required fields and value ranges for a car listing dictionary."""
    if not isinstance(car_details, dict):
        raise TypeError("car_details must be a dictionary.")

    missing_keys = [
        key for key in REQUIRED_INPUT_KEYS if key not in car_details or car_details[key] is None
    ]
    if missing_keys:
        raise ValueError(f"Missing required car detail fields: {missing_keys}")

    record = dict(car_details)

    if not str(record["name"]).strip():
        raise ValueError("'name' must be a non-empty string (e.g., 'Maruti Swift Dzire VDI').")

    current_max_year = datetime.now().year + 1
    try:
        year = int(record["year"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid 'year': {record['year']!r}") from exc
    if year < 1980 or year > current_max_year:
        raise ValueError(f"'year' must be between 1980 and {current_max_year}, got {year}.")
    record["year"] = year

    try:
        km_driven = float(record["km_driven"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid 'km_driven': {record['km_driven']!r}") from exc
    if km_driven < 0:
        raise ValueError(f"'km_driven' cannot be negative, got {km_driven}.")
    record["km_driven"] = km_driven

    categorical_validators = {
        "fuel": VALID_FUEL_TYPES,
        "seller_type": VALID_SELLER_TYPES,
        "transmission": VALID_TRANSMISSIONS,
        "owner": VALID_OWNERS,
    }
    for field, allowed in categorical_validators.items():
        val = str(record[field]).strip()
        if val not in allowed:
            raise ValueError(
                f"Invalid '{field}': {val!r}. Expected one of {sorted(allowed)}."
            )
        record[field] = val

    for opt_col in OPTIONAL_TECH_KEYS:
        if opt_col not in record or record[opt_col] is None:
            record[opt_col] = np.nan
        elif not pd.isna(record[opt_col]):
            parsed = (
                parse_torque_nm(record[opt_col])
                if opt_col == "torque"
                else parse_numeric_value(record[opt_col])
            )
            if pd.isna(parsed) or parsed <= 0:
                raise ValueError(
                    f"'{opt_col}' must be a positive value when provided, got {record[opt_col]!r}."
                )

    return record


def load_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> Any:
    """Load the saved Scikit-learn pipeline from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run 'python src/train.py' first."
        )
    return joblib.load(path)


def predict_car_price(
    car_details: Dict[str, Any],
    model: Any | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> float:
    """Predict selling price (in INR) for a single car listing dictionary."""
    validated = validate_car_input(car_details)
    raw_df = pd.DataFrame([validated])
    cleaned_df = clean_car_dataframe(raw_df, is_training=False)

    for col in ["mileage", "engine", "max_power", "torque", "seats"]:
        val = cleaned_df.loc[0, col]
        if pd.notna(val) and val <= 0:
            raise ValueError(f"'{col}' must be positive when provided, got {val}.")

    features = cleaned_df[MODEL_FEATURES]
    estimator = model if model is not None else load_model(model_path)
    prediction = float(estimator.predict(features)[0])
    return max(0.0, prediction)


def predict_batch(
    records: List[Dict[str, Any]],
    model: Any | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> List[float]:
    """Predict selling prices (in INR) for a list of car listing dictionaries."""
    if not records:
        return []
    validated = [validate_car_input(item) for item in records]
    raw_df = pd.DataFrame(validated)
    cleaned_df = clean_car_dataframe(raw_df, is_training=False)
    estimator = model if model is not None else load_model(model_path)
    preds = estimator.predict(cleaned_df[MODEL_FEATURES])
    return [max(0.0, float(p)) for p in preds]


EXAMPLE_CAR: Dict[str, Any] = {
    "name": "Maruti Swift Dzire VDI",
    "year": 2017,
    "km_driven": 45000,
    "fuel": "Diesel",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner",
    "mileage": "26.59 kmpl",
    "engine": "1248 CC",
    "max_power": "74 bhp",
    "torque": "190Nm@ 2000rpm",
    "seats": 5,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict used-car selling price in Indian Rupees (INR)."
    )
    parser.add_argument("--name", type=str, help="Full car name, e.g. 'Maruti Swift Dzire VDI'")
    parser.add_argument("--year", type=int, help="Manufacturing year, e.g. 2017")
    parser.add_argument("--km-driven", type=float, help="Total kilometres driven")
    parser.add_argument("--fuel", type=str, choices=sorted(VALID_FUEL_TYPES))
    parser.add_argument("--seller-type", type=str, choices=sorted(VALID_SELLER_TYPES))
    parser.add_argument("--transmission", type=str, choices=sorted(VALID_TRANSMISSIONS))
    parser.add_argument("--owner", type=str, choices=sorted(VALID_OWNERS))
    parser.add_argument("--mileage", type=str, default=None, help="e.g. '23.4 kmpl' or '23.4'")
    parser.add_argument("--engine", type=str, default=None, help="e.g. '1248 CC' or '1248'")
    parser.add_argument("--max-power", type=str, default=None, help="e.g. '74 bhp' or '74'")
    parser.add_argument("--torque", type=str, default=None, help="e.g. '190Nm@ 2000rpm' or '190'")
    parser.add_argument("--seats", type=float, default=None, help="Number of seats, e.g. 5")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to saved joblib model pipeline.",
    )
    args = parser.parse_args()

    cli_required = [
        args.name,
        args.year,
        args.km_driven,
        args.fuel,
        args.seller_type,
        args.transmission,
        args.owner,
    ]
    if all(v is None for v in cli_required):
        car_input = EXAMPLE_CAR
        print("No CLI arguments provided; running built-in example prediction:")
    elif any(v is None for v in cli_required):
        parser.error(
            "When specifying car details via CLI, --name, --year, --km-driven, "
            "--fuel, --seller-type, --transmission, and --owner are all required."
        )
        return
    else:
        car_input = {
            "name": args.name,
            "year": args.year,
            "km_driven": args.km_driven,
            "fuel": args.fuel,
            "seller_type": args.seller_type,
            "transmission": args.transmission,
            "owner": args.owner,
            "mileage": args.mileage,
            "engine": args.engine,
            "max_power": args.max_power,
            "torque": args.torque,
            "seats": args.seats,
        }

    predicted_price = predict_car_price(car_input, model_path=args.model_path)
    print(f"Input car details: {car_input}")
    print(
        f"Predicted Selling Price: INR {predicted_price:,.0f} "
        f"(approx. {predicted_price / 100_000:.2f} lakh)"
    )


if __name__ == "__main__":
    main()

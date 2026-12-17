"""Training, cross-validation comparison, hyperparameter tuning, and model saving."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import (
    DEFAULT_DATA_PATH,
    PROJECT_ROOT,
    build_preprocessor,
    load_and_clean_data,
    prepare_features_and_target,
)

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "training_metrics.json"
RANDOM_STATE = 42


def wrap_pipeline(
    estimator: Any,
    log_target: bool = False,
    model_min_frequency: int = 5,
) -> Any:
    """Wrap a regressor with the shared preprocessing pipeline and optional log1p target."""
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(model_min_frequency=model_min_frequency)),
            ("regressor", estimator),
        ]
    )
    if log_target:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return pipe


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute standard regression metrics in Indian rupees."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def get_candidate_models() -> List[Tuple[str, Any, bool]]:
    """Return baseline and candidate models for fair comparison."""
    return [
        ("Dummy Regressor (Mean)", DummyRegressor(strategy="mean"), False),
        ("Linear Regression (Raw)", LinearRegression(), False),
        ("Linear Regression (Log Target)", LinearRegression(), True),
        ("Ridge Regression (Log Target)", Ridge(alpha=0.5), True),
        ("Decision Tree (Raw)", DecisionTreeRegressor(random_state=RANDOM_STATE), False),
        ("Decision Tree (Log Target)", DecisionTreeRegressor(random_state=RANDOM_STATE), True),
        (
            "Random Forest (Raw)",
            RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1),
            False,
        ),
        (
            "Random Forest (Log Target)",
            RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1),
            True,
        ),
        (
            "Extra Trees (Raw)",
            ExtraTreesRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1),
            False,
        ),
        (
            "Extra Trees (Log Target)",
            ExtraTreesRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1),
            True,
        ),
        (
            "Gradient Boosting (Raw)",
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            False,
        ),
        (
            "Gradient Boosting (Log Target)",
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            True,
        ),
    ]


def evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: KFold,
) -> pd.DataFrame:
    """Evaluate all candidate models via 5-fold CV (train only) and held-out test set."""
    rows = []
    for name, estimator, log_target in get_candidate_models():
        pipeline = wrap_pipeline(estimator, log_target=log_target)
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=("r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"),
            n_jobs=-1,
        )

        pipeline.fit(X_train, y_train)
        train_metrics = compute_regression_metrics(y_train, pipeline.predict(X_train))
        test_metrics = compute_regression_metrics(y_test, pipeline.predict(X_test))

        rows.append(
            {
                "Model": name,
                "Log_Target": log_target,
                "CV_R2": float(cv_scores["test_r2"].mean()),
                "CV_RMSE": float(-cv_scores["test_neg_root_mean_squared_error"].mean()),
                "CV_MAE": float(-cv_scores["test_neg_mean_absolute_error"].mean()),
                "Train_R2": train_metrics["r2"],
                "Train_RMSE": train_metrics["rmse"],
                "Test_MAE": test_metrics["mae"],
                "Test_MSE": test_metrics["mse"],
                "Test_RMSE": test_metrics["rmse"],
                "Test_R2": test_metrics["r2"],
            }
        )

    return pd.DataFrame(rows).sort_values("CV_RMSE").reset_index(drop=True)


def tune_promising_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
) -> Dict[str, Tuple[Any, float, Dict[str, Any]]]:
    """Run RandomizedSearchCV strictly on training folds for top ensemble models."""
    search_configs = {
        "Tuned Random Forest (Raw)": (
            wrap_pipeline(
                RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
                log_target=False,
            ),
            {
                "regressor__n_estimators": [200, 300, 400],
                "regressor__max_depth": [None, 20, 30],
                "regressor__min_samples_split": [2, 5, 10],
                "regressor__min_samples_leaf": [1, 2, 4],
                "regressor__max_features": [0.5, 0.7, 1.0],
            },
        ),
        "Tuned Extra Trees (Raw)": (
            wrap_pipeline(
                ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=1),
                log_target=False,
            ),
            {
                "regressor__n_estimators": [200, 300, 400],
                "regressor__max_depth": [None, 20, 30],
                "regressor__min_samples_split": [2, 5, 10],
                "regressor__min_samples_leaf": [1, 2, 4],
                "regressor__max_features": [0.5, 0.7, 1.0],
            },
        ),
        "Tuned Gradient Boosting (Raw)": (
            wrap_pipeline(
                GradientBoostingRegressor(random_state=RANDOM_STATE),
                log_target=False,
            ),
            {
                "regressor__n_estimators": [150, 250, 350, 450],
                "regressor__learning_rate": [0.03, 0.05, 0.08],
                "regressor__max_depth": [3, 4, 5],
                "regressor__subsample": [0.8, 1.0],
                "regressor__min_samples_leaf": [1, 3, 5],
            },
        ),
    }

    tuned_results: Dict[str, Tuple[Any, float, Dict[str, Any]]] = {}
    for name, (pipeline, param_grid) in search_configs.items():
        print(f"Tuning {name}...", flush=True)
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=10,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        tuned_results[name] = (
            search.best_estimator_,
            float(-search.best_score_),
            search.best_params_,
        )
    return tuned_results


def train_and_save(
    data_path: Path | str = DEFAULT_DATA_PATH,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    metrics_path: Path | str = DEFAULT_METRICS_PATH,
) -> Dict[str, Any]:
    """Run full training workflow, select best model via CV, evaluate on test, and save."""
    cleaned_df = load_and_clean_data(data_path)
    X, y = prepare_features_and_target(cleaned_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print(f"Dataset cleaned shape: {cleaned_df.shape}")
    print(f"Train split: {X_train.shape[0]} rows | Test split: {X_test.shape[0]} rows\n")

    baseline_table = evaluate_models(X_train, y_train, X_test, y_test, cv)
    print("=== Baseline & Candidate Model Comparison ===")
    print(
        baseline_table[
            ["Model", "CV_R2", "CV_RMSE", "CV_MAE", "Train_R2", "Test_R2", "Test_RMSE", "Test_MAE"]
        ].to_string(index=False)
    )

    tuned_results = tune_promising_models(X_train, y_train, cv)
    tuned_rows = []
    for name, (estimator, best_cv_rmse, best_params) in tuned_results.items():
        train_m = compute_regression_metrics(y_train, estimator.predict(X_train))
        test_m = compute_regression_metrics(y_test, estimator.predict(X_test))
        cv_scores = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=("r2", "neg_mean_absolute_error"),
            n_jobs=-1,
        )
        tuned_rows.append(
            {
                "Model": name,
                "CV_R2": float(cv_scores["test_r2"].mean()),
                "CV_RMSE": best_cv_rmse,
                "CV_MAE": float(-cv_scores["test_neg_mean_absolute_error"].mean()),
                "Train_R2": train_m["r2"],
                "Train_RMSE": train_m["rmse"],
                "Test_MAE": test_m["mae"],
                "Test_MSE": test_m["mse"],
                "Test_RMSE": test_m["rmse"],
                "Test_R2": test_m["r2"],
                "Best_Params": best_params,
            }
        )

    tuned_table = pd.DataFrame(tuned_rows).sort_values("CV_RMSE").reset_index(drop=True)
    print("\n=== Tuned Ensemble Comparison ===")
    print(
        tuned_table[
            ["Model", "CV_R2", "CV_RMSE", "CV_MAE", "Train_R2", "Test_R2", "Test_RMSE", "Test_MAE"]
        ].to_string(index=False)
    )

    # Select best model strictly by 5-fold CV MAE (minimizing typical rupee error
    # across folds without using the held-out test set for model selection).
    tuned_table_by_mae = tuned_table.sort_values("CV_MAE").reset_index(drop=True)
    baseline_table_by_mae = baseline_table.sort_values("CV_MAE").reset_index(drop=True)

    best_tuned_name = tuned_table_by_mae.loc[0, "Model"]
    best_tuned_cv_mae = float(tuned_table_by_mae.loc[0, "CV_MAE"])
    best_baseline_name = baseline_table_by_mae.loc[0, "Model"]
    best_baseline_cv_mae = float(baseline_table_by_mae.loc[0, "CV_MAE"])

    if best_tuned_cv_mae <= best_baseline_cv_mae:
        selected_name = best_tuned_name
        best_model = tuned_results[best_tuned_name][0]
        selected_row = tuned_table_by_mae.loc[0].to_dict()
    else:
        selected_name = best_baseline_name
        est_map = {n: (e, log_t) for n, e, log_t in get_candidate_models()}
        est, log_t = est_map[best_baseline_name]
        best_model = wrap_pipeline(est, log_target=log_t)
        best_model.fit(X_train, y_train)
        selected_row = baseline_table_by_mae.loc[0].to_dict()

    out_model_path = Path(model_path)
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, out_model_path, compress=3)

    summary = {
        "selected_model": selected_name,
        "selected_metrics": {
            k: v for k, v in selected_row.items() if k != "Best_Params"
        },
        "best_params": selected_row.get("Best_Params", {}),
        "model_file_size_mb": round(out_model_path.stat().st_size / (1024 * 1024), 2),
        "baseline_comparison": baseline_table.to_dict(orient="records"),
        "tuned_comparison": [
            {k: v for k, v in r.items() if k != "Best_Params"}
            for r in tuned_table.to_dict(orient="records")
        ],
    }

    out_metrics_path = Path(metrics_path)
    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    out_metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSelected final model: {selected_name}")
    print(
        f"Test R2={selected_row['Test_R2']:.4f} | "
        f"Test RMSE=INR {selected_row['Test_RMSE']:,.0f} | "
        f"Test MAE=INR {selected_row['Test_MAE']:,.0f}"
    )
    print(f"Saved model pipeline to: {out_model_path} ({summary['model_file_size_mb']} MB)")
    return summary


if __name__ == "__main__":
    train_and_save()

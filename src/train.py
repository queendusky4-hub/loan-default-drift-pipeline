from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


FEATURE_COLUMNS = [
    "age",
    "annual_income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "debt_to_income",
    "missed_payments",
]

TARGET_COLUMN = "default"


def load_params() -> dict[str, Any]:
    """Load project configuration from params.yaml."""
    with open("params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_years(
    raw_data_directory: Path,
    years: list[int],
) -> pd.DataFrame:
    """Load and combine datasets for the requested years."""
    datasets: list[pd.DataFrame] = []

    for year in years:
        file_path = raw_data_directory / f"loan_applicants_{year}.csv"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}. "
                "Run src/generate_data.py first."
            )

        datasets.append(pd.read_csv(file_path))

    return pd.concat(datasets, ignore_index=True)


def calculate_metrics(
    model: RandomForestClassifier,
    features: pd.DataFrame,
    target: pd.Series,
) -> dict[str, float]:
    """Calculate classification performance metrics."""
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]

    return {
        "accuracy": accuracy_score(target, predictions),
        "precision": precision_score(
            target,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            target,
            predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            target,
            predictions,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(target, probabilities),
    }


def train_model(
    train_years: list[int],
    evaluation_year: int | None = None,
    model_name: str = "loan_default_model",
    run_name: str | None = None,
) -> tuple[RandomForestClassifier, dict[str, float], str]:
    """
    Train a Random Forest model and log the experiment to MLflow.

    Returns:
        Trained model, evaluation metrics and saved model path.
    """
    params = load_params()

    raw_data_directory = Path(params["paths"]["raw_data"])
    model_directory = Path(params["paths"]["models"])
    processed_directory = Path(params["paths"]["processed_data"])

    model_directory.mkdir(parents=True, exist_ok=True)
    processed_directory.mkdir(parents=True, exist_ok=True)

    training_data = load_years(
        raw_data_directory=raw_data_directory,
        years=train_years,
    )

    if evaluation_year is not None:
        evaluation_data = load_years(
            raw_data_directory=raw_data_directory,
            years=[evaluation_year],
        )
    else:
        evaluation_data = training_data.copy()

    x_train = training_data[FEATURE_COLUMNS]
    y_train = training_data[TARGET_COLUMN]

    x_evaluation = evaluation_data[FEATURE_COLUMNS]
    y_evaluation = evaluation_data[TARGET_COLUMN]

    model_params = params["model"]

    model = RandomForestClassifier(
        n_estimators=model_params["n_estimators"],
        max_depth=model_params["max_depth"],
        random_state=model_params["random_state"],
        class_weight="balanced",
        n_jobs=-1,
    )

    experiment_name = "loan-default-drift-pipeline"
    mlflow.set_experiment(experiment_name)

    if run_name is None:
        year_text = "-".join(str(year) for year in train_years)
        run_name = f"train_{year_text}"

    with mlflow.start_run(run_name=run_name):
        model.fit(x_train, y_train)

        metrics = calculate_metrics(
            model=model,
            features=x_evaluation,
            target=y_evaluation,
        )

        mlflow.log_param(
            "train_years",
            ",".join(str(year) for year in train_years),
        )
        mlflow.log_param("evaluation_year", evaluation_year)
        mlflow.log_param("model_type", model_params["type"])
        mlflow.log_param(
            "n_estimators",
            model_params["n_estimators"],
        )
        mlflow.log_param(
            "max_depth",
            model_params["max_depth"],
        )
        mlflow.log_param(
            "random_state",
            model_params["random_state"],
        )
        mlflow.log_param(
            "training_rows",
            len(training_data),
        )
        mlflow.log_param(
            "evaluation_rows",
            len(evaluation_data),
        )

        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        feature_importances = pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "importance": model.feature_importances_,
            }
        ).sort_values(
            by="importance",
            ascending=False,
        )

        feature_importance_file = (
            processed_directory / "feature_importances.csv"
        )
        feature_importances.to_csv(
            feature_importance_file,
            index=False,
        )

        predictions = model.predict(x_evaluation)

        report = classification_report(
            y_evaluation,
            predictions,
            zero_division=0,
            output_dict=True,
        )

        report_file = (
            processed_directory / "classification_report.json"
        )

        with open(
            report_file,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(report, file, indent=4)

        model_file_name = (
            f"{model_name}_"
            f"{'_'.join(str(year) for year in train_years)}.joblib"
        )
        model_path = model_directory / model_file_name

        joblib.dump(model, model_path)

        mlflow.log_artifact(str(feature_importance_file))
        mlflow.log_artifact(str(report_file))
        mlflow.log_artifact(str(model_path))

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
        )

        print("\nTraining completed.")
        print(f"Training years: {train_years}")

        if evaluation_year is not None:
            print(f"Evaluation year: {evaluation_year}")

        print(f"Model saved to: {model_path}")

        print("\nEvaluation metrics:")

        for metric_name, metric_value in metrics.items():
            print(f"{metric_name}: {metric_value:.4f}")

        print("\nFeature importance:")

        print(
            feature_importances.to_string(
                index=False,
            )
        )

    return model, metrics, str(model_path)


def main() -> None:
    """Train the baseline model using configured training years."""
    params = load_params()

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "sqlite:///mlflow.db",
    )
    mlflow.set_tracking_uri(tracking_uri)

    train_years = params["data"]["train_years"]

    test_years = params["data"]["test_years"]
    evaluation_year = test_years[0] if test_years else None

    train_model(
        train_years=train_years,
        evaluation_year=evaluation_year,
        model_name="baseline_loan_default_model",
        run_name="baseline_model",
    )


if __name__ == "__main__":
    main()
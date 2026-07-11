from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from drift_detection import compare_years
from train import FEATURE_COLUMNS, TARGET_COLUMN, load_years, train_model


def load_params() -> dict[str, Any]:
    """Load project configuration from params.yaml."""
    with open("params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def evaluate_model(
    model_path: str,
    evaluation_year: int,
) -> float:
    """Evaluate a saved model against one year's dataset."""
    params = load_params()

    raw_data_directory = Path(
        params["paths"]["raw_data"]
    )

    evaluation_data = load_years(
        raw_data_directory=raw_data_directory,
        years=[evaluation_year],
    )

    model = joblib.load(model_path)

    features = evaluation_data[FEATURE_COLUMNS]
    target = evaluation_data[TARGET_COLUMN]

    probabilities = model.predict_proba(features)[:, 1]

    return float(
        roc_auc_score(
            target,
            probabilities,
        )
    )


def run_retraining_pipeline() -> pd.DataFrame:
    """
    Run the complete drift monitoring and retraining workflow.

    Workflow:
    1. Train the baseline model on the configured training years.
    2. Evaluate each future year.
    3. Calculate PSI drift against the current reference data.
    4. Retrain when at least one feature crosses the PSI threshold.
    5. Record every decision in a decision ledger.
    """
    params = load_params()

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "sqlite:///mlflow.db",
    )

    mlflow.set_tracking_uri(tracking_uri)

    original_training_years = list(
        params["data"]["train_years"]
    )

    test_years = list(
        params["data"]["test_years"]
    )

    drift_threshold = float(
        params["drift"]["psi_threshold"]
    )

    if not original_training_years:
        raise ValueError(
            "At least one training year must be configured."
        )

    if not test_years:
        raise ValueError(
            "At least one test year must be configured."
        )

    print("=" * 70)
    print("LOAN DEFAULT DRIFT AND RETRAINING PIPELINE")
    print("=" * 70)

    print(
        f"\nTraining baseline model on years: "
        f"{original_training_years}"
    )

    baseline_evaluation_year = test_years[0]

    _, baseline_metrics, current_model_path = train_model(
        train_years=original_training_years,
        evaluation_year=baseline_evaluation_year,
        model_name="baseline_loan_default_model",
        run_name="baseline_model",
    )

    print(
        f"\nBaseline ROC-AUC on {baseline_evaluation_year}: "
        f"{baseline_metrics['roc_auc']:.4f}"
    )

    current_reference_years = original_training_years.copy()
    current_model_years = original_training_years.copy()

    decision_records: list[dict[str, Any]] = []

    for current_year in test_years:
        print("\n" + "-" * 70)
        print(f"Monitoring year: {current_year}")
        print(
            f"Current reference years: "
            f"{current_reference_years}"
        )
        print("-" * 70)

        auc_before_retraining = evaluate_model(
            model_path=current_model_path,
            evaluation_year=current_year,
        )

        drift_results, retrain_required = compare_years(
            reference_years=current_reference_years,
            current_year=current_year,
        )

        maximum_psi = float(
            drift_results["psi"].max()
        )

        highest_drift_feature = str(
            drift_results.iloc[0]["feature"]
        )

        drifted_features = drift_results.loc[
            drift_results["threshold_exceeded"],
            "feature",
        ].tolist()

        print("\nDrift results:")
        print(
            drift_results.to_string(
                index=False,
            )
        )

        print(
            f"\nModel ROC-AUC before retraining: "
            f"{auc_before_retraining:.4f}"
        )

        print(
            f"Highest PSI: {maximum_psi:.4f} "
            f"({highest_drift_feature})"
        )

        if drifted_features:
            print(
                "Features above threshold: "
                + ", ".join(drifted_features)
            )
        else:
            print(
                "Features above threshold: None"
            )

        auc_after_retraining: float | None = None

        if retrain_required:
            decision = "RETRAIN"

            updated_training_years = sorted(
                set(
                    current_model_years
                    + [current_year]
                )
            )

            print(
                f"\nDecision: {decision}"
            )
            print(
                f"Retraining model with years: "
                f"{updated_training_years}"
            )

            _, retrained_metrics, retrained_model_path = train_model(
                train_years=updated_training_years,
                evaluation_year=current_year,
                model_name="retrained_loan_default_model",
                run_name=f"retrain_after_{current_year}_drift",
            )

            auc_after_retraining = retrained_metrics[
                "roc_auc"
            ]

            current_model_path = retrained_model_path
            current_model_years = updated_training_years

            # The current year becomes part of the new
            # reference distribution after retraining.
            current_reference_years = updated_training_years

            print(
                f"ROC-AUC after retraining: "
                f"{auc_after_retraining:.4f}"
            )
        else:
            decision = "NO ACTION"

            print(
                f"\nDecision: {decision}"
            )

        with mlflow.start_run(
            run_name=f"drift_monitoring_{current_year}"
        ):
            mlflow.log_param(
                "current_year",
                current_year,
            )
            mlflow.log_param(
                "reference_years",
                ",".join(
                    str(year)
                    for year in current_reference_years
                ),
            )
            mlflow.log_param(
                "decision",
                decision,
            )
            mlflow.log_param(
                "highest_drift_feature",
                highest_drift_feature,
            )
            mlflow.log_param(
                "drifted_features",
                ",".join(drifted_features)
                if drifted_features
                else "none",
            )

            mlflow.log_metric(
                "maximum_psi",
                maximum_psi,
            )
            mlflow.log_metric(
                "psi_threshold",
                drift_threshold,
            )
            mlflow.log_metric(
                "auc_before_retraining",
                auc_before_retraining,
            )

            if auc_after_retraining is not None:
                mlflow.log_metric(
                    "auc_after_retraining",
                    auc_after_retraining,
                )

            drift_report_path = (
                Path(params["paths"]["processed_data"])
                / f"drift_report_{current_year}.csv"
            )

            drift_report_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            drift_results.to_csv(
                drift_report_path,
                index=False,
            )

            mlflow.log_artifact(
                str(drift_report_path)
            )

        decision_records.append(
            {
                "year": current_year,
                "reference_years": ",".join(
                    str(year)
                    for year in current_reference_years
                ),
                "maximum_psi": round(
                    maximum_psi,
                    4,
                ),
                "highest_drift_feature": (
                    highest_drift_feature
                ),
                "auc_before_retraining": round(
                    auc_before_retraining,
                    4,
                ),
                "decision": decision,
                "auc_after_retraining": (
                    round(auc_after_retraining, 4)
                    if auc_after_retraining is not None
                    else None
                ),
            }
        )

    decision_ledger = pd.DataFrame(
        decision_records
    )

    processed_directory = Path(
        params["paths"]["processed_data"]
    )

    processed_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    ledger_path = (
        processed_directory
        / "retraining_decision_ledger.csv"
    )

    decision_ledger.to_csv(
        ledger_path,
        index=False,
    )

    print("\n" + "=" * 70)
    print("PIPELINE DECISION LEDGER")
    print("=" * 70)

    print(
        decision_ledger.to_string(
            index=False,
        )
    )

    print(
        f"\nDecision ledger saved to: "
        f"{ledger_path}"
    )

    print("\nPipeline completed successfully.")

    return decision_ledger


def main() -> None:
    """Run the pipeline from the command line."""
    run_retraining_pipeline()


if __name__ == "__main__":
    main()
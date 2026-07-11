from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


FEATURE_COLUMNS = [
    "age",
    "annual_income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "debt_to_income",
    "missed_payments",
]


def load_params() -> dict[str, Any]:
    """Load project configuration from params.yaml."""
    with open("params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_year_data(
    raw_data_directory: Path,
    year: int,
) -> pd.DataFrame:
    """Load loan applicant data for one year."""
    file_path = raw_data_directory / f"loan_applicants_{year}.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}. "
            "Run src/generate_data.py first."
        )

    return pd.read_csv(file_path)


def calculate_psi(
    reference_values: pd.Series,
    current_values: pd.Series,
    bins: int = 10,
    epsilon: float = 0.0001,
) -> float:
    """
    Calculate the Population Stability Index.

    PSI interpretation:
        PSI below 0.10: little or no drift
        PSI from 0.10 to 0.25: moderate drift
        PSI above 0.25: significant drift
    """
    reference = pd.to_numeric(
        reference_values,
        errors="coerce",
    ).dropna()

    current = pd.to_numeric(
        current_values,
        errors="coerce",
    ).dropna()

    if reference.empty or current.empty:
        raise ValueError(
            "Reference and current values must contain valid numbers."
        )

    minimum_value = min(reference.min(), current.min())
    maximum_value = max(reference.max(), current.max())

    if minimum_value == maximum_value:
        return 0.0

    quantile_points = np.linspace(0, 1, bins + 1)

    bin_edges = np.unique(
        reference.quantile(quantile_points).to_numpy()
    )

    if len(bin_edges) < 3:
        bin_edges = np.linspace(
            minimum_value,
            maximum_value,
            bins + 1,
        )

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    reference_counts, _ = np.histogram(
        reference,
        bins=bin_edges,
    )

    current_counts, _ = np.histogram(
        current,
        bins=bin_edges,
    )

    reference_percentages = (
        reference_counts / len(reference)
    )

    current_percentages = (
        current_counts / len(current)
    )

    reference_percentages = np.where(
        reference_percentages == 0,
        epsilon,
        reference_percentages,
    )

    current_percentages = np.where(
        current_percentages == 0,
        epsilon,
        current_percentages,
    )

    psi_values = (
        current_percentages - reference_percentages
    ) * np.log(
        current_percentages / reference_percentages
    )

    return float(np.sum(psi_values))


def classify_drift(
    psi_score: float,
    threshold: float,
) -> str:
    """Convert a PSI score into an understandable drift level."""
    if psi_score >= threshold:
        return "SIGNIFICANT"

    if psi_score >= 0.10:
        return "MODERATE"

    return "STABLE"


def detect_feature_drift(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    threshold: float,
    bins: int = 10,
) -> pd.DataFrame:
    """Calculate PSI for every model feature."""
    results: list[dict[str, Any]] = []

    for feature in FEATURE_COLUMNS:
        psi_score = calculate_psi(
            reference_values=reference_data[feature],
            current_values=current_data[feature],
            bins=bins,
        )

        results.append(
            {
                "feature": feature,
                "psi": round(psi_score, 4),
                "drift_level": classify_drift(
                    psi_score=psi_score,
                    threshold=threshold,
                ),
                "threshold_exceeded": psi_score >= threshold,
            }
        )

    return pd.DataFrame(results).sort_values(
        by="psi",
        ascending=False,
    )


def should_retrain(
    drift_results: pd.DataFrame,
    threshold: float,
) -> bool:
    """
    Decide whether retraining is required.

    Retraining occurs when at least one feature exceeds
    the configured PSI threshold.
    """
    return bool(
        (drift_results["psi"] >= threshold).any()
    )


def compare_years(
    reference_years: list[int],
    current_year: int,
) -> tuple[pd.DataFrame, bool]:
    """Compare reference years against one current year."""
    params = load_params()

    raw_data_directory = Path(
        params["paths"]["raw_data"]
    )

    threshold = float(
        params["drift"]["psi_threshold"]
    )

    reference_frames = [
        load_year_data(
            raw_data_directory=raw_data_directory,
            year=year,
        )
        for year in reference_years
    ]

    reference_data = pd.concat(
        reference_frames,
        ignore_index=True,
    )

    current_data = load_year_data(
        raw_data_directory=raw_data_directory,
        year=current_year,
    )

    drift_results = detect_feature_drift(
        reference_data=reference_data,
        current_data=current_data,
        threshold=threshold,
    )

    retrain_required = should_retrain(
        drift_results=drift_results,
        threshold=threshold,
    )

    return drift_results, retrain_required


def main() -> None:
    """Run a standalone drift check."""
    params = load_params()

    reference_years = params["data"]["train_years"]
    test_years = params["data"]["test_years"]

    if not test_years:
        raise ValueError(
            "No test years are configured in params.yaml."
        )

    current_year = test_years[0]

    drift_results, retrain_required = compare_years(
        reference_years=reference_years,
        current_year=current_year,
    )

    print(
        f"\nReference years: {reference_years}"
    )
    print(f"Current year: {current_year}")

    print("\nPSI drift results:")
    print(
        drift_results.to_string(
            index=False,
        )
    )

    decision = (
        "RETRAIN"
        if retrain_required
        else "NO ACTION"
    )

    print(f"\nPipeline decision: {decision}")


if __name__ == "__main__":
    main()
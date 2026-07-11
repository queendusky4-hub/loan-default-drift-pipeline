from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_params() -> dict:
    """Load project configuration from params.yaml."""
    with open("params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def generate_year_data(
    year: int,
    samples: int,
    random_generator: np.random.Generator,
) -> pd.DataFrame:
    """
    Generate synthetic loan applicant data.

    Drift mechanisms:
    1. Income increases gradually from 2021 to 2024.
    2. Debt-to-income ratios become less stable over time.
    3. The relationship between applicant features and default risk changes.
    4. Later years contain slightly more label noise.
    """

    year_offset = year - 2021

    # Applicant age remains relatively stable.
    age = random_generator.normal(
        loc=40 + (0.3 * year_offset),
        scale=10,
        size=samples,
    )
    age = np.clip(age, 18, 75)

    # Covariate drift: income rises each year.
    annual_income = random_generator.lognormal(
        mean=10.7 + (0.08 * year_offset),
        sigma=0.45,
        size=samples,
    )
    annual_income = np.clip(annual_income, 12_000, 250_000)

    # Loan amounts also rise gradually.
    loan_amount = random_generator.lognormal(
        mean=9.7 + (0.05 * year_offset),
        sigma=0.50,
        size=samples,
    )
    loan_amount = np.clip(loan_amount, 1_000, 100_000)

    # Credit score weakens slightly in later years.
    credit_score = random_generator.normal(
        loc=680 - (4 * year_offset),
        scale=55 + (2 * year_offset),
        size=samples,
    )
    credit_score = np.clip(credit_score, 300, 850)

    # Employment length changes slightly over time.
    employment_years = random_generator.gamma(
        shape=2.5,
        scale=3.0,
        size=samples,
    )
    employment_years = np.clip(employment_years, 0, 40)

    # Debt-to-income ratio becomes higher and more variable.
    debt_to_income = random_generator.beta(
        a=2.2 + (0.25 * year_offset),
        b=max(3.8 - (0.2 * year_offset), 1.5),
        size=samples,
    )
    debt_to_income = np.clip(debt_to_income, 0.02, 0.95)

    # Number of previous missed payments rises slightly.
    missed_payments = random_generator.poisson(
        lam=0.55 + (0.15 * year_offset),
        size=samples,
    )
    missed_payments = np.clip(missed_payments, 0, 10)

    # Concept drift: feature relationships change over time.
    income_effect = -0.000012 + (0.0000015 * year_offset)
    debt_effect = 3.4 + (0.35 * year_offset)
    credit_effect = -0.010 + (0.0006 * year_offset)

    linear_risk = (
        -1.20
        + income_effect * annual_income
        + 0.000020 * loan_amount
        + debt_effect * debt_to_income
        + credit_effect * (credit_score - 650)
        - 0.025 * employment_years
        + 0.32 * missed_payments
        + 0.007 * np.maximum(age - 55, 0)
    )

    default_probability = 1 / (1 + np.exp(-linear_risk))

    # Label noise gradually increases in later years.
    label_noise = 0.01 + (0.015 * year_offset)

    default = random_generator.binomial(
        n=1,
        p=default_probability,
        size=samples,
    )

    noise_mask = random_generator.random(samples) < label_noise
    default[noise_mask] = 1 - default[noise_mask]

    return pd.DataFrame(
        {
            "applicant_id": [
                f"{year}-{index:06d}" for index in range(1, samples + 1)
            ],
            "year": year,
            "age": age.round(0).astype(int),
            "annual_income": annual_income.round(2),
            "loan_amount": loan_amount.round(2),
            "credit_score": credit_score.round(0).astype(int),
            "employment_years": employment_years.round(1),
            "debt_to_income": debt_to_income.round(4),
            "missed_payments": missed_payments.astype(int),
            "default": default.astype(int),
        }
    )


def main() -> None:
    params = load_params()

    seed = params["seed"]
    samples_per_year = params["data"]["samples_per_year"]

    output_directory = Path(params["paths"]["raw_data"])
    output_directory.mkdir(parents=True, exist_ok=True)

    random_generator = np.random.default_rng(seed)

    all_years = sorted(
        set(
            params["data"]["train_years"]
            + params["data"]["test_years"]
        )
    )

    complete_dataset = []

    for year in all_years:
        year_data = generate_year_data(
            year=year,
            samples=samples_per_year,
            random_generator=random_generator,
        )

        output_file = output_directory / f"loan_applicants_{year}.csv"
        year_data.to_csv(output_file, index=False)

        complete_dataset.append(year_data)

        default_rate = year_data["default"].mean()

        print(
            f"{year}: generated {len(year_data):,} records | "
            f"default rate: {default_rate:.2%} | "
            f"saved to {output_file}"
        )

    combined_data = pd.concat(complete_dataset, ignore_index=True)
    combined_file = output_directory / "loan_applicants_all_years.csv"
    combined_data.to_csv(combined_file, index=False)

    print("\nData generation completed successfully.")
    print(f"Combined dataset saved to: {combined_file}")


if __name__ == "__main__":
    main()
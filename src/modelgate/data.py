"""Synthetic loan portfolios for a fictional lender, Kestrel Lending.

Every row is generated from a known model. No real customer, lender or economic
data is used anywhere in this project. Because the true probability of default
(``true_pd``) is known for each row, tests can check the validator's findings
against ground truth instead of against another model's opinion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FEATURES: tuple[str, ...] = (
    "age",
    "annual_income",
    "months_employed",
    "debt_to_income",
    "credit_utilisation",
    "num_delinquencies",
    "loan_amount",
    "interest_rate",
)
TARGET = "defaulted"
TRUE_PD = "true_pd"

BASELINE_UNEMPLOYMENT = 4.5  # percent
BASELINE_BASE_RATE = 4.0  # percent
_MEDIAN_INCOME = 32_000.0


@dataclass(frozen=True)
class Scenario:
    """Economic and population conditions a portfolio is generated under.

    ``unemployment_rate`` and ``base_rate`` are percentages. ``income_change`` is a
    fraction (``-0.1`` means incomes fall by 10%). ``utilisation_shift`` is added to
    every applicant's credit utilisation. ``age_shift`` moves the applicant
    population without changing the economy, which is useful for testing drift
    detection on its own.
    """

    name: str = "baseline"
    unemployment_rate: float = BASELINE_UNEMPLOYMENT
    base_rate: float = BASELINE_BASE_RATE
    income_change: float = 0.0
    utilisation_shift: float = 0.0
    age_shift: float = 0.0

    def __post_init__(self) -> None:
        checks = [
            (0.0 <= self.unemployment_rate <= 50.0, "unemployment_rate must be within 0-50"),
            (-5.0 <= self.base_rate <= 50.0, "base_rate must be within -5-50"),
            (-0.9 <= self.income_change <= 1.0, "income_change must be within -0.9-1.0"),
            (-1.0 <= self.utilisation_shift <= 1.0, "utilisation_shift must be within -1-1"),
            (-30.0 <= self.age_shift <= 30.0, "age_shift must be within -30-30"),
        ]
        for ok, message in checks:
            if not ok:
                raise ValueError(f"Scenario {self.name!r}: {message}")


BASELINE = Scenario()


def _sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    return 1.0 / (1.0 + np.exp(-z))


def true_log_odds(frame: pd.DataFrame, scenario: Scenario) -> NDArray[np.float64]:
    """Log-odds of default under the generator's true model.

    The coefficients are fixed and documented here so that validation findings
    (for example "default risk rises with debt-to-income") can be checked against
    the truth.
    """
    z = (
        -3.1
        + 2.2 * (frame["debt_to_income"].to_numpy(float) - 0.35)
        + 1.8 * (frame["credit_utilisation"].to_numpy(float) - 0.33)
        + 0.45 * frame["num_delinquencies"].to_numpy(float)
        - 0.6 * (np.log(frame["annual_income"].to_numpy(float)) - np.log(_MEDIAN_INCOME))
        - 0.004 * (frame["months_employed"].to_numpy(float) - 60.0)
        + 0.12 * (frame["interest_rate"].to_numpy(float) - 8.5)
        - 0.01 * (frame["age"].to_numpy(float) - 45.0)
        + 0.25 * (scenario.unemployment_rate - BASELINE_UNEMPLOYMENT)
    )
    return np.asarray(z, dtype=np.float64)


def generate_portfolio(n: int, seed: int, scenario: Scenario = BASELINE) -> pd.DataFrame:
    """Generate ``n`` synthetic loans under ``scenario``.

    Returns a frame with the columns in :data:`FEATURES`, the observed outcome
    :data:`TARGET` (0 or 1) and the generator's true probability :data:`TRUE_PD`.
    The same ``n``, ``seed`` and ``scenario`` always give the same frame.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer")
    rng = np.random.default_rng(seed)

    age = np.clip(rng.integers(21, 71, size=n) + scenario.age_shift, 18, 85)
    base_income = np.exp(rng.normal(np.log(_MEDIAN_INCOME), 0.45, size=n))
    annual_income = np.round(base_income * (1.0 + scenario.income_change), 2)
    months_employed = np.clip(np.round(rng.gamma(2.0, 30.0, size=n)), 0, 480)
    # Debt is fixed in money terms, so a fall in income raises debt-to-income.
    debt_to_income = np.clip(
        rng.beta(2.5, 5.0, size=n) * 1.1 / (1.0 + scenario.income_change), 0, 2
    )
    credit_utilisation = np.clip(rng.beta(2.0, 4.0, size=n) + scenario.utilisation_shift, 0, 1)
    delinquency_rate = max(0.25 + 0.04 * (scenario.unemployment_rate - BASELINE_UNEMPLOYMENT), 0.01)
    num_delinquencies = rng.poisson(delinquency_rate, size=n)
    loan_amount = np.round(np.clip(base_income * rng.uniform(0.05, 0.4, size=n), 500, 60_000), -1)
    interest_rate = np.clip(
        scenario.base_rate
        + 2.5
        + 6.0 * credit_utilisation
        + 0.8 * num_delinquencies
        + rng.normal(0.0, 0.75, size=n),
        0.5,
        40.0,
    )

    frame = pd.DataFrame(
        {
            "age": age.astype(float),
            "annual_income": annual_income,
            "months_employed": months_employed.astype(float),
            "debt_to_income": debt_to_income,
            "credit_utilisation": credit_utilisation,
            "num_delinquencies": num_delinquencies.astype(float),
            "loan_amount": loan_amount,
            "interest_rate": np.round(interest_rate, 3),
        }
    )
    pd_true = _sigmoid(true_log_odds(frame, scenario))
    frame[TARGET] = (rng.random(n) < pd_true).astype(int)
    frame[TRUE_PD] = pd_true
    frame.attrs["scenario"] = scenario.name
    return frame

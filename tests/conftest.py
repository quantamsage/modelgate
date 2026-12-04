from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from modelgate.data import FEATURES, TARGET, generate_portfolio


class FormulaModel:
    """A classifier with a known formula, so explanations have exact answers.

    Probability = sigmoid(sum(weights[f] * x[f])) over the given features; every
    other column has no effect at all.
    """

    def __init__(self, weights: dict[str, float]) -> None:
        self.weights = weights

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        z = np.zeros(len(X))
        for name, weight in self.weights.items():
            z = z + weight * X[name].to_numpy(float)
        p = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1 - p, p])


@pytest.fixture(scope="session")
def train_frame() -> pd.DataFrame:
    return generate_portfolio(30_000, seed=1001)


@pytest.fixture(scope="session")
def test_frame() -> pd.DataFrame:
    return generate_portfolio(10_000, seed=1002)


@pytest.fixture(scope="session")
def trained_model(train_frame: pd.DataFrame) -> HistGradientBoostingClassifier:
    """A gradient-boosted model trained on baseline data, with policy monotonicity enforced."""
    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        random_state=0,
        monotonic_cst={"debt_to_income": 1, "credit_utilisation": 1, "annual_income": -1},
    )
    return model.fit(train_frame[list(FEATURES)], train_frame[TARGET])

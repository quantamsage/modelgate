"""Model explanations: SHAP feature importance and partial-dependence checks.

Validators need two different things from explanations. Global importance
answers "what drives this model?"; a monotonicity check answers "does it move
the way credit policy says it should?" (more debt should never lower predicted
risk). Both work on any classifier with ``predict_proba``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Literal, Protocol

import numpy as np
import pandas as pd
import shap
from numpy.typing import NDArray

Direction = Literal["increasing", "decreasing"]


class Classifier(Protocol):
    def predict_proba(self, X: pd.DataFrame) -> NDArray[np.float64]: ...  # noqa: N803


def default_probability(model: Classifier, X: pd.DataFrame) -> NDArray[np.float64]:  # noqa: N803
    """Probability of the positive class (default), validated."""
    proba = np.asarray(model.predict_proba(X), dtype=np.float64)
    if proba.ndim != 2 or proba.shape != (len(X), 2):
        raise ValueError(f"predict_proba must return shape ({len(X)}, 2), got {proba.shape}")
    return proba[:, 1]


def shap_importance(
    model: Classifier,
    X: pd.DataFrame,  # noqa: N803
    *,
    sample_size: int = 300,
    background_size: int = 100,
    seed: int = 0,
) -> dict[str, float]:
    """Mean absolute SHAP value per feature, in probability units, largest first.

    Uses SHAP's model-agnostic permutation explainer with an independent masker,
    so it works for any classifier, not only tree models. Rows are sampled for
    speed; the seed makes the sample and the result reproducible.
    """
    if sample_size < 1 or background_size < 1:
        raise ValueError("sample_size and background_size must be at least 1")
    if X.empty:
        raise ValueError("no rows to explain")
    rows = X.sample(n=min(sample_size, len(X)), random_state=seed)
    background = X.sample(n=min(background_size, len(X)), random_state=seed + 1)

    def predict(values: NDArray[np.float64]) -> NDArray[np.float64]:
        return default_probability(model, pd.DataFrame(values, columns=X.columns))

    explainer = shap.PermutationExplainer(
        predict,
        # max_samples must be set: SHAP otherwise caps the background at 100 rows
        # without telling the caller.
        shap.maskers.Independent(background.to_numpy(float), max_samples=len(background)),
        seed=seed,
    )
    explanation = explainer(rows.to_numpy(float), silent=True)
    mean_abs = np.abs(np.asarray(explanation.values)).mean(axis=0)
    ranked = sorted(zip(X.columns, mean_abs, strict=True), key=lambda kv: kv[1], reverse=True)
    return {str(name): float(value) for name, value in ranked}


def partial_dependence(
    model: Classifier,
    X: pd.DataFrame,  # noqa: N803
    feature: str,
    *,
    grid_points: int = 20,
    sample_size: int = 2_000,
    seed: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Average predicted default probability as ``feature`` is set to each grid value.

    The grid spans the 5th to 95th percentile of the feature, so sparse tails do
    not dominate the curve.
    """
    if feature not in X.columns:
        raise ValueError(f"unknown feature {feature!r}")
    if grid_points < 2:
        raise ValueError("grid_points must be at least 2")
    rows = X.sample(n=min(sample_size, len(X)), random_state=seed)
    lo, hi = np.quantile(rows[feature].to_numpy(float), [0.05, 0.95])
    grid = np.unique(np.linspace(lo, hi, grid_points))
    curve = np.empty(grid.size)
    for i, value in enumerate(grid):
        modified = rows.copy()
        modified[feature] = value
        curve[i] = default_probability(model, modified).mean()
    return grid, curve


@dataclass(frozen=True)
class MonotonicityCheck:
    feature: str
    expected: Direction
    worst_reversal: float
    tolerance: float
    passed: bool

    def as_dict(self) -> dict[str, str | float | bool]:
        return asdict(self)


def check_monotonicity(
    model: Classifier,
    X: pd.DataFrame,  # noqa: N803
    expectations: dict[str, Direction],
    *,
    tolerance: float = 0.0,
    grid_points: int = 20,
    seed: int = 0,
) -> list[MonotonicityCheck]:
    """Check each partial-dependence curve moves in the expected direction.

    ``worst_reversal`` is the largest step against the expected direction, in
    probability units. A check passes when it is at most ``tolerance``, which
    allows for the small wiggles tree ensembles produce.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    results = []
    for feature, expected in expectations.items():
        if expected not in ("increasing", "decreasing"):
            raise ValueError(f"{feature}: direction must be 'increasing' or 'decreasing'")
        _, curve = partial_dependence(model, X, feature, grid_points=grid_points, seed=seed)
        steps = np.diff(curve)
        against = -steps if expected == "increasing" else steps
        worst = float(np.max(against)) if against.size else 0.0
        # Clamp to zero; `max(-0.0, 0.0)` would keep -0.0 and print as "-0.00000".
        worst = worst if worst > 0.0 else 0.0
        results.append(
            MonotonicityCheck(
                feature=feature,
                expected=expected,
                worst_reversal=worst,
                tolerance=tolerance,
                passed=worst <= tolerance,
            )
        )
    return results


def top_features(importance: dict[str, float], k: int) -> Sequence[str]:
    """The ``k`` most important features."""
    return list(importance)[:k]

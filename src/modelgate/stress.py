"""Stress testing: how the model behaves when the economy turns.

A model trained in a calm economy only sees borrower features; it has no input
for unemployment or interest rates. In a downturn default rates rise for
reasons the model cannot see, so it under-predicts. Stress testing measures how
badly, per scenario.

In a bank, scenario portfolios come from an economic scenario-expansion
process. Here the synthetic generator plays that role: each scenario produces a
portfolio with known outcomes, and the model is scored on it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from modelgate.data import BASELINE, FEATURES, TARGET, Scenario, generate_portfolio
from modelgate.explain import Classifier, default_probability
from modelgate.metrics import auc, calibration_in_the_large


@dataclass(frozen=True)
class StressResult:
    scenario: str
    rows: int
    observed_default_rate: float
    predicted_default_rate: float
    calibration_in_the_large: float
    auc: float
    auc_change: float

    @property
    def under_prediction_ratio(self) -> float:
        """Observed / predicted default rate; above 1 means the model under-predicts."""
        return self.observed_default_rate / self.predicted_default_rate

    def as_dict(self) -> dict[str, str | int | float]:
        return {**asdict(self), "under_prediction_ratio": self.under_prediction_ratio}


def run_stress(
    model: Classifier,
    scenarios: Sequence[Scenario],
    *,
    rows: int = 20_000,
    seed: int = 0,
) -> list[StressResult]:
    """Score the model on a baseline portfolio and on each scenario.

    Every portfolio uses the same seed, so the borrowers are drawn the same way
    and differences come from the scenario, not from sampling. The baseline is
    always reported first; ``auc_change`` is relative to it.
    """
    if not scenarios:
        raise ValueError("at least one scenario is required")
    names = [s.name for s in scenarios]
    if len(set(names)) != len(names) or BASELINE.name in names:
        raise ValueError("scenario names must be unique and must not be 'baseline'")

    def score(scenario: Scenario) -> tuple[int, float, float, float, float]:
        frame = generate_portfolio(rows, seed=seed, scenario=scenario)
        y = frame[TARGET].to_numpy()
        p = default_probability(model, frame[list(FEATURES)])
        return (
            len(frame),
            float(y.mean()),
            float(np.mean(p)),
            calibration_in_the_large(y, p),
            auc(y, p),
        )

    n, observed, predicted, citl, base_auc = score(BASELINE)
    results = [StressResult(BASELINE.name, n, observed, predicted, citl, base_auc, 0.0)]
    for scenario in scenarios:
        n, observed, predicted, citl, scenario_auc = score(scenario)
        results.append(
            StressResult(
                scenario.name, n, observed, predicted, citl, scenario_auc, scenario_auc - base_auc
            )
        )
    return results

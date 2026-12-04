import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from modelgate.data import TRUE_PD, Scenario, generate_portfolio
from modelgate.stress import StressResult, run_stress

MILD = Scenario("mild_recession", unemployment_rate=6.5, base_rate=5.0, income_change=-0.03)
SEVERE = Scenario(
    "severe_recession",
    unemployment_rate=9.0,
    base_rate=7.0,
    income_change=-0.1,
    utilisation_shift=0.1,
)


class OracleModel:
    """Returns the generator's true probability by regenerating the same rows.

    It knows the economy, so it should stay calibrated under stress. The rows
    are matched by position, which works because run_stress scores portfolios
    generated with a fixed seed.
    """

    def __init__(self, scenario_frames: list[pd.DataFrame]) -> None:
        self.frames = scenario_frames
        self.calls = 0

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        frame = self.frames[self.calls]
        self.calls += 1
        assert len(frame) == len(X)
        p = frame[TRUE_PD].to_numpy()
        return np.column_stack([1 - p, p])


@pytest.fixture(scope="module")
def results(trained_model: HistGradientBoostingClassifier) -> dict[str, StressResult]:
    out = run_stress(trained_model, [MILD, SEVERE], rows=15_000, seed=7)
    return {r.scenario: r for r in out}


def test_baseline_first_and_calibrated(results: dict[str, StressResult]) -> None:
    assert next(iter(results)) == "baseline"
    base = results["baseline"]
    assert base.auc_change == 0.0
    assert abs(base.calibration_in_the_large) < 0.01
    assert 0.8 < base.under_prediction_ratio < 1.25


def test_baseline_trained_model_under_predicts_in_a_downturn(
    results: dict[str, StressResult],
) -> None:
    # The model has no unemployment input, so it misses part of the rise.
    mild, severe = results["mild_recession"], results["severe_recession"]
    assert severe.observed_default_rate > mild.observed_default_rate
    assert mild.observed_default_rate > results["baseline"].observed_default_rate
    assert mild.calibration_in_the_large < -0.01
    assert severe.calibration_in_the_large < mild.calibration_in_the_large
    assert severe.under_prediction_ratio > 1.3
    # It still sees the borrower-level changes, so predicted rates rise too.
    assert severe.predicted_default_rate > results["baseline"].predicted_default_rate


def test_ranking_degrades_less_than_calibration(results: dict[str, StressResult]) -> None:
    severe = results["severe_recession"]
    assert abs(severe.auc_change) < 0.08
    assert severe.as_dict()["under_prediction_ratio"] == severe.under_prediction_ratio


def test_oracle_stays_calibrated_under_stress() -> None:
    frames = [generate_portfolio(8_000, seed=3, scenario=s) for s in (Scenario(), SEVERE)]
    oracle = OracleModel(frames)
    out = run_stress(oracle, [SEVERE], rows=8_000, seed=3)  # type: ignore[arg-type]
    assert oracle.calls == 2
    assert all(abs(r.calibration_in_the_large) < 0.015 for r in out)


def test_unchanged_economy_reproduces_baseline_exactly(
    trained_model: HistGradientBoostingClassifier,
) -> None:
    # Same borrowers, same economy, different name: every number must match the
    # baseline exactly. A different seed per scenario would break this.
    out = run_stress(trained_model, [Scenario("control")], rows=4_000, seed=2)
    base, control = out
    assert control.observed_default_rate == base.observed_default_rate
    assert control.predicted_default_rate == base.predicted_default_rate
    assert control.auc_change == 0.0


def test_auc_change_is_scenario_minus_baseline(results: dict[str, StressResult]) -> None:
    for name in ("mild_recession", "severe_recession"):
        r = results[name]
        assert r.auc_change == pytest.approx(r.auc - results["baseline"].auc, abs=1e-15)


def test_same_seed_is_reproducible(trained_model: HistGradientBoostingClassifier) -> None:
    a = run_stress(trained_model, [MILD], rows=3_000, seed=11)
    b = run_stress(trained_model, [MILD], rows=3_000, seed=11)
    assert a == b


@pytest.mark.parametrize(
    "scenarios",
    [[], [MILD, MILD], [Scenario("baseline", unemployment_rate=7.0)]],
)
def test_rejects_bad_scenario_lists(
    trained_model: HistGradientBoostingClassifier, scenarios: list[Scenario]
) -> None:
    with pytest.raises(ValueError, match="scenario"):
        run_stress(trained_model, scenarios, rows=100)

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from conftest import FormulaModel
from modelgate.data import FEATURES
from modelgate.explain import (
    check_monotonicity,
    default_probability,
    partial_dependence,
    shap_importance,
    top_features,
)


@pytest.fixture(scope="module")
def small_x() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(400, 3)), columns=["a", "b", "noise"])


def test_shap_gives_zero_importance_to_unused_feature(small_x: pd.DataFrame) -> None:
    model = FormulaModel({"a": 2.0, "b": -0.5})
    importance = shap_importance(model, small_x, sample_size=100, background_size=50)
    assert list(importance) == ["a", "b", "noise"]
    assert importance["noise"] == pytest.approx(0.0, abs=1e-12)
    assert importance["a"] > 2 * importance["b"] > 0


def test_shap_values_add_up_to_prediction_minus_baseline(small_x: pd.DataFrame) -> None:
    # Efficiency property: for a single-feature model, that feature's SHAP value
    # is exactly the prediction minus the average prediction over the background.
    model = FormulaModel({"a": 1.5})
    importance = shap_importance(model, small_x, sample_size=400, background_size=400)
    p = default_probability(model, small_x)
    assert importance["a"] == pytest.approx(np.abs(p - p.mean()).mean(), rel=1e-6)


def test_shap_is_reproducible(small_x: pd.DataFrame) -> None:
    model = FormulaModel({"a": 1.0, "b": 1.0})
    first = shap_importance(model, small_x, sample_size=50, background_size=20, seed=4)
    second = shap_importance(model, small_x, sample_size=50, background_size=20, seed=4)
    assert first == second


def test_shap_on_trained_model_ranks_true_drivers_high(
    trained_model: HistGradientBoostingClassifier, test_frame: pd.DataFrame
) -> None:
    importance = shap_importance(
        trained_model, test_frame[list(FEATURES)], sample_size=150, background_size=50
    )
    # loan_amount is not in the generator's true model at all.
    assert set(top_features(importance, 3)) <= {
        "debt_to_income",
        "credit_utilisation",
        "interest_rate",
        "num_delinquencies",
        "annual_income",
    }
    assert importance["loan_amount"] < importance["debt_to_income"] / 3


@pytest.mark.parametrize("kwargs", [{"sample_size": 0}, {"background_size": 0}])
def test_shap_rejects_bad_sizes(small_x: pd.DataFrame, kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        shap_importance(FormulaModel({"a": 1.0}), small_x, **kwargs)


def test_shap_rejects_empty_frame() -> None:
    with pytest.raises(ValueError, match="no rows"):
        shap_importance(FormulaModel({"a": 1.0}), pd.DataFrame({"a": []}))


def test_bad_predict_proba_shape_is_rejected(small_x: pd.DataFrame) -> None:
    class OneColumn:
        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
            return np.zeros((len(X), 1))

    with pytest.raises(ValueError, match="shape"):
        default_probability(OneColumn(), small_x)  # type: ignore[arg-type]


def test_partial_dependence_matches_formula(small_x: pd.DataFrame) -> None:
    model = FormulaModel({"a": 1.0})
    grid, curve = partial_dependence(model, small_x, "a", grid_points=5)
    lo, hi = np.quantile(small_x["a"], [0.05, 0.95])
    np.testing.assert_allclose(grid, np.linspace(lo, hi, 5))
    np.testing.assert_allclose(curve, 1 / (1 + np.exp(-grid)))


def test_partial_dependence_is_flat_for_unused_feature(small_x: pd.DataFrame) -> None:
    _, curve = partial_dependence(FormulaModel({"a": 1.0}), small_x, "noise")
    assert np.ptp(curve) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("feature", "points", "message"), [("missing", 10, "unknown feature"), ("a", 1, "grid")]
)
def test_partial_dependence_rejects_bad_arguments(
    small_x: pd.DataFrame, feature: str, points: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        partial_dependence(FormulaModel({"a": 1.0}), small_x, feature, grid_points=points)


def test_monotonicity_passes_and_fails_on_known_formula(small_x: pd.DataFrame) -> None:
    model = FormulaModel({"a": 2.0, "b": -1.0})
    results = {
        r.feature: r
        for r in check_monotonicity(model, small_x, {"a": "increasing", "b": "increasing"})
    }
    assert results["a"].passed
    assert results["a"].worst_reversal == 0.0
    assert not results["b"].passed
    assert results["b"].worst_reversal > 0.01
    assert set(results["b"].as_dict()) == {
        "feature",
        "expected",
        "worst_reversal",
        "tolerance",
        "passed",
    }


def test_monotonicity_tolerance_absorbs_small_wiggles(small_x: pd.DataFrame) -> None:
    model = FormulaModel({"b": -0.01})
    strict = check_monotonicity(model, small_x, {"b": "increasing"})[0]
    lenient = check_monotonicity(model, small_x, {"b": "increasing"}, tolerance=0.01)[0]
    assert not strict.passed
    assert lenient.passed


def test_policy_constrained_model_is_monotonic(
    trained_model: HistGradientBoostingClassifier, test_frame: pd.DataFrame
) -> None:
    results = check_monotonicity(
        trained_model,
        test_frame[list(FEATURES)],
        {
            "debt_to_income": "increasing",
            "credit_utilisation": "increasing",
            "annual_income": "decreasing",
        },
    )
    assert all(r.passed for r in results), results


def test_unconstrained_model_breaks_policy_on_spurious_feature(
    train_frame: pd.DataFrame, test_frame: pd.DataFrame
) -> None:
    # loan_amount has no true effect, so an unconstrained model's curve for it
    # is noise and will move "the wrong way" somewhere. A validator must see that.
    model = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(
        train_frame[list(FEATURES)], train_frame["defaulted"]
    )
    result = check_monotonicity(model, test_frame[list(FEATURES)], {"loan_amount": "increasing"})[0]
    assert not result.passed


@pytest.mark.parametrize(("direction", "tolerance"), [("upwards", 0.0), ("increasing", -0.1)])
def test_monotonicity_rejects_bad_settings(
    small_x: pd.DataFrame, direction: str, tolerance: float
) -> None:
    with pytest.raises(ValueError, match=r"direction|tolerance"):
        check_monotonicity(
            FormulaModel({"a": 1.0}),
            small_x,
            {"a": direction},  # type: ignore[dict-item]
            tolerance=tolerance,
        )


def test_flat_curve_reports_positive_zero(small_x: pd.DataFrame) -> None:
    # A curve that never moves must report 0.0, not -0.0 ("-0.00000" in reports).
    result = check_monotonicity(FormulaModel({"a": 1.0}), small_x, {"noise": "increasing"})[0]
    assert result.passed
    assert str(result.worst_reversal) == "0.0"

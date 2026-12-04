from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from modelgate import gate as gate_module
from modelgate.criteria import Criteria, load_criteria
from modelgate.data import FEATURES, TARGET, Scenario, generate_portfolio
from modelgate.gate import CheckResult, run_gate
from modelgate.metrics import Estimate

EXAMPLE = Path(__file__).parent.parent / "examples" / "criteria.yaml"
FAST = {"n_resamples": 100, "stress_rows": 4_000, "shap_rows": 40}


def criteria(**sections: object) -> Criteria:
    return Criteria.model_validate({"model_name": "test", "settings": FAST, **sections})


@pytest.fixture(scope="module")
def current() -> pd.DataFrame:
    return generate_portfolio(12_000, seed=2001)


# Criteria file -------------------------------------------------------------


def test_example_criteria_file_loads() -> None:
    loaded = load_criteria(EXAMPLE)
    assert loaded.model_name == "kestrel-pd"
    assert loaded.stress is not None
    assert [s.name for s in loaded.stress.scenarios] == ["mild_recession", "severe_recession"]
    assert loaded.explainability.monotonic["annual_income"] == "decreasing"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("model_name: x\nperformance:\n  max_ecee: 0.1\n", "max_ecee"),
        ("model_name: x\nperformance:\n  min_auc_lower: 0.3\n", "min_auc_lower"),
        ("model_name: x\nexplainability:\n  monotonic:\n    age: upwards\n", "age"),
        ("performance: {}\n", "model_name"),
        ("- just\n- a list\n", "mapping"),
        ("model_name: [unclosed\n", "not valid YAML"),
        (
            "model_name: x\nstress:\n  scenarios:\n    - name: a\n    - name: a\n",
            "unique",
        ),
        (
            "model_name: x\nstress:\n  scenarios:\n    - name: a\n      unemployment_rate: 80\n",
            "unemployment_rate",
        ),
        ("model_name: x\nstress:\n  scenarios: []\n", "scenarios"),
    ],
)
def test_invalid_criteria_are_rejected_with_reason(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_criteria(path)


def test_missing_criteria_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        load_criteria(tmp_path / "nope.yaml")


# Gate ------------------------------------------------------------------------


def test_good_model_on_stable_population_passes(
    trained_model: HistGradientBoostingClassifier,
    train_frame: pd.DataFrame,
    current: pd.DataFrame,
) -> None:
    c = criteria(
        performance={
            "min_auc_lower": 0.65,
            "max_brier": 0.07,
            "max_ece": 0.02,
            "max_abs_calibration_in_the_large": 0.01,
        },
        drift={"max_feature_psi": 0.1, "max_score_psi": 0.1},
        explainability={"monotonic": {"debt_to_income": "increasing"}, "tolerance": 0.001},
    )
    result = run_gate(trained_model, train_frame, current, c)
    assert result.passed, result.failures
    assert {ch.check for ch in result.checks} == {
        "auc_lower",
        "brier",
        "ece",
        "abs_calibration_in_the_large",
        "max_feature_psi",
        "score_psi",
        "monotonic_debt_to_income",
    }
    assert result.rows_reference == len(train_frame)
    assert next(iter(result.importance)) in FEATURES
    assert result.stress == []


def test_unset_criteria_are_measured_but_not_checked(
    trained_model: HistGradientBoostingClassifier,
    train_frame: pd.DataFrame,
    current: pd.DataFrame,
) -> None:
    result = run_gate(trained_model, train_frame, current, criteria())
    assert result.checks == []
    assert result.passed
    assert set(result.metrics) >= {"auc", "brier"}
    assert len(result.drift) == len(FEATURES)


def test_auc_floor_uses_lower_bound_not_point(
    trained_model: HistGradientBoostingClassifier,
    train_frame: pd.DataFrame,
    current: pd.DataFrame,
) -> None:
    probe = run_gate(trained_model, train_frame, current, criteria())
    auc = probe.metrics["auc"]
    assert auc.lower is not None
    between = (auc.lower + auc.value) / 2  # above the lower bound, below the point
    result = run_gate(
        trained_model, train_frame, current, criteria(performance={"min_auc_lower": between})
    )
    check = result.checks[0]
    assert check.check == "auc_lower"
    assert not check.passed
    assert check.observed == auc.lower


def test_auc_floor_fails_when_no_interval_exists(
    trained_model: HistGradientBoostingClassifier,
    train_frame: pd.DataFrame,
    current: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # If too few resamples succeed there is no lower bound; the gate must fail
    # the check rather than skip it or compare against the point estimate.
    real_evaluate = gate_module.evaluate

    def no_interval(*args: object, **kwargs: object) -> dict[str, Estimate]:
        out = real_evaluate(*args, **kwargs)  # type: ignore[arg-type]
        out["auc"] = Estimate(value=0.99, resamples=1)
        return out

    monkeypatch.setattr(gate_module, "evaluate", no_interval)
    result = run_gate(
        trained_model, train_frame, current, criteria(performance={"min_auc_lower": 0.6})
    )
    check = result.checks[0]
    assert not check.passed
    assert np.isnan(check.observed)
    assert "no bootstrap interval" in check.detail


def test_miscalibrated_model_fails_calibration_checks(
    trained_model: HistGradientBoostingClassifier,
    train_frame: pd.DataFrame,
    current: pd.DataFrame,
) -> None:
    class Halved:
        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
            p = trained_model.predict_proba(X)[:, 1] / 2
            return np.column_stack([1 - p, p])

    c = criteria(performance={"max_ece": 0.02, "max_abs_calibration_in_the_large": 0.01})
    result = run_gate(Halved(), train_frame, current, c)  # type: ignore[arg-type]
    assert not result.passed
    citl = next(ch for ch in result.checks if ch.check == "abs_calibration_in_the_large")
    assert not citl.passed
    assert citl.detail == "model under-predicts defaults"


def test_population_shift_fails_drift_checks(
    trained_model: HistGradientBoostingClassifier, train_frame: pd.DataFrame
) -> None:
    shifted = generate_portfolio(8_000, seed=2002, scenario=Scenario("util", utilisation_shift=0.2))
    c = criteria(drift={"max_feature_psi": 0.25, "max_score_psi": 0.1})
    result = run_gate(trained_model, train_frame, shifted, c)
    by_check = {ch.check: ch for ch in result.checks}
    assert not by_check["max_feature_psi"].passed
    assert "credit_utilisation" in by_check["max_feature_psi"].detail
    assert not by_check["score_psi"].passed


def test_policy_violation_fails_explainability(
    train_frame: pd.DataFrame, current: pd.DataFrame
) -> None:
    unconstrained = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(
        train_frame[list(FEATURES)], train_frame[TARGET]
    )
    c = criteria(explainability={"monotonic": {"loan_amount": "increasing"}})
    result = run_gate(unconstrained, train_frame, current, c)
    assert not result.passed
    assert result.failures[0].check == "monotonic_loan_amount"


def test_unknown_monotonic_feature_is_an_error(
    trained_model: HistGradientBoostingClassifier,
    train_frame: pd.DataFrame,
    current: pd.DataFrame,
) -> None:
    c = criteria(explainability={"monotonic": {"shoe_size": "increasing"}})
    with pytest.raises(ValueError, match="monotonic criteria name unknown features: shoe_size"):
        run_gate(trained_model, train_frame, current, c)


def test_stress_checks_flag_under_prediction(
    trained_model: HistGradientBoostingClassifier,
    train_frame: pd.DataFrame,
    current: pd.DataFrame,
) -> None:
    stress = load_criteria(EXAMPLE).stress
    assert stress is not None
    c = criteria(stress=stress.model_dump())
    result = run_gate(trained_model, train_frame, current, c)
    by_check = {ch.check: ch for ch in result.checks}
    assert set(by_check) == {
        "under_prediction_mild_recession",
        "auc_drop_mild_recession",
        "under_prediction_severe_recession",
        "auc_drop_severe_recession",
    }
    assert by_check["under_prediction_mild_recession"].passed
    assert not by_check["under_prediction_severe_recession"].passed
    # One failing check fails the whole gate, even when others pass.
    assert not result.passed
    assert [f.check for f in result.failures] == ["under_prediction_severe_recession"]
    assert [s.scenario for s in result.stress] == ["baseline", "mild_recession", "severe_recession"]


@pytest.mark.parametrize(
    ("which", "drop", "message"),
    [
        ("reference", "age", "reference data is missing columns: age"),
        ("current", TARGET, "current data is missing columns: defaulted"),
    ],
)
def test_missing_columns_are_reported(
    trained_model: HistGradientBoostingClassifier,
    train_frame: pd.DataFrame,
    current: pd.DataFrame,
    which: str,
    drop: str,
    message: str,
) -> None:
    ref, cur = train_frame, current
    if which == "reference":
        ref = ref.drop(columns=[drop])
    else:
        cur = cur.drop(columns=[drop])
    with pytest.raises(ValueError, match=message):
        run_gate(trained_model, ref, cur, criteria())


def test_empty_current_is_rejected(
    trained_model: HistGradientBoostingClassifier, train_frame: pd.DataFrame
) -> None:
    with pytest.raises(ValueError, match="no rows"):
        run_gate(trained_model, train_frame, train_frame.iloc[:0], criteria())


def test_check_result_records_threshold() -> None:
    ch = CheckResult("drift", "score_psi", 0.2, 0.1, False)
    assert ch.detail == ""


def test_stress_with_only_auc_limit_checks_only_auc(
    trained_model: HistGradientBoostingClassifier,
    train_frame: pd.DataFrame,
    current: pd.DataFrame,
) -> None:
    c = criteria(
        stress={"max_auc_drop": 0.05, "scenarios": [{"name": "mild", "unemployment_rate": 6.5}]}
    )
    result = run_gate(trained_model, train_frame, current, c)
    assert [ch.check for ch in result.checks] == ["auc_drop_mild"]


def test_stress_with_only_ratio_limit_checks_only_ratio(
    trained_model: HistGradientBoostingClassifier,
    train_frame: pd.DataFrame,
    current: pd.DataFrame,
) -> None:
    c = criteria(
        stress={
            "max_under_prediction_ratio": 3.0,
            "scenarios": [{"name": "mild", "unemployment_rate": 6.5}],
        }
    )
    result = run_gate(trained_model, train_frame, current, c)
    assert [ch.check for ch in result.checks] == ["under_prediction_mild"]
    assert result.passed

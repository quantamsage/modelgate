import math

import numpy as np
import pandas as pd
import pytest

from modelgate.data import FEATURES, Scenario, generate_portfolio
from modelgate.drift import classify, drift_report, population_stability_index

SEVERE = Scenario(
    "severe", unemployment_rate=9.0, base_rate=7.0, income_change=-0.1, utilisation_shift=0.1
)


def test_psi_hand_example() -> None:
    # Two reference bins split at 2.5, shares 0.5 / 0.5.
    # Current shares 0.75 / 0.25:
    # 0.25 * ln(1.5) + (-0.25) * ln(0.5) = 0.101366 + 0.173287
    psi = population_stability_index([1, 2, 3, 4], [1, 1, 1, 4], n_bins=2)
    assert psi == pytest.approx(0.25 * math.log(1.5) - 0.25 * math.log(0.5))


def test_psi_of_identical_samples_is_zero() -> None:
    x = np.random.default_rng(0).normal(size=5_000)
    assert population_stability_index(x, x) == 0.0


def test_psi_values_outside_reference_range_fall_in_edge_bins() -> None:
    # Every current value is above the reference maximum: all in the top bin.
    ref = np.arange(100, dtype=float)
    cur = np.full(100, 1_000.0)
    # Top bin: ref share 0.1, cur share 1.0 -> 0.9 * ln(10).
    # Other 9 bins: cur share floored at 1e-4 -> each (1e-4 - 0.1) * ln(1e-3).
    expected = 0.9 * math.log(10) + 9 * (1e-4 - 0.1) * math.log(1e-4 / 0.1)
    assert population_stability_index(ref, cur) == pytest.approx(expected)


def test_psi_handles_discrete_values_without_empty_bins() -> None:
    # A count feature with three distinct values. Edge ties stay together, so
    # the index is computed on three real bins and stays finite and small.
    rng = np.random.default_rng(1)
    ref = rng.poisson(0.25, size=20_000).astype(float)
    cur = rng.poisson(0.25, size=20_000).astype(float)
    psi = population_stability_index(ref, cur)
    assert psi < 0.01


def test_psi_grows_with_the_size_of_the_shift() -> None:
    ref = generate_portfolio(20_000, seed=1)["age"]
    values = [
        population_stability_index(
            ref, generate_portfolio(20_000, seed=2, scenario=Scenario("a", age_shift=s))["age"]
        )
        for s in (0, 2, 5, 10)
    ]
    assert values == sorted(values)
    assert values[0] < 0.01
    assert values[-1] > 0.25


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"n_bins": 1}, "n_bins"), ({"epsilon": 0.0}, "epsilon"), ({"epsilon": 0.5}, "epsilon")],
)
def test_psi_rejects_bad_settings(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        population_stability_index([1, 2, 3], [1, 2, 3], **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("ref", "cur", "message"),
    [
        ([], [1.0], "reference must be a non-empty"),
        ([1.0], [[1.0]], "current must be a non-empty"),
        ([1.0, float("nan")], [1.0], "reference contains missing"),
        ([1.0], [float("inf")], "current contains missing"),
    ],
)
def test_psi_rejects_bad_samples(ref: list[object], cur: list[object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        population_stability_index(ref, cur)


@pytest.mark.parametrize(
    ("psi", "status"),
    [(0.0, "stable"), (0.0999, "stable"), (0.10, "watch"), (0.2499, "watch"), (0.25, "shift")],
)
def test_classify_boundaries(psi: float, status: str) -> None:
    assert classify(psi) == status


def test_classify_rejects_inverted_thresholds() -> None:
    with pytest.raises(ValueError, match="watch < shift"):
        classify(0.1, watch=0.3, shift=0.2)


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    return generate_portfolio(20_000, seed=50)


def test_same_population_shows_no_drift(reference: pd.DataFrame) -> None:
    current = generate_portfolio(20_000, seed=51)
    report = drift_report(reference, current, FEATURES)
    assert {r.status for r in report} == {"stable"}
    assert max(r.psi for r in report) < 0.01


def test_age_shift_flags_age_only(reference: pd.DataFrame) -> None:
    current = generate_portfolio(20_000, seed=52, scenario=Scenario("older", age_shift=10))
    report = drift_report(reference, current, FEATURES)
    assert report[0].feature == "age"
    assert report[0].status == "shift"
    assert report[0].ks_statistic > 0.1
    assert all(r.status == "stable" for r in report[1:])


def test_economic_stress_flags_the_affected_features(reference: pd.DataFrame) -> None:
    current = generate_portfolio(20_000, seed=53, scenario=SEVERE)
    by_feature = {r.feature: r for r in drift_report(reference, current, FEATURES)}
    for feature in ("credit_utilisation", "interest_rate"):
        assert by_feature[feature].status == "shift", feature
    # A 10% income fall raises debt-to-income by about 11%. That is a real
    # shift (far above the unaffected features, and the KS test is decisive),
    # yet its PSI stays under the 0.10 rule of thumb. PSI thresholds are coarse,
    # which is why the report keeps the KS statistic next to them.
    dti = by_feature["debt_to_income"]
    assert dti.status == "stable"
    assert dti.psi > 10 * by_feature["age"].psi
    assert dti.ks_pvalue < 1e-6
    assert by_feature["age"].status == "stable"
    assert by_feature["months_employed"].status == "stable"


def test_report_is_sorted_and_serialisable(reference: pd.DataFrame) -> None:
    current = generate_portfolio(5_000, seed=54, scenario=SEVERE)
    report = drift_report(reference, current, FEATURES)
    psis = [r.psi for r in report]
    assert psis == sorted(psis, reverse=True)
    row = report[0].as_dict()
    assert set(row) == {"feature", "psi", "ks_statistic", "ks_pvalue", "status"}


def test_report_uses_custom_thresholds(reference: pd.DataFrame) -> None:
    current = generate_portfolio(20_000, seed=55, scenario=Scenario("a", age_shift=3))
    age = next(r for r in drift_report(reference, current, ["age"]) if r.feature == "age")
    strict = drift_report(reference, current, ["age"], watch=0.001, shift=0.002)[0]
    assert age.status == "stable"
    assert strict.status == "shift"


def test_report_rejects_missing_columns(reference: pd.DataFrame) -> None:
    current = reference.drop(columns=["age", "loan_amount"])
    with pytest.raises(ValueError, match="current data is missing columns: age, loan_amount"):
        drift_report(reference, current, FEATURES)


def test_report_rejects_missing_values(reference: pd.DataFrame) -> None:
    current = reference.copy()
    current.loc[0, "age"] = np.nan
    with pytest.raises(ValueError, match=r"current\['age'\] contains missing"):
        drift_report(reference, current, ["age"])


def test_report_rejects_empty_feature_list(reference: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="no features"):
        drift_report(reference, reference, [])

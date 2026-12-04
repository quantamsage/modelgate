import numpy as np
import pandas as pd
import pytest

from modelgate.data import (
    BASELINE,
    FEATURES,
    TARGET,
    TRUE_PD,
    Scenario,
    generate_portfolio,
)

SEVERE = Scenario(
    "severe",
    unemployment_rate=9.0,
    base_rate=7.0,
    income_change=-0.1,
    utilisation_shift=0.1,
)


def test_same_seed_gives_identical_portfolio() -> None:
    a = generate_portfolio(2_000, seed=7)
    b = generate_portfolio(2_000, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_gives_different_portfolio() -> None:
    a = generate_portfolio(2_000, seed=7)
    b = generate_portfolio(2_000, seed=8)
    assert not a.equals(b)


def test_columns_and_types() -> None:
    frame = generate_portfolio(500, seed=1)
    assert list(frame.columns) == [*FEATURES, TARGET, TRUE_PD]
    assert set(frame[TARGET].unique()) <= {0, 1}
    assert frame.attrs["scenario"] == "baseline"
    assert not frame.isna().any().any()


def test_feature_ranges_are_plausible() -> None:
    frame = generate_portfolio(20_000, seed=3, scenario=SEVERE)
    assert frame["age"].between(18, 85).all()
    assert (frame["annual_income"] > 0).all()
    assert frame["credit_utilisation"].between(0, 1).all()
    assert frame["debt_to_income"].between(0, 2).all()
    assert frame["interest_rate"].between(0.5, 40).all()
    assert frame["loan_amount"].between(500, 60_000).all()
    assert frame[TRUE_PD].between(0, 1).all()


def test_baseline_default_rate_matches_design() -> None:
    frame = generate_portfolio(50_000, seed=11)
    assert 0.05 < frame[TARGET].mean() < 0.08


def test_observed_defaults_match_true_probabilities() -> None:
    # Outcomes are Bernoulli draws from true_pd, so their means must agree within
    # sampling error (about 0.0011 standard error at n=50,000).
    frame = generate_portfolio(50_000, seed=12)
    assert abs(frame[TARGET].mean() - frame[TRUE_PD].mean()) < 0.005
    # Agreement must hold within each risk quintile too, otherwise outcomes drawn
    # at a flat rate would pass the overall check.
    quintile = pd.qcut(frame[TRUE_PD], 5, labels=False)
    by_quintile = frame.groupby(quintile)[[TARGET, TRUE_PD]].mean()
    np.testing.assert_allclose(by_quintile[TARGET], by_quintile[TRUE_PD], atol=0.012)
    assert by_quintile[TARGET].iloc[-1] > 4 * by_quintile[TARGET].iloc[0]


def test_stress_raises_default_rate() -> None:
    base = generate_portfolio(30_000, seed=5)
    stressed = generate_portfolio(30_000, seed=5, scenario=SEVERE)
    assert stressed[TRUE_PD].mean() > 2 * base[TRUE_PD].mean()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("unemployment_rate", 12.0),
        ("base_rate", 9.0),
    ],
)
def test_each_macro_shock_on_its_own_raises_risk(field: str, value: float) -> None:
    base = generate_portfolio(30_000, seed=6)
    shocked = generate_portfolio(30_000, seed=6, scenario=Scenario("one", **{field: value}))
    assert shocked[TRUE_PD].mean() > base[TRUE_PD].mean() * 1.2


def test_income_fall_lowers_income_and_raises_debt_to_income() -> None:
    base = generate_portfolio(5_000, seed=9)
    shocked = generate_portfolio(5_000, seed=9, scenario=Scenario("inc", income_change=-0.2))
    np.testing.assert_allclose(shocked["annual_income"], base["annual_income"] * 0.8, atol=0.02)
    assert shocked["debt_to_income"].mean() > base["debt_to_income"].mean()


def test_age_shift_moves_population_without_changing_economy() -> None:
    base = generate_portfolio(10_000, seed=4)
    older = generate_portfolio(10_000, seed=4, scenario=Scenario("older", age_shift=10))
    assert older["age"].mean() > base["age"].mean() + 9
    # Same economy: delinquency counts come from the same distribution.
    assert older["num_delinquencies"].mean() == pytest.approx(
        base["num_delinquencies"].mean(), abs=0.02
    )


def test_baseline_constant_is_default_scenario() -> None:
    assert Scenario() == BASELINE


@pytest.mark.parametrize("n", [0, -5, 2.5, True])
def test_rejects_invalid_size(n: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        generate_portfolio(n, seed=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"unemployment_rate": -1.0}, "unemployment_rate"),
        ({"base_rate": 60.0}, "base_rate"),
        ({"income_change": -0.95}, "income_change"),
        ({"utilisation_shift": 1.5}, "utilisation_shift"),
        ({"age_shift": 40.0}, "age_shift"),
    ],
)
def test_scenario_rejects_out_of_range_values(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Scenario("bad", **kwargs)

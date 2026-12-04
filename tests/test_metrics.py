import numpy as np
import pytest

from modelgate.data import TARGET, TRUE_PD, generate_portfolio
from modelgate.metrics import (
    Estimate,
    auc,
    bootstrap,
    brier_score,
    calibration_in_the_large,
    check_inputs,
    evaluate,
    expected_calibration_error,
    gini,
    ks_statistic,
)

# Hand-computed examples ------------------------------------------------------


def test_auc_hand_example() -> None:
    # Pairs (default score > non-default score): 0.35>0.1 yes, 0.35>0.4 no,
    # 0.8>0.1 yes, 0.8>0.4 yes -> 3 of 4.
    assert auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)


def test_auc_counts_ties_as_half() -> None:
    assert auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    # One tie (0.3 vs 0.3) and one win (0.3 > 0.1): (0.5 + 1) / 2.
    assert auc([0, 0, 1], [0.1, 0.3, 0.3]) == pytest.approx(0.75)


def test_gini_is_two_auc_minus_one() -> None:
    assert gini([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.5)


def test_ks_hand_example() -> None:
    # Non-default CDF reaches 2/3 at 0.2 while no default is below 0.6.
    y = [1, 1, 1, 0, 0, 0]
    p = [0.6, 0.7, 0.8, 0.1, 0.2, 0.65]
    assert ks_statistic(y, p) == pytest.approx(2 / 3)


def test_perfect_separation() -> None:
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    assert auc(y, p) == 1.0
    assert ks_statistic(y, p) == 1.0


def test_brier_hand_example() -> None:
    # ((0.2-0)^2 + (0.6-1)^2) / 2 = (0.04 + 0.16) / 2
    assert brier_score([0, 1], [0.2, 0.6]) == pytest.approx(0.1)


def test_calibration_in_the_large_sign() -> None:
    assert calibration_in_the_large([0, 0, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.25)
    assert calibration_in_the_large([1, 1, 0, 0], [0.1, 0.1, 0.1, 0.1]) == pytest.approx(-0.4)


def test_ece_hand_example_two_bins() -> None:
    # Quantile bins split the 4 rows 2/2.
    # Low bin: predicted 0.1, observed 0.0 -> gap 0.1; high bin: predicted 0.7, observed 1.0 -> 0.3.
    y = [0, 0, 1, 1]
    p = [0.1, 0.1, 0.7, 0.7]
    assert expected_calibration_error(y, p, n_bins=2) == pytest.approx(0.5 * 0.1 + 0.5 * 0.3)


def test_ece_one_bin_equals_absolute_calibration_in_the_large() -> None:
    y = [0, 1, 0, 0, 1]
    p = [0.2, 0.3, 0.1, 0.4, 0.5]
    assert expected_calibration_error(y, p, n_bins=1) == pytest.approx(
        abs(calibration_in_the_large(y, p))
    )


def test_ece_keeps_tied_scores_apart_and_weights_by_bin_size() -> None:
    # Six loans scored 0.1 and two scored 0.9 (a scorecard with two bands).
    # Low band: predicted 0.1, observed 1/6 -> gap 1/15, weight 6/8.
    # High band: predicted 0.9, observed 1/2 -> gap 0.4, weight 2/8.
    y = [1, 0, 0, 0, 0, 0, 0, 1]
    p = [0.1] * 6 + [0.9] * 2
    expected = 0.75 * (1 / 15) + 0.25 * 0.4
    assert expected_calibration_error(y, p, n_bins=2) == pytest.approx(expected)
    assert expected_calibration_error(y, p, n_bins=4) == pytest.approx(expected)


def test_ece_rejects_zero_bins() -> None:
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([0, 1], [0.1, 0.9], n_bins=0)


# Ground truth from the generator ----------------------------------------------


@pytest.fixture(scope="module")
def portfolio() -> tuple[np.ndarray, np.ndarray]:
    frame = generate_portfolio(40_000, seed=21)
    return frame[TARGET].to_numpy(), frame[TRUE_PD].to_numpy()


def test_true_probabilities_are_well_calibrated(portfolio: tuple[np.ndarray, np.ndarray]) -> None:
    y, p = portfolio
    assert expected_calibration_error(y, p) < 0.01
    assert abs(calibration_in_the_large(y, p)) < 0.005


def test_doubled_probabilities_are_flagged_as_miscalibrated(
    portfolio: tuple[np.ndarray, np.ndarray],
) -> None:
    y, p = portfolio
    doubled = np.clip(2 * p, 0, 1)
    assert calibration_in_the_large(y, doubled) > 0.05
    assert expected_calibration_error(y, doubled) > 5 * expected_calibration_error(y, p)
    # Doubling keeps the ranking, so discrimination is unchanged.
    assert auc(y, doubled) == pytest.approx(auc(y, p), abs=1e-3)


def test_noise_lowers_discrimination(portfolio: tuple[np.ndarray, np.ndarray]) -> None:
    y, p = portfolio
    rng = np.random.default_rng(0)
    noisy = np.clip(p + rng.normal(0, 0.1, size=p.size), 0, 1)
    assert auc(y, noisy) < auc(y, p) - 0.05
    assert ks_statistic(y, noisy) < ks_statistic(y, p)


# Bootstrap -------------------------------------------------------------------


def test_bootstrap_is_reproducible_and_brackets_point(
    portfolio: tuple[np.ndarray, np.ndarray],
) -> None:
    y, p = portfolio
    a = bootstrap(auc, y, p, n_resamples=200, seed=3)
    b = bootstrap(auc, y, p, n_resamples=200, seed=3)
    assert a == b
    assert a.lower is not None
    assert a.upper is not None
    assert a.lower < a.value < a.upper
    assert a.resamples == 200


def test_bootstrap_interval_narrows_with_more_data() -> None:
    small = generate_portfolio(2_000, seed=31)
    large = generate_portfolio(32_000, seed=31)
    widths = []
    for frame in (small, large):
        est = bootstrap(auc, frame[TARGET], frame[TRUE_PD], n_resamples=200, seed=0)
        assert est.lower is not None
        assert est.upper is not None
        widths.append(est.upper - est.lower)
    # Width shrinks roughly with the square root of n: 16x the data, about 1/4 the width.
    assert widths[1] < 0.4 * widths[0]


def test_bootstrap_interval_covers_true_value() -> None:
    # The true probabilities are calibrated, so calibration-in-the-large is 0 in
    # expectation. A 90% interval should cover 0 in most independent samples.
    covered = 0
    trials = 40
    for seed in range(trials):
        frame = generate_portfolio(3_000, seed=100 + seed)
        est = bootstrap(
            calibration_in_the_large,
            frame[TARGET],
            frame[TRUE_PD],
            n_resamples=300,
            confidence=0.9,
            seed=seed,
        )
        assert est.lower is not None
        assert est.upper is not None
        covered += est.lower <= 0.0 <= est.upper
    assert covered >= 30  # 90% nominal; allows for sampling error over 40 trials


def test_bootstrap_skips_resamples_where_metric_is_undefined() -> None:
    # One default in 20 rows: about 36% of resamples contain no default.
    y = np.array([1] + [0] * 19)
    p = np.linspace(0.05, 0.95, 20)
    est = bootstrap(auc, y, p, n_resamples=300, seed=1)
    assert 100 < est.resamples < 300
    assert est.lower is not None


def test_bootstrap_returns_no_interval_without_enough_valid_resamples() -> None:
    def always_undefined(_y: object, _p: object) -> float:
        raise ValueError("undefined")

    def defined_for_first_calls(limit: int) -> object:
        calls = {"n": 0}

        def metric(_y: object, _p: object) -> float:
            calls["n"] += 1
            if calls["n"] <= limit:
                return 0.5
            raise ValueError("undefined")

        return metric

    with pytest.raises(ValueError, match="undefined"):
        bootstrap(always_undefined, [0, 1], [0.2, 0.8], n_resamples=5)
    # Point estimate only.
    est = bootstrap(defined_for_first_calls(1), [0, 1], [0.2, 0.8], n_resamples=5)  # type: ignore[arg-type]
    assert est == Estimate(value=0.5, lower=None, upper=None, resamples=0)
    # Point estimate plus a single resample: still too little for an interval.
    est = bootstrap(defined_for_first_calls(2), [0, 1], [0.2, 0.8], n_resamples=5)  # type: ignore[arg-type]
    assert est == Estimate(value=0.5, lower=None, upper=None, resamples=1)
    # Two resamples are enough.
    est = bootstrap(defined_for_first_calls(3), [0, 1], [0.2, 0.8], n_resamples=5)  # type: ignore[arg-type]
    assert est.resamples == 2
    assert est.lower == est.upper == 0.5


def test_bootstrap_interval_width_matches_theory() -> None:
    # Calibration-in-the-large is the mean of (p - y), so its sampling
    # distribution is close to normal with standard error sd(p - y) / sqrt(n).
    # A 95% interval should be about 2 * 1.96 standard errors wide, and a 50%
    # interval about 2 * 0.674.
    frame = generate_portfolio(5_000, seed=41)
    y, p = frame[TARGET].to_numpy(), frame[TRUE_PD].to_numpy()
    se = np.std(p - y, ddof=1) / np.sqrt(y.size)
    for confidence, z in [(0.95, 1.96), (0.5, 0.674)]:
        est = bootstrap(
            calibration_in_the_large, y, p, n_resamples=2_000, confidence=confidence, seed=5
        )
        assert est.lower is not None
        assert est.upper is not None
        assert est.upper - est.lower == pytest.approx(2 * z * se, rel=0.1)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"n_resamples": 0}, "n_resamples"), ({"confidence": 1.0}, "confidence")],
)
def test_bootstrap_rejects_bad_settings(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        bootstrap(auc, [0, 1], [0.2, 0.8], **kwargs)  # type: ignore[arg-type]


def test_evaluate_returns_every_metric(portfolio: tuple[np.ndarray, np.ndarray]) -> None:
    y, p = portfolio
    results = evaluate(y[:5_000], p[:5_000], n_resamples=50, seed=2)
    assert set(results) == {"auc", "gini", "ks", "brier", "ece", "calibration_in_the_large"}
    for est in results.values():
        assert est.resamples == 50
        assert set(est.as_dict()) == {"value", "lower", "upper", "resamples"}


# Input validation --------------------------------------------------------------


@pytest.mark.parametrize(
    ("y", "p", "message"),
    [
        ([0, 1], [0.5], "length mismatch"),
        ([], [], "no rows"),
        ([0, 2], [0.1, 0.2], "0 or 1"),
        ([0, 1], [0.1, 1.2], "within"),
        ([0, 1], [0.1, float("nan")], "finite"),
        ([[0, 1]], [[0.1, 0.2]], "one-dimensional"),
    ],
)
def test_check_inputs_rejects_bad_data(y: list[object], p: list[object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_inputs(y, p)


@pytest.mark.parametrize("metric", [auc, ks_statistic])
def test_ranking_metrics_need_both_classes(metric: object) -> None:
    with pytest.raises(ValueError, match="both"):
        metric([0, 0, 0], [0.1, 0.2, 0.3])  # type: ignore[operator]

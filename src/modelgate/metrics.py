"""Discrimination and calibration metrics with bootstrap confidence intervals.

Validation decisions should rest on an interval, not a single number: an AUC of
0.71 from 400 defaults and from 40 defaults are very different evidence. Every
metric here can be wrapped in :func:`bootstrap`, which resamples rows with
replacement and reports a percentile interval.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

Metric = Callable[[NDArray[np.int_], NDArray[np.float64]], float]


@dataclass(frozen=True)
class Estimate:
    """A point estimate with an optional bootstrap interval.

    ``lower`` and ``upper`` are ``None`` when no interval could be computed, for
    example when almost every resample contained only one class.
    """

    value: float
    lower: float | None = None
    upper: float | None = None
    resamples: int = 0

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "value": self.value,
            "lower": self.lower,
            "upper": self.upper,
            "resamples": self.resamples,
        }


def check_inputs(
    y_true: ArrayLike, y_prob: ArrayLike
) -> tuple[NDArray[np.int_], NDArray[np.float64]]:
    """Validate and convert labels and probabilities.

    Labels must be 0 or 1; probabilities must be finite and within [0, 1]; both
    must be one-dimensional, non-empty and the same length.
    """
    y = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 1:
        raise ValueError("labels and probabilities must be one-dimensional")
    if y.shape != p.shape:
        raise ValueError(f"length mismatch: {y.shape[0]} labels, {p.shape[0]} probabilities")
    if y.size == 0:
        raise ValueError("no rows to evaluate")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must be finite and within [0, 1]")
    return y.astype(np.int_), p


def _require_both_classes(y: NDArray[np.int_]) -> None:
    if np.unique(y).size < 2:
        raise ValueError("metric needs both defaulted and non-defaulted rows")


def auc(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Area under the ROC curve; ties between a default and a non-default count half."""
    y, p = check_inputs(y_true, y_prob)
    _require_both_classes(y)
    return float(roc_auc_score(y, p))


def gini(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Gini coefficient (accuracy ratio) as used in credit scoring: 2 * AUC - 1."""
    return 2.0 * auc(y_true, y_prob) - 1.0


def ks_statistic(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Largest gap between the score distributions of defaults and non-defaults."""
    y, p = check_inputs(y_true, y_prob)
    _require_both_classes(y)
    return float(ks_2samp(p[y == 1], p[y == 0]).statistic)


def brier_score(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Mean squared error of the predicted probabilities (lower is better)."""
    y, p = check_inputs(y_true, y_prob)
    return float(np.mean((p - y) ** 2))


def calibration_in_the_large(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Mean predicted default rate minus observed default rate.

    Positive means the model over-predicts defaults; negative means it
    under-predicts them, which is the more dangerous direction for a lender.
    """
    y, p = check_inputs(y_true, y_prob)
    return float(p.mean() - y.mean())


def expected_calibration_error(y_true: ArrayLike, y_prob: ArrayLike, n_bins: int = 10) -> float:
    """Weighted mean gap between predicted and observed default rate per bin.

    Bins are quantiles of the predicted probability, so each holds roughly the
    same number of loans. Equal-width bins would leave most bins empty for a
    portfolio whose probabilities sit mostly below 0.1.

    Scores often tie (points-based scorecards produce few distinct values). A row
    equal to a bin edge goes to the lower bin, so tied scores never merge two
    distinct values into one bin; with heavy ties some bins are simply empty and
    the remaining bins are weighted by their actual size.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    y, p = check_inputs(y_true, y_prob)
    interior_edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))[1:-1]
    bins = np.searchsorted(interior_edges, p, side="left")
    total = 0.0
    for b in np.unique(bins):
        mask = bins == b
        total += mask.mean() * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return total


def bootstrap(
    metric: Callable[[ArrayLike, ArrayLike], float],
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_resamples: int = 1_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Estimate:
    """Point estimate plus a percentile bootstrap interval.

    Resamples in which the metric is undefined (for example a resample with no
    defaults, for AUC) are skipped and not counted. If fewer than two resamples
    succeed, the interval is left empty rather than reported from too little
    evidence.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    y, p = check_inputs(y_true, y_prob)
    point = metric(y, p)
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, y.size, size=y.size)
        try:
            values.append(metric(y[idx], p[idx]))
        except ValueError:
            continue
    if len(values) < 2:
        return Estimate(value=point, resamples=len(values))
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(np.asarray(values), [tail, 1.0 - tail])
    return Estimate(value=point, lower=float(lower), upper=float(upper), resamples=len(values))


METRICS: dict[str, Callable[[ArrayLike, ArrayLike], float]] = {
    "auc": auc,
    "gini": gini,
    "ks": ks_statistic,
    "brier": brier_score,
    "ece": expected_calibration_error,
    "calibration_in_the_large": calibration_in_the_large,
}


def evaluate(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_resamples: int = 1_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Estimate]:
    """All metrics in :data:`METRICS`, each with a bootstrap interval.

    Every metric uses the same seed, so the intervals are reproducible.
    """
    return {
        name: bootstrap(
            fn, y_true, y_prob, n_resamples=n_resamples, confidence=confidence, seed=seed
        )
        for name, fn in METRICS.items()
    }

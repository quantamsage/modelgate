"""Population drift between a reference sample and a current sample.

The Population Stability Index (PSI) is the standard drift measure in credit
risk: bin the reference sample into quantiles, then compare the share of each
sample in each bin. Common rules of thumb treat PSI below 0.10 as stable, 0.10
to 0.25 as worth watching, and above 0.25 as a significant shift; both
thresholds are parameters here.

The two-sample Kolmogorov-Smirnov statistic is reported alongside. Its p-value
is included for completeness, but with tens of thousands of rows it is tiny for
shifts too small to matter, so decisions use PSI and the KS statistic, not the
p-value.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.stats import ks_2samp

DEFAULT_WATCH = 0.10
DEFAULT_SHIFT = 0.25


def _as_sample(values: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sample")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains missing or infinite values")
    return arr


def population_stability_index(
    reference: ArrayLike,
    current: ArrayLike,
    *,
    n_bins: int = 10,
    epsilon: float = 1e-4,
) -> float:
    """PSI of ``current`` against quantile bins of ``reference``.

    ``PSI = sum((cur_share - ref_share) * ln(cur_share / ref_share))``.

    Values outside the reference range fall into the first or last bin. Tied
    values never straddle a bin edge (an edge tie goes to the lower bin), so a
    discrete feature with few distinct values gets fewer, non-empty bins. A bin
    that is empty in one sample only is floored at ``epsilon`` so the index stays
    finite; bins empty in both samples contribute nothing.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    if not 0.0 < epsilon < 0.01:
        raise ValueError("epsilon must be between 0 and 0.01")
    ref = _as_sample(reference, "reference")
    cur = _as_sample(current, "current")
    interior_edges = np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1))[1:-1]
    ref_counts = np.bincount(np.searchsorted(interior_edges, ref, side="left"), minlength=n_bins)
    cur_counts = np.bincount(np.searchsorted(interior_edges, cur, side="left"), minlength=n_bins)
    used = (ref_counts + cur_counts) > 0
    ref_share = np.maximum(ref_counts[used] / ref.size, epsilon)
    cur_share = np.maximum(cur_counts[used] / cur.size, epsilon)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def classify(psi: float, *, watch: float = DEFAULT_WATCH, shift: float = DEFAULT_SHIFT) -> str:
    """``stable``, ``watch`` or ``shift`` for a PSI value."""
    if not 0.0 < watch < shift:
        raise ValueError("thresholds must satisfy 0 < watch < shift")
    if psi >= shift:
        return "shift"
    if psi >= watch:
        return "watch"
    return "stable"


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    status: str

    def as_dict(self) -> dict[str, str | float]:
        return asdict(self)


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: Sequence[str],
    *,
    n_bins: int = 10,
    watch: float = DEFAULT_WATCH,
    shift: float = DEFAULT_SHIFT,
) -> list[FeatureDrift]:
    """Drift for each feature, largest PSI first."""
    if not features:
        raise ValueError("no features given")
    for name, frame in (("reference", reference), ("current", current)):
        missing = [f for f in features if f not in frame.columns]
        if missing:
            raise ValueError(f"{name} data is missing columns: {', '.join(missing)}")
    results = []
    for feature in features:
        ref = _as_sample(reference[feature], f"reference[{feature!r}]")
        cur = _as_sample(current[feature], f"current[{feature!r}]")
        psi = population_stability_index(ref, cur, n_bins=n_bins)
        ks = ks_2samp(ref, cur)
        results.append(
            FeatureDrift(
                feature=feature,
                psi=psi,
                ks_statistic=float(ks.statistic),
                ks_pvalue=float(ks.pvalue),
                status=classify(psi, watch=watch, shift=shift),
            )
        )
    return sorted(results, key=lambda r: r.psi, reverse=True)

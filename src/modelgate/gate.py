"""Run every configured check and decide pass or fail.

The gate measures performance on the *current* labelled sample (recent loans
whose outcomes are known), drift between the reference sample the model was
developed on and the current sample, policy monotonicity, and stress
behaviour. Each criterion becomes one :class:`CheckResult`; the gate passes
only if every check passes. Unset criteria are not checked, but their
measurements still appear in the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from modelgate.criteria import Criteria
from modelgate.data import FEATURES, TARGET
from modelgate.drift import FeatureDrift, drift_report, population_stability_index
from modelgate.explain import (
    Classifier,
    MonotonicityCheck,
    check_monotonicity,
    default_probability,
    shap_importance,
)
from modelgate.metrics import Estimate, evaluate
from modelgate.stress import StressResult, run_stress


@dataclass(frozen=True)
class CheckResult:
    section: str
    check: str
    observed: float
    threshold: float
    passed: bool
    detail: str = ""

    def __post_init__(self) -> None:
        # Comparisons on numpy values return numpy types, which the json module
        # cannot serialise. Store plain Python types.
        object.__setattr__(self, "observed", float(self.observed))
        object.__setattr__(self, "threshold", float(self.threshold))
        object.__setattr__(self, "passed", bool(self.passed))


@dataclass
class GateResult:
    model_name: str
    rows_reference: int
    rows_current: int
    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Estimate] = field(default_factory=dict)
    drift: list[FeatureDrift] = field(default_factory=list)
    score_psi: float = 0.0
    importance: dict[str, float] = field(default_factory=dict)
    monotonicity: list[MonotonicityCheck] = field(default_factory=list)
    stress: list[StressResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]


def _require_columns(frame: pd.DataFrame, name: str, columns: list[str]) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} data is missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError(f"{name} data has no rows")


def _at_most(
    section: str, check: str, observed: float, limit: float, detail: str = ""
) -> CheckResult:
    return CheckResult(section, check, observed, limit, observed <= limit, detail)


def _at_least(
    section: str, check: str, observed: float, limit: float, detail: str = ""
) -> CheckResult:
    return CheckResult(section, check, observed, limit, observed >= limit, detail)


def run_gate(
    model: Classifier,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    criteria: Criteria,
) -> GateResult:
    features = list(FEATURES)
    _require_columns(reference, "reference", features)
    _require_columns(current, "current", [*features, TARGET])
    settings = criteria.settings
    result = GateResult(criteria.model_name, len(reference), len(current))

    # Performance on the current labelled sample.
    p_current = default_probability(model, current[features])
    result.metrics = evaluate(
        current[TARGET].to_numpy(),
        p_current,
        n_resamples=settings.n_resamples,
        confidence=settings.confidence,
        seed=settings.seed,
    )
    perf = criteria.performance
    m = result.metrics
    if perf.min_auc_lower is not None:
        lower = m["auc"].lower
        if lower is None:
            result.checks.append(
                CheckResult(
                    "performance",
                    "auc_lower",
                    float("nan"),
                    perf.min_auc_lower,
                    False,
                    "no bootstrap interval could be computed",
                )
            )
        else:
            result.checks.append(
                _at_least(
                    "performance",
                    "auc_lower",
                    lower,
                    perf.min_auc_lower,
                    f"{settings.confidence:.0%} lower bound; point {m['auc'].value:.4f}",
                )
            )
    if perf.max_brier is not None:
        result.checks.append(_at_most("performance", "brier", m["brier"].value, perf.max_brier))
    if perf.max_ece is not None:
        result.checks.append(_at_most("performance", "ece", m["ece"].value, perf.max_ece))
    if perf.max_abs_calibration_in_the_large is not None:
        citl = m["calibration_in_the_large"].value
        result.checks.append(
            _at_most(
                "performance",
                "abs_calibration_in_the_large",
                abs(citl),
                perf.max_abs_calibration_in_the_large,
                "model under-predicts defaults" if citl < 0 else "model over-predicts defaults",
            )
        )

    # Drift between reference and current populations, and in the model's scores.
    result.drift = drift_report(reference, current, features)
    p_reference = default_probability(model, reference[features])
    result.score_psi = population_stability_index(p_reference, p_current)
    if criteria.drift.max_feature_psi is not None:
        worst = result.drift[0]
        result.checks.append(
            _at_most(
                "drift",
                "max_feature_psi",
                worst.psi,
                criteria.drift.max_feature_psi,
                f"largest: {worst.feature}",
            )
        )
    if criteria.drift.max_score_psi is not None:
        result.checks.append(
            _at_most("drift", "score_psi", result.score_psi, criteria.drift.max_score_psi)
        )

    # Explanations: importance is always reported; monotonicity is checked when configured.
    result.importance = shap_importance(
        model, current[features], sample_size=settings.shap_rows, seed=settings.seed
    )
    expl = criteria.explainability
    if expl.monotonic:
        unknown = [f for f in expl.monotonic if f not in features]
        if unknown:
            raise ValueError(f"monotonic criteria name unknown features: {', '.join(unknown)}")
        result.monotonicity = check_monotonicity(
            model,
            current[features],
            dict(expl.monotonic),
            tolerance=expl.tolerance,
            seed=settings.seed,
        )
        for mono in result.monotonicity:
            result.checks.append(
                _at_most(
                    "explainability",
                    f"monotonic_{mono.feature}",
                    mono.worst_reversal,
                    mono.tolerance,
                    f"expected {mono.expected}",
                )
            )

    # Stress scenarios.
    if criteria.stress is not None:
        stress = criteria.stress
        result.stress = run_stress(
            model,
            [s.to_scenario() for s in stress.scenarios],
            rows=settings.stress_rows,
            seed=settings.seed,
        )
        for sr in result.stress[1:]:
            if stress.max_under_prediction_ratio is not None:
                result.checks.append(
                    _at_most(
                        "stress",
                        f"under_prediction_{sr.scenario}",
                        sr.under_prediction_ratio,
                        stress.max_under_prediction_ratio,
                        f"observed {sr.observed_default_rate:.2%} vs predicted "
                        f"{sr.predicted_default_rate:.2%}",
                    )
                )
            if stress.max_auc_drop is not None:
                result.checks.append(
                    _at_most(
                        "stress", f"auc_drop_{sr.scenario}", -sr.auc_change, stress.max_auc_drop
                    )
                )
    return result

"""Acceptance criteria, written in YAML and validated before any check runs.

Criteria are the contract between model developers and validators. Writing
them down in a file, under version control, means a change to a threshold is
a reviewed change, not a quiet edit. Unknown keys are rejected so a typo such
as ``max_ecee`` fails loudly instead of disabling a check.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from modelgate.data import BASELINE, Scenario


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PerformanceCriteria(_Strict):
    min_auc_lower: float | None = Field(None, ge=0.5, le=1.0)
    max_brier: float | None = Field(None, gt=0.0, le=1.0)
    max_ece: float | None = Field(None, gt=0.0, le=1.0)
    max_abs_calibration_in_the_large: float | None = Field(None, gt=0.0, le=1.0)


class DriftCriteria(_Strict):
    max_feature_psi: float | None = Field(None, gt=0.0)
    max_score_psi: float | None = Field(None, gt=0.0)


class ExplainabilityCriteria(_Strict):
    monotonic: dict[str, Literal["increasing", "decreasing"]] = Field(default_factory=dict)
    tolerance: float = Field(0.0, ge=0.0, le=0.1)


class StressScenarioSpec(_Strict):
    name: str = Field(min_length=1)
    unemployment_rate: float = BASELINE.unemployment_rate
    base_rate: float = BASELINE.base_rate
    income_change: float = 0.0
    utilisation_shift: float = 0.0

    def to_scenario(self) -> Scenario:
        return Scenario(
            name=self.name,
            unemployment_rate=self.unemployment_rate,
            base_rate=self.base_rate,
            income_change=self.income_change,
            utilisation_shift=self.utilisation_shift,
        )


class StressCriteria(_Strict):
    scenarios: list[StressScenarioSpec] = Field(min_length=1)
    max_under_prediction_ratio: float | None = Field(None, ge=1.0)
    max_auc_drop: float | None = Field(None, gt=0.0, le=0.5)

    @model_validator(mode="after")
    def _scenarios_valid(self) -> StressCriteria:
        names = [s.name for s in self.scenarios]
        if len(set(names)) != len(names) or BASELINE.name in names:
            raise ValueError("stress scenario names must be unique and not 'baseline'")
        for spec in self.scenarios:
            spec.to_scenario()  # raises ValueError for out-of-range values
        return self


class Settings(_Strict):
    n_resamples: int = Field(1_000, ge=50, le=20_000)
    confidence: float = Field(0.95, gt=0.5, lt=1.0)
    seed: int = 0
    stress_rows: int = Field(20_000, ge=1_000, le=500_000)
    shap_rows: int = Field(300, ge=10, le=5_000)


class Criteria(_Strict):
    model_name: str = Field(min_length=1)
    performance: PerformanceCriteria = Field(default_factory=PerformanceCriteria)
    drift: DriftCriteria = Field(default_factory=DriftCriteria)
    explainability: ExplainabilityCriteria = Field(default_factory=ExplainabilityCriteria)
    stress: StressCriteria | None = None
    settings: Settings = Field(default_factory=Settings)


def load_criteria(path: str | Path) -> Criteria:
    """Read and validate a criteria file; raise ``ValueError`` with every problem found."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"criteria file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"criteria file is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("criteria file must contain a mapping at the top level")
    try:
        return Criteria.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise ValueError(f"invalid criteria: {problems}") from exc

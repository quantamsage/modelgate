import json
from datetime import UTC, datetime

import pytest

from modelgate.drift import FeatureDrift
from modelgate.explain import MonotonicityCheck
from modelgate.gate import CheckResult, GateResult
from modelgate.metrics import Estimate
from modelgate.report import to_dict, to_json, to_markdown
from modelgate.stress import StressResult

STAMP = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)


def make_result(*, failing: bool) -> GateResult:
    checks = [
        CheckResult("performance", "auc_lower", 0.69, 0.65, True, "95% lower bound"),
        CheckResult("stress", "under_prediction_severe", 2.48, 1.75, not failing, "observed 29.6%"),
    ]
    return GateResult(
        model_name="kestrel-pd",
        rows_reference=30_000,
        rows_current=12_000,
        checks=checks,
        metrics={
            "auc": Estimate(0.705, 0.69, 0.72, 1000),
            "ece": Estimate(0.004),
        },
        drift=[FeatureDrift("age", 0.31, 0.2, 1e-30, "shift")],
        score_psi=0.012,
        importance={"debt_to_income": 0.021, "loan_amount": 0.001},
        monotonicity=[MonotonicityCheck("annual_income", "decreasing", 0.0, 0.001, True)],
        stress=[
            StressResult("baseline", 20_000, 0.0636, 0.0641, -0.0005, 0.70, 0.0),
            StressResult("severe", 20_000, 0.2959, 0.1195, -0.176, 0.68, -0.02),
        ],
    )


def test_markdown_leads_with_verdict_and_failures() -> None:
    md = to_markdown(make_result(failing=True), generated_at=STAMP)
    lines = md.splitlines()
    assert lines[0] == "# Validation report: kestrel-pd"
    assert lines[2] == "**Verdict: FAILED** (1 of 2 checks passed)"
    failed = md.index("## Failed checks")
    assert failed < md.index("## All checks") < md.index("## Performance")
    assert (
        "| stress | under_prediction_severe | 2.4800 | 1.7500 | **FAIL** | observed 29.6% |" in md
    )
    assert "2026-12-04T12:00:00+00:00" in md


def test_markdown_for_passing_result_has_no_failure_section() -> None:
    md = to_markdown(make_result(failing=False), generated_at=STAMP)
    assert "**Verdict: PASSED** (2 of 2 checks passed)" in md
    assert "## Failed checks" not in md


def test_markdown_shows_every_measurement() -> None:
    md = to_markdown(make_result(failing=True), generated_at=STAMP)
    assert "| auc | 0.7050 | 0.6900 to 0.7200 |" in md
    assert "| ece | 0.0040 | n/a |" in md
    assert "| age | 0.3100 | 0.2000 | shift |" in md
    assert "Score PSI (model output, reference vs current): 0.0120" in md
    assert "1. debt_to_income: 0.02100" in md
    assert "| annual_income | decreasing | 0.00000 | 0.00100 | pass |" in md
    assert "| severe | 29.59% | 11.95% | 2.48 | 0.6800 | -0.0200 |" in md
    assert "## Limitations" in md
    assert "Kestrel Lending" in md


def test_markdown_without_criteria_says_measurements_only() -> None:
    result = make_result(failing=False)
    result.checks = []
    result.monotonicity = []
    result.stress = []
    md = to_markdown(result, generated_at=STAMP)
    assert "No acceptance criteria were configured" in md
    assert "## All checks" not in md
    assert "## Stress scenarios" not in md
    assert "## Policy monotonicity" not in md


def test_json_round_trips_and_matches_verdict() -> None:
    data = json.loads(to_json(make_result(failing=True), generated_at=STAMP))
    assert data["passed"] is False
    assert data["model_name"] == "kestrel-pd"
    assert data["rows"] == {"reference": 30_000, "current": 12_000}
    assert data["metrics"]["auc"] == {
        "value": 0.705,
        "lower": 0.69,
        "upper": 0.72,
        "resamples": 1000,
    }
    assert data["stress"][1]["under_prediction_ratio"] == pytest.approx(0.2959 / 0.1195)
    assert data["checks"][1]["passed"] is False
    assert data["generated_at"] == "2026-12-04T12:00:00+00:00"


def test_json_writes_nan_as_null_not_invalid_json() -> None:
    result = make_result(failing=True)
    result.checks.append(CheckResult("performance", "auc_lower", float("nan"), 0.65, False))
    text = to_json(result, generated_at=STAMP)
    assert "NaN" not in text
    assert json.loads(text)["checks"][-1]["observed"] is None
    md = to_markdown(result, generated_at=STAMP)
    assert "| performance | auc_lower | n/a | 0.6500 | **FAIL** |  |" in md


def test_default_timestamp_is_utc() -> None:
    assert to_dict(make_result(failing=False))["generated_at"].endswith("+00:00")


def test_numpy_values_serialise() -> None:
    import numpy as np

    result = make_result(failing=False)
    result.checks.append(CheckResult("drift", "score_psi", np.float64(0.05), 0.1, np.bool_(True)))
    result.importance = {"age": np.float64(0.01)}  # type: ignore[dict-item]
    data = json.loads(to_json(result, generated_at=STAMP))
    assert data["checks"][-1] == {
        "section": "drift",
        "check": "score_psi",
        "observed": 0.05,
        "threshold": 0.1,
        "passed": True,
        "detail": "",
    }
    assert data["importance"] == {"age": 0.01}

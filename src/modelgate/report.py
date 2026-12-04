"""Audit-style reports: Markdown for people, JSON for machines.

The Markdown report leads with the verdict and the failed checks, because a
reviewer's first question is "what failed and by how much". Every measurement
follows, with its interval where one exists, and a limitations section says
what the numbers do not show.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any

import numpy as np

from modelgate import __version__
from modelgate.gate import CheckResult, GateResult


def _num(value: float | None, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def to_dict(result: GateResult, *, generated_at: datetime | None = None) -> dict[str, Any]:
    """Plain data for the JSON report. Non-finite numbers become ``null``."""
    stamp = (generated_at or datetime.now(UTC)).isoformat(timespec="seconds")
    data = {
        "model_name": result.model_name,
        "passed": result.passed,
        "generated_at": stamp,
        "modelgate_version": __version__,
        "rows": {"reference": result.rows_reference, "current": result.rows_current},
        "checks": [vars(c) for c in result.checks],
        "metrics": {k: v.as_dict() for k, v in result.metrics.items()},
        "score_psi": result.score_psi,
        "drift": [d.as_dict() for d in result.drift],
        "importance": result.importance,
        "monotonicity": [m.as_dict() for m in result.monotonicity],
        "stress": [s.as_dict() for s in result.stress],
    }
    return dict(_json_safe(data))


def to_json(result: GateResult, *, generated_at: datetime | None = None) -> str:
    return json.dumps(to_dict(result, generated_at=generated_at), indent=2, allow_nan=False)


def _check_rows(checks: list[CheckResult]) -> list[str]:
    rows = [
        "| Section | Check | Observed | Limit | Result | Detail |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for c in checks:
        verdict = "pass" if c.passed else "**FAIL**"
        rows.append(
            f"| {c.section} | {c.check} | {_num(c.observed)} | {_num(c.threshold)} "
            f"| {verdict} | {c.detail} |"
        )
    return rows


def to_markdown(result: GateResult, *, generated_at: datetime | None = None) -> str:
    stamp = (generated_at or datetime.now(UTC)).isoformat(timespec="seconds")
    verdict = "PASSED" if result.passed else "FAILED"
    lines = [
        f"# Validation report: {result.model_name}",
        "",
        f"**Verdict: {verdict}** ({len(result.checks) - len(result.failures)} of "
        f"{len(result.checks)} checks passed)",
        "",
        f"Generated {stamp} by modelgate {__version__}. Reference sample: "
        f"{result.rows_reference:,} rows. Current sample: {result.rows_current:,} rows.",
        "",
    ]
    if result.failures:
        lines += ["## Failed checks", "", *_check_rows(result.failures), ""]
    if not result.checks:
        lines += ["No acceptance criteria were configured; measurements only.", ""]

    lines += ["## All checks", "", *_check_rows(result.checks), ""] if result.checks else []

    lines += [
        "## Performance on the current sample",
        "",
        "| Metric | Value | Interval |",
        "| --- | --- | --- |",
    ]
    for name, est in result.metrics.items():
        interval = f"{_num(est.lower)} to {_num(est.upper)}" if est.lower is not None else "n/a"
        lines.append(f"| {name} | {_num(est.value)} | {interval} |")
    lines.append("")

    lines += [
        "## Population drift",
        "",
        f"Score PSI (model output, reference vs current): {_num(result.score_psi)}",
        "",
        "| Feature | PSI | KS statistic | Status |",
        "| --- | --- | --- | --- |",
    ]
    lines += [
        f"| {d.feature} | {_num(d.psi)} | {_num(d.ks_statistic)} | {d.status} |"
        for d in result.drift
    ]
    lines.append("")

    lines += ["## Feature importance (mean absolute SHAP, probability units)", ""]
    lines += [
        f"{i}. {name}: {_num(value, 5)}"
        for i, (name, value) in enumerate(result.importance.items(), 1)
    ]
    lines.append("")

    if result.monotonicity:
        lines += [
            "## Policy monotonicity",
            "",
            "| Feature | Expected | Worst reversal | Tolerance | Result |",
            "| --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {m.feature} | {m.expected} | {_num(m.worst_reversal, 5)} "
            f"| {_num(m.tolerance, 5)} | "
            f"{'pass' if m.passed else '**FAIL**'} |"
            for m in result.monotonicity
        ]
        lines.append("")

    if result.stress:
        lines += [
            "## Stress scenarios",
            "",
            "| Scenario | Observed default rate | Predicted | Observed / predicted "
            "| AUC | AUC change |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {s.scenario} | {s.observed_default_rate:.2%} | {s.predicted_default_rate:.2%} | "
            f"{_num(s.under_prediction_ratio, 2)} | {_num(s.auc)} | {_num(s.auc_change)} |"
            for s in result.stress
        ]
        lines.append("")

    lines += [
        "## Limitations",
        "",
        "- Performance is measured on the current sample only; it says nothing about "
        "segments that sample does not contain.",
        "- Stress portfolios come from scenario assumptions. In this project they are "
        "synthetic, generated for the fictional lender Kestrel Lending.",
        "- SHAP importance shows what drives this model, not what causes default.",
        "",
    ]
    return "\n".join(lines)

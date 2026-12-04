"""Command-line interface: generate demo data, train a demo model, run the gate.

Exit codes from ``validate`` are what CI relies on: 0 when every check passes,
1 when any check fails, 2 when the run itself could not be completed (bad
criteria, missing file, wrong columns). A broken run must never look like a
pass.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
import typer
from sklearn.ensemble import HistGradientBoostingClassifier

from modelgate import __version__
from modelgate.criteria import load_criteria
from modelgate.data import FEATURES, TARGET, Scenario, generate_portfolio
from modelgate.gate import run_gate
from modelgate.report import to_json, to_markdown

EXIT_PASS, EXIT_FAIL, EXIT_ERROR = 0, 1, 2

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Validate a credit-risk classifier against written acceptance criteria.",
)


def _error(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(EXIT_ERROR)


@app.command()
def version() -> None:
    """Print the modelgate version."""
    typer.echo(__version__)


@app.command()
def generate(
    out: Annotated[Path, typer.Argument(help="CSV file to write.")],
    rows: Annotated[int, typer.Option(min=1)] = 20_000,
    seed: Annotated[int, typer.Option()] = 0,
    name: Annotated[str, typer.Option(help="Scenario name.")] = "baseline",
    unemployment: Annotated[float, typer.Option(help="Unemployment rate, %.")] = 4.5,
    base_rate: Annotated[float, typer.Option(help="Central bank base rate, %.")] = 4.0,
    income_change: Annotated[float, typer.Option(help="-0.1 = incomes fall 10%.")] = 0.0,
    utilisation_shift: Annotated[float, typer.Option()] = 0.0,
    age_shift: Annotated[float, typer.Option(help="Years added to every applicant.")] = 0.0,
) -> None:
    """Write a synthetic Kestrel Lending portfolio (fictional lender) to CSV."""
    try:
        scenario = Scenario(
            name, unemployment, base_rate, income_change, utilisation_shift, age_shift
        )
    except ValueError as exc:
        raise _error(str(exc)) from exc
    frame = generate_portfolio(rows, seed=seed, scenario=scenario)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    typer.echo(f"wrote {len(frame):,} rows ({scenario.name}) to {out}")


@app.command()
def train(
    data: Annotated[Path, typer.Argument(help="Training CSV from `modelgate generate`.")],
    out: Annotated[Path, typer.Argument(help="Model file to write (.joblib).")],
    seed: Annotated[int, typer.Option()] = 0,
    monotonic: Annotated[
        bool, typer.Option(help="Enforce credit-policy monotonicity in the model.")
    ] = True,
) -> None:
    """Train the demo gradient-boosted model on a generated portfolio."""
    frame = _read_csv(data, [*FEATURES, TARGET])
    constraints = (
        {"debt_to_income": 1, "credit_utilisation": 1, "annual_income": -1} if monotonic else None
    )
    model = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.08, random_state=seed, monotonic_cst=constraints
    )
    model.fit(frame[list(FEATURES)], frame[TARGET])
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    typer.echo(f"trained on {len(frame):,} rows; wrote {out}")


def _read_csv(path: Path, columns: list[str]) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path)
    except FileNotFoundError as exc:
        raise _error(f"file not found: {path}") from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise _error(f"could not read {path} as CSV: {exc}") from exc
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise _error(f"{path} is missing columns: {', '.join(missing)}")
    return frame


@app.command()
def validate(
    model: Annotated[Path, typer.Option(help="Model file (.joblib). Load only files you trust.")],
    reference: Annotated[Path, typer.Option(help="CSV the model was developed on.")],
    current: Annotated[Path, typer.Option(help="Recent labelled CSV to validate on.")],
    criteria: Annotated[Path, typer.Option(help="Acceptance criteria YAML.")],
    out_dir: Annotated[Path, typer.Option(help="Where to write report.md and report.json.")] = Path(
        "reports"
    ),
) -> None:
    """Run every check in CRITERIA. Exit 0 = pass, 1 = fail, 2 = could not run."""
    try:
        spec = load_criteria(criteria)
    except ValueError as exc:
        raise _error(str(exc)) from exc
    ref = _read_csv(reference, list(FEATURES))
    cur = _read_csv(current, [*FEATURES, TARGET])
    if not model.is_file():
        raise _error(f"file not found: {model}")
    # joblib files are pickles and can run code when loaded; the option help
    # and the README say to load only model files you trust.
    loaded = joblib.load(model)
    if not callable(getattr(loaded, "predict_proba", None)):
        raise _error(f"{model} does not contain a classifier with predict_proba")
    try:
        result = run_gate(loaded, ref, cur, spec)
        markdown, json_text = to_markdown(result), to_json(result)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.md").write_text(markdown, encoding="utf-8")
        (out_dir / "report.json").write_text(json_text, encoding="utf-8")
    except ValueError as exc:
        raise _error(str(exc)) from exc
    except Exception as exc:
        # Anything unexpected must exit 2, never 1: CI reads 1 as "the model
        # failed its checks", and a crash is not a verdict.
        raise _error(f"unexpected {type(exc).__name__}: {exc}") from exc
    passed = len(result.checks) - len(result.failures)
    typer.echo(f"{spec.model_name}: {passed}/{len(result.checks)} checks passed")
    for failure in result.failures:
        typer.echo(
            f"  FAIL {failure.section}/{failure.check}: observed {failure.observed:.4f}, "
            f"limit {failure.threshold:.4f}" + (f" ({failure.detail})" if failure.detail else "")
        )
    typer.echo(f"reports written to {out_dir}")
    raise typer.Exit(EXIT_PASS if result.passed else EXIT_FAIL)

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from modelgate import __version__
from modelgate.cli import app

runner = CliRunner()
EXAMPLE = Path(__file__).parent.parent / "examples" / "criteria.yaml"
FAST = {"n_resamples": 100, "stress_rows": 4_000, "shap_rows": 40}


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("cli")
    for args in (
        ["generate", str(root / "reference.csv"), "--rows", "20000", "--seed", "1"],
        ["generate", str(root / "current.csv"), "--rows", "8000", "--seed", "2"],
        [
            "generate",
            str(root / "shifted.csv"),
            "--rows",
            "8000",
            "--seed",
            "3",
            "--name",
            "older",
            "--age-shift",
            "12",
        ],
        ["train", str(root / "reference.csv"), str(root / "model.joblib")],
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
    return root


def write_criteria(path: Path, **overrides: object) -> Path:
    spec = yaml.safe_load(EXAMPLE.read_text())
    spec["settings"] = FAST
    spec.update(overrides)
    path.write_text(yaml.safe_dump(spec))
    return path


def validate(root: Path, criteria: Path, current: str = "current.csv", out: str = "out") -> object:
    return runner.invoke(
        app,
        [
            "validate",
            "--model",
            str(root / "model.joblib"),
            "--reference",
            str(root / "reference.csv"),
            "--current",
            str(root / current),
            "--criteria",
            str(criteria),
            "--out-dir",
            str(root / out),
        ],
    )


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == __version__


def test_generate_reports_rows_and_scenario(workspace: Path) -> None:
    header = (workspace / "shifted.csv").read_text().splitlines()[0]
    assert header.startswith("age,annual_income")
    assert header.endswith("defaulted,true_pd")


def test_generate_rejects_bad_scenario(tmp_path: Path) -> None:
    result = runner.invoke(app, ["generate", str(tmp_path / "x.csv"), "--unemployment", "90"])
    assert result.exit_code == 2
    assert "unemployment_rate" in result.output


def test_validate_passes_without_stress(workspace: Path) -> None:
    criteria = write_criteria(workspace / "no_stress.yaml", stress=None)
    result = validate(workspace, criteria, out="pass")
    assert result.exit_code == 0, result.output
    assert "checks passed" in result.output
    report = json.loads((workspace / "pass" / "report.json").read_text())
    assert report["passed"] is True
    assert (workspace / "pass" / "report.md").read_text().startswith("# Validation report")


def test_validate_fails_severe_stress_with_exit_1(workspace: Path) -> None:
    criteria = write_criteria(workspace / "full.yaml")
    result = validate(workspace, criteria, out="fail")
    assert result.exit_code == 1, result.output
    assert "FAIL stress/under_prediction_severe_recession" in result.output
    assert "limit 1.7500 (observed " in result.output
    report = json.loads((workspace / "fail" / "report.json").read_text())
    assert report["passed"] is False


def test_validate_fails_population_drift(workspace: Path) -> None:
    criteria = write_criteria(workspace / "drift.yaml", stress=None)
    result = validate(workspace, criteria, current="shifted.csv", out="drift")
    assert result.exit_code == 1
    assert "FAIL drift/max_feature_psi" in result.output
    assert "largest: age" in result.output


def test_invalid_criteria_exit_2(workspace: Path) -> None:
    bad = workspace / "bad.yaml"
    bad.write_text("model_name: x\nperformance:\n  max_ecee: 0.1\n")
    result = validate(workspace, bad)
    assert result.exit_code == 2
    assert "max_ecee" in result.output


def test_missing_model_exit_2(workspace: Path) -> None:
    criteria = write_criteria(workspace / "c2.yaml", stress=None)
    result = runner.invoke(
        app,
        [
            "validate",
            "--model",
            str(workspace / "nope.joblib"),
            "--reference",
            str(workspace / "reference.csv"),
            "--current",
            str(workspace / "current.csv"),
            "--criteria",
            str(criteria),
        ],
    )
    assert result.exit_code == 2
    assert "file not found" in result.output


def test_non_classifier_model_exit_2(workspace: Path) -> None:
    import joblib

    joblib.dump({"not": "a model"}, workspace / "dict.joblib")
    criteria = write_criteria(workspace / "c3.yaml", stress=None)
    result = runner.invoke(
        app,
        [
            "validate",
            "--model",
            str(workspace / "dict.joblib"),
            "--reference",
            str(workspace / "reference.csv"),
            "--current",
            str(workspace / "current.csv"),
            "--criteria",
            str(criteria),
        ],
    )
    assert result.exit_code == 2
    assert "dict.joblib does not contain a classifier with predict_proba" in result.output


@pytest.mark.parametrize(
    ("content", "message"),
    [("age,income\n1,2\n", "bad.csv is missing columns"), ("", "could not read")],
)
def test_bad_current_csv_exit_2(workspace: Path, content: str, message: str) -> None:
    (workspace / "bad.csv").write_text(content)
    criteria = write_criteria(workspace / "c4.yaml", stress=None)
    result = validate(workspace, criteria, current="bad.csv")
    assert result.exit_code == 2
    assert message in result.output


def test_missing_csv_exit_2(workspace: Path) -> None:
    criteria = write_criteria(workspace / "c5.yaml", stress=None)
    result = validate(workspace, criteria, current="absent.csv")
    assert result.exit_code == 2
    assert "file not found" in result.output


def test_gate_value_error_exit_2(workspace: Path) -> None:
    criteria = write_criteria(
        workspace / "c6.yaml",
        stress=None,
        explainability={"monotonic": {"shoe_size": "increasing"}},
    )
    result = validate(workspace, criteria)
    assert result.exit_code == 2
    assert "shoe_size" in result.output


def test_train_without_monotonic_constraints(workspace: Path) -> None:
    result = runner.invoke(
        app,
        [
            "train",
            str(workspace / "reference.csv"),
            str(workspace / "free.joblib"),
            "--no-monotonic",
        ],
    )
    assert result.exit_code == 0
    assert (workspace / "free.joblib").is_file()


def test_unexpected_crash_exits_2_not_1(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import modelgate.cli as cli_module

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(cli_module, "run_gate", boom)
    criteria = write_criteria(workspace / "c7.yaml", stress=None)
    result = validate(workspace, criteria)
    assert result.exit_code == 2
    assert "unexpected RuntimeError: disk on fire" in result.output


def test_python_dash_m_entry_point() -> None:
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "modelgate", "version"], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == __version__

# modelgate

A validation gate for credit-risk classification models. It checks a trained model's
performance, population drift, explanations and behaviour under economic stress
against acceptance criteria written in YAML, writes an audit-style report, and exits
non-zero so a CI job can block a model that does not meet its criteria.

> **All data in this repository is synthetic.** Portfolios come from a generator for a
> fictional lender, *Kestrel Lending*. No real customer, lender, model or economic data
> is used, and no number here is a claim about any real portfolio.

## What it checks

| Area | Measures | Criterion examples |
| --- | --- | --- |
| Performance | AUC, Gini, KS, Brier, ECE, calibration-in-the-large, each with a bootstrap interval | AUC lower bound at least 0.65; ECE at most 0.015 |
| Drift | PSI and KS per feature; PSI of the model's scores | No feature PSI above 0.25; score PSI at most 0.10 |
| Explanations | Mean absolute SHAP per feature; partial-dependence monotonicity | Default risk must rise with debt-to-income and fall with income |
| Stress | Observed vs predicted default rate and AUC under recession scenarios | Observed/predicted ratio at most 1.75; AUC drop at most 0.05 |

## Quick start

```sh
python -m pip install -e ".[dev]"

modelgate generate reference.csv --rows 20000 --seed 1     # development sample
modelgate generate current.csv --rows 8000 --seed 2        # recent labelled sample
modelgate train reference.csv model.joblib                 # demo gradient-boosted model
modelgate validate --model model.joblib --reference reference.csv \
  --current current.csv --criteria examples/criteria.yaml --out-dir reports
```

Or with Docker (the image runs as a non-root user):

```sh
docker build -t modelgate .
docker run --rm -v "$PWD/work:/work" -v "$PWD/examples:/examples:ro" modelgate \
  validate --model model.joblib --reference reference.csv --current current.csv \
  --criteria /examples/criteria.yaml
```

`validate` exits **0** when every check passes, **1** when any check fails, and **2** when
the run could not be completed (invalid criteria, missing file or column, a crash). A
broken run never exits 1, so CI cannot mistake it for a model verdict.

Model files are joblib pickles, which can run code when loaded. Load only files you trust.

## Demo result

These commands, run on 4 December 2026, gave the following (full report in `reports/report.md`):

```text
kestrel-pd: 12/13 checks passed
  FAIL stress/under_prediction_severe_recession: observed 2.1494, limit 1.7500 (observed 29.59% vs predicted 13.77%)
```

| Scenario | Observed default rate | Predicted | Observed / predicted | AUC |
| --- | --- | --- | --- | --- |
| baseline | 6.37% | 6.36% | 1.00 | 0.694 |
| mild recession | 11.47% | 7.87% | 1.46 | 0.677 |
| severe recession | 29.59% | 13.77% | 2.15 | 0.668 |

The demo model is calibrated in a normal economy (AUC 0.690, interval 0.666 to 0.714, on the
current sample) and passes every performance, drift and monotonicity check. It fails
stress: the model has no input for unemployment or interest rates, so in a severe
recession it predicts 13.8% defaults when 29.6% occur. Its ranking barely moves (AUC
down 0.025), which is why the stress criteria look at calibration and not only at AUC.
The failure is the intended outcome of the demo.

## Acceptance criteria

Criteria live in a YAML file under version control, so changing a threshold is a
reviewed change. See [`examples/criteria.yaml`](examples/criteria.yaml). Unknown keys are
rejected, so a typo such as `max_ecee` fails loudly instead of disabling a check. Any
section can be left out; its measurements still appear in the report.

## Using it as a CI gate

```yaml
- name: Validate model
  run: |
    modelgate validate --model artifacts/model.joblib \
      --reference data/reference.csv --current data/current.csv \
      --criteria validation/criteria.yaml --out-dir validation-report
```

The step fails the job on exit 1 or 2. Upload `validation-report/` as an artifact so
reviewers can read why.

## Design

Notes on the main decisions, and what each one trades off.

- **Ground truth from a generator.** The generator draws every outcome from a documented
  logistic model and keeps each row's true probability of default (`true_pd`). Tests
  check the validator against that truth, for example that the true probabilities pass
  calibration and that doubled probabilities fail it. The cost: synthetic data is
  cleaner than real data, with no missing values or reporting lags.
- **Intervals, not points.** The AUC floor applies to the lower end of a percentile
  bootstrap interval, because the same AUC from 40 or 400 defaults is different
  evidence. Resamples where a metric is undefined are skipped and counted; with fewer
  than two valid resamples there is no interval and the check fails.
- **Calibration bins for credit data.** ECE uses quantile bins, because predicted
  probabilities sit mostly below 0.1 where equal-width bins would be empty. Tied scores
  (points-based scorecards) never straddle a bin edge.
- **PSI with KS beside it.** PSI is the industry drift measure, but its 0.10/0.25 rules of
  thumb are coarse: in testing, a 10% fall in incomes moved debt-to-income by about 11%
  yet gave a PSI of only 0.044. The report keeps the KS statistic next to PSI. The KS
  p-value is reported but not used for decisions; at tens of thousands of rows it flags
  shifts too small to matter.
- **Model-agnostic explanations.** SHAP's permutation explainer and a hand-written
  partial-dependence curve work for any model with `predict_proba`. Monotonicity is
  checked over the 5th to 95th percentile so sparse tails do not dominate.
- **Stress through scenario portfolios.** In a bank, scenario portfolios come from an
  economic scenario-expansion process; here the generator plays that role. Every
  scenario uses the same seed, so differences come from the economy, not from sampling.
- **Exit codes as a contract.** See above. Typer's default for an uncaught exception is
  exit 1; the CLI catches it and exits 2.

## Verification

Each feature was developed with tests, then each safeguard was broken on purpose to
confirm a test fails (72 deliberate breakages in all). Where a breakage was not caught,
the test was tightened; the commit messages record each case. Midway, the script that
applies these breakages was itself found to reuse stale Python bytecode in rare cases;
it was fixed and all 72 cases were re-run, and every one is caught. Bugs found this way include tied scores collapsing
into one calibration bin, SHAP silently capping its background sample at 100 rows, and
numpy booleans breaking the JSON report.

| Check | Where it ran |
| --- | --- |
| ruff, ruff format, mypy (strict), 157 tests, 100% branch coverage, Python 3.13 | Locally |
| The same on Python 3.11 and 3.12 | Locally |
| Wheel build | Locally |
| GitHub Actions matrix (3.11, 3.12, 3.13) | Not yet run: pending first CI run |
| Docker image build, non-root check, demo pipeline in the container | Not yet run: pending first CI run |

## Project layout

```text
src/modelgate/
  data.py       synthetic Kestrel Lending portfolios and scenarios
  metrics.py    discrimination and calibration metrics, bootstrap intervals
  drift.py      PSI and KS per feature
  explain.py    SHAP importance, partial dependence, monotonicity
  stress.py     scenario stress testing
  criteria.py   YAML acceptance criteria (pydantic)
  gate.py       runs every check, pass/fail
  report.py     Markdown and JSON reports
  cli.py        generate, train, validate
```

## Licence

MIT. See [LICENSE](LICENSE).

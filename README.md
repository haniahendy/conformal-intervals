# Prediction intervals that keep their promise, until the data moves

Three distribution-free regression interval methods, written in numpy, benchmarked on two real datasets, and one
honest failure: when the test data drifts away from the training data, the guarantee evaporates.

No dashboard. A library (`conformal/`), a benchmark (`src/benchmark.py`), tests, and the numbers below.

## The question

A point prediction with no interval hides its own uncertainty. Given a regression model, can we put an interval around
each prediction that is right 90% of the time, without assuming the errors are Gaussian? Split conformal, jackknife+
and CV+ all promise exactly that, and they are cheap. The interesting question is what that promise costs, how the
three compare, and where it breaks.

## The library

```python
from conformal import Ridge, split_conformal, jackknife_plus, cv_plus, coverage, mean_width

model = Ridge(alpha=1.0)
lo, hi = split_conformal(model, X_train, y_train, X_test, alpha=0.1)   # 90% intervals
lo, hi = jackknife_plus(model, X_train, y_train, X_test, alpha=0.1)
lo, hi = cv_plus(model, X_train, y_train, X_test, alpha=0.1, folds=5)
```

- **split conformal**: fit on half the training data, calibrate on the other half, widen every prediction by the
  `ceil((n+1)(1-alpha))/n` quantile of the calibration residuals. Cheapest, uses half the data for fitting.
- **jackknife+**: leave-one-out residuals, computed with the ridge leverage shortcut rather than n refits, and each
  test point's interval built from the LOO predictions adjusted towards it.
- **CV+**: K-fold version; every test point is scored against every fold's residuals.

`alpha` is the miscoverage rate, so `alpha=0.1` asks for 90% coverage.

## Datasets

| | |
|---|---|
| CCPP | UCI Combined Cycle Power Plant (id 294), 9,568 rows, 4 features, target: net hourly electrical output (MW) |
| ENB2012 | UCI Energy Efficiency (id 242), 768 rows, 8 features, target: heating load |
| Licence | CC BY 4.0 for both |
| Snapshot | zip sha256 `cc7b2a4977c0a44e` and `499441eee27929a4`, downloaded 2026-12-24 |
| Benchmark sample | a fixed random 2,000-row sample of CCPP, so jackknife+ and CV+ stay affordable; ENB2012 uses all 768 rows |

## Results

10 random 70/30 splits per cell, mean coverage over the splits. Nominal coverage is 1 − alpha.

**CCPP (2,000 rows)**

| Method | 80% | 90% | 95% | Mean width at 90% (MW) |
|---|---|---|---|---|
| split conformal | 0.807 | 0.906 | 0.955 | 14.56 |
| jackknife+ | 0.801 | 0.903 | 0.952 | 14.41 |
| CV+ | 0.801 | 0.903 | 0.953 | 14.40 |

**ENB2012 (768 rows)**

| Method | 80% | 90% | 95% | Mean width at 90% |
|---|---|---|---|---|
| split conformal | 0.808 | 0.911 | 0.955 | 12.04 |
| jackknife+ | 0.802 | 0.898 | 0.950 | 11.69 |
| CV+ | 0.805 | 0.897 | 0.951 | 11.67 |

On exchangeable data all three land on the nominal rate within about a point, and the two that reuse every training
row are slightly narrower than split conformal at the same coverage. That is the expected result, and it is worth
saying plainly: **this part is not a discovery, it is a check that the implementation is correct.**

## Where the promise breaks

Training on the cooler two thirds of the CCPP ambient-temperature range and testing on the hottest third:

| Method | 80% | 90% | 95% | Mean width at 90% (MW) |
|---|---|---|---|---|
| split conformal | 0.609 | 0.708 | 0.797 | 13.32 |
| jackknife+ | 0.622 | 0.711 | 0.796 | 12.84 |
| CV+ | 0.623 | 0.714 | 0.796 | 12.93 |

A 90% interval covers 71% of the shifted test points. The intervals do not widen, because the calibration residuals
never saw the hot regime. Coverage is a statement about exchangeable data, and a temperature shift is exactly the
kind of thing that breaks it while every diagnostic in the pipeline looks healthy. The Winkler score in
`results/summary.csv` tells the same story from the other side.

The practical consequence: conformal intervals are a calibration guarantee, not a safety net. They need a monitoring
signal that the input distribution has not moved, and a re-calibration when it has.

## What this does not do

- **Marginal, not conditional coverage.** 90% on average across all points, not 90% for every subpopulation. The
  README of any conformal paper says this; the benchmark shows what it means in practice, because the 90% intervals
  on CCPP still under-cover the extremes.
- **No model uncertainty.** Only the residual spread is calibrated. A misspecified model with small residuals on the
  calibration set gets narrow, confidently wrong intervals.
- **Ridge only.** The methods are model-agnostic, but the leverage shortcut in jackknife+ is ridge-specific; with a
  different model it needs the honest n-refit version, which is why the benchmark subsamples.
- **Two datasets, one shift.** Enough to show the failure, not enough to claim a general law about how fast coverage
  decays.

## Run it

```bash
python3 src/fetch.py        # downloads both zips, checks the sha256
python3 src/clean.py        # 9,568 and 768 rows, documented columns
python3 src/benchmark.py    # writes results/benchmark.csv and results/summary.csv, prints the tables above
python3 tests/test_conformal.py   # 20 checks, including a deliberate exchangeability break
```

Requires numpy and pandas (openpyxl for the xlsx sources).

## Layout

```
conformal/ridge.py     ridge with an intercept and a leverage shortcut
conformal/methods.py   split conformal, jackknife+, CV+
conformal/metrics.py   coverage, mean width, Winkler score
src/                   fetch, clean, benchmark
results/               benchmark.csv, summary.csv, summary.json
```

Code: MIT (see `LICENSE`). Data: CC BY 4.0, UCI, attributed above.

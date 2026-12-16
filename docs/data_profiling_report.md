# Data Profiling Report

## Scope and method

The raw dataset was loaded from `data/raw/Raw_data_diabetes.csv` and inspected in
[`notebooks/01_data_profiling.ipynb`](../notebooks/01_data_profiling.ipynb). The
notebook reports the dataset shape, schema, null counts, exact duplicate rows,
descriptive statistics, numeric predictor histograms, target distribution, zero
counts, and basic value-quality checks. This is profiling only; it does not clean
or modify the source data.

## Dataset structure

The dataset contains 2,000 rows and 9 columns. All columns are numeric.

| Column | Data type |
| --- | --- |
| Pregnancies | `int64` |
| Glucose | `int64` |
| BloodPressure | `int64` |
| SkinThickness | `int64` |
| Insulin | `int64` |
| BMI | `float64` |
| DiabetesPedigreeFunction | `float64` |
| Age | `int64` |
| Outcome | `int64` |

## Missing values and duplicates

No pandas null entries were found in any column. However, the dataset contains
**1,256 exact duplicate rows beyond their first occurrence** (62.8% of the rows).
There are 744 distinct full-row records. These counts do not imply that rows
should be deleted: validate the repetition against the source and sampling
process before choosing a deduplication policy.

## Distributions and quality checks

The target distribution is:

| Outcome | Rows | Percent |
| --- | ---: | ---: |
| 0 | 1,316 | 65.8% |
| 1 | 684 | 34.2% |

The target contains only the expected values 0 and 1. No negative numeric values,
infinite numeric values, or duplicate column names were found.

Zero counts in selected measurement columns are:

| Column | Zero values |
| --- | ---: |
| Glucose | 13 |
| BloodPressure | 90 |
| SkinThickness | 573 |
| Insulin | 956 |
| BMI | 28 |

The notebook also reports zero counts for every numeric column. A zero may be a
valid value or a special missing-value code; these counts are flags for
investigation, not a cleaning rule. In particular, zero pregnancies and the
`Outcome` value 0 have different meanings from zero-valued measurements.

As a statistical screen, the notebook counts values outside 1.5 times the
interquartile range for each predictor. These potential outliers are not
automatically invalid; interpret them alongside domain knowledge and the
distributions before any downstream action.

## Recommended follow-up

- Investigate the high proportion of exact repeated rows with the dataset source
  before deduplicating or splitting data for model evaluation.
- Confirm whether zeros in the selected measurement fields represent actual
  measurements or unavailable values before recoding or imputing them.
- Review IQR-flagged values as candidates for inspection, not automatic removal.
- Account for the observed target proportions when designing stratified model
  validation.

No rows, columns, or values were changed during this profiling step.
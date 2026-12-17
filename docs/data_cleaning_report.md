# Data Cleaning Report

## Scope

The raw dataset was loaded from `C:/Users/gebre/Desktop/Diabetes-Prediction-Using-ML/data/raw/Raw_data_diabetes.csv` and cleaned with
`scripts/clean_data.py`. The cleaned dataset was saved to
`C:/Users/gebre/Desktop/Diabetes-Prediction-Using-ML/data/processed/diabetes_cleaned.csv`.

## Cleaning summary

| Check | Result |
| --- | ---: |
| Initial rows | 2000 |
| Duplicate rows removed | 1256 |
| Rows removed for invalid Outcome values | 0 |
| Final rows | 744 |
| Null values present before cleaning | 0 |
| Missing values before median imputation | 623 |
| Final missing values | 0 |
| Final duplicate rows | 0 |

## Missing values and invalid values

Pandas null values and numeric conversion failures were included in the missing-value
counts. Zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and
`BMI` were treated as unavailable measurements because these fields cannot normally
be zero. Negative values in numeric predictor fields were also treated as invalid.

| Measurement | Zero values converted to missing |
| --- | ---: |
| Glucose | 5 |
| BloodPressure | 34 |
| SkinThickness | 215 |
| Insulin | 359 |
| BMI | 10 |

| Invalid predictor | Negative values converted to missing |
| --- | ---: |
| None | 0 |

## Deduplication and imputation

Exact duplicate rows were removed before imputation. Remaining missing predictor
values were median-imputed using the cleaned, deduplicated dataset. Rows with an
invalid `Outcome` value were removed because 0 and 1 are the only valid target values.

| Column | Median-imputed values |
| --- | ---: |
| Glucose | 5 |
| BloodPressure | 34 |
| SkinThickness | 215 |
| Insulin | 359 |
| BMI | 10 |

## Final data types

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

## Validation

The output contains no missing values, no exact duplicate rows, and only `0` and `1`
in `Outcome`. No outlier removal was performed because apparent extreme values can
represent valid observations and require domain-specific review.

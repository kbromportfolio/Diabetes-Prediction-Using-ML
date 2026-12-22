# Dataset Description

## Overview

The project uses a tabular diabetes classification dataset stored in:

- Raw data: `data/raw/Raw_data_diabetes.csv`
- Cleaned data: `data/processed/diabetes_cleaned.csv`

The repository does not include source provenance, a data-use license, collection
protocol, or a data dictionary supplied by the original collector. The source
should therefore not be assumed to be a validated clinical study dataset. The
dataset is used here as an educational data science example.

## Dataset size and structure

The raw dataset has 2,000 rows and 9 numeric columns. The cleaned dataset has
744 rows and 9 columns after exact duplicate removal and data-quality cleaning.

| Dataset | Rows | Columns | Missing values | Exact duplicate rows |
| --- | ---: | ---: | ---: | ---: |
| Raw | 2,000 | 9 | 0 pandas nulls initially | 1,256 beyond the first occurrence |
| Cleaned | 744 | 9 | 0 | 0 |

The cleaned dataset retains eight predictor columns and one binary target column:

| Column type | Columns |
| --- | --- |
| Predictors | `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age` |
| Target | `Outcome` |

## Target variable

`Outcome` is an integer class label:

| Value | Meaning used by this project | Cleaned rows | Percentage |
| --- | --- | ---: | ---: |
| 0 | No diabetes outcome recorded | 491 | 66.0% |
| 1 | Diabetes outcome recorded | 253 | 34.0% |

The outcome distribution is moderately imbalanced. The project uses stratified
splitting and cross-validation so that both partitions preserve the class
proportions approximately.

## Data quality characteristics

The raw file contains no pandas null values, no negative numeric values, no
infinite numeric values, and no duplicate column names. It does contain:

- 1,256 exact repeated records beyond their first occurrence.
- Zero values in measurement fields where a measured clinical value would
  normally be positive.
- Zero counts of 13 for `Glucose`, 90 for `BloodPressure`, 573 for
  `SkinThickness`, 956 for `Insulin`, and 28 for `BMI`.
- 744 distinct full-row records before cleaning.

The cleaning workflow removes exact duplicates, treats selected zero measurements
and negative predictor values as missing, median-imputes predictor values, removes
rows with invalid target values, and performs no automatic outlier removal.
Details are documented in [data_cleaning_report.md](data_cleaning_report.md).

## Scope and intended use

This dataset supports a supervised binary-classification demonstration. It is not
enough to establish diagnostic accuracy or clinical usefulness. The accompanying
model identifies patterns in this specific dataset and must not be interpreted as
a diagnosis or a medical recommendation.

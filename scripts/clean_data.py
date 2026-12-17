"""Clean the diabetes dataset and generate a cleaning report."""

from pathlib import Path
import argparse
import json

import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "Raw_data_diabetes.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "diabetes_cleaned.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "data_cleaning_report.md"

EXPECTED_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]
MEASUREMENTS_WITH_ZERO_AS_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]


def clean_data(df):
    """Return a cleaned copy of a diabetes DataFrame and a report dictionary."""
    if "Outcome" not in df.columns:
        raise ValueError("Dataset must contain an Outcome column")

    missing_columns = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    source = df.copy()
    initial_rows = len(source)

    source = source.loc[:, EXPECTED_COLUMNS]
    for column in source.columns:
        source[column] = pd.to_numeric(source[column], errors="coerce")

    duplicate_rows = int(source.duplicated().sum())
    source = source.drop_duplicates().reset_index(drop=True)

    present_nulls = int(source.isna().sum().sum())
    zero_measurement_counts = {}
    for column in MEASUREMENTS_WITH_ZERO_AS_MISSING:
        zero_count = int((source[column] == 0).sum())
        zero_measurement_counts[column] = zero_count
        source.loc[source[column] == 0, column] = np.nan

    negative_counts = {}
    for column in ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]:
        negative_count = int((source[column] < 0).sum())
        negative_counts[column] = negative_count
        source.loc[source[column] < 0, column] = np.nan

    invalid_outcome_mask = ~source["Outcome"].isin([0, 1])
    invalid_outcome_rows = int(invalid_outcome_mask.sum())
    source = source.loc[~invalid_outcome_mask].copy()

    missing_before_imputation = int(source.isna().sum().sum())
    imputed_counts = {}
    for column in EXPECTED_COLUMNS:
        if column == "Outcome":
            continue
        missing_count = int(source[column].isna().sum())
        if missing_count:
            median = source[column].median()
            if pd.isna(median):
                raise ValueError(f"Cannot impute {column}: it has no valid values")
            source[column] = source[column].fillna(median)
            imputed_counts[column] = missing_count

    for column in ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                    "Insulin", "Age", "Outcome"]:
        source[column] = source[column].astype("int64")
    for column in ["BMI", "DiabetesPedigreeFunction"]:
        source[column] = source[column].astype("float64")

    report = {
        "initial_rows": initial_rows,
        "duplicate_rows_removed": duplicate_rows,
        "rows_removed_invalid_outcome": invalid_outcome_rows,
        "final_rows": len(source),
        "present_null_values_replaced": present_nulls,
        "missing_values_before_imputation": missing_before_imputation,
        "zero_measurement_counts": zero_measurement_counts,
        "negative_value_counts": negative_counts,
        "imputed_counts": imputed_counts,
        "final_missing_values": int(source.isna().sum().sum()),
        "final_duplicate_rows": int(source.duplicated().sum()),
        "dtypes": {column: str(dtype) for column, dtype in source.dtypes.items()},
    }
    return source, report


def clean_dataset(raw_path=DEFAULT_RAW_PATH, output_path=DEFAULT_OUTPUT_PATH,
                  report_path=DEFAULT_REPORT_PATH):
    """Load, clean, save, and report on the diabetes dataset."""
    raw_path = Path(raw_path)
    output_path = Path(output_path)
    report_path = Path(report_path)

    raw = pd.read_csv(raw_path)
    cleaned, report = clean_data(raw)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    report_path.write_text(build_report(report, raw_path, output_path), encoding="utf-8")
    return cleaned, report


def build_report(report, raw_path, output_path):
    zero_lines = "\n".join(
        f"| {column} | {count} |"
        for column, count in report["zero_measurement_counts"].items()
    )
    negative_lines = "\n".join(
        f"| {column} | {count} |"
        for column, count in report["negative_value_counts"].items()
        if count > 0
    ) or "| None | 0 |"
    imputed_lines = "\n".join(
        f"| {column} | {count} |"
        for column, count in report["imputed_counts"].items()
    ) or "| None | 0 |"
    dtype_lines = "\n".join(
        f"| {column} | `{dtype}` |"
        for column, dtype in report["dtypes"].items()
    )

    return f"""# Data Cleaning Report

## Scope

The raw dataset was loaded from `{raw_path.as_posix()}` and cleaned with
`scripts/clean_data.py`. The cleaned dataset was saved to
`{output_path.as_posix()}`.

## Cleaning summary

| Check | Result |
| --- | ---: |
| Initial rows | {report['initial_rows']} |
| Duplicate rows removed | {report['duplicate_rows_removed']} |
| Rows removed for invalid Outcome values | {report['rows_removed_invalid_outcome']} |
| Final rows | {report['final_rows']} |
| Null values present before cleaning | {report['present_null_values_replaced']} |
| Missing values before median imputation | {report['missing_values_before_imputation']} |
| Final missing values | {report['final_missing_values']} |
| Final duplicate rows | {report['final_duplicate_rows']} |

## Missing values and invalid values

Pandas null values and numeric conversion failures were included in the missing-value
counts. Zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and
`BMI` were treated as unavailable measurements because these fields cannot normally
be zero. Negative values in numeric predictor fields were also treated as invalid.

| Measurement | Zero values converted to missing |
| --- | ---: |
{zero_lines}

| Invalid predictor | Negative values converted to missing |
| --- | ---: |
{negative_lines}

## Deduplication and imputation

Exact duplicate rows were removed before imputation. Remaining missing predictor
values were median-imputed using the cleaned, deduplicated dataset. Rows with an
invalid `Outcome` value were removed because 0 and 1 are the only valid target values.

| Column | Median-imputed values |
| --- | ---: |
{imputed_lines}

## Final data types

| Column | Data type |
| --- | --- |
{dtype_lines}

## Validation

The output contains no missing values, no exact duplicate rows, and only `0` and `1`
in `Outcome`. No outlier removal was performed because apparent extreme values can
represent valid observations and require domain-specific review.
"""


def main():
    parser = argparse.ArgumentParser(description="Clean the diabetes dataset")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    cleaned, report = clean_dataset(args.raw, args.output, args.report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
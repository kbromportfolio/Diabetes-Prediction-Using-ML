import pandas as pd

from scripts.clean_data import clean_data, clean_dataset


def test_clean_data_removes_duplicates_and_imputes_invalid_measurements():
    source = pd.DataFrame(
        {
            "Pregnancies": [1, 1, -1],
            "Glucose": [120, 120, 0],
            "BloodPressure": [70, 70, 80],
            "SkinThickness": [20, 20, 0],
            "Insulin": [100, 100, 0],
            "BMI": [30.0, 30.0, 25.0],
            "DiabetesPedigreeFunction": [0.5, 0.5, 0.4],
            "Age": [30, 30, -5],
            "Outcome": [0, 0, 1],
        }
    )

    cleaned, report = clean_data(source)

    assert len(cleaned) == 2
    assert not cleaned.isna().any().any()
    assert not cleaned.duplicated().any()
    assert report["duplicate_rows_removed"] == 1
    assert set(cleaned["Outcome"]) <= {0, 1}


def test_clean_data_removes_invalid_outcome_rows():
    source = pd.DataFrame(
        {
            "Pregnancies": [1, 2],
            "Glucose": [120, 130],
            "BloodPressure": [70, 75],
            "SkinThickness": [20, 25],
            "Insulin": [100, 110],
            "BMI": [30.0, 31.0],
            "DiabetesPedigreeFunction": [0.5, 0.6],
            "Age": [30, 35],
            "Outcome": [0, 9],
        }
    )

    cleaned, report = clean_data(source)

    assert len(cleaned) == 1
    assert report["rows_removed_invalid_outcome"] == 1


def test_clean_dataset_outputs_valid_csv_and_report(tmp_path):
    raw_path = tmp_path / "raw.csv"
    output_path = tmp_path / "processed.csv"
    report_path = tmp_path / "report.md"
    source = pd.DataFrame(
        {
            "Pregnancies": [1],
            "Glucose": [120],
            "BloodPressure": [70],
            "SkinThickness": [20],
            "Insulin": [100],
            "BMI": [30.0],
            "DiabetesPedigreeFunction": [0.5],
            "Age": [30],
            "Outcome": [0],
        }
    )
    source.to_csv(raw_path, index=False)

    cleaned, report = clean_dataset(raw_path, output_path, report_path)

    assert output_path.exists()
    assert report_path.exists()
    assert len(pd.read_csv(output_path)) == len(cleaned)
    assert report["final_missing_values"] == 0
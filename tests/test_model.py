import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_model_artifacts_exist():
    assert (PROJECT_ROOT / "models" / "selected_diabetes_classifier.joblib").is_file()
    assert (PROJECT_ROOT / "models" / "model_metadata.json").is_file()
    assert (
        PROJECT_ROOT / "reports" / "tables" / "model_comparison.csv"
    ).is_file()


def test_model_metadata_is_consistent():
    metadata = json.loads(
        (PROJECT_ROOT / "models" / "model_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert metadata["target_column"] == "Outcome"
    assert metadata["training_rows"] == 595
    assert metadata["held_out_test_rows"] == 149
    assert metadata["split"]["stratified"] is True
    assert metadata["cross_validation"]["folds"] == 5


def test_model_comparison_has_required_metrics():
    comparison = pd.read_csv(
        PROJECT_ROOT / "reports" / "tables" / "model_comparison.csv"
    )

    required = {
        "model",
        "accuracy_mean",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "roc_auc_mean",
    }
    assert required.issubset(comparison.columns)
    assert len(comparison) >= 2


def test_evaluation_outputs_exist():
    held_out = PROJECT_ROOT / "reports" / "tables" / "held_out_model_evaluation.csv"
    report = PROJECT_ROOT / "docs" / "model_evaluation_report.md"
    confusion_matrix = PROJECT_ROOT / "reports" / "figures" / "confusion_matrix.png"
    roc_curve = PROJECT_ROOT / "reports" / "figures" / "roc_curve.png"

    assert held_out.is_file()
    assert report.is_file()
    assert confusion_matrix.is_file()
    assert roc_curve.is_file()
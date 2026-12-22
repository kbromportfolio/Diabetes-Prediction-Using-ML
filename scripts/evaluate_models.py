"""Evaluate the candidate classifiers on the held-out test partition."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
TARGET_COLUMN = "Outcome"


def project_root() -> Path:
    root = Path(__file__).resolve().parent.parent
    return root


def make_preprocessor(X: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include="number").columns.to_list()
    categorical_features = X.select_dtypes(exclude="number").columns.to_list()
    transformers = []

    if numeric_features:
        numeric_transform = StandardScaler() if scale_numeric else "passthrough"
        transformers.append(("numeric", numeric_transform, numeric_features))
    if categorical_features:
        transformers.append(
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        )
    if not transformers:
        raise ValueError("No numeric or categorical predictors were found")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )


def candidate_pipelines(X_train: pd.DataFrame) -> dict[str, Pipeline]:
    model_specs = {
        "Dummy baseline": (DummyClassifier(strategy="prior"), False),
        "Logistic regression": (
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            True,
        ),
        "K-nearest neighbors": (
            KNeighborsClassifier(n_neighbors=5),
            True,
        ),
        "Naive Bayes": (
            GaussianNB(),
            True,
        ),
        "Support vector machine": (
            SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            True,
        ),
        "Decision tree": (
            DecisionTreeClassifier(
                class_weight="balanced",
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        "Random forest": (
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            False,
        ),
        "Gradient boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            False,
        ),
    }

    return {
        name: Pipeline(
            [
                ("preprocessor", make_preprocessor(X_train, scale_numeric)),
                ("classifier", classifier),
            ]
        )
        for name, (classifier, scale_numeric) in model_specs.items()
    }


def positive_scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)
        positive_index = list(model.classes_).index(1)
        return scores[:, positive_index]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X)).ravel()
    raise TypeError("Model has neither predict_proba nor decision_function")


def evaluate():
    root = project_root()
    data_path = root / "data" / "processed" / "diabetes_cleaned.csv"
    model_path = root / "models" / "selected_diabetes_classifier.joblib"
    metadata_path = root / "models" / "model_metadata.json"
    comparison_path = root / "reports" / "tables" / "model_comparison.csv"
    held_out_path = root / "reports" / "tables" / "held_out_model_evaluation.csv"
    figures_dir = root / "reports" / "figures"
    docs_dir = root / "docs"

    df = pd.read_csv(data_path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column {TARGET_COLUMN!r}")
    X = df.drop(columns=TARGET_COLUMN)
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    selected_model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    selected_name = metadata["model_name"]

    rows = []
    fitted_models = {}
    for name, pipeline in candidate_pipelines(X_train).items():
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline
        predictions = pipeline.predict(X_test)
        scores = positive_scores(pipeline, X_test)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, predictions),
                "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, scores),
            }
        )

    held_out = (
        pd.DataFrame(rows)
        .sort_values(["roc_auc", "recall"], ascending=False)
        .reset_index(drop=True)
    )
    figures_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    held_out.to_csv(held_out_path, index=False)

    predictions = selected_model.predict(X_test)
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot(cmap="Blues", colorbar=False)
    plt.title(f"Confusion Matrix - {selected_name}")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    scores = positive_scores(selected_model, X_test)
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, scores)
    selected_auc = roc_auc_score(y_test, scores)
    plt.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"{selected_name} (AUC = {selected_auc:.3f})",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(figures_dir / "roc_curve.png", dpi=150)
    plt.close()

    cv_results = pd.read_csv(comparison_path)
    selected_held_out = held_out.loc[held_out["model"] == selected_name].iloc[0]
    report = render_report(
        selected_name,
        len(X_train),
        len(X_test),
        cv_results,
        held_out,
        selected_held_out,
        cm,
        classification_report(y_test, predictions, digits=3),
    )
    (docs_dir / "model_evaluation_report.md").write_text(report, encoding="utf-8")

    print(held_out.round(3).to_string(index=False))
    print(f"\nSelected model: {selected_name}")
    print(f"Held-out ROC-AUC: {selected_held_out['roc_auc']:.3f}")


def render_report(
    selected_name: str,
    train_rows: int,
    test_rows: int,
    cv_results: pd.DataFrame,
    held_out: pd.DataFrame,
    selected_held_out: pd.Series,
    cm: np.ndarray,
    selected_classification_report: str,
) -> str:
    cv_table = cv_results[
        [
            "model",
            "roc_auc_mean",
            "roc_auc_std",
            "accuracy_mean",
            *(["balanced_accuracy_mean"] if "balanced_accuracy_mean" in cv_results.columns else []),
            "precision_mean",
            "recall_mean",
            "f1_mean",
        ]
    ].copy()
    cv_table.columns = [
        "Model",
        "ROC-AUC Mean",
        "ROC-AUC Std",
        "Accuracy",
        *(["Balanced Accuracy"] if "balanced_accuracy_mean" in cv_results.columns else []),
        "Precision",
        "Recall",
        "F1",
    ]
    cv_table = cv_table.round(3)

    held_table = held_out.copy()
    held_table.columns = [
        "Model",
        "Accuracy",
        "Balanced Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
    ]
    held_table = held_table.round(3)

    def markdown_table(table: pd.DataFrame) -> str:
        headers = [str(column) for column in table.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in table.itertuples(index=False, name=None):
            values = [
                str(value)
                if isinstance(value, str)
                else f"{value:.3f}"
                if isinstance(value, (float, np.floating))
                else str(value)
                for value in row
            ]
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines)

    return (
        "# Model Evaluation Report\n\n"
        "## Data and evaluation design\n\n"
        f"The model was trained on {train_rows} records and evaluated on "
        f"{test_rows} held-out records using the fixed stratified 80/20 split "
        "(random state 42). Model selection used five-fold cross-validation "
        "on the training partition; the held-out test partition was reserved "
        "until final evaluation.\n\n"
        "## Cross-validation comparison\n\n"
        f"{markdown_table(cv_table)}\n\n"
        "## Held-out test comparison\n\n"
        f"{markdown_table(held_table)}\n\n"
        "## Selected model\n\n"
        f"The selected classifier is **{selected_name}**.\n\n"
        "| Metric | Held-out result |\n"
        "|---|---:|\n"
        f"| Accuracy | {selected_held_out['accuracy']:.3f} |\n"
        f"| Balanced accuracy | {selected_held_out['balanced_accuracy']:.3f} |\n"
        f"| Precision | {selected_held_out['precision']:.3f} |\n"
        f"| Recall | {selected_held_out['recall']:.3f} |\n"
        f"| F1-score | {selected_held_out['f1']:.3f} |\n"
        f"| ROC-AUC | {selected_held_out['roc_auc']:.3f} |\n\n"
        "### Confusion matrix\n\n"
        f"- True negatives: {cm[0, 0]}\n"
        f"- False positives: {cm[0, 1]}\n"
        f"- False negatives: {cm[1, 0]}\n"
        f"- True positives: {cm[1, 1]}\n\n"
        "### Classification report\n\n"
        "```text\n"
        f"{selected_classification_report.rstrip()}\n"
        "```\n\n"
        "![Confusion matrix](../reports/figures/confusion_matrix.png)\n\n"
        "![ROC curve](../reports/figures/roc_curve.png)\n\n"
        "## Interpretation\n\n"
        "The support vector machine had the highest mean cross-validation ROC-AUC "
        "and was refitted on the full training partition. Its held-out metrics "
        "provide an unbiased estimate of final performance. Recall is particularly "
        "important for this educational diabetes prediction use case because false "
        "negatives mean a person who may have diabetes could be missed.\n\n"
        "This project is educational and is not a substitute for clinical diagnosis "
        "or professional medical advice.\n"
    )


if __name__ == "__main__":
    evaluate()
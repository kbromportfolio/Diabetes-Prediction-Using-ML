"""Train and compare the configured diabetes classifiers."""

import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
TARGET_COLUMN = "Outcome"


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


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


def candidate_pipelines(X: pd.DataFrame) -> dict[str, Pipeline]:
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
        "K-nearest neighbors": (KNeighborsClassifier(n_neighbors=5), True),
        "Naive Bayes": (GaussianNB(), True),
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
                ("preprocessor", make_preprocessor(X, scale_numeric)),
                ("classifier", classifier),
            ]
        )
        for name, (classifier, scale_numeric) in model_specs.items()
    }


def train():
    root = project_root()
    data_path = root / "data" / "processed" / "diabetes_cleaned.csv"
    model_dir = root / "models"
    table_dir = root / "reports" / "tables"
    model_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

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

    scoring = {
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    rows = []
    pipelines = candidate_pipelines(X_train)
    for model_name, pipeline in pipelines.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        row = {"model": model_name}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std(ddof=1)
        rows.append(row)

    comparison = (
        pd.DataFrame(rows)
        .sort_values(["roc_auc_mean", "recall_mean"], ascending=False)
        .reset_index(drop=True)
    )
    comparison_path = table_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    selected_name = comparison.iloc[0]["model"]
    selected_row = comparison.iloc[0]
    selected_pipeline = pipelines[selected_name]
    selected_pipeline.fit(X_train, y_train)

    model_path = model_dir / "selected_diabetes_classifier.joblib"
    metadata_path = model_dir / "model_metadata.json"
    joblib.dump(selected_pipeline, model_path)
    metadata = {
        "model_name": selected_name,
        "target_column": TARGET_COLUMN,
        "feature_columns": X.columns.to_list(),
        "training_rows": int(len(X_train)),
        "held_out_test_rows": int(len(X_test)),
        "split": {
            "test_size": 0.20,
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
        "cross_validation": {
            "method": "StratifiedKFold",
            "folds": 5,
            "random_state": RANDOM_STATE,
            "selection_metric": "roc_auc",
            "selected_mean_roc_auc": float(selected_row["roc_auc_mean"]),
            "selected_std_roc_auc": float(selected_row["roc_auc_std"]),
            "selected_mean_recall": float(selected_row["recall_mean"]),
        },
        "scikit_learn_version": sklearn.__version__,
        "model_path": "models/selected_diabetes_classifier.joblib",
        "comparison_path": "reports/tables/model_comparison.csv",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(comparison.round(3).to_string(index=False))
    print(f"\nSelected model: {selected_name}")
    print(f"Mean CV ROC-AUC: {selected_row['roc_auc_mean']:.3f}")


if __name__ == "__main__":
    train()
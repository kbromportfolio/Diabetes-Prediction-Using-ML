# Model Development Report

## Objective

The modeling objective is binary classification of `Outcome` using the eight
numeric predictors in the cleaned diabetes dataset. The project compares
multiple algorithms and selects the candidate with the highest mean
cross-validated ROC-AUC.

## Data preparation

The cleaned dataset contains 744 records. A fixed, stratified split reserves
20% of the records for held-out evaluation:

| Partition | Rows | Outcome 0 | Outcome 1 |
| --- | ---: | ---: | ---: |
| Training | 595 | 392 | 203 |
| Held-out test | 149 | 99 | 50 |

The split uses `random_state=42`. The test partition is not used for model
selection or preprocessing fit decisions.

All predictors are numeric, so no categorical encoding is required. A
`ColumnTransformer` selects numeric and any future categorical columns
explicitly. Standardization is applied inside the candidate pipeline for
scale-sensitive models: logistic regression, K-nearest neighbors, and
support vector machine. Tree-based and dummy models use passthrough numeric
features.

## Candidate models

Five-fold stratified cross-validation is performed on the training partition
with `shuffle=True` and `random_state=42`. Preprocessing is fitted separately
within each training fold.

| Model | Key configuration |
| --- | --- |
| Dummy baseline | Prior-class baseline |
| Logistic regression | `max_iter=2000`, balanced class weights, random state 42 |
| K-nearest neighbors | Five neighbors |
| Naive Bayes | Gaussian naive Bayes |
| Support vector machine | RBF kernel, probability estimates enabled, balanced class weights |
| Decision tree | Minimum leaf size 5, balanced class weights |
| Random forest | 300 trees, minimum leaf size 2, balanced class weights |
| Gradient boosting | Scikit-learn defaults with random state 42 |

The primary selection metric is mean cross-validated ROC-AUC. Mean recall is
used as a secondary ordering metric in the reported sorting behavior.

## Cross-validation results

| Model | ROC-AUC mean | ROC-AUC std | Accuracy | Balanced accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Support vector machine | 0.835 | 0.044 | 0.758 | 0.757 | 0.618 | 0.752 | 0.678 |
| Logistic regression | 0.830 | 0.068 | 0.748 | 0.740 | 0.609 | 0.717 | 0.659 |
| Random forest | 0.816 | 0.051 | 0.753 | 0.718 | 0.646 | 0.609 | 0.624 |
| Naive Bayes | 0.810 | 0.057 | 0.739 | 0.699 | 0.629 | 0.574 | 0.600 |
| Gradient boosting | 0.807 | 0.059 | 0.739 | 0.692 | 0.636 | 0.544 | 0.585 |
| K-nearest neighbors | 0.784 | 0.045 | 0.738 | 0.701 | 0.621 | 0.585 | 0.602 |
| Decision tree | 0.726 | 0.067 | 0.677 | 0.665 | 0.523 | 0.628 | 0.570 |
| Dummy baseline | 0.500 | 0.000 | 0.661 | 0.500 | 0.000 | 0.000 | 0.000 |

## Selected model

The selected model is an RBF support vector machine with balanced class weights.
It achieved the highest mean cross-validation ROC-AUC:

- Mean ROC-AUC: 0.8348
- ROC-AUC standard deviation: 0.0438
- Mean recall: 0.7521

The cross-validation winner is refitted on all 595 training rows. The resulting
preprocessing-and-classifier pipeline is serialized to
`models/selected_diabetes_classifier.joblib`, and selection details are stored
in `models/model_metadata.json`.

## Reproducibility

The model development workflow is recorded in
`notebooks/05_model_development.ipynb`. Development used the environment's
scikit-learn version recorded in `models/model_metadata.json`.
Serialized estimators should be regenerated after a major scikit-learn change,
and the model artifact must be loaded with the same feature column order used
during training:

`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`,
`DiabetesPedigreeFunction`, `Age`.

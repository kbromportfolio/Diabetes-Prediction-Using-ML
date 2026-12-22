# Diabetes Prediction Using Machine Learning

This repository contains a portfolio project exploring a machine-learning approach to
diabetes prediction, from dataset profiling and preparation through model evaluation
and a Flask demonstration application.

> **Disclaimer:** This project is for educational purposes only. Its predictions are
> not medical advice and must not be used to diagnose or treat any condition.

## Project progress

The project proposal and objectives are documented in the
[project proposal](docs/project_proposal.md). Supporting plans, analysis reports,
and results are collected in [`docs/`](docs/).

## GitHub repository and folder structure

```text
.
|-- app/                 # Flask application, templates, CSS, JavaScript, and images
|-- config/              # Application configuration
|-- data/
|   |-- external/        # External data sources
|   |-- interim/         # Intermediate data products
|   |-- processed/       # Cleaned data used by the project
|   `-- raw/             # Original source data
|-- docs/                # Project planning, dataset, and analysis documentation
|-- models/              # Saved model and metadata
|-- notebooks/           # Profiling, cleaning, EDA, preparation, and modeling
|-- reports/
|   |-- figures/         # Generated charts
|   `-- tables/          # Generated result tables
|-- screenshots/         # Application screenshots
|-- scripts/             # Data and model command-line scripts
|-- tests/               # Automated tests
|-- requirements.txt     # Python dependencies
`-- run.py               # Application entry point
```

Git does not retain empty directories, so `.gitkeep` placeholders preserve the
empty `app/static/images/`, `data/external/`, and `data/interim/` directories.

## Documentation

- [Dataset description](docs/dataset_description.md)
- [Data dictionary](docs/data_dictionary.md)
- [Data profiling report](docs/data_profiling_report.md)
- [Data cleaning report](docs/data_cleaning_report.md)
- [Exploratory data analysis report](docs/eda_report.md)
- [Model development report](docs/model_development_report.md)
- [Model evaluation report](docs/model_evaluation_report.md)
- [Project time management](docs/project_time_management.md)
- [Limitations](docs/limitations.md)
- [Project progress tracker](docs/project_progress_tracker.md)
- [References](docs/references.md)

## Data loading and understanding

The initial inspection in [`notebooks/01_data_profiling.ipynb`](notebooks/01_data_profiling.ipynb)
loads the source CSV and inspects its sample rows, dimensions, data types, and null counts.
The dataset contains 2,000 rows and 9 columns: seven `int64` columns and two `float64`
columns. No pandas null entries were found in this initial check.

## Data profiling

The [profiling notebook](notebooks/01_data_profiling.ipynb) and
[profiling report](docs/data_profiling_report.md) document the raw dataset checks.
The source has no null entries, but 1,256 of 2,000 rows are exact repeats beyond
their first occurrence. Several measurement columns also contain zero values that
need source validation before cleaning. No records have been removed.

# Data cleaning and preparation

The data cleaning workflow is implemented in
[`scripts/clean_data.py`](scripts/clean_data.py) and can be reproduced with:

```bash
python scripts/clean_data.py
```

The cleaning process:

- Loads the raw dataset from [`data/raw/Raw_data_diabetes.csv`](data/raw/Raw_data_diabetes.csv).
- Converts every required column to its expected numeric data type.
- Removes 1,256 exact duplicate rows.
- Converts zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`,
  and `BMI` to missing values, then median-imputes the remaining missing predictor
  values.
- Converts invalid negative predictor values to missing values.
- Removes rows with `Outcome` values outside `0` and `1`.
- Retains valid extreme observations instead of applying automatic outlier removal.

The cleaned 744-row dataset is saved to
[`data/processed/diabetes_cleaned.csv`](data/processed/diabetes_cleaned.csv), and the
transformation details are recorded in
[`docs/data_cleaning_report.md`](docs/data_cleaning_report.md). The cleaning behavior
is covered by [`tests/test_data_cleaning.py`](tests/test_data_cleaning.py).

# Exploratory data analysis

The EDA workflow analyzes the 744-row cleaned dataset and documents:

- Descriptive statistics and target class balance.
- Predictor distributions for diabetes and non-diabetes groups.
- Mean predictor values across outcome classes.
- Pearson correlations and a correlation heatmap.
- Modeling implications for validation and evaluation.

The reproducible analysis is available in
[`notebooks/03_exploratory_data_analysis.ipynb`](notebooks/03_exploratory_data_analysis.ipynb),
with a written summary in [`docs/eda_report.md`](docs/eda_report.md). Figures are
stored in [`reports/figures/`](reports/figures/), including:

- [`outcome_distribution.png`](reports/figures/outcome_distribution.png)
- [`feature_distributions.png`](reports/figures/feature_distributions.png)
- [`correlation_heatmap.png`](reports/figures/correlation_heatmap.png)

# Feature preparation and train-test split

The reproducible preprocessing workflow is in
[`notebooks/04_feature_preparation.ipynb`](notebooks/04_feature_preparation.ipynb).
It separates the predictors from `Outcome`, creates a stratified 80/20
train-test split with a fixed random seed, and fits preprocessing on the training
data only. The cleaned dataset contains only numeric predictors, so no feature
categorical encoding is required; the already-binary `Outcome` is retained as
the target. Numeric predictors are standardized for scale-sensitive models.
Tree-based models can use the original unscaled split instead.

# Machine learning model development

The supervised classifiers are developed and compared in
[`notebooks/05_model_development.ipynb`](notebooks/05_model_development.ipynb).
The notebook evaluates a prior-only baseline, logistic regression, K-nearest
neighbors, Naive Bayes, support vector machine, decision tree, random forest, and gradient
boosting with five-fold stratified cross-validation on the training partition.
Preprocessing is fitted within each fold; the held-out test set is reserved for
the evaluation stage. The highest mean cross-validated ROC-AUC selects the model,
with recall reported as a complementary metric.

Running the notebook refits the selected preprocessing-and-classifier pipeline on
the full training partition and writes
[`selected_diabetes_classifier.joblib`](models/selected_diabetes_classifier.joblib),
[`model_metadata.json`](models/model_metadata.json), and the cross-validation
results to [`model_comparison.csv`](reports/tables/model_comparison.csv).
The metadata records the scikit-learn version used to create the model; regenerate
the artifact after changing scikit-learn versions, since serialized estimators are
not guaranteed to be portable across versions.

# Model evaluation and comparison

The held-out evaluation workflow compares the developed classifiers using
accuracy, balanced accuracy, precision, recall, F1-score, and ROC-AUC. Run it from the project
root with:

```bash
python scripts/evaluate_models.py
```

The evaluation writes
[`held_out_model_evaluation.csv`](reports/tables/held_out_model_evaluation.csv)
and updates the
[`model_evaluation_report.md`](docs/model_evaluation_report.md), confusion matrix,
and ROC curve under [`reports/figures/`](reports/figures/). The
cross-validation comparison remains in
[`model_comparison.csv`](reports/tables/model_comparison.csv).

# Results, limitations, and conclusions

## Results

The support vector machine was selected because it achieved the highest mean
five-fold cross-validation ROC-AUC (0.835). On the reserved 149-record test
partition, it achieved:

- Accuracy: 0.738
- Balanced accuracy: 0.740
- Precision: 0.594
- Recall: 0.745
- F1-score: 0.661
- ROC-AUC: 0.812

The confusion matrix contained 72 true negatives, 26 false positives, 13 false
negatives, and 38 true positives. The selected model therefore missed 13 of 51
positive held-out outcomes and correctly identified 38.

## Limitations

The dataset is limited to 744 cleaned records after exact-deduplication, and the
repository does not document a collection protocol or original source licensing.
Zero-value handling and median imputation are assumptions rather than
clinician-validated transformations. The held-out partition is a single split,
with no external-population validation, calibration analysis, subgroup
analysis, or confidence intervals. The probability is not a calibrated clinical
risk score. The Flask app is a local demonstration and is not production-ready
or medically validated.

## Conclusions

The project demonstrates a complete reproducible pipeline from profiling and
cleaning through cross-validation, held-out evaluation, artifact serialization,
and Flask demonstration. The support vector machine is the strongest candidate
among the tested classifiers under the selected mean ROC-AUC criterion, but its
performance is not sufficient for a diagnostic claim. Recall is important for
this educational use case, but false negatives and false positives remain
substantial. The model should not be used for diagnosis or patient care without
external clinical validation and independent review.

# Flask prediction demonstration

Start the local demonstration from the project root:

```bash
python run.py
```

Open `http://127.0.0.1:5000/` to enter the eight model features. The app validates
the inputs and uses the saved preprocessing-and-classifier pipeline. Inputs are
not stored. The output is educational only and is not medical advice or a
clinical risk assessment.

The same model can be called from the command line by supplying all eight values:

```bash
python scripts/predict.py --pregnancies 2 --glucose 138 --bloodpressure 62 --skinthickness 35 --insulin 126 --bmi 33.6 --diabetespedigreefunction 0.127 --age 47
```

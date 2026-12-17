# Exploratory Data Analysis Report

## Scope

This analysis uses the cleaned dataset with 744 rows and 9 columns:
`data/processed/diabetes_cleaned.csv`. The target is `Outcome`, where `0` indicates
no diabetes and `1` indicates diabetes.

## Summary statistics

The cleaned dataset contains 491 non-diabetes records (66.0%)
and 253 diabetes records (34.0%). The class distribution is
moderately imbalanced.

Detailed descriptive statistics are available in the
[EDA notebook](../notebooks/03_exploratory_data_analysis.ipynb).

## Distributions

- Glucose has a clear shift toward higher values for the diabetes outcome.
- Age and BMI distributions also differ across outcome groups.
- Insulin and SkinThickness remain right-skewed, with many values concentrated in
  the lower-to-middle range.
- Pregnancies is a discrete count variable and is highest in some older records.

The predictor distributions are shown in
[`feature_distributions.png`](../reports/figures/feature_distributions.png).
Outcome counts are shown in
[`outcome_distribution.png`](../reports/figures/outcome_distribution.png).

## Relationships with Outcome

| Predictor | Pearson correlation with Outcome |
| --- | ---: |
| Glucose | 0.481 |
| BMI | 0.283 |
| Age | 0.242 |
| Pregnancies | 0.221 |
| SkinThickness | 0.200 |
| Insulin | 0.194 |
| BloodPressure | 0.185 |
| DiabetesPedigreeFunction | 0.175 |

Glucose has the strongest linear relationship with Outcome. BMI, Age, and
Pregnancies also show meaningful positive relationships. Correlation does not
establish causation.

The mean values by outcome are:

| Predictor | Outcome 0 mean | Outcome 1 mean |
| --- | ---: | ---: |
| Pregnancies | 3.22 | 4.78 |
| Glucose | 111.21 | 142.00 |
| BloodPressure | 70.65 | 75.35 |
| SkinThickness | 27.94 | 31.91 |
| Insulin | 128.85 | 162.61 |
| BMI | 31.19 | 35.54 |
| DiabetesPedigreeFunction | 0.43 | 0.55 |
| Age | 31.10 | 37.10 |

The correlation heatmap is shown in
[`correlation_heatmap.png`](../reports/figures/correlation_heatmap.png).

## Initial modeling implications

- Use stratified train/test splitting to preserve the outcome proportions.
- Glucose is the strongest candidate numeric predictor in this analysis.
- No automatic outlier removal was applied during cleaning.
- Consider scaling for distance-based models and preserving the nonlinear
  relationships visible in predictor distributions.
- Evaluate diabetes prediction with recall and ROC-AUC, alongside accuracy,
  because the classes are imbalanced.

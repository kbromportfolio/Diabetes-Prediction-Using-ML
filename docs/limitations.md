# Limitations

## Medical and ethical limitations

- This project is for education and portfolio demonstration only.
- The output is not a clinical diagnosis, medical advice, or a calibrated
  patient-specific risk assessment.
- The model should not determine treatment, triage, insurance eligibility,
  employment decisions, or access to care.
- A user-facing prediction requires appropriate clinical validation and
  professional medical review before real-world use.

## Dataset limitations

- The repository includes a CSV file but does not document the original
  collector, collection date, sampling method, consent process, or data-use
  license.
- The meaning of `Outcome`, `DiabetesPedigreeFunction`, and the units of the
  clinical measurements are not supplied as authoritative original metadata.
- The raw data has 2,000 rows but 1,256 exact repeated rows. Deduplication
  reduces the dataset to 744 distinct full-row records and may change apparent
  sample size and population representation.
- The repeated-row structure may indicate duplicate sampling or synthetic
  augmentation. Its source cannot be confirmed from repository evidence.
- The cleaned dataset is moderately imbalanced: 491 negative and 253 positive
  outcomes.
- Classifying a positive outcome in this dataset does not demonstrate that the
  data support diagnosis under current clinical standards.

## Data-quality limitations

- The source initially has no pandas null values, but selected clinical
  measurements contain zeros that are likely unavailable values. This is a
  cleaning assumption rather than confirmed original metadata.
- Median imputation uses the cleaned, deduplicated dataset and replaces
  missingness without preserving a missingness indicator.
- Median imputation is single-value substitution and understates uncertainty.
  It can distort variance and relationships, especially for
  `SkinThickness` and `Insulin`.
- Negative predictor values are converted to missing values. The raw source
  contained no negative values, so this rule has not encountered any real
  negative observations in the provided data.
- No outliers are removed. Very large values remain, such as Insulin 744 and
  BMI 80.6, but there is no clinical review confirming whether they are valid.
- The cleaning workflow treats exact duplicate rows across every column as
  duplicates. Near-duplicates and duplicated patient identities are not
  detected.

## Modeling limitations

- The 595-record training partition and 149-record test partition are small
  relative to the variability and uncertainty needed for clinical deployment.
- The held-out test set provides a point estimate from one split only. It does
  not provide independent external validation or confidence intervals across
  different populations.
- Model selection is based on mean five-fold ROC-AUC, with recall used only as
  a secondary ordering metric. Threshold tuning is not a clinical validation.
- Probability outputs are not guaranteed to be calibrated. The Flask
  application labels them as model probabilities rather than validated risk.
- The support vector machine uses balanced class weights, but no cost-benefit
  threshold analysis was established with clinicians or patients.
- No demographic, geographic, temporal, or institution-level fairness analysis
  is included.
- The model does not account for medications, laboratory context, pregnancy
  history in a longitudinal sense, comorbidities, or other clinical variables
  absent from the dataset.
- Performance may degrade on populations or data-acquisition processes that
  differ from the repository dataset.

## Evaluation limitations

The selected support vector machine has:

| Metric | Held-out value |
| --- | ---: |
| Accuracy | 0.738 |
| Balanced accuracy | 0.740 |
| Precision | 0.594 |
| Recall | 0.745 |
| F1-score | 0.661 |
| ROC-AUC | 0.812 |

On the held-out set, the confusion matrix has 72 true negatives, 26 false
positives, 13 false negatives, and 38 true positives. The false-negative rate
means the model missed 13 of 51 positive outcomes. Its false-positive burden
also could create unnecessary concern.

The evaluation includes no precision-recall curve, calibration plot, subgroup
analysis, bootstrap confidence intervals, or prospective validation.

## Deployment limitations

- The Flask app is a local demonstration and has no authentication,
  authorization, audit logging, encryption, monitoring, or production deployment
  controls.
- The app validates user-entered values for form completeness and basic
  non-negative, finite constraints, but does not validate clinical plausibility
  against a clinician-reviewed range.
- Inputs are not stored by the demonstrated application, but data protection,
  consent, regulatory compliance, and responsible disclosure have not been
  established.
- The serialized model depends on the scikit-learn version recorded in
  `models/model_metadata.json`. It should be regenerated
  and retested after changing the library or execution environment.

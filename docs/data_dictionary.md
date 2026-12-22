# Data Dictionary

The table describes the columns in `data/processed/diabetes_cleaned.csv`.
Units commonly associated with the Pima diabetes dataset are shown only as
context; the repository does not contain a collector-supplied specification
that independently verifies those units.

| Column | Type | Role | Description | Cleaned range | Notes |
| --- | --- | --- | --- | --- | --- |
| `Pregnancies` | Integer | Predictor | Number of pregnancies recorded for the individual | 0-17 | Discrete count; not a continuous measurement |
| `Glucose` | Integer | Predictor | Plasma glucose measurement | 44-199 | Commonly reported in mg/dL; zeros were converted to missing before imputation |
| `BloodPressure` | Integer | Predictor | Blood pressure measurement | 24-122 | Commonly reported as diastolic mmHg; zeros were converted to missing before imputation |
| `SkinThickness` | Integer | Predictor | Skinfold thickness measurement | 7-110 | Commonly reported in mm; zeros were converted to missing before imputation |
| `Insulin` | Integer | Predictor | Insulin measurement | 14-744 | Commonly reported in mu U/mL; zeros were converted to missing before imputation |
| `BMI` | Float | Predictor | Body mass index | 18.2-80.6 | Commonly reported in kg/m^2; zeros were converted to missing before imputation |
| `DiabetesPedigreeFunction` | Float | Predictor | Family-history-derived diabetes function | 0.078-2.42 | Unitless in the dataset; no documented formula is included |
| `Age` | Integer | Predictor | Age in years | 21-81 | Discrete in the source and cleaned data |
| `Outcome` | Integer | Target | Diabetes outcome class | 0-1 | 0 = no diabetes outcome recorded; 1 = diabetes outcome recorded |

## Data types and validity

- Predictor types are seven integers and one float.
- `Outcome` is an integer binary target.
- Missing values in the cleaned file are not expected to remain.
- The cleaned file has no exact duplicate rows.
- Negative predictor values are not present in the cleaned file.
- The cleaning workflow does not remove extreme values beyond converting
  invalid measurements and imputation rules.

## Encoding and interpretation

- `Pregnancies` is not an indicator variable; its value is a count.
- `Outcome` is the dependent variable and must not be supplied as a predictor.
- `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` use
  median-imputed values where the source contained a zero or an invalid
  value. The imputation does not encode whether a value was originally
  observed or missing.
- `DiabetesPedigreeFunction` is a dataset-specific numerical feature; a
  clinical formula or provenance is not supplied in this repository.

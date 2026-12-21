"""Field definitions and server-side validation for prediction requests."""

import math
from collections.abc import Mapping


FORM_FIELDS = (
    {
        "name": "Pregnancies",
        "label": "Pregnancies",
        "unit": "count",
        "step": "1",
        "min": "0",
    },
    {
        "name": "Glucose",
        "label": "Glucose",
        "unit": "mg/dL",
        "step": "any",
        "min": "0",
    },
    {
        "name": "BloodPressure",
        "label": "Diastolic blood pressure",
        "unit": "mm Hg",
        "step": "any",
        "min": "0",
    },
    {
        "name": "SkinThickness",
        "label": "Skin thickness",
        "unit": "mm",
        "step": "any",
        "min": "0",
    },
    {
        "name": "Insulin",
        "label": "Insulin",
        "unit": "mu U/mL",
        "step": "any",
        "min": "0",
    },
    {
        "name": "BMI",
        "label": "BMI",
        "unit": "kg/m²",
        "step": "any",
        "min": "0",
    },
    {
        "name": "DiabetesPedigreeFunction",
        "label": "Diabetes pedigree function",
        "unit": "score",
        "step": "any",
        "min": "0",
    },
    {
        "name": "Age",
        "label": "Age",
        "unit": "years",
        "step": "1",
        "min": "1",
    },
)

FEATURE_NAMES = tuple(field["name"] for field in FORM_FIELDS)
INTEGER_FIELDS = frozenset({"Pregnancies", "Age"})
NON_NEGATIVE_FIELDS = frozenset({"Pregnancies", "DiabetesPedigreeFunction"})


def validate_form_data(form_data: Mapping[str, str]) -> tuple[dict[str, float | int], dict[str, str]]:
    """Parse and validate all prediction features, returning values and field errors."""
    values: dict[str, float | int] = {}
    errors: dict[str, str] = {}

    for field in FORM_FIELDS:
        name = field["name"]
        raw_value = form_data.get(name, "").strip()
        if not raw_value:
            errors[name] = "This field is required."
            continue

        try:
            value = float(raw_value)
        except ValueError:
            errors[name] = "Enter a valid number."
            continue

        if not math.isfinite(value):
            errors[name] = "Enter a finite number."
        elif name in INTEGER_FIELDS and not value.is_integer():
            errors[name] = "Enter a whole number."
        elif name in NON_NEGATIVE_FIELDS and value < 0:
            errors[name] = "Enter zero or a positive number."
        elif name not in NON_NEGATIVE_FIELDS and value <= 0:
            errors[name] = "Enter a number greater than zero."
        else:
            values[name] = int(value) if name in INTEGER_FIELDS else value

    return values, errors
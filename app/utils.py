"""Prediction helpers shared by the Flask interface and command-line script."""

import pandas as pd

from app.forms import FEATURE_NAMES


def predict_diabetes(model, values: dict[str, float | int]) -> dict[str, float | int | None]:
    """Return the model class and, when available, its estimated positive probability."""
    sample = pd.DataFrame(
        [{name: values[name] for name in FEATURE_NAMES}],
        columns=FEATURE_NAMES,
    )
    prediction = int(model.predict(sample)[0])

    probability = None
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        if 1 not in classes:
            raise ValueError("The loaded model does not expose a positive class labelled 1")
        probabilities = model.predict_proba(sample)
        probability = float(probabilities[0][classes.index(1)])

    return {"prediction": prediction, "probability": probability}
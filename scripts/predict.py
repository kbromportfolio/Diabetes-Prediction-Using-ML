"""Make one prediction from command-line feature values."""

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import load_model
from app.forms import FORM_FIELDS, validate_form_data
from app.utils import predict_diabetes
from config.config import Config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict an outcome from eight diabetes model features."
    )
    for field in FORM_FIELDS:
        parser.add_argument(
            f"--{field['name'].lower()}",
            dest=field["name"],
            required=True,
            help=f"{field['label']} ({field['unit']})",
        )
    args = parser.parse_args()

    values, errors = validate_form_data(vars(args))
    if errors:
        parser.error("; ".join(f"{name}: {message}" for name, message in errors.items()))

    result = predict_diabetes(load_model(Config.MODEL_PATH), values)
    result["label"] = "positive model prediction" if result["prediction"] == 1 else "negative model prediction"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
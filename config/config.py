"""Default Flask configuration for local development."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Config:
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
    MODEL_PATH = PROJECT_ROOT / "models" / "selected_diabetes_classifier.joblib"
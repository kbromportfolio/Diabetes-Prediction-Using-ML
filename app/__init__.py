"""Flask application factory and saved-model loading."""

from pathlib import Path

import joblib
from flask import Flask

from config.config import Config


def load_model(model_path: str | Path):
    """Load the configured classifier, reporting a useful error if it is absent."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trained model was not found: {path}")
    return joblib.load(path)


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config is not None:
        app.config.update(test_config)

    model = app.config.get("MODEL")
    if model is None:
        model = load_model(app.config["MODEL_PATH"])
    app.extensions["diabetes_model"] = model

    from app.routes import main

    app.register_blueprint(main)
    return app
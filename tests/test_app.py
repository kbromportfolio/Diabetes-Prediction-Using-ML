
from pathlib import Path

import pytest

from app import create_app
from app.forms import FEATURE_NAMES, validate_form_data


class FakeModel:
    classes_ = (0, 1)

    def predict(self, features):
        assert tuple(features.columns) == FEATURE_NAMES
        return [1]

    def predict_proba(self, features):
        assert tuple(features.columns) == FEATURE_NAMES
        return [[0.2, 0.8]]


VALID_FORM = {
    "Pregnancies": "2",
    "Glucose": "138",
    "BloodPressure": "62",
    "SkinThickness": "35",
    "Insulin": "126",
    "BMI": "33.6",
    "DiabetesPedigreeFunction": "0.127",
    "Age": "47",
}


def test_prediction_form_loads_all_fields():
    app = create_app({"TESTING": True, "MODEL": FakeModel()})
    client = app.test_client()

    response = client.get("/")

    assert response.status_code == 200
    for name in FEATURE_NAMES:
        assert f'name="{name}"'.encode() in response.data


def test_validate_form_data_rejects_missing_invalid_and_non_finite_values():
    form_data = VALID_FORM.copy()
    form_data["Pregnancies"] = "1.5"
    form_data["Glucose"] = "NaN"
    del form_data["Age"]

    values, errors = validate_form_data(form_data)

    assert set(values) == {
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
    }
    assert errors["Pregnancies"] == "Enter a whole number."
    assert errors["Glucose"] == "Enter a finite number."
    assert errors["Age"] == "This field is required."


def test_prediction_form_returns_model_result_and_disclaimer():
    app = create_app({"TESTING": True, "MODEL": FakeModel()})
    client = app.test_client()

    response = client.post("/", data=VALID_FORM)

    assert response.status_code == 200
    assert b"Positive model prediction" in response.data
    assert b"80.0%" in response.data
    assert b"not a diagnosis" in response.data


def test_invalid_prediction_request_renders_field_errors():
    app = create_app({"TESTING": True, "MODEL": FakeModel()})
    client = app.test_client()
    form_data = VALID_FORM.copy()
    form_data["Glucose"] = "0"

    response = client.post("/", data=form_data)

    assert response.status_code == 400
    assert b"Enter a number greater than zero." in response.data
    assert b'value="0"' in response.data


def test_about_page_and_saved_model_prediction():
    app = create_app({"TESTING": True})
    client = app.test_client()

    about_response = client.get("/about")
    prediction_response = client.post("/", data=VALID_FORM)

    assert about_response.status_code == 200
    assert b"not a calibrated clinical" in about_response.data
    assert prediction_response.status_code == 200
    assert b"model prediction" in prediction_response.data


def test_model_loading_reports_missing_artifact(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Trained model was not found"):
        create_app(
            {
                "TESTING": True,
                "MODEL_PATH": tmp_path / "missing.joblib",
            }
        )

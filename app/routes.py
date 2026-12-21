"""Routes for the diabetes prediction demonstration."""

from flask import Blueprint, current_app, render_template, request

from app.forms import FORM_FIELDS, validate_form_data
from app.utils import predict_diabetes


main = Blueprint("main", __name__)


@main.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html", fields=FORM_FIELDS, errors={})

    values, errors = validate_form_data(request.form)
    if errors:
        return (
            render_template(
                "index.html",
                fields=FORM_FIELDS,
                errors=errors,
                form_data=request.form,
            ),
            400,
        )

    result = predict_diabetes(
        current_app.extensions["diabetes_model"],
        values,
    )
    return render_template(
        "result.html",
        prediction=result["prediction"],
        probability=result["probability"],
    )


@main.route("/about")
def about():
    return render_template("about.html")
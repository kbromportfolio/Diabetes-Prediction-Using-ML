"""Run the Flask diabetes prediction demonstration."""

from app import create_app


app = create_app()


if __name__ == "__main__":
    app.run()
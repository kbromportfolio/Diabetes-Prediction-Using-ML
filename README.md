# Diabetes Prediction Using Machine Learning

This repository contains a portfolio project exploring a machine-learning approach to
diabetes prediction, from dataset profiling and preparation through model evaluation
and a Flask demonstration application.

> **Disclaimer:** This project is for educational purposes only. Its predictions are
> not medical advice and must not be used to diagnose or treat any condition.

## Project progress

The project proposal and objectives are documented in the
[project proposal](docs/project_proposal.md). Supporting plans, analysis reports,
and results are collected in [`docs/`](docs/).

## GitHub repository and folder structure

```text
.
|-- app/                 # Flask application, templates, CSS, JavaScript, and images
|-- config/              # Application configuration
|-- data/
|   |-- external/        # External data sources
|   |-- interim/         # Intermediate data products
|   |-- processed/       # Cleaned data used by the project
|   `-- raw/             # Original source data
|-- docs/                # Project planning, dataset, and analysis documentation
|-- models/              # Saved model and metadata
|-- notebooks/           # Profiling, cleaning, EDA, preparation, and modeling
|-- reports/
|   |-- figures/         # Generated charts
|   `-- tables/          # Generated result tables
|-- screenshots/         # Application screenshots
|-- scripts/             # Data and model command-line scripts
|-- tests/               # Automated tests
|-- requirements.txt     # Python dependencies
`-- run.py               # Application entry point
```

Git does not retain empty directories, so `.gitkeep` placeholders preserve the
empty `app/static/images/`, `data/external/`, and `data/interim/` directories.

## Documentation

- [Dataset description](docs/dataset_description.md)
- [Data dictionary](docs/data_dictionary.md)
- [Data profiling report](docs/data_profiling_report.md)
- [Data cleaning report](docs/data_cleaning_report.md)
- [Exploratory data analysis report](docs/eda_report.md)
- [Model development report](docs/model_development_report.md)
- [Model evaluation report](docs/model_evaluation_report.md)
- [Project progress tracker](docs/project_progress_tracker.md)
- [References](docs/references.md)

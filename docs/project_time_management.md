# Project Time Management Plan

This plan maps the repository workflow to the seven-day schedule in the project
proposal. The estimates describe planned work, not elapsed person-hours.

| Day | Planned activities | Planned duration | Deliverables |
| --- | --- | ---: | --- |
| 1 | Define scope and objectives; inspect repository and dataset | 3-4 hours | Proposal, repository structure, dataset description, profiling notebook |
| 2 | Investigate duplicates and zero measurements; clean data | 3-4 hours | Cleaned CSV, cleaning report, cleaning tests |
| 3 | Explore distributions and relationships | 3-4 hours | EDA notebook, EDA report, charts |
| 4 | Prepare features and create a stratified 80/20 split | 3-4 hours | Feature-preparation notebook and preprocessing pipeline |
| 5 | Develop and compare candidate classifiers | 3-4 hours | Model-development notebook and comparison table |
| 6 | Evaluate the selected model on held-out data | 3-4 hours | Evaluation report, confusion matrix, ROC curve, saved model |
| 7 | Build the Flask demo and finalize documentation/tests | 3-4 hours | Flask app, tests, README and project reports |

## Work-management approach

The project used a sequential data-analysis workflow: planning, profiling,
cleaning, EDA, preparation, development, evaluation and demonstration.
Documentation was updated alongside implementation where possible so that
reported results correspond to reproducible artifacts.

## Critical path

1. Confirm the cleaned dataset and target split.
2. Fit preprocessing only on training data.
3. Complete stratified cross-validation.
4. Select the highest-ROC-AUC candidate.
5. Refit and evaluate the final pipeline.
6. Integrate the saved pipeline in Flask.
7. Run tests and update documentation.

## Risk allocation

- Dataset quality and duplicate records receive early investigation.
- Preprocessing and split leakage receive explicit validation.
- Overfitting risk is managed through cross-validation and a held-out test.
- Environment compatibility is tracked for serialized model portability.
- Medical interpretation is restricted through disclaimers and limitations.

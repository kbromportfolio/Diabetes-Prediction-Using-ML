"""Run exploratory analysis and generate its notebook, report, and figures."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "diabetes_cleaned.csv"
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "03_exploratory_data_analysis.ipynb"
REPORT_PATH = PROJECT_ROOT / "docs" / "eda_report.md"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

PREDICTORS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]


def generate_figures(df):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    outcome_counts = df["Outcome"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(data=df, x="Outcome", ax=ax)
    ax.set_title("Outcome Distribution")
    ax.set_xlabel("Outcome (0 = No diabetes, 1 = Diabetes)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "outcome_distribution.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(12, 14))
    axes = axes.ravel()
    for axis, column in zip(axes, PREDICTORS):
        sns.histplot(data=df, x=column, hue="Outcome", kde=True,
                     bins=25, common_norm=False, ax=axis)
        axis.set_title(column)
    fig.suptitle("Predictor Distributions by Outcome", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_distributions.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    correlation = df.corr(numeric_only=True)
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, square=True, linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    return outcome_counts


def build_report(df, outcome_counts):
    correlations = df.corr(numeric_only=True)["Outcome"].drop("Outcome").sort_values(
        ascending=False
    )
    means = df.groupby("Outcome")[PREDICTORS].mean()

    top_correlations = "\n".join(
        f"| {feature} | {value:.3f} |"
        for feature, value in correlations.items()
    )
    mean_lines = "\n".join(
        f"| {feature} | {means.loc[0, feature]:.2f} | {means.loc[1, feature]:.2f} |"
        for feature in PREDICTORS
    )

    non_diabetes = int(outcome_counts.loc[0])
    diabetes = int(outcome_counts.loc[1])
    diabetes_percent = 100 * diabetes / len(df)

    return f"""# Exploratory Data Analysis Report

## Scope

This analysis uses the cleaned dataset with 744 rows and 9 columns:
`data/processed/diabetes_cleaned.csv`. The target is `Outcome`, where `0` indicates
no diabetes and `1` indicates diabetes.

## Summary statistics

The cleaned dataset contains {non_diabetes} non-diabetes records ({100 * non_diabetes / len(df):.1f}%)
and {diabetes} diabetes records ({diabetes_percent:.1f}%). The class distribution is
moderately imbalanced.

Detailed descriptive statistics are available in the
[EDA notebook](../notebooks/03_exploratory_data_analysis.ipynb).

## Distributions

- Glucose has a clear shift toward higher values for the diabetes outcome.
- Age and BMI distributions also differ across outcome groups.
- Insulin and SkinThickness remain right-skewed, with many values concentrated in
  the lower-to-middle range.
- Pregnancies is a discrete count variable and is highest in some older records.

The predictor distributions are shown in
[`feature_distributions.png`](../reports/figures/feature_distributions.png).
Outcome counts are shown in
[`outcome_distribution.png`](../reports/figures/outcome_distribution.png).

## Relationships with Outcome

| Predictor | Pearson correlation with Outcome |
| --- | ---: |
{top_correlations}

Glucose has the strongest linear relationship with Outcome. BMI, Age, and
Pregnancies also show meaningful positive relationships. Correlation does not
establish causation.

The mean values by outcome are:

| Predictor | Outcome 0 mean | Outcome 1 mean |
| --- | ---: | ---: |
{mean_lines}

The correlation heatmap is shown in
[`correlation_heatmap.png`](../reports/figures/correlation_heatmap.png).

## Initial modeling implications

- Use stratified train/test splitting to preserve the outcome proportions.
- Glucose is the strongest candidate numeric predictor in this analysis.
- No automatic outlier removal was applied during cleaning.
- Consider scaling for distance-based models and preserving the nonlinear
  relationships visible in predictor distributions.
- Evaluate diabetes prediction with recall and ROC-AUC, alongside accuracy,
  because the classes are imbalanced.
"""


def build_notebook():
    notebook = nbformat.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3"},
    }
    cells = [
        nbformat.v4.new_markdown_cell(
            "# Exploratory Data Analysis\n\n"
            "This notebook analyzes distributions, descriptive statistics, relationships, "
            "and visualizations for the cleaned diabetes dataset."
        ),
        nbformat.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "\n"
            "sns.set_theme(style='whitegrid')\n"
            "project_root = Path.cwd().resolve()\n"
            "if project_root.name == 'notebooks':\n"
            "    project_root = project_root.parent\n"
            "df = pd.read_csv(project_root / 'data/processed/diabetes_cleaned.csv')\n"
            "df.shape"
        ),
        nbformat.v4.new_markdown_cell("## Descriptive Statistics"),
        nbformat.v4.new_code_cell("df.describe().T"),
        nbformat.v4.new_markdown_cell("## Target Distribution"),
        nbformat.v4.new_code_cell(
            "df['Outcome'].value_counts().sort_index().rename("
            "{0: 'No diabetes', 1: 'Diabetes'})"
        ),
        nbformat.v4.new_code_cell(
            "fig, ax = plt.subplots(figsize=(7, 5))\n"
            "sns.countplot(data=df, x='Outcome', ax=ax)\n"
            "ax.set_title('Outcome Distribution')\n"
            "ax.set_xlabel('Outcome (0 = No diabetes, 1 = Diabetes)')\n"
            "ax.set_ylabel('Count')\n"
            "plt.show()"
        ),
        nbformat.v4.new_markdown_cell("## Predictor Distributions"),
        nbformat.v4.new_code_cell(
            "predictors = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', "
            "'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']\n"
            "fig, axes = plt.subplots(4, 2, figsize=(12, 14))\n"
            "for ax, column in zip(axes.ravel(), predictors):\n"
            "    sns.histplot(data=df, x=column, hue='Outcome', kde=True, bins=25,\n"
            "                 common_norm=False, ax=ax)\n"
            "    ax.set_title(column)\n"
            "fig.suptitle('Predictor Distributions by Outcome', y=1.01)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        nbformat.v4.new_markdown_cell("## Mean Predictor Values by Outcome"),
        nbformat.v4.new_code_cell("df.groupby('Outcome')[predictors].mean().T"),
        nbformat.v4.new_markdown_cell("## Correlation Analysis"),
        nbformat.v4.new_code_cell(
            "correlations = df.corr(numeric_only=True)['Outcome'].drop('Outcome')"
            ".sort_values(ascending=False)\n"
            "correlations"
        ),
        nbformat.v4.new_code_cell(
            "fig, ax = plt.subplots(figsize=(10, 8))\n"
            "sns.heatmap(df.corr(numeric_only=True), annot=True, fmt='.2f', "
            "cmap='coolwarm', center=0, square=True, linewidths=0.5, ax=ax)\n"
            "ax.set_title('Correlation Heatmap')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        nbformat.v4.new_markdown_cell(
            "## Findings\n\n"
            "- Glucose has the strongest positive relationship with diabetes outcome.\n"
            "- BMI, Age, and Pregnancies also have meaningful positive associations.\n"
            "- The target classes are moderately imbalanced; use stratified evaluation "
            "and metrics beyond accuracy.\n"
            "- No outliers were removed, and some predictors have right-skewed distributions."
        ),
    ]
    notebook["cells"] = cells
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, NOTEBOOK_PATH)


def main():
    df = pd.read_csv(DATA_PATH)
    outcome_counts = generate_figures(df)
    REPORT_PATH.write_text(build_report(df, outcome_counts), encoding="utf-8")
    build_notebook()
    print(f"Generated EDA notebook: {NOTEBOOK_PATH}")
    print(f"Generated EDA report: {REPORT_PATH}")
    print(f"Generated figures in: {FIGURE_DIR}")


if __name__ == "__main__":
    main()


import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_PATH = PROJECT_ROOT / "reports" / "profiling_report.json"

OUTPUT_DIR = PROJECT_ROOT / "visualisations"

sns.set_theme(style="whitegrid")


def load_report():
    """Load the profiling report."""

    with open(REPORT_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def plot_missing_values(report):
    """Visualise columns with missing values."""

    columns = report["column_profiles"]

    missing_data = [
        item for item in columns
        if item["missing_percentage"] > 0
    ]

    missing_data.sort(
        key=lambda item: item["missing_percentage"],
        reverse=True
    )

    # Show the top 15 columns
    missing_data = missing_data[:15]

    names = [
        item["column_name"] for item in missing_data
    ]

    percentages = [
        item["missing_percentage"] for item in missing_data
    ]

    plt.figure(figsize=(12, 7))

    sns.barplot(
        x=percentages,
        y=names
    )

    plt.title("Top 15 Columns with Missing Values")
    plt.xlabel("Missing Values (%)")
    plt.ylabel("Columns")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "missing_values.png",
        dpi=300
    )

    plt.close()


def plot_data_types(report):
    """Visualise numerical and categorical columns."""

    columns = report["column_profiles"]

    types = [
        "Numerical" if item["data_type"] in ["int64", "float64"]
        else "Categorical"
        for item in columns
    ]

    type_counts = pd.Series(types).value_counts()

    plt.figure(figsize=(7, 7))

    plt.pie(
        type_counts.values,
        labels=type_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    plt.title("Dataset Data Type Distribution")

    plt.savefig(
        OUTPUT_DIR / "data_type_distribution.png",
        dpi=300
    )

    plt.close()


def plot_quality_summary(report):
    """Visualise overall dataset quality indicators."""

    info = report["dataset_information"]

    total_rows = info["total_rows"]
    total_columns = info["total_columns"]
    duplicates = info["duplicate_rows"]

    total_cells = total_rows * total_columns

    missing_cells = sum(
        item["missing_values"]
        for item in report["column_profiles"]
    )

    completeness = (
        (total_cells - missing_cells) / total_cells
    ) * 100

    metrics = {
        "Completeness (%)": completeness,
        "Missingness (%)": 100 - completeness,
        "Duplicate Rows": duplicates
    }

    plt.figure(figsize=(9, 5))

    sns.barplot(
        x=list(metrics.keys()),
        y=list(metrics.values())
    )

    plt.title("Dataset Quality Overview")
    plt.ylabel("Value")
    plt.xticks(rotation=10)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "quality_overview.png",
        dpi=300
    )

    plt.close()

    print("\nDataset Quality Summary")
    print("-----------------------")
    print("Rows:", total_rows)
    print("Columns:", total_columns)
    print("Duplicate rows:", duplicates)
    print("Cell completeness:", round(completeness, 2), "%")


if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading profiling report...")

    report = load_report()

    print("Generating visualisations...")

    plot_missing_values(report)
    plot_data_types(report)
    plot_quality_summary(report)

    print("\nAll visualisations generated successfully!")

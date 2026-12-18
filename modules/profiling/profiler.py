
import pandas as pd
import json
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "diabetic_data.csv"

REPORT_PATH = PROJECT_ROOT / "reports" / "profiling_report.json"


def load_dataset(file_path):
    """Load a CSV dataset."""

    df = pd.read_csv(
        file_path,
        na_values=["?", "NA", "N/A", ""]
    )

    return df


def profile_dataset(df):
    """Generate a comprehensive dataset profile."""

    total_rows = len(df)

    # Missing value analysis
    missing_counts = df.isnull().sum()

    missing_percentages = (
        missing_counts / total_rows * 100
    )

    # Column-level information
    column_profiles = []

    for column in df.columns:

        column_info = {
            "column_name": column,
            "data_type": str(df[column].dtype),
            "missing_values": int(missing_counts[column]),
            "missing_percentage": round(
                missing_percentages[column], 2
            ),
            "unique_values": int(df[column].nunique()),
            "sample_values": [
                str(value)
                for value in df[column].dropna().unique()[:5]
            ]
        }

        column_profiles.append(column_info)

    # Numerical statistics
    numerical_summary = (
        df.describe()
        .to_dict()
    )

    # Categorical statistics
    categorical_summary = {}

    for column in df.select_dtypes(
        include=["object", "str", "category"]
    ).columns:

        categorical_summary[column] = (
            df[column]
            .value_counts()
            .head(5)
            .to_dict()
        )

    # Final report
    report = {

        "dataset_information": {
            "total_rows": int(df.shape[0]),
            "total_columns": int(df.shape[1]),
            "duplicate_rows": int(df.duplicated().sum())
        },

        "column_profiles": column_profiles,

        "numerical_summary": numerical_summary,

        "categorical_summary": categorical_summary

    }

    return report


def save_report(report, output_path):
    """Save profiling results as JSON."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            default=str
        )

    print("\nProfiling report saved successfully!")
    print("Location:", output_path)


if __name__ == "__main__":

    print("Loading dataset...")

    dataset = load_dataset(DATASET_PATH)

    print("Generating dataset profile...")

    profiling_report = profile_dataset(dataset)

    save_report(
        profiling_report,
        REPORT_PATH
    )

    print("\nDataset profiling completed!")

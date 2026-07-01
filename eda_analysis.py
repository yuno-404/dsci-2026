"""
EDA and data quality outputs for the cross-subject student performance study.

This script produces report-ready summaries for:
  - dataset shape and missing values,
  - the 382-student overlap,
  - grade distributions,
  - Math/Portuguese cross-subject grade correlations.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


MERGE_KEYS = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
]

OUTPUT_DIR = Path("results") / "eda"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mat = pd.read_csv("student-mat.csv")
    por = pd.read_csv("student-por.csv")
    merged = pd.merge(mat, por, on=MERGE_KEYS, suffixes=("_mat", "_por"))
    if len(merged) != 382:
        raise ValueError(f"Expected 382 overlapping students, got {len(merged)}")
    return mat, por, merged


def data_quality_summary(mat: pd.DataFrame, por: pd.DataFrame, merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, df in [("Math", mat), ("Portuguese", por), ("Overlap", merged)]:
        rows.append(
            {
                "dataset": name,
                "rows": len(df),
                "columns": df.shape[1],
                "missing_cells": int(df.isna().sum().sum()),
                "duplicate_rows": int(df.duplicated().sum()),
                "numeric_columns": int(df.select_dtypes(include="number").shape[1]),
                "categorical_columns": int(df.select_dtypes(exclude="number").shape[1]),
            }
        )
    return pd.DataFrame(rows)


def overlap_summary(mat: pd.DataFrame, por: pd.DataFrame, merged: pd.DataFrame) -> pd.DataFrame:
    overlap = len(merged)
    return pd.DataFrame(
        [
            {
                "math_rows": len(mat),
                "portuguese_rows": len(por),
                "overlap_rows": overlap,
                "overlap_pct_of_math": overlap / len(mat) * 100,
                "overlap_pct_of_portuguese": overlap / len(por) * 100,
                "merge_key_count": len(MERGE_KEYS),
                "merge_keys": ", ".join(MERGE_KEYS),
            }
        ]
    )


def grade_distribution_summary(mat: pd.DataFrame, por: pd.DataFrame, merged: pd.DataFrame) -> pd.DataFrame:
    grade_specs = [
        ("Math", mat, ["G1", "G2", "G3"]),
        ("Portuguese", por, ["G1", "G2", "G3"]),
        ("Overlap Math", merged, ["G1_mat", "G2_mat", "G3_mat"]),
        ("Overlap Portuguese", merged, ["G1_por", "G2_por", "G3_por"]),
    ]
    rows = []
    for dataset, df, cols in grade_specs:
        for col in cols:
            series = df[col]
            rows.append(
                {
                    "dataset": dataset,
                    "grade": col,
                    "mean": series.mean(),
                    "std": series.std(),
                    "min": series.min(),
                    "median": series.median(),
                    "max": series.max(),
                    "pass_rate_gte_10": (series >= 10).mean() * 100,
                }
            )
    return pd.DataFrame(rows)


def grade_correlations(merged: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("G1_mat", "G1_por"),
        ("G2_mat", "G2_por"),
        ("G3_mat", "G3_por"),
        ("G1_por", "G3_mat"),
        ("G2_por", "G3_mat"),
        ("G1_mat", "G3_por"),
        ("G2_mat", "G3_por"),
    ]
    rows = []
    for left, right in pairs:
        rows.append(
            {
                "left_grade": left,
                "right_grade": right,
                "pearson_corr": merged[left].corr(merged[right], method="pearson"),
                "spearman_corr": merged[left].corr(merged[right], method="spearman"),
            }
        )
    return pd.DataFrame(rows)


def plot_grade_distributions(mat: pd.DataFrame, por: pd.DataFrame, merged: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    plots = [
        ("Math all students", mat, "G3", axes[0, 0]),
        ("Portuguese all students", por, "G3", axes[0, 1]),
        ("Overlap Math", merged, "G3_mat", axes[1, 0]),
        ("Overlap Portuguese", merged, "G3_por", axes[1, 1]),
    ]
    bins = range(0, 22, 2)
    for title, df, col, ax in plots:
        ax.hist(df[col], bins=bins, color="#4C78A8", edgecolor="white")
        ax.axvline(10, color="#E45756", linestyle="--", linewidth=1.5)
        ax.set_title(title)
        ax.set_xlabel("Final grade")
        ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "grade_distributions.png", dpi=140)
    plt.close(fig)


def plot_cross_subject_scatter(merged: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    pairs = [
        ("G1_mat", "G1_por", "G1 Math vs Portuguese"),
        ("G2_mat", "G2_por", "G2 Math vs Portuguese"),
        ("G3_mat", "G3_por", "G3 Math vs Portuguese"),
    ]
    for ax, (x_col, y_col, title) in zip(axes, pairs):
        ax.scatter(merged[x_col], merged[y_col], alpha=0.65, s=22, color="#54A24B")
        ax.set_title(title)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_xlim(-0.5, 20.5)
        ax.set_ylim(-0.5, 20.5)
        ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cross_subject_grade_scatter.png", dpi=140)
    plt.close(fig)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    mat, por, merged = load_data()

    data_quality_summary(mat, por, merged).to_csv(
        OUTPUT_DIR / "data_quality_summary.csv",
        index=False,
    )
    overlap_summary(mat, por, merged).to_csv(
        OUTPUT_DIR / "overlap_summary.csv",
        index=False,
    )
    grade_distribution_summary(mat, por, merged).to_csv(
        OUTPUT_DIR / "grade_distribution_summary.csv",
        index=False,
    )
    grade_correlations(merged).to_csv(
        OUTPUT_DIR / "math_por_grade_correlations.csv",
        index=False,
    )
    plot_grade_distributions(mat, por, merged)
    plot_cross_subject_scatter(merged)

    print("Saved EDA outputs under results/eda/")


if __name__ == "__main__":
    main()

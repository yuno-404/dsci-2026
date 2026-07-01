"""
Coefficient-based interpretability for the best repeated-CV regression model.

The full repeated-CV results show Ridge has the lowest RMSE across the main
regression scenarios. This script fits standardized Ridge models for the two
early-warning transfer scenarios and exports coefficient rankings.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RNG = 42
ALPHA = 1.0

MERGE_KEYS = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
]

OUTPUT_DIR = Path("results") / "ridge_interpretability"


def load_merged() -> pd.DataFrame:
    mat = pd.read_csv("student-mat.csv")
    por = pd.read_csv("student-por.csv")
    merged = pd.merge(mat, por, on=MERGE_KEYS, suffixes=("_mat", "_por"))
    if len(merged) != 382:
        raise ValueError(f"Expected 382 overlapping students, got {len(merged)}")
    return merged


def build_scenarios(merged: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.Series, str]]:
    demo = merged[MERGE_KEYS].copy()
    return {
        "T2_PorG1G2_to_Math": (
            pd.concat([demo, merged[["G1_por", "G2_por"]]], axis=1),
            merged["G3_mat"],
            "Math G3",
        ),
        "T4_MatG1G2_to_Por": (
            pd.concat([demo, merged[["G1_mat", "G2_mat"]]], axis=1),
            merged["G3_por"],
            "Portuguese G3",
        ),
    }


def fit_ridge_coefficients(X_raw: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    X = pd.get_dummies(X_raw, drop_first=True)
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=ALPHA, random_state=RNG)),
        ]
    )
    model.fit(X, y)

    coefs = model.named_steps["ridge"].coef_
    ranking = pd.DataFrame(
        {
            "feature": X.columns,
            "coefficient": coefs,
            "abs_coefficient": np.abs(coefs),
            "direction": np.where(coefs >= 0, "positive", "negative"),
        }
    )
    return ranking.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, separator]
    for _, row in df.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_summary(rankings: dict[str, pd.DataFrame]) -> None:
    sections = [
        "# Ridge Interpretability Summary",
        "",
        "Coefficients are from Ridge models trained on standardized one-hot encoded features.",
        "A positive coefficient increases the predicted target grade; a negative coefficient decreases it.",
        "",
    ]

    for name, ranking in rankings.items():
        top_abs = ranking.head(10)
        top_pos = ranking[ranking["coefficient"] > 0].head(8)
        top_neg = ranking[ranking["coefficient"] < 0].head(8)

        sections.extend(
            [
                f"## {name}",
                "",
                "### Top Absolute Coefficients",
                "",
                markdown_table(
                    top_abs,
                    ["feature", "coefficient", "abs_coefficient", "direction"],
                ),
                "",
                "### Strongest Positive Predictors",
                "",
                markdown_table(
                    top_pos,
                    ["feature", "coefficient", "abs_coefficient"],
                ),
                "",
                "### Strongest Negative Predictors",
                "",
                markdown_table(
                    top_neg,
                    ["feature", "coefficient", "abs_coefficient"],
                ),
                "",
            ]
        )

    (OUTPUT_DIR / "ridge_interpretability_summary.md").write_text(
        "\n".join(sections),
        encoding="utf-8",
    )


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    merged = load_merged()
    scenarios = build_scenarios(merged)

    rankings: dict[str, pd.DataFrame] = {}
    for name, (X, y, _) in scenarios.items():
        ranking = fit_ridge_coefficients(X, y)
        ranking.to_csv(OUTPUT_DIR / f"{name}_coefficients.csv", index=False)
        rankings[name] = ranking

    write_summary(rankings)

    print("Saved:")
    for name in scenarios:
        print(f"  results/ridge_interpretability/{name}_coefficients.csv")
    print("  results/ridge_interpretability/ridge_interpretability_summary.md")


if __name__ == "__main__":
    main()

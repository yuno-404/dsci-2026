"""
Create report-ready summaries from the full repeated-CV experiment outputs.

Inputs:
  - results/regression_results.csv
  - results/classification_results.csv

Outputs:
  - results/best_regression_by_scenario.csv
  - results/best_classification_by_scenario.csv
  - results/transfer_improvement_summary.csv
  - results/report_key_findings.md
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


RESULTS_DIR = Path("results")
REG_PATH = RESULTS_DIR / "regression_results.csv"
CLF_PATH = RESULTS_DIR / "classification_results.csv"
EDA_DIR = RESULTS_DIR / "eda"
DATA_QUALITY_PATH = EDA_DIR / "data_quality_summary.csv"
CORRELATION_PATH = EDA_DIR / "math_por_grade_correlations.csv"
SS_BEST_REG_PATH = RESULTS_DIR / "single_subject_repeated_cv_best_regression.csv"
SS_BEST_CLF_PATH = RESULTS_DIR / "single_subject_repeated_cv_best_classification.csv"


TRANSFER_PAIRS = [
    {
        "label": "Por G1+G2 -> Math",
        "target": "Math",
        "baseline": "B0_demo->Math",
        "transfer": "T2_PorG1G2->Math",
    },
    {
        "label": "Por full -> Math",
        "target": "Math",
        "baseline": "B0_demo->Math",
        "transfer": "T1_PorFull->Math",
    },
    {
        "label": "Mat G1+G2 -> Por",
        "target": "Por",
        "baseline": "B0_demo->Por",
        "transfer": "T4_MatG1G2->Por",
    },
    {
        "label": "Mat full -> Por",
        "target": "Por",
        "baseline": "B0_demo->Por",
        "transfer": "T3_MatFull->Por",
    },
]


def require_inputs() -> None:
    missing = [str(path) for path in [REG_PATH, CLF_PATH] if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required input files: {', '.join(missing)}")


def best_regression(reg: pd.DataFrame) -> pd.DataFrame:
    best = reg.loc[reg.groupby("scenario")["RMSE_mean"].idxmin()].copy()
    best = best.sort_values(["target", "scenario"]).reset_index(drop=True)
    return best[
        ["scenario", "target", "model", "RMSE_mean", "RMSE_std", "MAE_mean", "R2_mean"]
    ]


def best_classification(clf: pd.DataFrame) -> pd.DataFrame:
    best = clf.loc[clf.groupby("scenario")["F1_mean"].idxmax()].copy()
    best = best.sort_values(["target", "scenario"]).reset_index(drop=True)
    return best[
        ["scenario", "target", "model", "Acc_mean", "Acc_std", "F1_mean", "AUC_mean"]
    ]


def transfer_improvements(reg: pd.DataFrame, clf: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []

    for pair in TRANSFER_PAIRS:
        base_reg = reg[reg["scenario"] == pair["baseline"]]
        transfer_reg = reg[reg["scenario"] == pair["transfer"]]
        for model in sorted(set(base_reg["model"]) & set(transfer_reg["model"])):
            b = base_reg[base_reg["model"] == model].iloc[0]
            t = transfer_reg[transfer_reg["model"] == model].iloc[0]
            rows.append(
                {
                    "task": pair["label"],
                    "metric_family": "regression",
                    "target": pair["target"],
                    "model": model,
                    "baseline_scenario": pair["baseline"],
                    "transfer_scenario": pair["transfer"],
                    "baseline_primary": b["RMSE_mean"],
                    "transfer_primary": t["RMSE_mean"],
                    "primary_metric": "RMSE_mean",
                    "improvement": b["RMSE_mean"] - t["RMSE_mean"],
                    "improvement_pct": (b["RMSE_mean"] - t["RMSE_mean"]) / b["RMSE_mean"] * 100,
                    "secondary_baseline": b["R2_mean"],
                    "secondary_transfer": t["R2_mean"],
                    "secondary_metric": "R2_mean",
                }
            )

        base_clf = clf[clf["scenario"] == pair["baseline"]]
        transfer_clf = clf[clf["scenario"] == pair["transfer"]]
        for model in sorted(set(base_clf["model"]) & set(transfer_clf["model"])):
            b = base_clf[base_clf["model"] == model].iloc[0]
            t = transfer_clf[transfer_clf["model"] == model].iloc[0]
            rows.append(
                {
                    "task": pair["label"],
                    "metric_family": "classification",
                    "target": pair["target"],
                    "model": model,
                    "baseline_scenario": pair["baseline"],
                    "transfer_scenario": pair["transfer"],
                    "baseline_primary": b["F1_mean"],
                    "transfer_primary": t["F1_mean"],
                    "primary_metric": "F1_mean",
                    "improvement": t["F1_mean"] - b["F1_mean"],
                    "improvement_pct": (t["F1_mean"] - b["F1_mean"]) / b["F1_mean"] * 100,
                    "secondary_baseline": b["AUC_mean"],
                    "secondary_transfer": t["AUC_mean"],
                    "secondary_metric": "AUC_mean",
                }
            )

    return pd.DataFrame(rows)


def fmt(x: float) -> str:
    return f"{x:.3f}"


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, separator]
    for _, row in df.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append(fmt(value))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def optional_table(path: Path, columns: list[str], sort_by: list[str] | None = None) -> str:
    if not path.exists():
        return "_Not generated yet._"
    df = pd.read_csv(path)
    if sort_by:
        df = df.sort_values(sort_by)
    return markdown_table(df, columns)


def write_key_findings(
    best_reg: pd.DataFrame,
    best_clf: pd.DataFrame,
    improvements: pd.DataFrame,
) -> None:
    t2_ridge = improvements[
        (improvements["task"] == "Por G1+G2 -> Math")
        & (improvements["metric_family"] == "regression")
        & (improvements["model"] == "Ridge")
    ].iloc[0]
    t4_ridge = improvements[
        (improvements["task"] == "Mat G1+G2 -> Por")
        & (improvements["metric_family"] == "regression")
        & (improvements["model"] == "Ridge")
    ].iloc[0]

    best_transfer_reg = improvements[
        improvements["metric_family"] == "regression"
    ].sort_values("improvement_pct", ascending=False).head(8)
    best_transfer_clf = improvements[
        improvements["metric_family"] == "classification"
    ].sort_values("improvement_pct", ascending=False).head(8)

    content = f"""# Report Key Findings

Generated from the full repeated-CV outputs.

## Main Finding

- Early cross-subject prediction improves over demographic-only baselines in both directions.
- Por G1+G2 -> Math with Ridge reduces RMSE from {fmt(t2_ridge['baseline_primary'])} to {fmt(t2_ridge['transfer_primary'])}, a {fmt(t2_ridge['improvement_pct'])}% reduction.
- Mat G1+G2 -> Por with Ridge reduces RMSE from {fmt(t4_ridge['baseline_primary'])} to {fmt(t4_ridge['transfer_primary'])}, a {fmt(t4_ridge['improvement_pct'])}% reduction.

## Data Quality Summary

{optional_table(DATA_QUALITY_PATH, ["dataset", "rows", "columns", "missing_cells", "duplicate_rows"])}

## Cross-Subject Grade Correlations

{optional_table(CORRELATION_PATH, ["left_grade", "right_grade", "pearson_corr", "spearman_corr"])}

## Best Single-Subject Regression Baselines

{optional_table(SS_BEST_REG_PATH, ["subject", "setup", "model", "RMSE_mean", "MAE_mean", "R2_mean"], ["subject", "setup"])}

## Best Single-Subject Classification Baselines

{optional_table(SS_BEST_CLF_PATH, ["subject", "setup", "model", "Acc_mean", "F1_mean", "AUC_mean"], ["subject", "setup"])}

## Best Regression Model Per Scenario

{markdown_table(best_reg, ["scenario", "target", "model", "RMSE_mean", "MAE_mean", "R2_mean"])}

## Best Classification Model Per Scenario

{markdown_table(best_clf, ["scenario", "target", "model", "Acc_mean", "F1_mean", "AUC_mean"])}

## Largest Regression Transfer Improvements

{markdown_table(best_transfer_reg, ["task", "model", "baseline_primary", "transfer_primary", "improvement_pct"])}

## Largest Classification Transfer Improvements

{markdown_table(best_transfer_clf, ["task", "model", "baseline_primary", "transfer_primary", "improvement_pct"])}

## Method Note

Ridge has the best RMSE in the repeated-CV regression table for several scenarios. The current SHAP analysis explains XGBoost models, so the report should either frame SHAP as nonlinear-model interpretability or add an explanation method for the best Ridge models.
"""

    (RESULTS_DIR / "report_key_findings.md").write_text(content, encoding="utf-8")


def main() -> None:
    require_inputs()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    reg = pd.read_csv(REG_PATH)
    clf = pd.read_csv(CLF_PATH)

    best_reg = best_regression(reg)
    best_clf = best_classification(clf)
    improvements = transfer_improvements(reg, clf)

    best_reg.to_csv(RESULTS_DIR / "best_regression_by_scenario.csv", index=False)
    best_clf.to_csv(RESULTS_DIR / "best_classification_by_scenario.csv", index=False)
    improvements.to_csv(RESULTS_DIR / "transfer_improvement_summary.csv", index=False)
    write_key_findings(best_reg, best_clf, improvements)

    print("Saved:")
    print("  results/best_regression_by_scenario.csv")
    print("  results/best_classification_by_scenario.csv")
    print("  results/transfer_improvement_summary.csv")
    print("  results/report_key_findings.md")


if __name__ == "__main__":
    main()

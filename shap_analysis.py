"""
SHAP-based interpretability analysis (per Lundberg & Lee, 2017).

For each cross-subject scenario:
  - Train an XGBoost regressor on the full 382 overlap dataset
  - Compute SHAP values
  - Save:
      * Global feature importance bar chart
      * SHAP summary (beeswarm) plot
      * Top-N feature ranking CSV
      * Individual force plots for 3 representative students (high/mid/low risk)

Then compare the global SHAP rankings across scenarios to identify:
  - Common factors (predictors of academic success across both subjects)
  - Subject-specific factors
"""

from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
RNG = 42

MERGE_KEYS = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
]

os.makedirs("results/shap", exist_ok=True)


def load_merged() -> pd.DataFrame:
    mat = pd.read_csv("student-mat.csv")
    por = pd.read_csv("student-por.csv")
    return pd.merge(mat, por, on=MERGE_KEYS, suffixes=("_mat", "_por"))


def build_scenarios(merged: pd.DataFrame) -> dict:
    demo = merged[MERGE_KEYS].copy()
    return {
        "T2_PorG1G2_to_Math": (
            pd.concat([demo, merged[["G1_por", "G2_por"]]], axis=1),
            merged["G3_mat"], "Math G3"),
        "T4_MatG1G2_to_Por": (
            pd.concat([demo, merged[["G1_mat", "G2_mat"]]], axis=1),
            merged["G3_por"], "Por G3"),
    }


def fit_xgb(X: pd.DataFrame, y: pd.Series) -> XGBRegressor:
    m = XGBRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=4,
        random_state=RNG, n_jobs=-1, verbosity=0,
    )
    m.fit(X, y)
    return m


def analyze_scenario(name: str, X_raw: pd.DataFrame, y: pd.Series,
                     target_label: str) -> pd.DataFrame:
    print(f"\n=== SHAP analysis: {name}  (predicting {target_label}) ===")
    X = pd.get_dummies(X_raw, drop_first=True)

    model = fit_xgb(X, y)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Global feature importance (mean abs SHAP)
    importance = pd.DataFrame({
        "feature": X.columns,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    importance.to_csv(f"results/shap/{name}_feature_ranking.csv", index=False)
    print("  Top 10 features by mean |SHAP|:")
    print(importance.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Bar chart
    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X, plot_type="bar", show=False, max_display=15)
    plt.title(f"{name}: Global Feature Importance ({target_label})")
    plt.tight_layout()
    plt.savefig(f"results/shap/{name}_importance_bar.png", dpi=120)
    plt.close()

    # Beeswarm
    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X, show=False, max_display=15)
    plt.title(f"{name}: SHAP Summary ({target_label})")
    plt.tight_layout()
    plt.savefig(f"results/shap/{name}_summary_beeswarm.png", dpi=120)
    plt.close()

    # Individual force plots for 3 representative students
    preds = model.predict(X)
    sorted_idx = np.argsort(preds)
    representatives = {
        "low_predicted":  sorted_idx[0],
        "mid_predicted":  sorted_idx[len(sorted_idx) // 2],
        "high_predicted": sorted_idx[-1],
    }
    for label, idx in representatives.items():
        plt.figure(figsize=(12, 3))
        shap.plots.waterfall(
            shap.Explanation(
                values=shap_values[idx],
                base_values=explainer.expected_value,
                data=X.iloc[idx].values,
                feature_names=list(X.columns),
            ),
            max_display=10, show=False,
        )
        plt.title(f"{name}: student[{idx}] {label} "
                  f"(predicted {target_label}={preds[idx]:.2f}, actual={y.iloc[idx]})")
        plt.tight_layout()
        plt.savefig(f"results/shap/{name}_individual_{label}.png", dpi=120,
                    bbox_inches="tight")
        plt.close()
    print(f"  Saved global + 3 individual SHAP plots for {name}")

    return importance


def compare_rankings(rank_a: pd.DataFrame, rank_b: pd.DataFrame, top_n: int = 15) -> None:
    """Compare top-N features between two scenarios -> common vs subject-specific."""
    top_a = set(rank_a.head(top_n)["feature"])
    top_b = set(rank_b.head(top_n)["feature"])
    common = top_a & top_b
    only_a = top_a - top_b
    only_b = top_b - top_a

    print("\n" + "=" * 78)
    print(f"Common vs Subject-specific Factors  (Top-{top_n} comparison)")
    print("=" * 78)
    print(f"\nCOMMON (cross-subject academic predictors): {len(common)}")
    for f in sorted(common):
        print(f"  - {f}")
    print(f"\nMATH-SPECIFIC (only in Por->Math top {top_n}): {len(only_a)}")
    for f in sorted(only_a):
        print(f"  - {f}")
    print(f"\nPOR-SPECIFIC (only in Mat->Por top {top_n}): {len(only_b)}")
    for f in sorted(only_b):
        print(f"  - {f}")

    pd.DataFrame({
        "common":         pd.Series(sorted(common)),
        "math_specific":  pd.Series(sorted(only_a)),
        "por_specific":   pd.Series(sorted(only_b)),
    }).to_csv("results/shap/common_vs_specific.csv", index=False)


def main() -> None:
    print("=" * 78)
    print("SHAP analysis (Lundberg & Lee, 2017)")
    print("=" * 78)

    merged = load_merged()
    scenarios = build_scenarios(merged)

    rankings: dict[str, pd.DataFrame] = {}
    for name, (X, y, lbl) in scenarios.items():
        rankings[name] = analyze_scenario(name, X, y, lbl)

    compare_rankings(
        rankings["T2_PorG1G2_to_Math"],
        rankings["T4_MatG1G2_to_Por"],
    )

    print("\nAll SHAP outputs saved to results/shap/")


if __name__ == "__main__":
    main()

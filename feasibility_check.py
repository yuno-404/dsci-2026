"""
Feasibility verification script for the cross-subject transfer learning proposal.

Goals:
  1. Verify we can reproduce the 382 overlapping students (per student-merge.R).
  2. Reproduce Cortez & Silva (2008) single-subject baselines (A/B/C).
  3. Run the core cross-subject transfer experiments (T1, T2, T3) vs baseline B0.
  4. Print a summary table to confirm the project is feasible.

Run:
  python feasibility_check.py
"""

from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
RNG = 42
RESULTS_DIR = "results"

MERGE_KEYS = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mat = pd.read_csv("student-mat.csv")
    por = pd.read_csv("student-por.csv")
    merged = pd.merge(mat, por, on=MERGE_KEYS, suffixes=("_mat", "_por"))
    return mat, por, merged


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode all object columns; keep numerics as is."""
    return pd.get_dummies(df, drop_first=True)


# ---------------------------------------------------------------------------
# CV evaluation
# ---------------------------------------------------------------------------
def cv_eval(X: pd.DataFrame, y: pd.Series, model_fn, n_splits: int = 5) -> dict:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RNG)
    rmses, maes, r2s = [], [], []
    for tr, te in kf.split(X):
        m = model_fn()
        m.fit(X.iloc[tr], y.iloc[tr])
        pred = m.predict(X.iloc[te])
        rmses.append(np.sqrt(mean_squared_error(y.iloc[te], pred)))
        maes.append(mean_absolute_error(y.iloc[te], pred))
        r2s.append(r2_score(y.iloc[te], pred))
    return {
        "RMSE": np.mean(rmses),
        "MAE": np.mean(maes),
        "R2": np.mean(r2s),
    }


def rf_factory():
    return RandomForestRegressor(n_estimators=300, random_state=RNG, n_jobs=-1)


# ---------------------------------------------------------------------------
# Single-subject baseline (paper replication)
# ---------------------------------------------------------------------------
def single_subject_baselines(df: pd.DataFrame, subject: str) -> pd.DataFrame:
    """Three input setups A/B/C following Cortez & Silva (2008)."""
    y = df["G3"]
    base = df.drop(columns=["G3"])
    setups = {
        "A (with G1+G2)": base,
        "B (with G1)": base.drop(columns=["G2"]),
        "C (no grades)": base.drop(columns=["G1", "G2"]),
    }
    rows = []
    for name, X_raw in setups.items():
        X = encode(X_raw)
        m = cv_eval(X, y, rf_factory)
        rows.append({"subject": subject, "setup": name, **m})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cross-subject transfer experiments
# ---------------------------------------------------------------------------
def cross_subject_experiments(merged: pd.DataFrame) -> pd.DataFrame:
    """T1, T2, T3 vs B0 baseline, all on the 382 overlapping students."""
    y_mat = merged["G3_mat"]
    y_por = merged["G3_por"]

    # Demographic features = the 13 merge keys
    demo = merged[MERGE_KEYS].copy()

    # Por features (as predictors)
    por_full = pd.concat([demo, merged[["G1_por", "G2_por", "G3_por"]]], axis=1)
    por_grades_only_g1g2 = pd.concat([demo, merged[["G1_por", "G2_por"]]], axis=1)

    # Mat features (as predictors)
    mat_full = pd.concat([demo, merged[["G1_mat", "G2_mat", "G3_mat"]]], axis=1)

    rows = []

    # B0: demographics only -> Math G3
    rows.append({
        "exp": "B0_demoOnly_to_Math",
        "desc": "Baseline: only demographics -> Math G3",
        **cv_eval(encode(demo), y_mat, rf_factory),
    })

    # B0: demographics only -> Por G3
    rows.append({
        "exp": "B0_demoOnly_to_Por",
        "desc": "Baseline: only demographics -> Por G3",
        **cv_eval(encode(demo), y_por, rf_factory),
    })

    # T1: Por full (incl. Por G3) -> Math G3
    rows.append({
        "exp": "T1_PorFull_to_Math",
        "desc": "Por full (G1+G2+G3) + demo -> Math G3",
        **cv_eval(encode(por_full), y_mat, rf_factory),
    })

    # T2: Por G1+G2 only (no Math grades) -> Math G3   <-- KEY EXPERIMENT
    rows.append({
        "exp": "T2_PorG1G2_to_Math",
        "desc": "Por G1+G2 + demo (no Math grades) -> Math G3",
        **cv_eval(encode(por_grades_only_g1g2), y_mat, rf_factory),
    })

    # T3: Mat full -> Por G3 (reverse direction)
    rows.append({
        "exp": "T3_MatFull_to_Por",
        "desc": "Mat full (G1+G2+G3) + demo -> Por G3",
        **cv_eval(encode(mat_full), y_por, rf_factory),
    })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 78)
    print("FEASIBILITY VERIFICATION: cross-subject transfer learning proposal")
    print("=" * 78)

    mat, por, merged = load_data()
    print(f"\n[Stage 1] Data loaded.")
    print(f"  student-mat.csv : {len(mat):>4d} rows, {mat.shape[1]} cols")
    print(f"  student-por.csv : {len(por):>4d} rows, {por.shape[1]} cols")
    print(f"  Overlap (merge) : {len(merged):>4d} rows  "
          f"-> expected 382 per Cortez&Silva R script")
    assert len(merged) == 382, "Overlap count does not match the paper!"
    print("  PASS: overlap count matches the paper.")

    print("\n[Stage 2] Single-subject baselines (paper replication)")
    print("-" * 78)
    base_mat = single_subject_baselines(mat, "Math")
    base_por = single_subject_baselines(por, "Portuguese")
    base_all = pd.concat([base_mat, base_por], ignore_index=True)
    base_all.to_csv(
        os.path.join(RESULTS_DIR, "single_subject_baseline_results.csv"),
        index=False,
    )
    print(base_all.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n  Reference (Cortez&Silva 2008, RF regression RMSE):")
    print("    Math    A=1.75  B=2.46  C=3.90")
    print("    Por     A=1.32  B=1.79  C=2.67")

    print("\n[Stage 3] Cross-subject transfer experiments (382 overlapping students)")
    print("-" * 78)
    cross = cross_subject_experiments(merged)
    cross.to_csv(
        os.path.join(RESULTS_DIR, "feasibility_cross_subject_results.csv"),
        index=False,
    )
    print(cross.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n[Stage 4] Feasibility verdict")
    print("-" * 78)
    b0_math = cross.loc[cross.exp == "B0_demoOnly_to_Math", "RMSE"].iloc[0]
    t2_math = cross.loc[cross.exp == "T2_PorG1G2_to_Math", "RMSE"].iloc[0]
    pct = (b0_math - t2_math) / b0_math * 100
    print(f"  B0 (demographics only -> Math) RMSE = {b0_math:.3f}")
    print(f"  T2 (Por G1+G2 -> Math)         RMSE = {t2_math:.3f}")
    print(f"  Improvement of T2 over B0           = {pct:+.1f}% RMSE reduction")
    if pct > 5:
        print("\n  CONCLUSION: feasible. Cross-subject signal exists -> proposal is viable.")
    else:
        print("\n  CONCLUSION: weak signal; proposal angle needs revisiting.")
    print("\nSaved:")
    print("  results/single_subject_baseline_results.csv")
    print("  results/feasibility_cross_subject_results.csv")
    print("=" * 78)


if __name__ == "__main__":
    main()

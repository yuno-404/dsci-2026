"""
Full experiment: cross-subject transfer learning on the 382 overlapping students.

Compared to feasibility_check.py, this script adds:
  - Multiple models: Ridge, RandomForest, XGBoost, LightGBM
  - Both regression (G3) AND binary classification (Pass/Fail at G3 >= 10)
  - 5-fold CV repeated 10 times (per Cortez & Silva)
  - Saves all results to CSV under ./results/
"""

from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, f1_score, roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier

warnings.filterwarnings("ignore")
RNG = 42
N_REPEATS = 10
N_SPLITS = 5

MERGE_KEYS = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
]

os.makedirs("results", exist_ok=True)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mat = pd.read_csv("student-mat.csv")
    por = pd.read_csv("student-por.csv")
    merged = pd.merge(mat, por, on=MERGE_KEYS, suffixes=("_mat", "_por"))
    return mat, por, merged


def encode(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df, drop_first=True)


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------
REG_MODELS = {
    "Ridge":   lambda: Ridge(alpha=1.0, random_state=RNG),
    "RF":      lambda: RandomForestRegressor(n_estimators=300, random_state=RNG, n_jobs=-1),
    "XGB":     lambda: XGBRegressor(n_estimators=300, learning_rate=0.05,
                                    max_depth=4, random_state=RNG, n_jobs=-1, verbosity=0),
    "LGBM":    lambda: LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                     max_depth=4, random_state=RNG, n_jobs=-1, verbose=-1),
}

CLF_MODELS = {
    "LogReg":  lambda: LogisticRegression(max_iter=2000, random_state=RNG),
    "RF":      lambda: RandomForestClassifier(n_estimators=300, random_state=RNG, n_jobs=-1),
    "XGB":     lambda: XGBClassifier(n_estimators=300, learning_rate=0.05,
                                     max_depth=4, random_state=RNG, n_jobs=-1,
                                     verbosity=0, eval_metric="logloss"),
    "LGBM":    lambda: LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                      max_depth=4, random_state=RNG, n_jobs=-1, verbose=-1),
}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def repeated_cv_regression(X: pd.DataFrame, y: pd.Series, model_factory,
                           n_repeats: int = N_REPEATS, n_splits: int = N_SPLITS) -> dict:
    rmses, maes, r2s = [], [], []
    for r in range(n_repeats):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=RNG + r)
        for tr, te in kf.split(X):
            scaler = StandardScaler(with_mean=False)  # safe for sparse-like dummies
            Xtr = scaler.fit_transform(X.iloc[tr])
            Xte = scaler.transform(X.iloc[te])
            m = model_factory()
            m.fit(Xtr, y.iloc[tr])
            pred = m.predict(Xte)
            rmses.append(np.sqrt(mean_squared_error(y.iloc[te], pred)))
            maes.append(mean_absolute_error(y.iloc[te], pred))
            r2s.append(r2_score(y.iloc[te], pred))
    return {
        "RMSE_mean": float(np.mean(rmses)), "RMSE_std": float(np.std(rmses)),
        "MAE_mean":  float(np.mean(maes)),
        "R2_mean":   float(np.mean(r2s)),
    }


def repeated_cv_classification(X: pd.DataFrame, y: pd.Series, model_factory,
                               n_repeats: int = N_REPEATS, n_splits: int = N_SPLITS) -> dict:
    accs, f1s, aucs = [], [], []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RNG + r)
        for tr, te in skf.split(X, y):
            scaler = StandardScaler(with_mean=False)
            Xtr = scaler.fit_transform(X.iloc[tr])
            Xte = scaler.transform(X.iloc[te])
            m = model_factory()
            m.fit(Xtr, y.iloc[tr])
            pred = m.predict(Xte)
            try:
                proba = m.predict_proba(Xte)[:, 1]
                aucs.append(roc_auc_score(y.iloc[te], proba))
            except Exception:
                aucs.append(np.nan)
            accs.append(accuracy_score(y.iloc[te], pred))
            f1s.append(f1_score(y.iloc[te], pred))
    return {
        "Acc_mean":  float(np.mean(accs)), "Acc_std": float(np.std(accs)),
        "F1_mean":   float(np.mean(f1s)),
        "AUC_mean":  float(np.nanmean(aucs)),
    }


# ---------------------------------------------------------------------------
# Build feature sets for the four scenarios + reverse direction
# ---------------------------------------------------------------------------
def build_feature_sets(merged: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.Series, str]]:
    """
    Returns dict scenario_name -> (X, y, target_label).
    target_label is "Math" or "Por" — used for grouping in the output.
    """
    demo = merged[MERGE_KEYS].copy()
    y_mat = merged["G3_mat"]
    y_por = merged["G3_por"]

    # --- Predict Math G3 ---
    # B0: only demographics
    X_b0_mat = demo.copy()

    # T1: Por full grades (G1+G2+G3) + demo
    X_t1_mat = pd.concat([demo, merged[["G1_por", "G2_por", "G3_por"]]], axis=1)

    # T2: Por G1+G2 only + demo (key cross-subject early-warning scenario)
    X_t2_mat = pd.concat([demo, merged[["G1_por", "G2_por"]]], axis=1)

    # --- Predict Por G3 ---
    X_b0_por = demo.copy()
    X_t3_por = pd.concat([demo, merged[["G1_mat", "G2_mat", "G3_mat"]]], axis=1)
    X_t4_por = pd.concat([demo, merged[["G1_mat", "G2_mat"]]], axis=1)

    return {
        "B0_demo->Math":          (X_b0_mat, y_mat, "Math"),
        "T1_PorFull->Math":       (X_t1_mat, y_mat, "Math"),
        "T2_PorG1G2->Math":       (X_t2_mat, y_mat, "Math"),
        "B0_demo->Por":           (X_b0_por, y_por, "Por"),
        "T3_MatFull->Por":        (X_t3_por, y_por, "Por"),
        "T4_MatG1G2->Por":        (X_t4_por, y_por, "Por"),
    }


# ---------------------------------------------------------------------------
# Main experiments
# ---------------------------------------------------------------------------
def run_regression_experiments(merged: pd.DataFrame) -> pd.DataFrame:
    scenarios = build_feature_sets(merged)
    rows = []
    for scen, (X_raw, y, tgt) in scenarios.items():
        X = encode(X_raw)
        for mname, mfact in REG_MODELS.items():
            metrics = repeated_cv_regression(X, y, mfact)
            rows.append({"scenario": scen, "target": tgt, "model": mname, **metrics})
            print(f"  [Reg] {scen:24s} | {mname:5s} | "
                  f"RMSE={metrics['RMSE_mean']:.3f}±{metrics['RMSE_std']:.3f} | "
                  f"R2={metrics['R2_mean']:.3f}")
    return pd.DataFrame(rows)


def run_classification_experiments(merged: pd.DataFrame) -> pd.DataFrame:
    """Pass/Fail at G3 >= 10."""
    scenarios = build_feature_sets(merged)
    rows = []
    for scen, (X_raw, y, tgt) in scenarios.items():
        y_bin = (y >= 10).astype(int)
        X = encode(X_raw)
        for mname, mfact in CLF_MODELS.items():
            metrics = repeated_cv_classification(X, y_bin, mfact)
            rows.append({"scenario": scen, "target": tgt, "model": mname, **metrics})
            print(f"  [Cls] {scen:24s} | {mname:5s} | "
                  f"Acc={metrics['Acc_mean']:.3f} | F1={metrics['F1_mean']:.3f} | "
                  f"AUC={metrics['AUC_mean']:.3f}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def summarize(reg: pd.DataFrame, clf: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("REGRESSION best model per scenario (lowest RMSE)")
    print("=" * 78)
    best = reg.loc[reg.groupby("scenario")["RMSE_mean"].idxmin()].sort_values(
        ["target", "scenario"])
    cols = ["scenario", "target", "model", "RMSE_mean", "R2_mean"]
    print(best[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 78)
    print("CLASSIFICATION best model per scenario (highest F1)")
    print("=" * 78)
    bestc = clf.loc[clf.groupby("scenario")["F1_mean"].idxmax()].sort_values(
        ["target", "scenario"])
    cols2 = ["scenario", "target", "model", "Acc_mean", "F1_mean", "AUC_mean"]
    print(bestc[cols2].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 78)
    print("KEY CROSS-SUBJECT FINDING — improvement of T2 over B0 (Math direction)")
    print("=" * 78)
    for model in REG_MODELS:
        b0 = reg.query("scenario=='B0_demo->Math' and model==@model")["RMSE_mean"].iloc[0]
        t2 = reg.query("scenario=='T2_PorG1G2->Math' and model==@model")["RMSE_mean"].iloc[0]
        pct = (b0 - t2) / b0 * 100
        print(f"  {model:5s}: B0 RMSE={b0:.3f} -> T2 RMSE={t2:.3f}  ({pct:+.1f}%)")

    print("\n  KEY CROSS-SUBJECT FINDING — improvement of T4 over B0 (Por direction)")
    for model in REG_MODELS:
        b0 = reg.query("scenario=='B0_demo->Por' and model==@model")["RMSE_mean"].iloc[0]
        t4 = reg.query("scenario=='T4_MatG1G2->Por' and model==@model")["RMSE_mean"].iloc[0]
        pct = (b0 - t4) / b0 * 100
        print(f"  {model:5s}: B0 RMSE={b0:.3f} -> T4 RMSE={t4:.3f}  ({pct:+.1f}%)")


def main() -> None:
    print("=" * 78)
    print("FULL EXPERIMENT — cross-subject transfer (382 overlapping students)")
    print("=" * 78)

    _, _, merged = load_data()
    print(f"Overlap rows: {len(merged)} (expected 382)")

    print("\n--- Regression experiments ---")
    reg = run_regression_experiments(merged)
    reg.to_csv("results/regression_results.csv", index=False)

    print("\n--- Classification experiments (Pass/Fail at G3 >= 10) ---")
    clf = run_classification_experiments(merged)
    clf.to_csv("results/classification_results.csv", index=False)

    summarize(reg, clf)

    print("\nSaved: results/regression_results.csv, results/classification_results.csv")


if __name__ == "__main__":
    main()

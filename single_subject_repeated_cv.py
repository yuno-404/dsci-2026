"""
Full single-subject baseline reproduction with repeated cross-validation.

This script evaluates Math and Portuguese independently using the Cortez &
Silva A/B/C input setups:
  - A: with G1 and G2
  - B: with G1 only
  - C: no prior grades

It uses the same 5-fold CV repeated 10 times protocol as the cross-subject
experiment and exports report-ready regression and classification tables.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor


warnings.filterwarnings("ignore")

RNG = 42
N_REPEATS = 10
N_SPLITS = 5
RESULTS_DIR = Path("results")
REG_OUT = RESULTS_DIR / "single_subject_repeated_cv_regression.csv"
CLF_OUT = RESULTS_DIR / "single_subject_repeated_cv_classification.csv"
BEST_REG_OUT = RESULTS_DIR / "single_subject_repeated_cv_best_regression.csv"
BEST_CLF_OUT = RESULTS_DIR / "single_subject_repeated_cv_best_classification.csv"


REG_MODELS = {
    "Ridge": lambda: Ridge(alpha=1.0, random_state=RNG),
    "RF": lambda: RandomForestRegressor(n_estimators=300, random_state=RNG, n_jobs=-1),
    "XGB": lambda: XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        random_state=RNG,
        n_jobs=-1,
        verbosity=0,
    ),
    "LGBM": lambda: LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        random_state=RNG,
        n_jobs=-1,
        verbose=-1,
    ),
}


CLF_MODELS = {
    "LogReg": lambda: LogisticRegression(max_iter=2000, random_state=RNG),
    "RF": lambda: RandomForestClassifier(n_estimators=300, random_state=RNG, n_jobs=-1),
    "XGB": lambda: XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        random_state=RNG,
        n_jobs=-1,
        verbosity=0,
        eval_metric="logloss",
    ),
    "LGBM": lambda: LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        random_state=RNG,
        n_jobs=-1,
        verbose=-1,
    ),
}


def encode(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df, drop_first=True)


def build_setups(df: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    y = df["G3"]
    base = df.drop(columns=["G3"])
    return {
        "A_with_G1_G2": (base, y),
        "B_with_G1": (base.drop(columns=["G2"]), y),
        "C_no_grades": (base.drop(columns=["G1", "G2"]), y),
    }


def repeated_cv_regression(X: pd.DataFrame, y: pd.Series, model_factory) -> dict:
    rmses, maes, r2s = [], [], []
    for repeat in range(N_REPEATS):
        cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RNG + repeat)
        for train_idx, test_idx in cv.split(X):
            scaler = StandardScaler(with_mean=False)
            X_train = scaler.fit_transform(X.iloc[train_idx])
            X_test = scaler.transform(X.iloc[test_idx])
            model = model_factory()
            model.fit(X_train, y.iloc[train_idx])
            pred = model.predict(X_test)
            rmses.append(np.sqrt(mean_squared_error(y.iloc[test_idx], pred)))
            maes.append(mean_absolute_error(y.iloc[test_idx], pred))
            r2s.append(r2_score(y.iloc[test_idx], pred))
    return {
        "RMSE_mean": float(np.mean(rmses)),
        "RMSE_std": float(np.std(rmses)),
        "MAE_mean": float(np.mean(maes)),
        "R2_mean": float(np.mean(r2s)),
    }


def repeated_cv_classification(X: pd.DataFrame, y: pd.Series, model_factory) -> dict:
    y_bin = (y >= 10).astype(int)
    accs, f1s, aucs = [], [], []
    for repeat in range(N_REPEATS):
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RNG + repeat)
        for train_idx, test_idx in cv.split(X, y_bin):
            scaler = StandardScaler(with_mean=False)
            X_train = scaler.fit_transform(X.iloc[train_idx])
            X_test = scaler.transform(X.iloc[test_idx])
            model = model_factory()
            model.fit(X_train, y_bin.iloc[train_idx])
            pred = model.predict(X_test)
            accs.append(accuracy_score(y_bin.iloc[test_idx], pred))
            f1s.append(f1_score(y_bin.iloc[test_idx], pred))
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_test)[:, 1]
                aucs.append(roc_auc_score(y_bin.iloc[test_idx], proba))
            else:
                aucs.append(np.nan)
    return {
        "Acc_mean": float(np.mean(accs)),
        "Acc_std": float(np.std(accs)),
        "F1_mean": float(np.mean(f1s)),
        "AUC_mean": float(np.nanmean(aucs)),
    }


def load_existing(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def append_row(path: Path, row: dict) -> None:
    pd.DataFrame([row]).to_csv(
        path,
        mode="a",
        header=not path.exists(),
        index=False,
    )


def completed_keys(df: pd.DataFrame) -> set[tuple[str, str, str]]:
    if df.empty:
        return set()
    return set(zip(df["subject"], df["setup"], df["model"]))


def run_subject(
    subject: str,
    df: pd.DataFrame,
    done_reg: set[tuple[str, str, str]],
    done_clf: set[tuple[str, str, str]],
) -> None:
    for setup, (X_raw, y) in build_setups(df).items():
        X = encode(X_raw)
        for model_name, model_factory in REG_MODELS.items():
            key = (subject, setup, model_name)
            if key in done_reg:
                print(f"[Skip Reg] {subject:10s} {setup:12s} {model_name:5s}", flush=True)
                continue
            metrics = repeated_cv_regression(X, y, model_factory)
            row = {"subject": subject, "setup": setup, "model": model_name, **metrics}
            append_row(REG_OUT, row)
            done_reg.add(key)
            print(
                f"[Reg] {subject:10s} {setup:12s} {model_name:5s} "
                f"RMSE={metrics['RMSE_mean']:.3f}",
                flush=True,
            )
        for model_name, model_factory in CLF_MODELS.items():
            key = (subject, setup, model_name)
            if key in done_clf:
                print(f"[Skip Cls] {subject:10s} {setup:12s} {model_name:6s}", flush=True)
                continue
            metrics = repeated_cv_classification(X, y, model_factory)
            row = {"subject": subject, "setup": setup, "model": model_name, **metrics}
            append_row(CLF_OUT, row)
            done_clf.add(key)
            print(
                f"[Cls] {subject:10s} {setup:12s} {model_name:6s} "
                f"F1={metrics['F1_mean']:.3f}",
                flush=True,
            )


def write_best_tables() -> None:
    reg = pd.read_csv(REG_OUT)
    clf = pd.read_csv(CLF_OUT)
    best_reg = reg.loc[reg.groupby(["subject", "setup"])["RMSE_mean"].idxmin()].copy()
    best_clf = clf.loc[clf.groupby(["subject", "setup"])["F1_mean"].idxmax()].copy()
    best_reg.sort_values(["subject", "setup"]).to_csv(BEST_REG_OUT, index=False)
    best_clf.sort_values(["subject", "setup"]).to_csv(BEST_CLF_OUT, index=False)


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    existing_reg = load_existing(REG_OUT)
    existing_clf = load_existing(CLF_OUT)
    done_reg = completed_keys(existing_reg)
    done_clf = completed_keys(existing_clf)

    datasets = {
        "Math": pd.read_csv("student-mat.csv"),
        "Portuguese": pd.read_csv("student-por.csv"),
    }

    for subject, df in datasets.items():
        run_subject(subject, df, done_reg, done_clf)

    expected_reg = len(datasets) * 3 * len(REG_MODELS)
    expected_clf = len(datasets) * 3 * len(CLF_MODELS)
    reg_count = len(pd.read_csv(REG_OUT)) if REG_OUT.exists() else 0
    clf_count = len(pd.read_csv(CLF_OUT)) if CLF_OUT.exists() else 0
    if reg_count != expected_reg or clf_count != expected_clf:
        raise RuntimeError(
            f"Incomplete run: regression rows {reg_count}/{expected_reg}, "
            f"classification rows {clf_count}/{expected_clf}. Rerun the script to resume."
        )

    write_best_tables()

    print("Saved:")
    print(f"  {REG_OUT}")
    print(f"  {CLF_OUT}")
    print(f"  {BEST_REG_OUT}")
    print(f"  {BEST_CLF_OUT}")


if __name__ == "__main__":
    main()

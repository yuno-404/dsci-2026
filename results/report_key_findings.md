# Report Key Findings

Generated from the full repeated-CV outputs.

## Main Finding

- Early cross-subject prediction improves over demographic-only baselines in both directions.
- Por G1+G2 -> Math with Ridge reduces RMSE from 4.677 to 3.888, a 16.867% reduction.
- Mat G1+G2 -> Por with Ridge reduces RMSE from 2.843 to 2.327, a 18.162% reduction.

## Data Quality Summary

| dataset | rows | columns | missing_cells | duplicate_rows |
| --- | --- | --- | --- | --- |
| Math | 395 | 33 | 0 | 0 |
| Portuguese | 649 | 33 | 0 | 0 |
| Overlap | 382 | 53 | 0 | 0 |

## Cross-Subject Grade Correlations

| left_grade | right_grade | pearson_corr | spearman_corr |
| --- | --- | --- | --- |
| G1_mat | G1_por | 0.568 | 0.544 |
| G2_mat | G2_por | 0.570 | 0.582 |
| G3_mat | G3_por | 0.480 | 0.549 |
| G1_por | G3_mat | 0.495 | 0.527 |
| G2_por | G3_mat | 0.536 | 0.569 |
| G1_mat | G3_por | 0.551 | 0.576 |
| G2_mat | G3_por | 0.507 | 0.561 |

## Best Single-Subject Regression Baselines

| subject | setup | model | RMSE_mean | MAE_mean | R2_mean |
| --- | --- | --- | --- | --- | --- |
| Math | A_with_G1_G2 | RF | 1.589 | 0.994 | 0.873 |
| Math | B_with_G1 | RF | 2.363 | 1.693 | 0.724 |
| Math | C_no_grades | RF | 3.890 | 2.946 | 0.258 |
| Portuguese | A_with_G1_G2 | Ridge | 1.288 | 0.829 | 0.837 |
| Portuguese | B_with_G1 | RF | 1.770 | 1.234 | 0.691 |
| Portuguese | C_no_grades | RF | 2.704 | 1.994 | 0.283 |

## Best Single-Subject Classification Baselines

| subject | setup | model | Acc_mean | F1_mean | AUC_mean |
| --- | --- | --- | --- | --- | --- |
| Math | A_with_G1_G2 | LogReg | 0.913 | 0.935 | 0.971 |
| Math | B_with_G1 | RF | 0.825 | 0.874 | 0.909 |
| Math | C_no_grades | RF | 0.704 | 0.805 | 0.683 |
| Portuguese | A_with_G1_G2 | RF | 0.927 | 0.958 | 0.971 |
| Portuguese | B_with_G1 | RF | 0.903 | 0.944 | 0.940 |
| Portuguese | C_no_grades | RF | 0.852 | 0.918 | 0.835 |

## Best Regression Model Per Scenario

| scenario | target | model | RMSE_mean | MAE_mean | R2_mean |
| --- | --- | --- | --- | --- | --- |
| B0_demo->Math | Math | Ridge | 4.677 | 3.585 | -0.016 |
| T1_PorFull->Math | Math | Ridge | 3.915 | 2.930 | 0.285 |
| T2_PorG1G2->Math | Math | Ridge | 3.888 | 2.917 | 0.295 |
| B0_demo->Por | Por | Ridge | 2.843 | 2.155 | 0.025 |
| T3_MatFull->Por | Por | Ridge | 2.329 | 1.677 | 0.343 |
| T4_MatG1G2->Por | Por | Ridge | 2.327 | 1.674 | 0.345 |

## Best Classification Model Per Scenario

| scenario | target | model | Acc_mean | F1_mean | AUC_mean |
| --- | --- | --- | --- | --- | --- |
| B0_demo->Math | Math | LogReg | 0.630 | 0.751 | 0.604 |
| T1_PorFull->Math | Math | LogReg | 0.740 | 0.815 | 0.792 |
| T2_PorG1G2->Math | Math | LogReg | 0.739 | 0.814 | 0.789 |
| B0_demo->Por | Por | RF | 0.913 | 0.954 | 0.728 |
| T3_MatFull->Por | Por | RF | 0.917 | 0.956 | 0.746 |
| T4_MatG1G2->Por | Por | RF | 0.917 | 0.956 | 0.754 |

## Largest Regression Transfer Improvements

| task | model | baseline_primary | transfer_primary | improvement_pct |
| --- | --- | --- | --- | --- |
| Mat full -> Por | RF | 2.906 | 2.354 | 18.985 |
| Mat full -> Por | XGB | 3.058 | 2.483 | 18.805 |
| Mat G1+G2 -> Por | Ridge | 2.843 | 2.327 | 18.162 |
| Mat full -> Por | LGBM | 2.952 | 2.416 | 18.159 |
| Mat full -> Por | Ridge | 2.843 | 2.329 | 18.082 |
| Mat G1+G2 -> Por | RF | 2.906 | 2.384 | 17.957 |
| Mat G1+G2 -> Por | LGBM | 2.952 | 2.436 | 17.483 |
| Mat G1+G2 -> Por | XGB | 3.058 | 2.525 | 17.422 |

## Largest Classification Transfer Improvements

| task | model | baseline_primary | transfer_primary | improvement_pct |
| --- | --- | --- | --- | --- |
| Por G1+G2 -> Math | LGBM | 0.726 | 0.793 | 9.339 |
| Por full -> Math | LGBM | 0.726 | 0.791 | 9.060 |
| Por full -> Math | LogReg | 0.751 | 0.815 | 8.450 |
| Por G1+G2 -> Math | LogReg | 0.751 | 0.814 | 8.369 |
| Por full -> Math | XGB | 0.732 | 0.787 | 7.576 |
| Por G1+G2 -> Math | XGB | 0.732 | 0.784 | 7.166 |
| Por full -> Math | RF | 0.744 | 0.792 | 6.360 |
| Por G1+G2 -> Math | RF | 0.744 | 0.790 | 6.095 |

## Method Note

Ridge has the best RMSE in the repeated-CV regression table for several scenarios. The current SHAP analysis explains XGBoost models, so the report should either frame SHAP as nonlinear-model interpretability or add an explanation method for the best Ridge models.

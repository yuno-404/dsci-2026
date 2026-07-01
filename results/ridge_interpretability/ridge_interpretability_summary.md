# Ridge Interpretability Summary

Coefficients are from Ridge models trained on standardized one-hot encoded features.
A positive coefficient increases the predicted target grade; a negative coefficient decreases it.

## T2_PorG1G2_to_Math

### Top Absolute Coefficients

| feature | coefficient | abs_coefficient | direction |
| --- | --- | --- | --- |
| G2_por | 2.504 | 2.504 | positive |
| sex_M | 1.063 | 1.063 | positive |
| age | -0.846 | 0.846 | negative |
| Mjob_services | 0.436 | 0.436 | positive |
| school_MS | 0.372 | 0.372 | positive |
| reason_other | 0.319 | 0.319 | positive |
| Fjob_other | 0.314 | 0.314 | positive |
| Medu | 0.287 | 0.287 | positive |
| famsize_LE3 | 0.276 | 0.276 | positive |
| Mjob_teacher | -0.253 | 0.253 | negative |

### Strongest Positive Predictors

| feature | coefficient | abs_coefficient |
| --- | --- | --- |
| G2_por | 2.504 | 2.504 |
| sex_M | 1.063 | 1.063 |
| Mjob_services | 0.436 | 0.436 |
| school_MS | 0.372 | 0.372 |
| reason_other | 0.319 | 0.319 |
| Fjob_other | 0.314 | 0.314 |
| Medu | 0.287 | 0.287 |
| famsize_LE3 | 0.276 | 0.276 |

### Strongest Negative Predictors

| feature | coefficient | abs_coefficient |
| --- | --- | --- |
| age | -0.846 | 0.846 |
| Mjob_teacher | -0.253 | 0.253 |
| address_U | -0.148 | 0.148 |
| reason_home | -0.026 | 0.026 |
| Fedu | -0.015 | 0.015 |
| Pstatus_T | -0.007 | 0.007 |

## T4_MatG1G2_to_Por

### Top Absolute Coefficients

| feature | coefficient | abs_coefficient | direction |
| --- | --- | --- | --- |
| G1_mat | 1.280 | 1.280 | positive |
| sex_M | -0.849 | 0.849 | negative |
| school_MS | -0.434 | 0.434 | negative |
| G2_mat | 0.432 | 0.432 | positive |
| Fjob_services | -0.365 | 0.365 | negative |
| Mjob_teacher | 0.289 | 0.289 | positive |
| Fjob_other | -0.289 | 0.289 | negative |
| address_U | 0.279 | 0.279 | positive |
| Fjob_teacher | -0.269 | 0.269 | negative |
| age | 0.241 | 0.241 | positive |

### Strongest Positive Predictors

| feature | coefficient | abs_coefficient |
| --- | --- | --- |
| G1_mat | 1.280 | 1.280 |
| G2_mat | 0.432 | 0.432 |
| Mjob_teacher | 0.289 | 0.289 |
| address_U | 0.279 | 0.279 |
| age | 0.241 | 0.241 |
| reason_reputation | 0.146 | 0.146 |
| reason_home | 0.146 | 0.146 |
| Mjob_health | 0.093 | 0.093 |

### Strongest Negative Predictors

| feature | coefficient | abs_coefficient |
| --- | --- | --- |
| sex_M | -0.849 | 0.849 |
| school_MS | -0.434 | 0.434 |
| Fjob_services | -0.365 | 0.365 |
| Fjob_other | -0.289 | 0.289 |
| Fjob_teacher | -0.269 | 0.269 |
| Fjob_health | -0.224 | 0.224 |
| reason_other | -0.203 | 0.203 |
| Mjob_other | -0.200 | 0.200 |

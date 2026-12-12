# Learning curves

xresnet1d101 against feature models on identical fold 10 records. Each size is a mean over 3 repeats of nested patient subsets, scored on the labels with a positive in that subset. The difference is CNN minus XGBoost, with a paired 95% interval over the fold 10 records; it does not include the spread between repeats, which the SD columns show.

## superdiagnostic classes (superdiagnostic model, All three features)

| Patients | Records | Labels | Updates | CNN (SD) | XGBoost (SD) | Logistic | CNN - XGBoost (95% CI) | Winner | CNN - best on fold 9 (95% CI) | Winner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 172 | 5 | 1700 | 0.803 (0.002) | 0.855 (0.015) | 0.845 | -0.052 (-0.059 to -0.045) | features | -0.052 (-0.059 to -0.045) | features |
| 2% | 342 | 5 | 1700 | 0.833 (0.007) | 0.883 (0.005) | 0.863 | -0.051 (-0.057 to -0.045) | features | -0.051 (-0.057 to -0.045) | features |
| 5% | 858 | 5 | 1700 | 0.858 (0.003) | 0.908 (0.003) | 0.883 | -0.051 (-0.057 to -0.045) | features | -0.051 (-0.057 to -0.045) | features |
| 10% | 1717 | 5 | 850 | 0.878 (0.005) | 0.919 (0.001) | 0.894 | -0.041 (-0.046 to -0.037) | features | -0.041 (-0.046 to -0.037) | features |
| 25% | 4267 | 5 | 1700 | 0.906 (0.004) | 0.928 (0.002) | 0.907 | -0.023 (-0.027 to -0.018) | features | -0.023 (-0.027 to -0.018) | features |
| 50% | 8494 | 5 | 1700 | 0.923 (0.002) | 0.932 (0.001) | 0.913 | -0.009 (-0.012 to -0.005) | features | -0.009 (-0.012 to -0.005) | features |
| 100% | 17088 | 5 | 3400 | 0.932 (0.001) | 0.938 (0.001) | 0.917 | -0.005 (-0.009 to -0.002) | features | -0.005 (-0.009 to -0.002) | features |

Smallest size with a CNN win over XGBoost: none.

## all statements (all model, All three features)

| Patients | Records | Labels | Updates | CNN (SD) | XGBoost (SD) | Logistic | CNN - XGBoost (95% CI) | Winner | CNN - best on fold 9 (95% CI) | Winner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 176 | 47 | 6800 | 0.744 (0.007) | 0.731 (0.005) | 0.789 | +0.013 (+0.004 to +0.022) | CNN | -0.045 (-0.055 to -0.036) | features |
| 2% | 350 | 55 | 6800 | 0.768 (0.020) | 0.774 (0.011) | 0.814 | -0.006 (-0.015 to +0.004) | tie | -0.046 (-0.058 to -0.036) | features |
| 5% | 877 | 61 | 1700 | 0.795 (0.009) | 0.827 (0.008) | 0.844 | -0.032 (-0.043 to -0.021) | features | -0.049 (-0.061 to -0.036) | features |
| 10% | 1748 | 67 | 1700 | 0.837 (0.011) | 0.840 (0.006) | 0.859 | -0.003 (-0.013 to +0.007) | tie | -0.011 (-0.022 to +0.001) | tie |
| 25% | 4347 | 70 | 3400 | 0.892 (0.004) | 0.896 (0.009) | 0.889 | -0.004 (-0.013 to +0.004) | tie | -0.003 (-0.012 to +0.005) | tie |
| 50% | 8661 | 71 | 3400 | 0.913 (0.004) | 0.928 (0.003) | 0.907 | -0.016 (-0.024 to -0.007) | features | -0.016 (-0.024 to -0.007) | features |
| 100% | 17414 | 71 | 6800 | 0.926 (0.002) | 0.942 (0.002) | 0.918 | -0.015 (-0.024 to -0.006) | features | -0.015 (-0.024 to -0.006) | features |

Smallest size with a CNN win over XGBoost: 1%.

## diagnostic statements (all model, All three features)

| Patients | Records | Labels | Updates | CNN (SD) | XGBoost (SD) | Logistic | CNN - XGBoost (95% CI) | Winner | CNN - best on fold 9 (95% CI) | Winner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 176 | 28 | 6800 | 0.763 (0.004) | 0.742 (0.021) | 0.810 | +0.022 (+0.011 to +0.033) | CNN | -0.047 (-0.058 to -0.035) | features |
| 2% | 350 | 33 | 6800 | 0.780 (0.011) | 0.774 (0.005) | 0.830 | +0.005 (-0.007 to +0.018) | tie | -0.050 (-0.064 to -0.036) | features |
| 5% | 877 | 37 | 1700 | 0.810 (0.005) | 0.839 (0.013) | 0.863 | -0.029 (-0.043 to -0.014) | features | -0.053 (-0.068 to -0.037) | features |
| 10% | 1748 | 41 | 1700 | 0.850 (0.018) | 0.857 (0.015) | 0.878 | -0.008 (-0.020 to +0.006) | tie | -0.013 (-0.027 to +0.003) | tie |
| 25% | 4347 | 43 | 3400 | 0.902 (0.005) | 0.903 (0.009) | 0.906 | -0.002 (-0.013 to +0.009) | tie | -0.002 (-0.013 to +0.009) | tie |
| 50% | 8661 | 44 | 3400 | 0.922 (0.001) | 0.937 (0.003) | 0.922 | -0.015 (-0.025 to -0.004) | features | -0.015 (-0.025 to -0.004) | features |
| 100% | 17414 | 44 | 6800 | 0.935 (0.002) | 0.949 (0.001) | 0.932 | -0.014 (-0.023 to -0.005) | features | -0.014 (-0.023 to -0.005) | features |

Smallest size with a CNN win over XGBoost: 1%.

## form statements (all model, All three features)

| Patients | Records | Labels | Updates | CNN (SD) | XGBoost (SD) | Logistic | CNN - XGBoost (95% CI) | Winner | CNN - best on fold 9 (95% CI) | Winner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 176 | 14 | 6800 | 0.711 (0.003) | 0.695 (0.016) | 0.734 | +0.016 (-0.000 to +0.033) | tie | -0.022 (-0.038 to -0.004) | features |
| 2% | 350 | 15 | 6800 | 0.738 (0.029) | 0.741 (0.005) | 0.754 | -0.004 (-0.019 to +0.012) | tie | -0.017 (-0.036 to +0.004) | tie |
| 5% | 877 | 17 | 1700 | 0.770 (0.034) | 0.807 (0.016) | 0.795 | -0.037 (-0.055 to -0.021) | features | -0.025 (-0.043 to -0.006) | features |
| 10% | 1748 | 19 | 1700 | 0.803 (0.016) | 0.817 (0.016) | 0.802 | -0.014 (-0.037 to +0.006) | tie | -0.002 (-0.026 to +0.021) | tie |
| 25% | 4347 | 19 | 3400 | 0.856 (0.011) | 0.868 (0.011) | 0.839 | -0.011 (-0.024 to +0.000) | tie | -0.002 (-0.017 to +0.012) | tie |
| 50% | 8661 | 19 | 3400 | 0.873 (0.011) | 0.885 (0.005) | 0.864 | -0.013 (-0.033 to +0.005) | tie | -0.013 (-0.033 to +0.005) | tie |
| 100% | 17414 | 19 | 6800 | 0.880 (0.004) | 0.906 (0.006) | 0.875 | -0.027 (-0.052 to +0.004) | tie | -0.027 (-0.052 to +0.004) | tie |

Smallest size with a CNN win over XGBoost: none.

## rhythm statements (all model, All three features)

| Patients | Records | Labels | Updates | CNN (SD) | XGBoost (SD) | Logistic | CNN - XGBoost (95% CI) | Winner | CNN - best on fold 9 (95% CI) | Winner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 176 | 7 | 6800 | 0.729 (0.026) | 0.754 (0.086) | 0.802 | -0.025 (-0.047 to -0.002) | features | -0.073 (-0.099 to -0.049) | features |
| 2% | 350 | 9 | 6800 | 0.774 (0.029) | 0.823 (0.060) | 0.839 | -0.050 (-0.075 to -0.025) | features | -0.066 (-0.092 to -0.042) | features |
| 5% | 877 | 10 | 1700 | 0.788 (0.007) | 0.826 (0.035) | 0.848 | -0.037 (-0.063 to -0.012) | features | -0.060 (-0.098 to -0.022) | features |
| 10% | 1748 | 11 | 1700 | 0.852 (0.027) | 0.827 (0.022) | 0.886 | +0.025 (+0.006 to +0.044) | CNN | -0.018 (-0.041 to +0.006) | tie |
| 25% | 4347 | 12 | 3400 | 0.908 (0.010) | 0.917 (0.009) | 0.903 | -0.009 (-0.031 to +0.015) | tie | -0.011 (-0.031 to +0.010) | tie |
| 50% | 8661 | 12 | 3400 | 0.935 (0.008) | 0.958 (0.006) | 0.918 | -0.022 (-0.034 to -0.007) | features | -0.022 (-0.034 to -0.007) | features |
| 100% | 17414 | 12 | 6800 | 0.957 (0.004) | 0.961 (0.004) | 0.929 | -0.004 (-0.015 to +0.009) | tie | -0.004 (-0.015 to +0.009) | tie |

Smallest size with a CNN win over XGBoost: 10%.

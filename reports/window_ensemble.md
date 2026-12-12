# Combining window lengths

xresnet1d101 at 100 Hz with 2.5-s windows (the reproduction) and with 5-s windows. A pair averages the
probabilities of two models with equal weights: two seeds with the same window, or a 2.5-s and a 5-s model
(2.5 s + 5 s, all nine combinations). Each arm is the mean macro-AUC over its models or pairs on fold 10, on the
records with features; intervals are paired 95% bootstrap intervals (1,000 resamples). Single networks
are compared with single XGBoost models on all three feature sets, pairs with pairs of XGBoost seeds.
Nothing is tuned, so fold 9 is not used.

## Macro-AUC

| Task | XGBoost | XGBoost pair | 2.5 s | 5 s | 2.5 s pair | 5 s pair | 2.5 s + 5 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | 0.942 | 0.945 | 0.926 | 0.924 | 0.929 | 0.930 | 0.930 |
| all: diagnostic statements | 0.949 | 0.952 | 0.935 | 0.931 | 0.938 | 0.936 | 0.938 |
| all: form statements | 0.906 | 0.912 | 0.880 | 0.882 | 0.882 | 0.885 | 0.884 |
| all: rhythm statements | 0.961 | 0.963 | 0.957 | 0.957 | 0.960 | 0.971 | 0.968 |
| diagnostic | 0.951 | 0.953 | 0.933 | 0.926 | 0.937 | 0.929 | 0.935 |
| subdiagnostic | 0.944 | 0.946 | 0.929 | 0.923 | 0.932 | 0.928 | 0.931 |
| superdiagnostic | 0.938 | 0.939 | 0.931 | 0.925 | 0.934 | 0.930 | 0.933 |
| form | 0.889 | 0.894 | 0.898 | 0.881 | 0.904 | 0.888 | 0.899 |
| rhythm | 0.965 | 0.966 | 0.958 | 0.965 | 0.960 | 0.967 | 0.966 |

## The mixed pair against pairs of the same size

A difference above zero favours the first arm. The last two columns show what a second seed adds.

| Task | 2.5 s + 5 s minus 2.5 s pair | 2.5 s + 5 s minus 5 s pair | 2.5 s pair minus 2.5 s | 5 s pair minus 5 s |
| --- | --- | --- | --- | --- |
| all | +0.002 (+0.000 to +0.003) | +0.000 (-0.002 to +0.002) | +0.003 (+0.002 to +0.004) | +0.006 (+0.004 to +0.009) |
| all: diagnostic statements | -0.000 (-0.002 to +0.001) | +0.002 (-0.001 to +0.004) | +0.003 (+0.002 to +0.004) | +0.005 (+0.003 to +0.007) |
| all: form statements | +0.002 (-0.002 to +0.006) | -0.001 (-0.004 to +0.004) | +0.003 (+0.001 to +0.004) | +0.003 (+0.001 to +0.004) |
| all: rhythm statements | +0.008 (+0.005 to +0.010) | -0.003 (-0.005 to -0.001) | +0.003 (+0.002 to +0.004) | +0.013 (+0.003 to +0.033) |
| diagnostic | -0.002 (-0.004 to -0.000) | +0.005 (+0.003 to +0.009) | +0.004 (+0.002 to +0.005) | +0.003 (+0.002 to +0.004) |
| subdiagnostic | -0.002 (-0.003 to -0.000) | +0.002 (-0.001 to +0.005) | +0.003 (+0.003 to +0.004) | +0.005 (+0.004 to +0.007) |
| superdiagnostic | -0.001 (-0.002 to -0.000) | +0.002 (+0.001 to +0.004) | +0.004 (+0.003 to +0.004) | +0.006 (+0.005 to +0.006) |
| form | -0.005 (-0.009 to -0.001) | +0.011 (+0.003 to +0.020) | +0.006 (+0.005 to +0.007) | +0.007 (+0.005 to +0.010) |
| rhythm | +0.006 (+0.004 to +0.009) | -0.001 (-0.005 to +0.003) | +0.002 (+0.001 to +0.003) | +0.002 (+0.000 to +0.004) |

## Against the features

Each network arm minus the XGBoost arm of the same size; above zero favours the network.

| Task | 2.5 s | 5 s | 2.5 s pair | 5 s pair | 2.5 s + 5 s |
| --- | --- | --- | --- | --- | --- |
| all | -0.015 (-0.024 to -0.006) | -0.017 (-0.027 to -0.006) | -0.016 (-0.026 to -0.006) | -0.015 (-0.025 to -0.004) | -0.015 (-0.024 to -0.004) |
| all: diagnostic statements | -0.014 (-0.023 to -0.005) | -0.018 (-0.028 to -0.007) | -0.014 (-0.022 to -0.006) | -0.016 (-0.025 to -0.006) | -0.014 (-0.023 to -0.006) |
| all: form statements | -0.027 (-0.052 to +0.004) | -0.024 (-0.052 to +0.008) | -0.030 (-0.058 to +0.005) | -0.027 (-0.057 to +0.009) | -0.028 (-0.057 to +0.008) |
| all: rhythm statements | -0.004 (-0.015 to +0.009) | -0.003 (-0.027 to +0.015) | -0.004 (-0.015 to +0.009) | +0.007 (-0.003 to +0.019) | +0.004 (-0.006 to +0.015) |
| diagnostic | -0.018 (-0.027 to -0.008) | -0.025 (-0.035 to -0.015) | -0.017 (-0.026 to -0.008) | -0.024 (-0.034 to -0.015) | -0.019 (-0.028 to -0.010) |
| subdiagnostic | -0.015 (-0.026 to -0.006) | -0.020 (-0.034 to -0.009) | -0.014 (-0.025 to -0.005) | -0.018 (-0.030 to -0.008) | -0.015 (-0.027 to -0.006) |
| superdiagnostic | -0.007 (-0.011 to -0.003) | -0.013 (-0.017 to -0.009) | -0.005 (-0.008 to -0.001) | -0.008 (-0.012 to -0.004) | -0.006 (-0.009 to -0.002) |
| form | +0.009 (-0.008 to +0.030) | -0.008 (-0.022 to +0.007) | +0.011 (-0.006 to +0.033) | -0.005 (-0.019 to +0.009) | +0.006 (-0.010 to +0.025) |
| rhythm | -0.007 (-0.016 to +0.003) | +0.000 (-0.010 to +0.010) | -0.006 (-0.016 to +0.004) | +0.001 (-0.009 to +0.011) | +0.000 (-0.010 to +0.010) |

## Outcomes over the six tasks

| Arm | Features win | Tie | Network wins |
| --- | --- | --- | --- |
| 2.5 s | 4 | 2 | 0 |
| 5 s | 4 | 2 | 0 |
| 2.5 s pair | 4 | 2 | 0 |
| 5 s pair | 4 | 2 | 0 |
| 2.5 s + 5 s | 4 | 2 | 0 |

| 2.5 s + 5 s against | Better | Tie | Worse |
| --- | --- | --- | --- |
| 2.5 s pair | 2 | 1 | 3 |
| 5 s pair | 3 | 3 | 0 |

## Per label on all statements

71 intervals without correction for multiple testing, so the counts matter more than any single label.

Each network arm against the XGBoost arm of the same size:

| Arm | Category | Features better | Tie | Network better |
| --- | --- | --- | --- | --- |
| 2.5 s | all | 15 | 49 | 7 |
| 2.5 s | diagnostic | 10 | 29 | 5 |
| 2.5 s | form | 2 | 14 | 3 |
| 2.5 s | rhythm | 3 | 9 | 0 |
| 5 s | all | 16 | 50 | 5 |
| 5 s | diagnostic | 12 | 30 | 2 |
| 5 s | form | 3 | 13 | 3 |
| 5 s | rhythm | 1 | 10 | 1 |
| 2.5 s pair | all | 14 | 50 | 7 |
| 2.5 s pair | diagnostic | 9 | 30 | 5 |
| 2.5 s pair | form | 2 | 14 | 3 |
| 2.5 s pair | rhythm | 3 | 9 | 0 |
| 5 s pair | all | 16 | 49 | 6 |
| 5 s pair | diagnostic | 12 | 29 | 3 |
| 5 s pair | form | 3 | 13 | 3 |
| 5 s pair | rhythm | 1 | 10 | 1 |
| 2.5 s + 5 s | all | 14 | 50 | 7 |
| 2.5 s + 5 s | diagnostic | 11 | 28 | 5 |
| 2.5 s + 5 s | form | 2 | 14 | 3 |
| 2.5 s + 5 s | rhythm | 1 | 11 | 0 |

2.5 s + 5 s against the pairs of the same size:

| Against | Category | Mixed pair better | Tie | Mixed pair worse |
| --- | --- | --- | --- | --- |
| 2.5 s pair | all | 7 | 57 | 7 |
| 2.5 s pair | diagnostic | 2 | 36 | 6 |
| 2.5 s pair | form | 1 | 17 | 1 |
| 2.5 s pair | rhythm | 4 | 8 | 0 |
| 5 s pair | all | 6 | 57 | 8 |
| 5 s pair | diagnostic | 5 | 37 | 2 |
| 5 s pair | form | 1 | 17 | 1 |
| 5 s pair | rhythm | 0 | 7 | 5 |

Sinus labels, each network arm minus the XGBoost arm of the same size:

| Label | Positives | 2.5 s | 5 s | 2.5 s pair | 5 s pair | 2.5 s + 5 s |
| --- | --- | --- | --- | --- | --- | --- |
| SR | 1674 | -0.057 (-0.072 to -0.040) | -0.025 (-0.038 to -0.013) | -0.055 (-0.071 to -0.039) | -0.023 (-0.036 to -0.011) | -0.030 (-0.043 to -0.017) |
| SARRH | 77 | -0.060 (-0.097 to -0.025) | +0.004 (-0.022 to +0.031) | -0.051 (-0.087 to -0.015) | +0.007 (-0.017 to +0.034) | -0.002 (-0.029 to +0.024) |
| SBRAD | 64 | -0.021 (-0.040 to -0.005) | -0.014 (-0.035 to +0.003) | -0.020 (-0.040 to -0.003) | -0.010 (-0.028 to +0.005) | -0.016 (-0.033 to +0.000) |

Labels where 2.5 s + 5 s differs significantly from the 2.5 s pair:

| Label | Description | Category | Positives | 2.5 s + 5 s minus 2.5 s pair |
| --- | --- | --- | --- | --- |
| TAB_ | T-wave abnormality | form | 3 | -0.017 (-0.029 to -0.009) |
| LPFB | left posterior fascicular block | diagnostic | 18 | -0.013 (-0.033 to -0.001) |
| ISCIN | ischemic in inferior leads | diagnostic | 22 | -0.008 (-0.014 to -0.002) |
| RAO/RAE | right atrial overload/enlargement | diagnostic | 10 | -0.008 (-0.017 to -0.001) |
| 2AVB | second degree AV block | diagnostic | 1 | -0.007 (-0.010 to -0.006) |
| PMI | posterior myocardial infarction | diagnostic | 2 | -0.003 (-0.007 to -0.000) |
| LAFB | left anterior fascicular block | diagnostic | 163 | -0.001 (-0.002 to -0.000) |
| PVC | ventricular premature complex | form | 115 | +0.001 (+0.000 to +0.003) |
| SBRAD | sinus bradycardia | rhythm | 64 | +0.004 (+0.001 to +0.009) |
| INJLA | subendocardial injury in lateral leads | diagnostic | 2 | +0.007 (+0.000 to +0.014) |
| BIGU | bigeminal pattern (unknown origin, SV or Ventricular) | rhythm | 8 | +0.008 (+0.000 to +0.016) |
| LAO/LAE | left atrial overload/enlargement | diagnostic | 42 | +0.010 (+0.002 to +0.019) |
| SR | sinus rhythm | rhythm | 1674 | +0.025 (+0.017 to +0.033) |
| SARRH | sinus arrhythmia | rhythm | 77 | +0.049 (+0.032 to +0.068) |

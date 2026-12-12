# Network variants against the reproduction and the features

Fold 10 macro-AUC, mean of 3 seeds, on the records of compare_feature_models.py (records with features).
Intervals are paired 95% bootstrap intervals (1,000 resamples). All variants run at 100 Hz with 2.5-s
windows unless named otherwise. The paper setting is the 500 Hz setting of the paper's appendix: 5-s
windows and kernels five times longer. The features are XGBoost on all three sets.

## Macro-AUC

| Task | Features | xresnet1d101 | 5-s windows | 10-s windows | 500 Hz | 500 Hz, paper setting | Transformer | Fusion | Late fusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 0.942 | 0.926 | 0.924 | 0.916 | 0.931 | 0.921 | 0.880 | 0.930 | 0.946 |
| all: diagnostic statements | 0.949 | 0.935 | 0.931 | 0.925 | 0.940 | 0.925 | 0.898 | 0.936 | 0.952 |
| all: form statements | 0.906 | 0.880 | 0.882 | 0.863 | 0.891 | 0.882 | 0.836 | 0.899 | 0.909 |
| all: rhythm statements | 0.961 | 0.957 | 0.957 | 0.952 | 0.954 | 0.956 | 0.886 | 0.950 | 0.971 |
| diagnostic | 0.951 | 0.933 | 0.926 | 0.919 | 0.935 | 0.918 | 0.903 | 0.927 | 0.954 |
| subdiagnostic | 0.944 | 0.929 | 0.923 | 0.894 | 0.931 | 0.908 | 0.911 | 0.926 | 0.945 |
| superdiagnostic | 0.938 | 0.931 | 0.925 | 0.904 | 0.931 | 0.909 | 0.919 | 0.923 | 0.941 |
| form | 0.889 | 0.898 | 0.881 | 0.826 | 0.890 | 0.885 | 0.812 | 0.872 | 0.908 |
| rhythm | 0.965 | 0.958 | 0.965 | 0.957 | 0.960 | 0.960 | 0.900 | 0.928 | 0.970 |

## Each variant minus the reproduction's xresnet1d101

A difference above zero favours the variant.

| Task | 5-s windows | 10-s windows | 500 Hz | 500 Hz, paper setting | Transformer | Fusion |
| --- | --- | --- | --- | --- | --- | --- |
| all | -0.002 (-0.006 to +0.002) | -0.010 (-0.015 to -0.005) | +0.004 (+0.001 to +0.008) | -0.005 (-0.010 to -0.000) | -0.045 (-0.053 to -0.037) | +0.004 (-0.004 to +0.011) |
| all: diagnostic statements | -0.004 (-0.008 to +0.000) | -0.010 (-0.015 to -0.005) | +0.004 (+0.001 to +0.008) | -0.010 (-0.014 to -0.005) | -0.037 (-0.044 to -0.030) | +0.000 (-0.009 to +0.009) |
| all: form statements | +0.003 (-0.006 to +0.009) | -0.016 (-0.033 to -0.000) | +0.011 (-0.001 to +0.023) | +0.003 (-0.011 to +0.018) | -0.044 (-0.052 to -0.036) | +0.020 (+0.005 to +0.034) |
| all: rhythm statements | +0.001 (-0.018 to +0.012) | -0.005 (-0.015 to +0.004) | -0.003 (-0.007 to +0.001) | -0.001 (-0.008 to +0.006) | -0.071 (-0.107 to -0.034) | -0.007 (-0.032 to +0.010) |
| diagnostic | -0.007 (-0.011 to -0.003) | -0.014 (-0.019 to -0.009) | +0.002 (-0.002 to +0.006) | -0.016 (-0.024 to -0.008) | -0.030 (-0.037 to -0.022) | -0.006 (-0.017 to +0.004) |
| subdiagnostic | -0.006 (-0.010 to -0.001) | -0.035 (-0.047 to -0.023) | +0.002 (-0.003 to +0.006) | -0.021 (-0.030 to -0.012) | -0.018 (-0.025 to -0.011) | -0.003 (-0.014 to +0.008) |
| superdiagnostic | -0.006 (-0.008 to -0.004) | -0.027 (-0.031 to -0.023) | +0.000 (-0.003 to +0.003) | -0.022 (-0.026 to -0.018) | -0.012 (-0.016 to -0.008) | -0.007 (-0.012 to -0.002) |
| form | -0.017 (-0.027 to -0.004) | -0.071 (-0.082 to -0.061) | -0.008 (-0.018 to +0.001) | -0.013 (-0.027 to +0.003) | -0.086 (-0.099 to -0.074) | -0.025 (-0.044 to -0.009) |
| rhythm | +0.007 (+0.001 to +0.012) | -0.002 (-0.013 to +0.009) | +0.002 (-0.005 to +0.010) | +0.002 (-0.005 to +0.007) | -0.058 (-0.084 to -0.032) | -0.031 (-0.059 to -0.007) |

## Each variant minus the features

A difference above zero favours the network. The last column is the signal-only network with the best
fold 9 score (all variants except fusion, including inception1d at 100 and 500 Hz).

| Task | xresnet1d101 | 5-s windows | 10-s windows | 500 Hz | 500 Hz, paper setting | Transformer | Fusion | Picked on fold 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | -0.015 (-0.024 to -0.006) | -0.017 (-0.027 to -0.006) | -0.026 (-0.034 to -0.017) | -0.011 (-0.021 to -0.002) | -0.021 (-0.029 to -0.011) | -0.061 (-0.074 to -0.048) | -0.012 (-0.022 to -0.001) | 500 Hz: -0.011 (-0.021 to -0.002) |
| all: diagnostic statements | -0.014 (-0.023 to -0.005) | -0.018 (-0.028 to -0.007) | -0.024 (-0.034 to -0.013) | -0.009 (-0.018 to -0.002) | -0.024 (-0.033 to -0.014) | -0.051 (-0.062 to -0.040) | -0.013 (-0.024 to -0.004) | 500 Hz: -0.009 (-0.018 to -0.002) |
| all: form statements | -0.027 (-0.052 to +0.004) | -0.024 (-0.052 to +0.008) | -0.043 (-0.064 to -0.021) | -0.015 (-0.047 to +0.014) | -0.024 (-0.051 to +0.002) | -0.071 (-0.099 to -0.039) | -0.007 (-0.038 to +0.024) | 500 Hz: -0.015 (-0.047 to +0.014) |
| all: rhythm statements | -0.004 (-0.015 to +0.009) | -0.003 (-0.027 to +0.015) | -0.009 (-0.022 to +0.004) | -0.007 (-0.018 to +0.005) | -0.004 (-0.013 to +0.006) | -0.074 (-0.118 to -0.031) | -0.011 (-0.034 to +0.008) | 500 Hz: -0.007 (-0.018 to +0.005) |
| diagnostic | -0.018 (-0.027 to -0.008) | -0.025 (-0.035 to -0.015) | -0.032 (-0.042 to -0.021) | -0.016 (-0.025 to -0.007) | -0.033 (-0.046 to -0.021) | -0.047 (-0.060 to -0.035) | -0.023 (-0.037 to -0.014) | 500 Hz: -0.016 (-0.025 to -0.007) |
| subdiagnostic | -0.015 (-0.026 to -0.006) | -0.020 (-0.034 to -0.009) | -0.050 (-0.066 to -0.035) | -0.013 (-0.026 to -0.003) | -0.036 (-0.052 to -0.021) | -0.032 (-0.046 to -0.022) | -0.018 (-0.028 to -0.009) | inception1d 500 Hz: -0.015 (-0.026 to -0.004) |
| superdiagnostic | -0.007 (-0.011 to -0.003) | -0.013 (-0.017 to -0.009) | -0.034 (-0.039 to -0.029) | -0.007 (-0.011 to -0.003) | -0.029 (-0.034 to -0.023) | -0.019 (-0.023 to -0.015) | -0.014 (-0.018 to -0.010) | xresnet1d101: -0.007 (-0.011 to -0.003) |
| form | +0.009 (-0.008 to +0.030) | -0.008 (-0.022 to +0.007) | -0.063 (-0.078 to -0.045) | +0.001 (-0.021 to +0.028) | -0.004 (-0.018 to +0.010) | -0.077 (-0.100 to -0.053) | -0.017 (-0.044 to +0.016) | inception1d: -0.004 (-0.032 to +0.030) |
| rhythm | -0.007 (-0.016 to +0.003) | +0.000 (-0.010 to +0.010) | -0.008 (-0.021 to +0.005) | -0.005 (-0.013 to +0.004) | -0.005 (-0.015 to +0.006) | -0.064 (-0.090 to -0.039) | -0.037 (-0.065 to -0.016) | 5-s windows: +0.000 (-0.010 to +0.010) |

## Fusion against late fusion

Late fusion averages the 100 Hz xresnet1d101 and XGBoost probabilities with the CNN weight w chosen on fold 9.

| Task | Fusion | Late fusion | w | Fusion minus late fusion |
| --- | --- | --- | --- | --- |
| all | 0.930 | 0.946 | 0.1 | -0.016 (-0.024 to -0.009) |
| all: diagnostic statements | 0.936 | 0.952 | 0.1 | -0.016 (-0.025 to -0.009) |
| all: form statements | 0.899 | 0.909 | 0.1 | -0.010 (-0.029 to +0.007) |
| all: rhythm statements | 0.950 | 0.971 | 0.1 | -0.021 (-0.046 to -0.005) |
| diagnostic | 0.927 | 0.954 | 0.2 | -0.027 (-0.038 to -0.017) |
| subdiagnostic | 0.926 | 0.945 | 0.1 | -0.020 (-0.029 to -0.011) |
| superdiagnostic | 0.923 | 0.941 | 0.3 | -0.018 (-0.022 to -0.014) |
| form | 0.872 | 0.908 | 0.1 | -0.036 (-0.056 to -0.015) |
| rhythm | 0.928 | 0.970 | 0.2 | -0.043 (-0.071 to -0.020) |

## Outcomes over the six tasks

| Network | Better than xresnet1d101 | Tie | Worse | Features win | Tie | Network wins |
| --- | --- | --- | --- | --- | --- | --- |
| xresnet1d101 | - | - | - | 4 | 2 | 0 |
| 5-s windows | 1 | 1 | 4 | 4 | 2 | 0 |
| 10-s windows | 0 | 1 | 5 | 5 | 1 | 0 |
| 500 Hz | 1 | 5 | 0 | 4 | 2 | 0 |
| 500 Hz, paper setting | 0 | 2 | 4 | 4 | 2 | 0 |
| Transformer | 0 | 0 | 6 | 6 | 0 | 0 |
| Fusion | 0 | 3 | 3 | 5 | 1 | 0 |
| Late fusion | - | - | - | 0 | 4 | 2 |
| Picked on fold 9 | - | - | - | 4 | 2 | 0 |

## Fold 9 scores used for the pick

| Task | xresnet1d101 | 5-s windows | 10-s windows | 500 Hz | 500 Hz, paper setting | inception1d | inception1d 500 Hz | Transformer | Picked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 0.9288 | 0.9258 | 0.9165 | 0.9334 | 0.9219 | 0.9267 | 0.9251 | 0.8833 | 500 Hz |
| diagnostic | 0.9328 | 0.9282 | 0.9131 | 0.9409 | 0.9202 | 0.9351 | 0.9391 | 0.8967 | 500 Hz |
| subdiagnostic | 0.9120 | 0.9032 | 0.8948 | 0.9245 | 0.8938 | 0.9253 | 0.9272 | 0.8919 | inception1d 500 Hz |
| superdiagnostic | 0.9316 | 0.9248 | 0.9076 | 0.9307 | 0.9099 | 0.9220 | 0.9305 | 0.9228 | xresnet1d101 |
| form | 0.8664 | 0.8599 | 0.8456 | 0.8586 | 0.8658 | 0.8738 | 0.8511 | 0.7855 | inception1d |
| rhythm | 0.9792 | 0.9839 | 0.9711 | 0.9786 | 0.9748 | 0.9709 | 0.9595 | 0.9069 | 5-s windows |

## Transformer learning rate

Seed 0, fold 9 macro-AUC; the mean over both tasks picked 0.003. The CNNs use 0.01.

| Peak learning rate | all | superdiagnostic | Mean |
| --- | --- | --- | --- |
| 0.01 | 0.8630 | 0.9189 | 0.8910 |
| 0.003 | 0.8868 | 0.9227 | 0.9047 |
| 0.001 | 0.8563 | 0.9221 | 0.8892 |
| 0.0003 | 0.8020 | 0.9181 | 0.8601 |

## Training time

Mean minutes per run, training only, as recorded in metrics.json:

- xresnet1d101: 6.9
- 5-s windows: 7.0
- 10-s windows: 7.1
- 500 Hz: 7.4
- 500 Hz, paper setting: 12.2
- inception1d: 2.8
- inception1d 500 Hz: 16.0
- Transformer: 5.1
- Fusion: 7.1

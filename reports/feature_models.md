# Feature models against the CNNs, full training size

Each row scores both sides on the same fold 10 records. A difference above zero favours the CNN.

## Best feature model per task, chosen on fold 9

| Task | Features | Model | Fold 9 | Fold 10 | xresnet1d101 | Difference (95% CI) | inception1d | Difference (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | All three | XGBoost | 0.941 | 0.942 | 0.926 | -0.015 (-0.024 to -0.006) | 0.926 | -0.015 (-0.024 to -0.006) |
| diagnostic | All three | XGBoost | 0.951 | 0.951 | 0.933 | -0.018 (-0.027 to -0.008) | 0.931 | -0.020 (-0.030 to -0.010) |
| subdiagnostic | All three | XGBoost | 0.948 | 0.944 | 0.929 | -0.015 (-0.026 to -0.006) | 0.929 | -0.015 (-0.024 to -0.008) |
| superdiagnostic | All three | XGBoost | 0.939 | 0.938 | 0.931 | -0.007 (-0.011 to -0.003) | 0.920 | -0.017 (-0.021 to -0.013) |
| form | All three | XGBoost | 0.875 | 0.889 | 0.898 | +0.009 (-0.008 to +0.030) | 0.885 | -0.004 (-0.032 to +0.030) |
| rhythm | All three | XGBoost | 0.985 | 0.965 | 0.958 | -0.007 (-0.016 to +0.003) | 0.955 | -0.010 (-0.021 to +0.003) |

## All candidates

| Task | Features | Model | Fold 9 | Fold 10 | xresnet1d101 | Difference (95% CI) | inception1d | Difference (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | Uni-G | XGBoost | 0.932 | 0.930 | 0.926 | -0.004 (-0.012 to +0.004) | 0.926 | -0.004 (-0.013 to +0.005) |
| all | Uni-G | Logistic regression | 0.900 | 0.900 | 0.926 | +0.026 (+0.016 to +0.037) | 0.926 | +0.026 (+0.015 to +0.037) |
| all | Uni-G | Random Forest | 0.879 | 0.873 | 0.926 | +0.053 (+0.042 to +0.065) | 0.926 | +0.053 (+0.042 to +0.065) |
| all | 12SL | XGBoost | 0.913 | 0.912 | 0.926 | +0.014 (+0.003 to +0.025) | 0.926 | +0.014 (+0.003 to +0.025) |
| all | 12SL | Logistic regression | 0.890 | 0.896 | 0.926 | +0.030 (+0.020 to +0.040) | 0.926 | +0.030 (+0.019 to +0.040) |
| all | 12SL | Random Forest | 0.866 | 0.861 | 0.926 | +0.065 (+0.054 to +0.076) | 0.926 | +0.065 (+0.053 to +0.076) |
| all | ECGDeli | XGBoost | 0.925 | 0.918 | 0.926 | +0.008 (-0.003 to +0.020) | 0.926 | +0.008 (-0.004 to +0.021) |
| all | ECGDeli | Logistic regression | 0.895 | 0.881 | 0.926 | +0.045 (+0.031 to +0.059) | 0.926 | +0.045 (+0.031 to +0.060) |
| all | ECGDeli | Random Forest | 0.865 | 0.842 | 0.926 | +0.085 (+0.072 to +0.098) | 0.926 | +0.085 (+0.071 to +0.098) |
| all | All three | XGBoost | 0.941 | 0.942 | 0.926 | -0.015 (-0.024 to -0.006) | 0.926 | -0.015 (-0.024 to -0.006) |
| all | All three | Logistic regression | 0.924 | 0.918 | 0.926 | +0.008 (-0.001 to +0.018) | 0.926 | +0.008 (-0.001 to +0.018) |
| diagnostic | Uni-G | XGBoost | 0.949 | 0.942 | 0.933 | -0.009 (-0.018 to -0.001) | 0.931 | -0.011 (-0.020 to -0.002) |
| diagnostic | Uni-G | Logistic regression | 0.932 | 0.921 | 0.933 | +0.012 (-0.000 to +0.024) | 0.931 | +0.009 (-0.002 to +0.022) |
| diagnostic | Uni-G | Random Forest | 0.901 | 0.890 | 0.933 | +0.043 (+0.026 to +0.061) | 0.931 | +0.041 (+0.026 to +0.058) |
| diagnostic | 12SL | XGBoost | 0.947 | 0.941 | 0.933 | -0.008 (-0.018 to +0.002) | 0.931 | -0.010 (-0.020 to +0.001) |
| diagnostic | 12SL | Logistic regression | 0.931 | 0.923 | 0.933 | +0.010 (-0.001 to +0.021) | 0.931 | +0.008 (-0.003 to +0.020) |
| diagnostic | 12SL | Random Forest | 0.896 | 0.881 | 0.933 | +0.052 (+0.036 to +0.069) | 0.931 | +0.050 (+0.035 to +0.067) |
| diagnostic | ECGDeli | XGBoost | 0.938 | 0.919 | 0.933 | +0.015 (+0.002 to +0.027) | 0.931 | +0.012 (-0.001 to +0.025) |
| diagnostic | ECGDeli | Logistic regression | 0.915 | 0.896 | 0.933 | +0.037 (+0.020 to +0.056) | 0.931 | +0.035 (+0.019 to +0.053) |
| diagnostic | ECGDeli | Random Forest | 0.881 | 0.871 | 0.933 | +0.062 (+0.050 to +0.076) | 0.931 | +0.060 (+0.048 to +0.072) |
| diagnostic | All three | XGBoost | 0.951 | 0.951 | 0.933 | -0.018 (-0.027 to -0.008) | 0.931 | -0.020 (-0.030 to -0.010) |
| diagnostic | All three | Logistic regression | 0.944 | 0.934 | 0.933 | -0.000 (-0.011 to +0.011) | 0.931 | -0.003 (-0.013 to +0.009) |
| subdiagnostic | Uni-G | XGBoost | 0.946 | 0.941 | 0.929 | -0.012 (-0.024 to -0.004) | 0.929 | -0.013 (-0.021 to -0.005) |
| subdiagnostic | Uni-G | Logistic regression | 0.928 | 0.927 | 0.929 | +0.002 (-0.010 to +0.010) | 0.929 | +0.001 (-0.008 to +0.011) |
| subdiagnostic | Uni-G | Random Forest | 0.884 | 0.888 | 0.929 | +0.041 (+0.025 to +0.054) | 0.929 | +0.040 (+0.028 to +0.053) |
| subdiagnostic | 12SL | XGBoost | 0.945 | 0.943 | 0.929 | -0.014 (-0.025 to -0.005) | 0.929 | -0.014 (-0.023 to -0.007) |
| subdiagnostic | 12SL | Logistic regression | 0.924 | 0.927 | 0.929 | +0.002 (-0.010 to +0.013) | 0.929 | +0.002 (-0.010 to +0.012) |
| subdiagnostic | 12SL | Random Forest | 0.879 | 0.884 | 0.929 | +0.045 (+0.024 to +0.065) | 0.929 | +0.045 (+0.026 to +0.064) |
| subdiagnostic | ECGDeli | XGBoost | 0.929 | 0.925 | 0.929 | +0.004 (-0.006 to +0.015) | 0.929 | +0.004 (-0.005 to +0.013) |
| subdiagnostic | ECGDeli | Logistic regression | 0.907 | 0.906 | 0.929 | +0.023 (+0.009 to +0.037) | 0.929 | +0.022 (+0.009 to +0.036) |
| subdiagnostic | ECGDeli | Random Forest | 0.884 | 0.880 | 0.929 | +0.049 (+0.037 to +0.064) | 0.929 | +0.049 (+0.037 to +0.064) |
| subdiagnostic | All three | XGBoost | 0.948 | 0.944 | 0.929 | -0.015 (-0.026 to -0.006) | 0.929 | -0.015 (-0.024 to -0.008) |
| subdiagnostic | All three | Logistic regression | 0.936 | 0.937 | 0.929 | -0.008 (-0.019 to +0.002) | 0.929 | -0.008 (-0.018 to +0.002) |
| superdiagnostic | Uni-G | XGBoost | 0.936 | 0.937 | 0.931 | -0.006 (-0.010 to -0.002) | 0.920 | -0.016 (-0.021 to -0.012) |
| superdiagnostic | Uni-G | Logistic regression | 0.910 | 0.912 | 0.931 | +0.019 (+0.013 to +0.025) | 0.920 | +0.009 (+0.003 to +0.015) |
| superdiagnostic | Uni-G | Random Forest | 0.924 | 0.921 | 0.931 | +0.010 (+0.005 to +0.014) | 0.920 | -0.001 (-0.005 to +0.004) |
| superdiagnostic | 12SL | XGBoost | 0.936 | 0.935 | 0.931 | -0.005 (-0.009 to -0.001) | 0.920 | -0.015 (-0.019 to -0.011) |
| superdiagnostic | 12SL | Logistic regression | 0.912 | 0.911 | 0.931 | +0.020 (+0.014 to +0.025) | 0.920 | +0.009 (+0.004 to +0.015) |
| superdiagnostic | 12SL | Random Forest | 0.927 | 0.922 | 0.931 | +0.009 (+0.004 to +0.014) | 0.920 | -0.002 (-0.007 to +0.003) |
| superdiagnostic | ECGDeli | XGBoost | 0.926 | 0.921 | 0.931 | +0.010 (+0.005 to +0.015) | 0.920 | -0.000 (-0.005 to +0.004) |
| superdiagnostic | ECGDeli | Logistic regression | 0.883 | 0.875 | 0.931 | +0.056 (+0.049 to +0.064) | 0.920 | +0.045 (+0.038 to +0.054) |
| superdiagnostic | ECGDeli | Random Forest | 0.902 | 0.887 | 0.931 | +0.044 (+0.038 to +0.050) | 0.920 | +0.033 (+0.027 to +0.040) |
| superdiagnostic | All three | XGBoost | 0.939 | 0.938 | 0.931 | -0.007 (-0.011 to -0.003) | 0.920 | -0.017 (-0.021 to -0.013) |
| superdiagnostic | All three | Logistic regression | 0.918 | 0.917 | 0.931 | +0.013 (+0.008 to +0.018) | 0.920 | +0.003 (-0.003 to +0.008) |
| form | Uni-G | XGBoost | 0.837 | 0.868 | 0.898 | +0.029 (+0.014 to +0.045) | 0.885 | +0.017 (+0.002 to +0.036) |
| form | Uni-G | Logistic regression | 0.795 | 0.819 | 0.898 | +0.079 (+0.061 to +0.099) | 0.885 | +0.067 (+0.046 to +0.090) |
| form | Uni-G | Random Forest | 0.813 | 0.812 | 0.898 | +0.085 (+0.070 to +0.102) | 0.885 | +0.073 (+0.055 to +0.091) |
| form | 12SL | XGBoost | 0.814 | 0.850 | 0.898 | +0.048 (+0.034 to +0.061) | 0.885 | +0.036 (+0.009 to +0.061) |
| form | 12SL | Logistic regression | 0.797 | 0.819 | 0.898 | +0.079 (+0.063 to +0.095) | 0.885 | +0.067 (+0.043 to +0.090) |
| form | 12SL | Random Forest | 0.809 | 0.802 | 0.898 | +0.096 (+0.075 to +0.114) | 0.885 | +0.083 (+0.064 to +0.103) |
| form | ECGDeli | XGBoost | 0.834 | 0.852 | 0.898 | +0.045 (+0.021 to +0.074) | 0.885 | +0.033 (-0.002 to +0.075) |
| form | ECGDeli | Logistic regression | 0.774 | 0.798 | 0.898 | +0.100 (+0.078 to +0.123) | 0.885 | +0.088 (+0.056 to +0.124) |
| form | ECGDeli | Random Forest | 0.789 | 0.808 | 0.898 | +0.089 (+0.075 to +0.103) | 0.885 | +0.077 (+0.053 to +0.101) |
| form | All three | XGBoost | 0.875 | 0.889 | 0.898 | +0.009 (-0.008 to +0.030) | 0.885 | -0.004 (-0.032 to +0.030) |
| form | All three | Logistic regression | 0.824 | 0.858 | 0.898 | +0.040 (+0.024 to +0.057) | 0.885 | +0.028 (+0.002 to +0.053) |
| rhythm | Uni-G | XGBoost | 0.966 | 0.952 | 0.958 | +0.006 (-0.012 to +0.027) | 0.955 | +0.003 (-0.013 to +0.022) |
| rhythm | Uni-G | Logistic regression | 0.901 | 0.895 | 0.958 | +0.063 (+0.029 to +0.097) | 0.955 | +0.059 (+0.027 to +0.091) |
| rhythm | Uni-G | Random Forest | 0.962 | 0.925 | 0.958 | +0.033 (+0.011 to +0.056) | 0.955 | +0.030 (+0.005 to +0.057) |
| rhythm | 12SL | XGBoost | 0.906 | 0.889 | 0.958 | +0.070 (+0.041 to +0.099) | 0.955 | +0.066 (+0.037 to +0.095) |
| rhythm | 12SL | Logistic regression | 0.850 | 0.855 | 0.958 | +0.103 (+0.075 to +0.130) | 0.955 | +0.100 (+0.070 to +0.128) |
| rhythm | 12SL | Random Forest | 0.886 | 0.841 | 0.958 | +0.117 (+0.099 to +0.136) | 0.955 | +0.114 (+0.096 to +0.131) |
| rhythm | ECGDeli | XGBoost | 0.980 | 0.953 | 0.958 | +0.005 (-0.005 to +0.015) | 0.955 | +0.001 (-0.011 to +0.015) |
| rhythm | ECGDeli | Logistic regression | 0.959 | 0.929 | 0.958 | +0.029 (+0.007 to +0.056) | 0.955 | +0.025 (+0.005 to +0.050) |
| rhythm | ECGDeli | Random Forest | 0.969 | 0.940 | 0.958 | +0.018 (+0.007 to +0.029) | 0.955 | +0.014 (+0.003 to +0.026) |
| rhythm | All three | XGBoost | 0.985 | 0.965 | 0.958 | -0.007 (-0.016 to +0.003) | 0.955 | -0.010 (-0.021 to +0.003) |
| rhythm | All three | Logistic regression | 0.971 | 0.932 | 0.958 | +0.026 (+0.004 to +0.053) | 0.955 | +0.022 (+0.000 to +0.050) |

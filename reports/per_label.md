# Per-label differences on all 71 statements

xresnet1d101 (mean of 3 seeds) minus XGBoost on all three feature sets, fold 10. A negative difference
favours the features. Intervals are paired 95% bootstrap intervals without correction for 71 labels.
The CNN reads 100 Hz with 2.5-s windows unless named otherwise.

## Labels with a significant difference, per category

| Input | Category | Features better | Tie | CNN better |
| --- | --- | --- | --- | --- |
| 100 Hz | all | 15 | 49 | 7 |
| 100 Hz | diagnostic | 10 | 29 | 5 |
| 100 Hz | form | 2 | 14 | 3 |
| 100 Hz | rhythm | 3 | 9 | 0 |
| 500 Hz | all | 12 | 52 | 7 |
| 500 Hz | diagnostic | 7 | 33 | 4 |
| 500 Hz | form | 2 | 14 | 3 |
| 500 Hz | rhythm | 3 | 8 | 1 |
| 5-s windows | all | 16 | 50 | 5 |
| 5-s windows | diagnostic | 12 | 30 | 2 |
| 5-s windows | form | 3 | 13 | 3 |
| 5-s windows | rhythm | 1 | 10 | 1 |
| 10-s windows | all | 33 | 33 | 5 |
| 10-s windows | diagnostic | 22 | 20 | 2 |
| 10-s windows | form | 9 | 8 | 2 |
| 10-s windows | rhythm | 3 | 8 | 1 |
| 500 Hz, paper setting | all | 25 | 42 | 4 |
| 500 Hz, paper setting | diagnostic | 18 | 24 | 2 |
| 500 Hz, paper setting | form | 4 | 12 | 3 |
| 500 Hz, paper setting | rhythm | 3 | 9 | 0 |

## Every label, sorted by the 100 Hz difference

| Label | Description | Category | Positives | XGBoost AUC | CNN 100 Hz minus features | CNN 500 Hz minus features | CNN 5-s windows minus features | CNN 10-s windows minus features | CNN 500 Hz, paper setting minus features |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| STE_ | non-specific ST elevation | form | 3 | 0.875 | -0.414 (-0.544 to -0.274) | -0.327 (-0.624 to -0.116) | -0.341 (-0.613 to -0.102) | -0.373 (-0.614 to -0.110) | -0.387 (-0.647 to -0.041) |
| IPLMI | inferoposterolateral myocardial infarction | diagnostic | 5 | 0.917 | -0.091 (-0.208 to +0.000) | -0.085 (-0.223 to +0.001) | -0.080 (-0.270 to +0.036) | -0.086 (-0.201 to -0.001) | -0.099 (-0.309 to +0.036) |
| LNGQT | long QT-interval | diagnostic, form | 11 | 0.940 | -0.079 (-0.197 to +0.023) | -0.031 (-0.146 to +0.052) | -0.064 (-0.164 to +0.034) | -0.103 (-0.236 to +0.013) | -0.059 (-0.157 to +0.034) |
| LAO/LAE | left atrial overload/enlargement | diagnostic | 42 | 0.890 | -0.068 (-0.117 to -0.023) | -0.062 (-0.109 to -0.022) | -0.050 (-0.094 to -0.008) | -0.077 (-0.129 to -0.033) | -0.061 (-0.096 to -0.029) |
| LPFB | left posterior fascicular block | diagnostic | 18 | 0.996 | -0.067 (-0.142 to -0.009) | -0.076 (-0.172 to -0.011) | -0.087 (-0.191 to -0.011) | -0.099 (-0.187 to -0.029) | -0.084 (-0.179 to -0.017) |
| SARRH | sinus arrhythmia | rhythm | 77 | 0.942 | -0.060 (-0.097 to -0.025) | -0.087 (-0.129 to -0.048) | +0.004 (-0.022 to +0.031) | -0.050 (-0.086 to -0.013) | -0.018 (-0.047 to +0.009) |
| SR | sinus rhythm | rhythm | 1674 | 0.920 | -0.057 (-0.072 to -0.040) | -0.054 (-0.070 to -0.039) | -0.025 (-0.038 to -0.013) | -0.014 (-0.025 to -0.004) | -0.036 (-0.049 to -0.023) |
| IPMI | inferoposterior myocardial infarction | diagnostic | 3 | 0.981 | -0.054 (-0.139 to -0.003) | -0.063 (-0.121 to -0.021) | -0.063 (-0.120 to -0.029) | -0.074 (-0.194 to +0.011) | -0.071 (-0.149 to -0.025) |
| IVCD | non-specific intraventricular conduction disturbance (block) | diagnostic | 79 | 0.783 | -0.045 (-0.078 to -0.009) | +0.002 (-0.026 to +0.031) | -0.034 (-0.070 to +0.003) | -0.049 (-0.089 to -0.009) | -0.046 (-0.080 to -0.011) |
| LVOLT | low QRS voltages in the frontal and horizontal leads | form | 18 | 0.953 | -0.045 (-0.087 to +0.001) | -0.029 (-0.068 to +0.015) | -0.043 (-0.079 to -0.003) | -0.081 (-0.164 to -0.017) | -0.083 (-0.161 to -0.018) |
| LMI | lateral myocardial infarction | diagnostic | 20 | 0.928 | -0.044 (-0.088 to -0.001) | -0.028 (-0.070 to +0.014) | -0.044 (-0.093 to +0.003) | -0.055 (-0.109 to -0.009) | -0.064 (-0.134 to -0.004) |
| WPW | Wolf-Parkinson-White syndrome | diagnostic | 8 | 0.886 | -0.044 (-0.252 to +0.133) | -0.016 (-0.218 to +0.159) | -0.039 (-0.274 to +0.142) | -0.017 (-0.239 to +0.175) | -0.032 (-0.232 to +0.118) |
| RAO/RAE | right atrial overload/enlargement | diagnostic | 10 | 0.993 | -0.039 (-0.088 to -0.008) | -0.015 (-0.032 to -0.001) | -0.050 (-0.099 to -0.013) | -0.095 (-0.170 to -0.041) | -0.075 (-0.139 to -0.024) |
| ANEUR | ST-T changes compatible with ventricular aneurysm | diagnostic | 10 | 0.974 | -0.038 (-0.103 to +0.009) | -0.035 (-0.096 to +0.014) | -0.042 (-0.116 to +0.013) | -0.066 (-0.147 to -0.005) | -0.066 (-0.146 to -0.002) |
| INJLA | subendocardial injury in lateral leads | diagnostic | 2 | 0.886 | -0.036 (-0.076 to +0.005) | -0.020 (-0.045 to +0.007) | -0.035 (-0.100 to +0.029) | +0.013 (-0.056 to +0.084) | -0.053 (-0.070 to -0.033) |
| AMI | anterior myocardial infarction | diagnostic | 35 | 0.949 | -0.036 (-0.076 to +0.000) | -0.019 (-0.054 to +0.013) | -0.046 (-0.095 to -0.003) | -0.061 (-0.110 to -0.014) | -0.047 (-0.092 to -0.004) |
| ISCIN | ischemic in inferior leads | diagnostic | 22 | 0.956 | -0.029 (-0.082 to +0.016) | -0.037 (-0.088 to +0.010) | -0.050 (-0.109 to +0.001) | -0.055 (-0.111 to -0.002) | -0.051 (-0.121 to +0.005) |
| DIG | digitalis-effect | diagnostic, form | 18 | 0.955 | -0.028 (-0.067 to +0.005) | -0.013 (-0.043 to +0.013) | -0.027 (-0.067 to +0.005) | -0.037 (-0.072 to -0.007) | -0.032 (-0.073 to +0.002) |
| VCLVH | voltage criteria (QRS) for left ventricular hypertrophy | form | 87 | 0.947 | -0.028 (-0.050 to -0.011) | -0.023 (-0.042 to -0.008) | -0.032 (-0.053 to -0.015) | -0.052 (-0.075 to -0.031) | -0.036 (-0.058 to -0.019) |
| TAB_ | T-wave abnormality | form | 3 | 0.583 | -0.025 (-0.445 to +0.517) | +0.018 (-0.521 to +0.515) | -0.054 (-0.465 to +0.505) | -0.043 (-0.263 to +0.231) | +0.127 (-0.241 to +0.489) |
| EL | electrolytic disturbance or drug (former EDIS) | diagnostic | 9 | 0.939 | -0.024 (-0.094 to +0.030) | -0.030 (-0.125 to +0.038) | -0.016 (-0.075 to +0.032) | -0.018 (-0.067 to +0.027) | -0.025 (-0.083 to +0.026) |
| SBRAD | sinus bradycardia | rhythm | 64 | 0.967 | -0.021 (-0.040 to -0.005) | -0.021 (-0.039 to -0.007) | -0.014 (-0.035 to +0.003) | -0.038 (-0.066 to -0.013) | -0.021 (-0.040 to -0.004) |
| QWAVE | Q waves present | form | 55 | 0.862 | -0.017 (-0.057 to +0.030) | -0.005 (-0.037 to +0.032) | -0.018 (-0.058 to +0.025) | -0.053 (-0.102 to -0.002) | -0.032 (-0.075 to +0.016) |
| STD_ | non-specific ST depression | form | 101 | 0.900 | -0.015 (-0.037 to +0.007) | -0.013 (-0.035 to +0.008) | -0.017 (-0.040 to +0.005) | -0.042 (-0.069 to -0.015) | -0.025 (-0.048 to -0.003) |
| ISCIL | ischemic in inferolateral leads | diagnostic | 18 | 0.954 | -0.014 (-0.050 to +0.013) | +0.001 (-0.024 to +0.021) | -0.011 (-0.051 to +0.022) | -0.025 (-0.068 to +0.011) | -0.041 (-0.086 to -0.001) |
| 3AVB | third degree AV block | diagnostic | 2 | 1.000 | -0.013 (-0.030 to +0.000) | -0.007 (-0.016 to -0.001) | -0.101 (-0.208 to -0.001) | -0.026 (-0.055 to -0.000) | -0.069 (-0.145 to -0.000) |
| SVTAC | supraventricular tachycardia | rhythm | 3 | 0.994 | -0.013 (-0.037 to +0.004) | -0.015 (-0.033 to +0.005) | -0.114 (-0.346 to +0.004) | -0.050 (-0.152 to +0.005) | -0.003 (-0.011 to +0.006) |
| IRBBB | incomplete right bundle branch block | diagnostic | 112 | 0.988 | -0.012 (-0.018 to -0.007) | -0.005 (-0.010 to -0.001) | -0.012 (-0.017 to -0.007) | -0.020 (-0.029 to -0.013) | -0.016 (-0.023 to -0.009) |
| IMI | inferior myocardial infarction | diagnostic | 267 | 0.945 | -0.010 (-0.017 to -0.004) | -0.006 (-0.013 to +0.000) | -0.010 (-0.017 to -0.003) | -0.029 (-0.039 to -0.019) | -0.026 (-0.036 to -0.017) |
| HVOLT | high QRS voltage | form | 6 | 0.953 | -0.010 (-0.084 to +0.047) | +0.008 (-0.037 to +0.054) | -0.005 (-0.068 to +0.047) | -0.020 (-0.096 to +0.043) | -0.037 (-0.164 to +0.051) |
| ISCAS | ischemic in anteroseptal leads | diagnostic | 17 | 0.968 | -0.010 (-0.059 to +0.031) | -0.007 (-0.046 to +0.030) | -0.013 (-0.061 to +0.027) | -0.012 (-0.046 to +0.024) | -0.013 (-0.059 to +0.027) |
| LVH | left ventricular hypertrophy | diagnostic | 214 | 0.959 | -0.007 (-0.014 to -0.000) | -0.005 (-0.013 to +0.002) | -0.011 (-0.019 to -0.003) | -0.028 (-0.040 to -0.017) | -0.022 (-0.032 to -0.011) |
| ALMI | anterolateral myocardial infarction | diagnostic | 28 | 0.980 | -0.007 (-0.030 to +0.008) | -0.005 (-0.024 to +0.011) | -0.010 (-0.036 to +0.009) | -0.030 (-0.073 to -0.005) | -0.005 (-0.028 to +0.011) |
| NT_ | non-specific T-wave changes | form | 42 | 0.954 | -0.007 (-0.027 to +0.012) | -0.017 (-0.038 to +0.003) | -0.011 (-0.029 to +0.006) | -0.027 (-0.048 to -0.007) | -0.015 (-0.035 to +0.005) |
| ASMI | anteroseptal myocardial infarction | diagnostic | 235 | 0.982 | -0.006 (-0.011 to -0.002) | -0.002 (-0.006 to +0.002) | -0.009 (-0.015 to -0.003) | -0.015 (-0.023 to -0.009) | -0.011 (-0.016 to -0.006) |
| PAC | atrial premature complex | form | 40 | 0.950 | -0.006 (-0.037 to +0.023) | -0.004 (-0.028 to +0.022) | +0.009 (-0.021 to +0.039) | +0.013 (-0.010 to +0.038) | +0.010 (-0.019 to +0.040) |
| ISCAN | ischemic in anterior leads | diagnostic | 4 | 0.897 | -0.005 (-0.136 to +0.223) | +0.012 (-0.084 to +0.226) | -0.018 (-0.130 to +0.234) | +0.005 (-0.103 to +0.227) | -0.008 (-0.105 to +0.222) |
| 1AVB | first degree AV block | diagnostic | 79 | 0.978 | -0.004 (-0.010 to +0.002) | -0.002 (-0.010 to +0.005) | -0.004 (-0.010 to +0.002) | -0.014 (-0.024 to -0.006) | -0.005 (-0.011 to +0.001) |
| ISCAL | ischemic in anterolateral leads | diagnostic | 66 | 0.951 | -0.003 (-0.013 to +0.006) | -0.006 (-0.016 to +0.005) | -0.004 (-0.014 to +0.006) | -0.014 (-0.025 to -0.003) | -0.004 (-0.016 to +0.006) |
| INVT | inverted T-waves | form | 29 | 0.962 | -0.003 (-0.021 to +0.018) | -0.007 (-0.024 to +0.012) | -0.004 (-0.020 to +0.017) | -0.025 (-0.053 to +0.004) | -0.011 (-0.029 to +0.009) |
| LAFB | left anterior fascicular block | diagnostic | 163 | 0.989 | -0.001 (-0.005 to +0.001) | -0.001 (-0.004 to +0.002) | -0.004 (-0.009 to -0.001) | -0.008 (-0.013 to -0.004) | -0.006 (-0.012 to -0.002) |
| NORM | normal ECG | diagnostic | 963 | 0.952 | -0.001 (-0.005 to +0.003) | +0.001 (-0.003 to +0.005) | -0.001 (-0.005 to +0.003) | -0.013 (-0.018 to -0.008) | -0.011 (-0.015 to -0.006) |
| INJIL | subendocardial injury in inferolateral leads | diagnostic | 2 | 0.989 | -0.001 (-0.017 to +0.015) | -0.001 (-0.018 to +0.016) | +0.002 (-0.011 to +0.015) | +0.001 (-0.013 to +0.015) | -0.007 (-0.025 to +0.011) |
| AFIB | atrial fibrillation | rhythm | 152 | 0.986 | -0.001 (-0.006 to +0.005) | -0.001 (-0.006 to +0.003) | -0.001 (-0.008 to +0.007) | +0.001 (-0.006 to +0.008) | +0.000 (-0.005 to +0.005) |
| CRBBB | complete right bundle branch block | diagnostic | 54 | 0.998 | -0.001 (-0.002 to +0.000) | -0.000 (-0.001 to +0.001) | -0.001 (-0.002 to +0.000) | -0.000 (-0.001 to +0.000) | -0.001 (-0.002 to +0.000) |
| STACH | sinus tachycardia | rhythm | 82 | 0.994 | -0.001 (-0.003 to +0.002) | -0.001 (-0.004 to +0.003) | -0.003 (-0.011 to +0.001) | -0.005 (-0.018 to +0.002) | -0.003 (-0.008 to +0.001) |
| CLBBB | complete left bundle branch block | diagnostic | 54 | 0.998 | -0.000 (-0.001 to +0.000) | +0.000 (-0.001 to +0.001) | -0.002 (-0.005 to +0.000) | -0.002 (-0.006 to +0.000) | -0.001 (-0.004 to +0.000) |
| SVARR | supraventricular arrhythmia | rhythm | 14 | 0.961 | +0.000 (-0.026 to +0.028) | +0.003 (-0.043 to +0.047) | -0.011 (-0.048 to +0.028) | -0.047 (-0.101 to +0.005) | -0.044 (-0.088 to -0.002) |
| ILMI | inferolateral myocardial infarction | diagnostic | 48 | 0.956 | +0.001 (-0.016 to +0.018) | +0.000 (-0.011 to +0.013) | -0.002 (-0.018 to +0.014) | -0.006 (-0.026 to +0.014) | -0.003 (-0.020 to +0.013) |
| PSVT | paroxysmal supraventricular tachycardia | rhythm | 2 | 0.996 | +0.001 (-0.003 to +0.005) | +0.003 (-0.001 to +0.008) | -0.001 (-0.003 to +0.001) | +0.002 (-0.000 to +0.006) | +0.002 (-0.002 to +0.006) |
| ISCLA | ischemic in lateral leads | diagnostic | 13 | 0.927 | +0.001 (-0.021 to +0.026) | -0.002 (-0.029 to +0.029) | -0.004 (-0.031 to +0.024) | -0.014 (-0.068 to +0.034) | -0.012 (-0.049 to +0.025) |
| ISC_ | non-specific ischemic | diagnostic | 128 | 0.961 | +0.002 (-0.005 to +0.009) | +0.003 (-0.003 to +0.009) | +0.002 (-0.005 to +0.009) | -0.003 (-0.013 to +0.008) | -0.004 (-0.013 to +0.004) |
| LPR | prolonged PR interval | form | 34 | 0.981 | +0.003 (-0.003 to +0.010) | +0.002 (-0.003 to +0.007) | +0.005 (-0.001 to +0.013) | -0.011 (-0.025 to +0.003) | +0.004 (-0.003 to +0.012) |
| RVH | right ventricular hypertrophy | diagnostic | 12 | 0.954 | +0.003 (-0.068 to +0.077) | -0.013 (-0.095 to +0.061) | +0.011 (-0.040 to +0.075) | +0.015 (-0.033 to +0.080) | -0.005 (-0.063 to +0.046) |
| ABQRS | abnormal QRS | form | 322 | 0.852 | +0.004 (-0.011 to +0.017) | +0.005 (-0.009 to +0.019) | -0.000 (-0.015 to +0.014) | -0.020 (-0.037 to -0.004) | -0.012 (-0.029 to +0.004) |
| NDT | non-diagnostic T abnormalities | diagnostic, form | 182 | 0.930 | +0.004 (-0.005 to +0.014) | +0.001 (-0.007 to +0.010) | +0.000 (-0.010 to +0.011) | -0.011 (-0.024 to +0.001) | -0.006 (-0.016 to +0.005) |
| LOWT | low amplitude T-waves | form | 44 | 0.928 | +0.005 (-0.011 to +0.021) | +0.008 (-0.007 to +0.025) | -0.001 (-0.018 to +0.015) | -0.022 (-0.040 to -0.003) | -0.012 (-0.032 to +0.008) |
| INJAS | subendocardial injury in anteroseptal leads | diagnostic | 22 | 0.985 | +0.005 (-0.006 to +0.022) | +0.007 (-0.006 to +0.025) | +0.006 (-0.005 to +0.023) | +0.007 (-0.005 to +0.025) | +0.005 (-0.008 to +0.023) |
| ILBBB | incomplete left bundle branch block | diagnostic | 8 | 0.919 | +0.006 (-0.024 to +0.043) | +0.021 (-0.006 to +0.069) | -0.007 (-0.023 to +0.006) | -0.040 (-0.101 to -0.002) | -0.004 (-0.030 to +0.021) |
| INJAL | subendocardial injury in anterolateral leads | diagnostic | 14 | 0.974 | +0.008 (-0.013 to +0.029) | +0.009 (-0.013 to +0.032) | +0.010 (-0.010 to +0.031) | +0.009 (-0.014 to +0.032) | +0.007 (-0.017 to +0.029) |
| SEHYP | septal hypertrophy | diagnostic | 2 | 0.986 | +0.009 (+0.000 to +0.017) | +0.013 (+0.006 to +0.021) | +0.007 (-0.003 to +0.016) | +0.006 (+0.001 to +0.011) | -0.012 (-0.042 to +0.017) |
| PACE | normal functioning artificial pacemaker | rhythm | 28 | 0.960 | +0.018 (-0.005 to +0.048) | +0.028 (+0.001 to +0.070) | +0.018 (-0.010 to +0.058) | +0.016 (-0.014 to +0.053) | +0.005 (-0.031 to +0.047) |
| 2AVB | second degree AV block | diagnostic | 1 | 0.970 | +0.018 (+0.013 to +0.025) | +0.024 (+0.018 to +0.030) | -0.010 (-0.017 to -0.003) | -0.007 (-0.014 to -0.000) | -0.021 (-0.029 to -0.014) |
| BIGU | bigeminal pattern (unknown origin, SV or Ventricular) | rhythm | 8 | 0.940 | +0.024 (-0.034 to +0.104) | +0.007 (-0.051 to +0.081) | +0.038 (-0.020 to +0.122) | +0.033 (-0.007 to +0.116) | +0.037 (-0.015 to +0.112) |
| AFLT | atrial flutter | rhythm | 7 | 0.925 | +0.027 (-0.007 to +0.101) | +0.025 (-0.000 to +0.077) | +0.028 (-0.007 to +0.097) | +0.008 (-0.007 to +0.036) | +0.001 (-0.003 to +0.008) |
| PMI | posterior myocardial infarction | diagnostic | 2 | 0.945 | +0.038 (+0.001 to +0.082) | -0.027 (-0.054 to -0.006) | +0.029 (-0.002 to +0.065) | +0.031 (-0.027 to +0.094) | +0.019 (-0.011 to +0.053) |
| TRIGU | trigeminal pattern (unknown origin, SV or Ventricular) | rhythm | 2 | 0.942 | +0.038 (-0.020 to +0.100) | +0.035 (-0.016 to +0.089) | +0.045 (+0.004 to +0.089) | +0.036 (+0.013 to +0.063) | +0.028 (-0.002 to +0.064) |
| NST_ | non-specific ST changes | diagnostic, form | 77 | 0.835 | +0.039 (+0.019 to +0.061) | +0.034 (+0.015 to +0.055) | +0.033 (+0.010 to +0.056) | +0.009 (-0.015 to +0.034) | +0.026 (+0.006 to +0.048) |
| PVC | ventricular premature complex | form | 115 | 0.943 | +0.046 (+0.029 to +0.066) | +0.048 (+0.031 to +0.068) | +0.048 (+0.032 to +0.068) | +0.043 (+0.027 to +0.063) | +0.048 (+0.031 to +0.068) |
| PRC(S) | premature complex(es) | form | 1 | 0.918 | +0.068 (+0.059 to +0.079) | +0.059 (+0.050 to +0.068) | +0.066 (+0.056 to +0.076) | +0.037 (+0.027 to +0.047) | +0.075 (+0.065 to +0.085) |
| INJIN | subendocardial injury in inferior leads | diagnostic | 2 | 0.921 | +0.071 (+0.021 to +0.125) | +0.075 (+0.023 to +0.132) | +0.074 (+0.023 to +0.129) | +0.074 (+0.021 to +0.131) | +0.077 (+0.024 to +0.135) |

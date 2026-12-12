# Subgroup results

Fold 10, 5 superdiagnostic classes. CNN: xresnet1d101, 3 seeds. Features: xgb on All three (best on fold 9). Overall on these records: CNN 0.931, features 0.938. Gaps are unadjusted for case mix.

| Variable | Group | Records | CNN (95% CI) | Features (95% CI) | CNN - features (95% CI) |
| --- | --- | --- | --- | --- | --- |
| sex | male | 1111 | 0.940 (0.931-0.948) | 0.946 (0.937-0.954) | -0.006 (-0.011 to -0.001) |
| sex | female | 1048 | 0.920 (0.910-0.931) | 0.929 (0.919-0.938) | -0.009 (-0.015 to -0.003) |
| age | under 40 | 284 | 0.932 (0.907-0.953) | 0.952 (0.933-0.967) | -0.020 (-0.033 to -0.007) |
| age | 40-59 | 640 | 0.922 (0.906-0.937) | 0.926 (0.910-0.942) | -0.004 (-0.014 to +0.004) |
| age | 60-74 | 706 | 0.928 (0.915-0.939) | 0.932 (0.921-0.943) | -0.005 (-0.011 to +0.001) |
| age | 75 and over | 514 | 0.903 (0.889-0.918) | 0.918 (0.904-0.931) | -0.015 (-0.025 to -0.005) |
| static noise | flagged | 307 | 0.917 (0.893-0.938) | 0.925 (0.904-0.944) | -0.008 (-0.019 to +0.003) |
| static noise | not flagged | 1852 | 0.933 (0.926-0.940) | 0.940 (0.933-0.946) | -0.007 (-0.011 to -0.003) |
| baseline drift | flagged | 231 | 0.930 (0.908-0.948) | 0.934 (0.909-0.954) | -0.005 (-0.017 to +0.007) |
| baseline drift | not flagged | 1928 | 0.931 (0.923-0.938) | 0.938 (0.931-0.945) | -0.007 (-0.011 to -0.003) |
| any noise flag | flagged | 513 | 0.922 (0.906-0.936) | 0.927 (0.913-0.943) | -0.006 (-0.014 to +0.002) |
| any noise flag | not flagged | 1646 | 0.934 (0.926-0.941) | 0.941 (0.934-0.947) | -0.007 (-0.011 to -0.003) |

## Gaps against the reference group

| Variable | Group | Reference | Model | Gap | 95% CI |
| --- | --- | --- | --- | --- | --- |
| sex | female | male | cnn | -0.020 | -0.033 to -0.006 |
| sex | female | male | features | -0.017 | -0.029 to -0.004 |
| age | under 40 | 40-59 | cnn | +0.010 | -0.018 to +0.036 |
| age | under 40 | 40-59 | features | +0.025 | +0.002 to +0.047 |
| age | 60-74 | 40-59 | cnn | +0.005 | -0.014 to +0.025 |
| age | 60-74 | 40-59 | features | +0.006 | -0.012 to +0.026 |
| age | 75 and over | 40-59 | cnn | -0.019 | -0.039 to +0.004 |
| age | 75 and over | 40-59 | features | -0.008 | -0.028 to +0.013 |
| static noise | flagged | not flagged | cnn | -0.016 | -0.041 to +0.008 |
| static noise | flagged | not flagged | features | -0.015 | -0.036 to +0.006 |
| baseline drift | flagged | not flagged | cnn | -0.002 | -0.024 to +0.019 |
| baseline drift | flagged | not flagged | features | -0.004 | -0.029 to +0.016 |
| any noise flag | flagged | not flagged | cnn | -0.012 | -0.031 to +0.005 |
| any noise flag | flagged | not flagged | features | -0.013 | -0.030 to +0.003 |

## Single classes, CNN, where the group has at least 10 positives

| Variable | Group | CD | HYP | MI | NORM | STTC |
| --- | --- | --- | --- | --- | --- | --- |
| sex | male | 0.942 | 0.909 | 0.947 | 0.954 | 0.948 |
| sex | female | 0.917 | 0.901 | 0.919 | 0.946 | 0.919 |
| age | under 40 | 0.900 | 0.964 |  | 0.865 | 0.944 |
| age | 40-59 | 0.907 | 0.887 | 0.945 | 0.924 | 0.948 |
| age | 60-74 | 0.936 | 0.909 | 0.914 | 0.944 | 0.936 |
| age | 75 and over | 0.929 | 0.865 | 0.895 | 0.949 | 0.878 |
| static noise | flagged | 0.918 | 0.899 | 0.916 | 0.925 | 0.929 |
| static noise | not flagged | 0.932 | 0.906 | 0.938 | 0.954 | 0.936 |
| baseline drift | flagged | 0.945 | 0.911 | 0.911 | 0.947 | 0.933 |
| baseline drift | not flagged | 0.928 | 0.905 | 0.937 | 0.950 | 0.936 |
| any noise flag | flagged | 0.921 | 0.900 | 0.919 | 0.940 | 0.927 |
| any noise flag | not flagged | 0.932 | 0.907 | 0.939 | 0.952 | 0.938 |

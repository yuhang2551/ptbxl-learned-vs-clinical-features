# Reduced-lead retraining

xresnet1d101, official recipe, 3 seeds, fold 10. Loss is 12 leads minus the lead set.

| Task | 12 leads | Six limb leads | Loss (95% CI) | Lead I | Loss (95% CI) |
| --- | --- | --- | --- | --- | --- |
| all | 0.926 | 0.900 | +0.026 (+0.019 to +0.033) | 0.870 | +0.056 (+0.046 to +0.065) |
| diagnostic | 0.933 | 0.904 | +0.029 (+0.020 to +0.039) | 0.864 | +0.069 (+0.056 to +0.080) |
| subdiagnostic | 0.929 | 0.908 | +0.021 (+0.011 to +0.029) | 0.861 | +0.068 (+0.052 to +0.082) |
| superdiagnostic | 0.931 | 0.897 | +0.034 (+0.028 to +0.040) | 0.838 | +0.093 (+0.084 to +0.102) |
| form | 0.898 | 0.860 | +0.037 (+0.022 to +0.054) | 0.824 | +0.074 (+0.051 to +0.098) |
| rhythm | 0.958 | 0.954 | +0.003 (-0.003 to +0.010) | 0.950 | +0.008 (-0.004 to +0.019) |

## By statement category, all-statements model, identical records

| Category | Labels | 12 leads | Six limb leads | Lead I | Loss with lead I (95% CI) |
| --- | --- | --- | --- | --- | --- |
| diagnostic | 44 | 0.935 | 0.906 | 0.867 | +0.068 (+0.057 to +0.080) |
| form | 19 | 0.880 | 0.852 | 0.827 | +0.053 (+0.028 to +0.074) |
| rhythm | 12 | 0.957 | 0.955 | 0.945 | +0.012 (+0.000 to +0.023) |

## H3 contrasts

| Contrast | Difference | 95% CI |
| --- | --- | --- |
| diagnostic loss minus rhythm loss | +0.057 | +0.040 to +0.073 |
| form loss minus rhythm loss | +0.041 | +0.013 to +0.065 |

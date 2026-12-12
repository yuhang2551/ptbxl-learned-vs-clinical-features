# Released Random Forest code, mean of five seeds

PTB-XL+ benchmark code run unchanged (default depth), seeds 0-4, from runs/rf_repro. Fold 10 is the
documented test fold (the code calls it val_auc); fold 9 is what the code calls test_auc.

| Feature set | Task | Table 2 | Fold 10 | Fold 9 |
| --- | --- | --- | --- | --- |
| unig | all | 0.875 | 0.835764 | 0.862722 |
| unig | diagnostic | 0.907 | 0.855592 | 0.863069 |
| unig | subdiagnostic | 0.886 | 0.887529 | 0.871668 |
| unig | superdiagnostic | 0.921 | 0.918341 | 0.920618 |
| unig | form | 0.803 | 0.787322 | 0.785771 |
| unig | rhythm | 0.945 | 0.918892 | 0.930851 |
| 12sl | all | 0.856 | 0.829061 | 0.841253 |
| 12sl | diagnostic | 0.906 | 0.854910 | 0.873029 |
| 12sl | subdiagnostic | 0.878 | 0.892686 | 0.875315 |
| 12sl | superdiagnostic | 0.924 | 0.920878 | 0.925415 |
| 12sl | form | 0.794 | 0.791232 | 0.778906 |
| 12sl | rhythm | 0.870 | 0.828578 | 0.863385 |
| ecgdeli | all | 0.864 | 0.806984 | 0.829421 |
| ecgdeli | diagnostic | 0.891 | 0.824227 | 0.839001 |
| ecgdeli | subdiagnostic | 0.883 | 0.864305 | 0.859588 |
| ecgdeli | superdiagnostic | 0.899 | 0.886222 | 0.897493 |
| ecgdeli | form | 0.776 | 0.774460 | 0.770194 |
| ecgdeli | rhythm | 0.964 | 0.915839 | 0.953026 |

Within 0.01 of Table 2 on fold 10: 5 of 18.

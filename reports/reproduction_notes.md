# Reproduction notes

Facts checked against the official code, data and shipped results. Each has its check next to it.

## Our pipeline against the authors' shipped run

The official repository ships one complete run under `output/exp0`: xresnet1d101 on all 71 statements.
`scripts/verify_official.py` compares it with this code; `reports/verify_official.json` holds the numbers.

- Labels: `y_train`, `y_val`, `y_test` and the class order are identical (17,441 / 2,193 / 2,203 records, 71 labels).
- Evaluation: on the shipped resamples we match the shipped `te_results.csv` to 14 decimals
  (point 0.92543586, 5th percentile 0.91852303, 95th percentile 0.93148457).
- Model: the checkpoint loads into our model key by key, 1,880,775 parameters.
- Whole test path: the authors' weights in our code give macro-AUC 0.92544 against their 0.92544,
  with a mean absolute difference of 3.7e-6 per prediction.

## Where the paper, the code and the shipped files disagree

1. **The interval is 90%, not 95%.** The paper says 95% bootstrap intervals, but `scp_experiment.py` takes the
   0.05 and 0.95 quantiles. Fresh resampling of the authors' predictions gives 0.918-0.933 for 5-95% and
   0.917-0.934 for 2.5-97.5%. The published "±" is therefore slightly too narrow for a 95% interval.
2. **100 resamples are shipped, 1,000 are described.** The paper says 1,000 iterations. The shipped
   `test_bootstrap_ids.npy` holds 100, the default of `evaluate()`, and they reproduce the shipped results exactly.
3. **The wavelet is db6, not db4.** The paper says Daubechies db4; `wavelet.py` defaults to `db6`.
4. **The shipped scaler comes from a 500 Hz run.** `standard_scaler.pkl` has seen 1,046,460,000 samples, which is
   17,441 x 5,000 x 12, while the shipped predictions are at 100 Hz. Our 100 Hz scaler matches those predictions
   with a mean difference of 3.7e-6; the shipped scaler gives 4.3e-4.
5. **The released PTB-XL+ benchmark code** (`run_feature_benchmark.py`, `feature_utils/utils.py`):
   - the value named `val_auc` is computed on fold 10 and `test_auc` on fold 9;
   - `ecg_id` stays in the feature matrix, because the result of `drop()` is discarded;
   - each split fills missing values with its own medians;
   - every record of the fold is scored, including records with no label in the task
     (fold 10, form statements: about 2,200 records against 882 in the 2021 benchmark).

## Reproduction results

Tables: `reports/repro_results.md` (CNNs), `reports/rf_results.md` (Random Forest, seed 0).

- **CNNs:** 2 models, 6 tasks, 3 seeds. All 12 cells fall inside the paper's interval. The largest gap is inception1d
  on form (0.885 against 0.899 ± 0.022); the other 11 gaps are at most 0.004. Paired with the authors' shipped run
  on all statements, xresnet1d101 differs by +0.0005 (95% CI -0.0024 to +0.0035).
- **Wavelet + NN:** 3 seeds, db6 as in the code. 5 of 6 tasks fall inside the paper's interval. All statements is
  low, 0.830 against 0.849 ± 0.013. The cause is not investigated.
- **Random Forest, released code, 5 seeds:** Table 2 is not reproduced. The criterion was within 0.01 on fold 10.

| Setting | Fold | Mean absolute gap | Cells within 0.01 |
| --- | --- | --- | --- |
| default depth | 10 | 0.027 | 5/18 |
| default depth | 9 | 0.017 | 6/18 |
| depth 10 | 10 | 0.016 | 7/18 |
| depth 10 | 9 | 0.009 | 10/18 |

  The seed SD averages 0.009 per cell and reaches 0.025, so these are noisy numbers: with 100 trees, a few rare
  labels move the macro-AUC. The published values sit closest to a limited depth read on fold 9, which fits the
  swapped fold names and an unreported tuned depth. The paper states neither, so this is a hint, not a proof.

## CNNs against forests on identical records

Table: `reports/full_data_comparison.md`. The forest is the release's model with the code problems fixed: no ecg_id,
training medians, records with a label in the task only, depth chosen on fold 9, mean of 5 forest seeds.

- xresnet1d101 beats the forest in 18 of 18 task and feature combinations, each with a 95% interval above zero.
- inception1d does so in 16 of 18. On superdiagnostic labels it ties the Uni-G and 12SL forests (differences -0.001 and -0.002).
- The closest forests: 12SL on superdiagnostic (0.922 against 0.931), ECGDeli on rhythm (0.940 against 0.958).
- The largest gaps among the best forest per task: form, 0.812 against 0.898.
- PTB-XL+ reports ECGDeli beating the CNN on rhythm, 0.964 against 0.957. That is not confirmed here: the ECGDeli forest
  loses, and ECGDeli with XGBoost ties the CNN (0.953 against 0.958, interval contains zero).

These results cover forests only. With XGBoost the comparison changes: see `reports/extension_notes.md`.

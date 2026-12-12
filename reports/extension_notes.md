# Extension notes: CNNs against clinical ECG features

Everything was chosen on fold 9. Fold 10 was read only after the choices were fixed. A difference counts only if
its paired 95% bootstrap interval (1,000 resamples) excludes zero. CNN and feature models are scored on identical
records. Differences below are CNN minus features, so a negative value favours the features.

Tables: `feature_models.md`, `learning_curves.md`, `subgroups.md`, `reduced_leads.md`, `check_imputation.md`,
`check_v103.md`, `hz500.md`, `per_label.md`, `late_fusion.md`, `variants.md`, `window_ensemble.md`,
`check_500hz_signals.json`, and `figures/learning_curves.png`.

## Main result

Forests understate the features. XGBoost on all three feature sets combined was the best feature model on fold 9
for all six tasks, and on fold 10 it beats both CNNs on four tasks and ties them on two.

| Task | xresnet1d101 | XGBoost, all three sets | Difference (95% CI) |
| --- | --- | --- | --- |
| all | 0.926 | 0.942 | -0.015 (-0.024 to -0.006) |
| diagnostic | 0.933 | 0.951 | -0.018 (-0.027 to -0.008) |
| subdiagnostic | 0.929 | 0.944 | -0.015 (-0.026 to -0.006) |
| superdiagnostic | 0.931 | 0.938 | -0.007 (-0.011 to -0.003) |
| form | 0.898 | 0.889 | +0.009 (-0.008 to +0.030) |
| rhythm | 0.958 | 0.965 | -0.007 (-0.016 to +0.003) |

Against xresnet1d101, per model and feature set:

| Model | Feature sets | Features win | Tie | CNN wins |
| --- | --- | --- | --- | --- |
| Random Forest | each set, 18 cells | 0 | 0 | 18 |
| Logistic regression | each set, 18 cells | 0 | 4 | 14 |
| Logistic regression | all three, 6 cells | 0 | 3 | 3 |
| XGBoost | each set, 18 cells | 5 | 6 | 7 |
| XGBoost | all three, 6 cells | 4 | 2 | 0 |

So the 18 of 18 in `reproduction_notes.md` is a statement about forests only. Much of the lead comes from combining
the sets: on a single set XGBoost wins 5 of 18 cells, and every form cell goes to the CNN.

No network variant removes this lead (*What drives the feature lead* below). Picking per task on fold 9 among eight
signal-only networks still gives four feature wins and two ties: both CNNs at 100 and 500 Hz, xresnet1d101 with 5-s
and 10-s windows and in the 500 Hz setting of the paper's appendix, and a Transformer. Feeding the features into the
CNN's head does no better, and averaging a 2.5-s and a 5-s network leaves the count unchanged. Only late fusion, a weighted average of the CNN's and XGBoost's outputs, beats the
features, on superdiagnostic classes and form.

## Hypotheses

**H1: at small sizes features match or beat the CNN, and the CNN overtakes first on form statements.**
The first half holds; the second does not. The CNN does not overtake on any kind of label.

- Superdiagnostic classes: XGBoost wins at all 7 sizes. The gap closes from -0.052 at 1% to -0.005 at 100%.
- Against the feature model picked on fold 9 per size and repeat, the CNN wins none of the 35 size and category
  comparisons; features win 23 and 12 tie.
- Against XGBoost alone, as the proposal defines it, the smallest size with a CNN win is 1% on all statements (+0.013)
  and on diagnostic statements (+0.022), 10% on rhythm statements (+0.025), and none on form statements or
  superdiagnostic classes. These wins stand alone: the next sizes are ties or feature wins, and logistic regression
  significantly beats the CNN at each of the three points (0.789 against 0.744, 0.810 against 0.763, 0.886 against
  0.852). A likely cause, not tested here, is that few records leave rare labels with almost no positives for XGBoost.
- At 100%, form and rhythm statements are ties on the all-statements model. All and diagnostic statements stay
  feature wins, with a gap as large at 100% as at 50% (-0.015 and -0.014 against -0.016 and -0.015).

**H2: on rhythm the CNN does not significantly beat the best feature model, even with all data.** Holds:
0.958 against 0.965 on the rhythm task, -0.007 (-0.016 to +0.003), and 0.957 against 0.961 on rhythm statements of the
all-statements model, -0.004 (-0.015 to +0.009).

**H3: lead I costs more on diagnostic and form statements than on rhythm statements.** Holds. On the all-statements
model, the loss is 0.068 on diagnostic, 0.053 on form and 0.012 on rhythm statements. The contrasts with rhythm are
+0.057 (+0.040 to +0.073) and +0.041 (+0.013 to +0.065). Models trained per task give the same picture: lead I
costs 0.069 on diagnostic, 0.074 on form and 0.008 on rhythm (-0.004 to +0.019). Six limb leads cost 0.026 on all
statements and 0.003 on rhythm.

## Subgroups

Superdiagnostic classes, fold 10, CNN and XGBoost on all three sets. Gaps are against the reference group and
unadjusted for case mix; no correction for testing 14 gaps.

- Both models do worse on female than on male patients: -0.020 (-0.033 to -0.006) and -0.017 (-0.029 to -0.004).
- Age 75 and over against 40-59: -0.019 (-0.039 to +0.004) and -0.008 (-0.028 to +0.013), both within noise.
  XGBoost does better under 40, +0.025 (+0.002 to +0.047).
- Noise flags: no significant gap for either model, with any flag at -0.012 (-0.031 to +0.005) and -0.013
  (-0.030 to +0.003). Flagged noise affects both about equally.
- The XGBoost lead is widest in the youngest and oldest bands (-0.020 and -0.015).

## What drives the feature lead

### Sampling rate

The 12SL and Uni-G features are measured at 500 Hz; the CNNs read 100 Hz. Both CNNs were rerun on the 500 Hz
records with the reproduction's recipe and seeds (`hz500.md`). As in the official code, which sets window lengths
from the sampling rate, the windows stay 2.5 s long (1,250 samples) and the kernels are unchanged. The 500 Hz array
matches the authors' shipped 500 Hz scaler (same mean, standard deviation and sample count).

- xresnet1d101 gains on all statements, +0.004 (+0.001 to +0.008), and ties on the other five tasks.
- inception1d loses on all statements (-0.011) and form (-0.035) and gains on superdiagnostic classes (+0.007).
  Its kernels of 39, 19 and 9 samples cover a fifth of the time at 500 Hz.
- The feature lead barely moves. xresnet1d101 at 500 Hz still loses on four tasks: all -0.011 (-0.021 to -0.002),
  diagnostic -0.016, subdiagnostic -0.013 and superdiagnostic -0.007. It ties on form and rhythm. Picking the
  model and rate on fold 9 per task gives 4 feature wins and 2 ties, as at 100 Hz.
- An inception1d run takes 16.0 minutes at 500 Hz against 2.8 at 100 Hz. xresnet1d101 takes 7.4 against 6.9, because
  each step is limited by one CPU core.

The paper's appendix ran 500 Hz on superdiagnostic classes with 5-s windows and kernels five times longer. Its Table
VI goes from 0.928 at 100 Hz to 0.933 at 500 Hz for xresnet1d101 and from 0.921 to 0.931 for inception1d, each
±0.006, and the authors find no convincing gain. xresnet1d101 was rerun in that setting on all six tasks
(`variants.md`). Every convolution kernel longer than one sample grows from 5 to 25 samples, so it spans the same time
as at 100 Hz, and the network grows from 1.88 to 4.65 million parameters. As in the appendix, nothing else changes.

- On superdiagnostic classes it scores 0.909, against 0.931 for the 100 Hz CNN, -0.022 (-0.026 to -0.018). The
  appendix's 0.933 does not reproduce.
- Against the 100 Hz CNN it loses on four tasks, by 0.005 on all statements to 0.022 on superdiagnostic classes, and
  ties on form and rhythm. Against the features it gives 4 feature wins and 2 ties, and fold 9 picks it for no task.
- It fits its training records more closely: the final training loss on superdiagnostic classes is 0.084, against
  0.148 with 5-s windows at 100 Hz and 0.183 with 2.5-s windows. Under this recipe the longer kernels mainly add
  overfitting.
- Per label the features win 25 labels against it, 18 of them diagnostic. Its 5-s windows tie sinus arrhythmia again,
  -0.018 (-0.047 to +0.009).

### Window length

The CNN reads 2.5-s windows: random crops in training, and at test time 7 overlapping windows per record whose
outputs are combined by their maximum. Several labels the features win are read from the whole 10-s record.
xresnet1d101 was rerun at 100 Hz with 5-s windows (3 test windows) and 10-s windows, all else unchanged
(`variants.md`). A 10-s window is the whole record, so that network trains without random crops.

- 5-s windows tie on all statements (-0.002) and gain on the rhythm task, +0.007 (+0.001 to +0.012). They lose on the
  other four tasks, by 0.006 to 0.017.
- 10-s windows lose on five tasks, by up to 0.071 on form, and tie on rhythm. Without crops the network nearly
  memorises its training records: the final training loss on superdiagnostic classes is 0.032, against 0.183 with
  2.5-s windows.
- Against the features, 5-s windows give 4 feature wins and 2 ties, and 10-s windows 5 and 1.

### Which labels

Per label on all statements (`per_label.md`). These are 71 unadjusted intervals, so the counts matter more than any
single label.

| xresnet1d101 input | Features better | Tie | CNN better |
| --- | --- | --- | --- |
| 100 Hz | 15 | 49 | 7 |
| 500 Hz | 12 | 52 | 7 |
| 5-s windows | 16 | 50 | 5 |
| 10-s windows | 33 | 33 | 5 |
| 500 Hz, paper setting | 25 | 42 | 4 |

- The features keep ten labels at both rates with 2.5-s windows. These labels are read from the whole record or defined by measurement
  criteria: sinus rhythm (SR, 0.920 against 0.863 at 100 Hz and 0.866 at 500 Hz, 1,674 positives), sinus
  arrhythmia (SARRH) and sinus bradycardia (SBRAD); atrial overload (LAO/LAE, RAO/RAE); conduction blocks (LPFB,
  IRBBB); voltage criteria for LVH (VCLVH); and IPMI and STE_, with 3 positives each.
- 500 Hz turns five feature wins into ties, all of them QRS-shape labels: ASMI, IMI, LMI, LVH and IVCD (-0.045 at
  100 Hz, +0.002 at 500 Hz). It also makes pacing (PACE) a CNN win, +0.028. That fits narrow pacing spikes that
  survive only at 500 Hz: of the 245 records whose 500 Hz and 100 Hz signals correlate below 0.9, 19% carry the
  pacemaker flag, against 1.3% of all records.
- The CNN wins on beat-level events at both rates: premature ventricular complexes (PVC, +0.046, 115 positives),
  non-specific ST changes (NST_, +0.039), and four labels with one or two positives.

Longer windows act on the three sinus labels, which depend on the rate and its variation over several beats (CNN
minus features):

| Label | Positives | 2.5-s windows | 5-s windows | 10-s windows |
| --- | --- | --- | --- | --- |
| SR, sinus rhythm | 1,674 | -0.057 (features) | -0.025 (features) | -0.014 (features) |
| SARRH, sinus arrhythmia | 77 | -0.060 (features) | +0.004 (tie) | -0.050 (features) |
| SBRAD, sinus bradycardia | 64 | -0.021 (features) | -0.014 (tie) | -0.038 (features) |

The 5-s windows close the sinus-arrhythmia gap and halve the sinus-rhythm gap. Uni-G measures the spread of RR
intervals over the whole record (`RR_StdDev_Global`), which is what defines sinus arrhythmia, while a 2.5-s window
holds two to four beats. The rhythm macro-AUC of this all-statements model still barely moves (+0.001), because
rhythm labels with few positives swing the other way (SVTAC, 3 positives, loses 0.101). Diagnostic labels go the other
way too: the features win 12 of them with 5-s windows and 22 with 10-s windows, against 10 with 2.5-s windows. So window length explains part of the rhythm gap,
but no single length suits every kind of label.

### Combining window lengths

The two window lengths win different labels, so their outputs were averaged with equal weights
(`window_ensemble.md`). Any average of two networks gains from seed diversity alone, so the mixed pair, one 2.5-s and
one 5-s network (all nine combinations), is compared with pairs of the same size: two 2.5-s seeds, two 5-s seeds, and
two XGBoost seeds on the feature side. Nothing is trained or tuned, so fold 9 is not used.

- Against the 2.5-s pair, the mixed pair gains on the rhythm task, +0.006 (+0.004 to +0.009), and on all statements,
  +0.0015 (+0.0001 to +0.0031), through the rhythm statements of that model (+0.008). It ties on diagnostic (-0.002,
  its interval just reaching zero) and loses 0.001 to 0.005 on subdiagnostic, superdiagnostic and form. For scale, a
  second 2.5-s seed adds 0.002 to 0.006 on every task.
- Per label it moves toward the 5-s network on the sinus labels. Against the 2.5-s pair it gains 0.049 on sinus
  arrhythmia and 0.025 on sinus rhythm, and loses on six diagnostic labels, by at most 0.013, while gaining on two.
  Against the XGBoost pair, the features win 14 labels for both pairs: for the mixed pair 1 rhythm label (SR) and 11
  diagnostic ones, for the 2.5-s pair 3 and 9.
- Against the XGBoost pair, every arm, single or pair, gives 4 feature wins and 2 ties.

So averaging the two windows trades diagnostic labels for sinus labels rather than keeping both, and the feature lead
on the six tasks stays as it was.

### Late fusion

A weighted average of CNN and XGBoost probabilities, with the weight chosen on fold 9 (`late_fusion.md`). Fold 9 gives
the CNN a weight of 0.1 to 0.3 at both rates.

- The average beats XGBoost only on superdiagnostic classes (+0.004 with the 100 Hz CNN, +0.003 with the 500 Hz CNN)
  and on form (+0.019 and +0.023). On the other four tasks it adds +0.001 to +0.006, within noise.
- It beats the CNN on every task, by +0.010 to +0.021.

So the CNN adds little that the features lack, except on form statements, where it was already the stronger model.

### Fusion inside the network

The proposal's fusion model is xresnet1d101 whose head also reads the record's features. They are appended to the
pooled CNN output (512 values) before the head's first batch norm, prepared as for logistic regression (clipped, gaps
filled with training medians and flagged, standardised): 2,538 to 2,806 inputs per task. It uses the CNN recipe
unchanged and trains on the records with features (`variants.md`).

- Against xresnet1d101 it ties on three tasks and loses on superdiagnostic classes (-0.007), form (-0.025) and
  rhythm (-0.031). Its one gain is on form statements of the all-statements model, +0.020 (+0.005 to +0.034).
- The features beat it on five tasks and tie on form. On rhythm it is worse than either part alone: 0.928, against
  0.958 for the CNN and 0.965 for XGBoost.
- Late fusion beats it on all six tasks, by 0.016 to 0.043, every interval excluding zero.

It fits the training records more closely than the CNN (final training loss on rhythm 0.023 against 0.039), so the
feature inputs mainly add overfitting under the CNN's recipe. The feature branch was not tuned, so a better fused
network is not ruled out; here, averaging two separately trained models is the better combination.

## Transformer

The proposal's optional new architecture. Each 0.25-s patch of all 12 leads becomes one token, 10 per 2.5-s window,
with a learned position embedding. Nine pre-norm encoder layers of width 128 follow, then the CNNs' head. It has 1.86
million parameters against 1.88 million for xresnet1d101, and it uses the same windows and recipe except the peak
learning rate. On fold 9 (seed 0, mean of all statements and superdiagnostic classes), 0.003 scored 0.905, against
0.891 for the CNNs' 0.01, 0.889 for 0.001 and 0.860 for 0.0003 (`variants.md`).

- It loses to xresnet1d101 on every task: by 0.012 on superdiagnostic classes, 0.045 on all statements and 0.086 on
  form. The features beat it on every task.
- Its training loss stays above the CNN's on every task (0.069 against 0.049 on all statements), so it underfits
  rather than overfits.

Only the learning rate was tuned and nothing was pretrained, so this shows that this Transformer is no drop-in
replacement for the CNN, not that Transformers cannot work on PTB-XL.

## Changes from the proposal

| Proposal | What ran | Effect |
| --- | --- | --- |
| Median imputation for every feature model | XGBoost keeps gaps as a value of its own, since a feature that could not be measured can carry information | Checked on each task's best cell: at most 0.0024 on fold 10, every interval contains zero |
| Logistic regression with medians | Also clipped at training quantiles, with missing-value columns | Baseline only |
| Learning curves for CNN and boosted trees | Logistic regression added, plus a best-on-fold-9 comparison | A simple model may hold up better on few records, and at the smallest sizes it did |
| Training length tuned at every size | Chosen on repeat 0, reused for repeats 1 and 2 | Saves 112 runs |
| Longest length 6,800 updates | 13,600 updates tried where 6,800 won (all statements at 1%, 2%, 100%) | 6,800 stayed best on fold 9 each time, so the grid does not cap the CNN |
| v1.0.3 check on final models | Predictions rescored with v1.0.3 labels, no retraining | At most 0.0001 on fold 10; 1 record changes label in the kept set |
| CNNs on 100 Hz input | Both CNNs also at 500 Hz in the official code's setting, and xresnet1d101 in the paper's appendix setting | Added because two feature sets come from 500 Hz signals; neither setting removes the feature lead |
| Random 2.5-s crops and 2.5-s test windows | xresnet1d101 also with 5-s and 10-s windows | Added because the features summarise the whole 10-s record |
| Single networks only | Also equal-weight pairs: a 2.5-s with a 5-s network, against two seeds of either window and two XGBoost seeds | Added after the window results; it trades diagnostic for sinus labels and leaves the task outcomes unchanged |
| Optional fusion: features fed into the CNN head | As planned, on the records with features, plus late fusion as a simpler combination | Late fusion beats the fused network on all six tasks |
| Optional Transformer with the same recipe and windows | Same windows and recipe, except a peak learning rate of 0.003 picked on fold 9 from four values | With the CNNs' 0.01 it scored 0.014 lower on fold 9 |

At 100%, the learning curve uses 3,400 updates for the superdiagnostic CNN (0.932), because fold 9 picked it, and the
50-epoch runs for all statements.

## Limits on these comparisons

- **Input resolution and window length.** The 12SL and Uni-G median-beat headers say 500 Hz, and the features
  summarise the whole 10-s record. The CNN was rerun at 500 Hz in two settings and with 5-s and 10-s windows, and none
  of these removes the feature lead. No 500 Hz setting had its training retuned. Averaging a 2.5-s and a 5-s network
  was tried; a single network that reads both window lengths was not.
- **Effort is unequal.** XGBoost had depth and rounds tuned. The networks use the published CNN recipe, with training
  length tuned only in the learning curves; the Transformer's learning rate was picked from four values and the fused
  network was not tuned. Neither side was ensembled across seeds, except in `window_ensemble.md`, where both sides
  average pairs.
- **The feature sets are not a light baseline.** Two of them come from commercial ECG algorithms. XGBoost was not searched
  to exhaustion either: 6 of 24 cells picked the top of the rounds grid (200).
- **Validation at small sizes is generous.** At 1% of patients a model is tuned on fold 9, about 12 times the size of its
  own training set. That holds for both sides.
- **The intervals cover fold 10 sampling, not retraining.** Spread between repeats is shown as SD in `learning_curves.md`,
  and reaches 0.034 for the CNN and 0.086 for XGBoost at small sizes.
- **Only macro-AUC was compared.** Rhythm scores also fall from fold 9 to fold 10 on both sides, so rhythm differences of a
  few thousandths deserve little weight.

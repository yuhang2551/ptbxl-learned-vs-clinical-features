# When do learned features beat clinical ECG features?

A from-scratch PyTorch reproduction of the PTB-XL ECG benchmark, compared with the PTB-XL+ clinical features on identical test records.

This is the final project for CBIO7401 (MBZUAI, Fall 2026). The report is [`reports/final_report/final_report.pdf`](reports/final_report/final_report.pdf).

## Who this is for

- **You want the PTB-XL benchmark CNNs in current PyTorch.** The official benchmark code is built on fastai. Here, xresnet1d101 and inception1d, the data pipeline and the evaluation are rewritten in plain PyTorch, and all 12 results (two models, six tasks) fall inside the published intervals.
- **You compare an ECG model with clinical features.** The comparison scripts score networks and feature models on the same records with paired bootstrap intervals. They include an XGBoost baseline that is much stronger than the published Random Forest.
- **You rely on the PTB-XL+ Random Forest benchmark.** [`reports/reproduction_notes.md`](reports/reproduction_notes.md) explains why its published numbers do not reproduce; for example, the value its code calls `test_auc` is computed on fold 9.
- **You are reading the course report.** Every table and figure in it can be rebuilt from the result files in `reports/`, without the data.

## At a glance

The project trains the two best CNNs of Strodthoff et al. (IEEE JBHI 2021) on PTB-XL with its own pipeline. It checks them against the published numbers and against the authors' shipped run. It then asks when they beat models trained on the PTB-XL+ measurements of Uni-G, 12SL and ECGDeli. The answer depends on the feature model. Random Forests lose to the CNN on every task. XGBoost on all three feature sets beats both CNNs on four of six tasks and ties on the other two.

```mermaid
flowchart LR
    A["PhysioNet archives<br/>PTB-XL, PTB-XL+"] -->|"download_data.sh, setup.sh"| B["Signal arrays, labels,<br/>clinical features"]
    B --> C["CNNs<br/>src/train.py"]
    B --> D["Feature models<br/>scripts/feature_models.py"]
    C --> E["Predictions<br/>runs/"]
    D --> E
    E -->|"compare and summarize scripts"| F["Result tables<br/>reports/"]
    F -->|"make_report_tables.py, plot_report_figures.py"| G["Final report"]
```

| | |
| --- | --- |
| Models | xresnet1d101, inception1d and a wavelet baseline. Random Forest, logistic regression and XGBoost on the PTB-XL+ features. Variants: 500 Hz input, 5-s and 10-s windows, features in the CNN head, late fusion and a Transformer |
| Data | PTB-XL v1.0.1 and PTB-XL+ v1.0.1 from PhysioNet (CC BY 4.0), 4.4 GB of archives; not included |
| Evaluation | macro-AUC on fold 10 with paired 95% bootstrap intervals (1,000 resamples); every choice is made on fold 9 |
| Compute | one NVIDIA GPU. On all statements, an xresnet1d101 run took about 8 minutes and an inception1d run about 3, with four runs sharing the GPU. The reproduction is 36 runs |
| Main limitation | one data source and no external test set |

## Results

All numbers are fold 10 macro-AUC. The full tables are in [`reports/`](reports/).

**Reproduction.** Mean of three seeds, next to the published value and the largest deviation of its interval.

| Task (labels) | xresnet1d101 | Paper | inception1d | Paper |
| --- | --- | --- | --- | --- |
| All statements (71) | 0.926 | 0.925 ± 0.007 | 0.926 | 0.925 ± 0.008 |
| Diagnostic (44) | 0.933 | 0.937 ± 0.008 | 0.931 | 0.931 ± 0.009 |
| Subdiagnostic (23) | 0.929 | 0.929 ± 0.014 | 0.929 | 0.930 ± 0.010 |
| Superdiagnostic (5) | 0.931 | 0.928 ± 0.005 | 0.920 | 0.921 ± 0.006 |
| Form (19) | 0.898 | 0.896 ± 0.012 | 0.885 | 0.899 ± 0.022 |
| Rhythm (12) | 0.958 | 0.957 ± 0.019 | 0.955 | 0.953 ± 0.013 |

The wavelet baseline reproduces on five of six tasks. The released PTB-XL+ Random Forest code, run unchanged, comes within 0.01 of the published values in only 5 of 18 cells.

**CNN against clinical features on identical records.** XGBoost on all three PTB-XL+ feature sets against xresnet1d101:

| Task | Test records | XGBoost | xresnet1d101 | CNN minus XGBoost [95% CI] |
| --- | --- | --- | --- | --- |
| All statements | 2,198 | 0.942 | 0.926 | −0.015 [−0.024, −0.006] |
| Diagnostic | 2,159 | 0.951 | 0.933 | −0.018 [−0.027, −0.008] |
| Subdiagnostic | 2,159 | 0.944 | 0.929 | −0.015 [−0.026, −0.006] |
| Superdiagnostic | 2,159 | 0.938 | 0.931 | −0.007 [−0.011, −0.003] |
| Form | 881 | 0.889 | 0.898 | +0.009 [−0.008, +0.030], tie |
| Rhythm | 2,098 | 0.965 | 0.958 | −0.007 [−0.016, +0.003], tie |

The report adds four findings:
- Learning curves from 1% to 100% of the training patients show no size from which the CNN leads.
- Lead I alone costs the CNN 0.068 on diagnostic but only 0.012 on rhythm statements.
- 500 Hz input, longer windows, features fed into the network and a Transformer all leave the feature lead in place.
- Only an average of the CNN's and XGBoost's outputs beats the features, on superdiagnostic classes and form statements.

## What is in the repository

### Reproduction of the PTB-XL benchmark

- `src/models.py`: xresnet1d101 and inception1d. The block definitions follow the official code.
- `src/data.py`, `src/train.py`, `src/metrics.py`, `src/evaluate.py`: data loading, training and evaluation. The recipe follows the paper and the official defaults: AdamW, a one-cycle schedule with a peak learning rate of 0.01, 50 epochs, batch size 128 and random 2.5-s crops. At test time, seven overlapping windows are combined by their maximum.
- `scripts/verify_official.py`: scores the authors' shipped run with this code. Labels are identical, the evaluation matches to 14 decimal places, and their weights in this model reproduce their predictions to a mean absolute difference of 3.7e-6.
- `scripts/wavelet_baseline.py`: the wavelet and shallow-network baseline.
- `scripts/run_released_rf.py` and `scripts/run_rf_*.sh`: the released PTB-XL+ Random Forest benchmark, run unchanged.

### Deep against non-deep models

- `scripts/feature_models.py`: XGBoost and logistic regression on each PTB-XL+ feature set and on all three combined.
- `scripts/compare_full_data.py` and `scripts/compare_feature_models.py`: every feature model against the CNNs on identical records, with paired intervals. The first also holds the Random Forest with the released code's problems fixed.

### Analyses

Learning curves, reduced lead sets, subgroups, sampling rate, window length, per-label results, fusion and a Transformer. The table in [Running everything](#running-everything) lists the script and output of each.

### Report

[`reports/final_report/`](reports/final_report/) holds the LaTeX source, tables, figures and PDF. `scripts/make_report_tables.py` and `scripts/plot_report_figures.py` rebuild the tables and figures from `reports/*.md` and `reports/*.json`.

## Quick start

These steps assume Linux with bash, curl, unzip and git, an NVIDIA GPU, and about 20 GB of free disk for the archives, the signal arrays and the PyTorch environment.

1. Get the code.
   ```bash
   git clone https://github.com/yuhang2551/ptbxl-learned-vs-clinical-features.git
   cd ptbxl-learned-vs-clinical-features
   ```
2. Download the three PhysioNet archives (4.4 GB) into `data/raw/`. The download can be restarted, and finished pieces are kept. It prints `finished ptb-xl-1.0.1.zip (...)` for each archive.
   ```bash
   bash scripts/download_data.sh
   ```
3. Set up the environment and the data. This creates `.venv/` and extracts the metadata and features into `data/`. It builds the two signal arrays in `local/processed/` (6.3 GB) and clones the official benchmark code into `local/reference/`. It ends with `ready`, and finished steps are skipped on a rerun. If your CUDA version is not 12.8, set `TORCH_INDEX_URL` first.
   ```bash
   bash setup.sh
   ```
4. Train the reproduction: 2 models × 6 tasks × 3 seeds, four at a time on one GPU. Finished runs are skipped.
   ```bash
   bash scripts/run_repro.sh
   ```
5. Summarize it into `reports/repro_results.md`.
   ```bash
   .venv/bin/python scripts/summarize_repro.py
   ```

To rebuild only the report's tables and figures from the committed results, run these two commands. They need no data and no GPU, only Python with numpy and matplotlib.

```bash
python3 scripts/make_report_tables.py
python3 scripts/plot_report_figures.py
```

### Settings

| Variable | Default | Used by |
| --- | --- | --- |
| `CBIO_LOCAL` | `./local` | fast disk for the signal arrays and the reference code (`setup.sh`, training, run scripts) |
| `VENV` | `./.venv` | `setup.sh` |
| `PYTHON` | `python3` | interpreter that `setup.sh` uses to create the environment |
| `TORCH_INDEX_URL` | `https://download.pytorch.org/whl/cu128` | PyTorch wheel index in `setup.sh` |
| `PY` | `./.venv/bin/python` | interpreter of the `scripts/run_*.sh` scripts |
| `JOBS` | 2 to 5, per script | network runs sharing the GPU in the `scripts/run_*.sh` scripts (4 in `run_repro.sh`) |
| `RF_JOBS` | 5 or 8, per script | CPU cores per forest in `scripts/run_rf_*.sh` |

## Running everything

Each script's docstring gives its options. Most scripts read finished runs from `runs/` and write a table to `reports/`.

| Step | Script | Output |
| --- | --- | --- |
| Check against the authors' run | `scripts/verify_official.py local/reference/official reports/verify_official.json` | `reports/verify_official.json` |
| CNN reproduction | `scripts/run_repro.sh`, `scripts/summarize_repro.py` | `reports/repro_results.md` |
| Wavelet baseline | `scripts/wavelet_baseline.py` | `reports/wavelet_results.md` via `scripts/make_report_tables.py` |
| Released Random Forest | `scripts/run_rf_repro.sh`, `scripts/run_rf_seeds.sh`, `scripts/run_rf_depth_sweep.sh`, `scripts/summarize_rf.py` | `reports/rf_results.md` |
| CNNs against fixed forests | `scripts/compare_full_data.py` | `reports/full_data_comparison.md` |
| XGBoost and logistic regression | `scripts/feature_models.py`, `scripts/compare_feature_models.py` | `reports/feature_models.md` |
| Learning curves | `scripts/run_curves.py`, `scripts/curves_features.py`, `scripts/summarize_curves.py`, `scripts/plot_curves.py` | `reports/learning_curves.md` |
| Reduced lead sets | `scripts/run_leads.sh`, `scripts/summarize_leads.py` | `reports/reduced_leads.md` |
| Subgroups | `scripts/subgroups.py` | `reports/subgroups.md` |
| Data checks | `scripts/check_imputation.py`, `scripts/check_v103.py`, `scripts/check_500hz_signals.py` | `reports/check_*.md`, `reports/check_*.json` |
| 500 Hz input | `scripts/run_500hz.sh`, `scripts/run_hz500_paper.sh`, `scripts/compare_500hz.py` | `reports/hz500.md` |
| Window length, fusion, Transformer | `scripts/run_variants.sh`, `scripts/window_ensemble.py`, `scripts/late_fusion.py` | `reports/window_ensemble.md`, `reports/late_fusion.md` |
| Per-label results | `scripts/per_label.py` | `reports/per_label.md` |
| All network variants | `scripts/compare_variants.py` | `reports/variants.md` |
| Report tables and figures | `scripts/make_report_tables.py`, `scripts/plot_report_figures.py` | `reports/final_report/tables/`, `reports/final_report/figures/` |

[`reports/reproduction_notes.md`](reports/reproduction_notes.md) lists what was checked and where the paper and the code disagree. [`reports/extension_notes.md`](reports/extension_notes.md) gives the extension results, the changes from the proposal and the limits of the comparison.

## What was verified, and what was not

- **The results** in `reports/` come from these scripts with PyTorch 2.11.0 (CUDA 12.8 build), as each run's `metrics.json` records. Other package versions were not recorded, so `requirements.txt` is unpinned.
- **Path changes in this public version.** Machine-specific paths were replaced by paths relative to the repository and the settings above. After the change:
  - `setup.sh` and `scripts/download_data.sh` were test-run with stand-in commands, without a real download or install. The extracted files matched the originals.
  - Every Python file compiles.
  - The report's tables were rebuilt from the committed results and are identical to the ones in the report.
  - The training and comparison scripts were not rerun.
- **The released Random Forest benchmark** needs the PTB-XL+ benchmark code from Zenodo and a work directory prepared with `scripts/prepare_feature_benchmark.py`. This step is only partly scripted; see the docstrings of `scripts/prepare_feature_benchmark.py` and `scripts/run_released_rf.py`.
- **The scientific limits** are discussed in the report: one data source, unequal tuning, and lead I cut from 12-lead recordings.

## Repository layout

```text
setup.sh            environment, data extraction, signal arrays, official code
requirements.txt
src/                data loading, models, training, metrics, evaluation
scripts/            download, run, compare and summarize scripts
reports/            result tables (.md, .json), reproduction and extension notes
reports/final_report/   LaTeX source, tables, figures and PDF of the report
```

**Not in the repository.** `.gitignore` keeps these out:
- `data/` (5.4 GB): PhysioNet archives, metadata and features.
- `runs/` (2.6 GB): checkpoints, predictions and logs.
- `local/`: signal arrays and reference code.
- `.venv/`

Steps 2 and 3 of the quick start recreate `data/` and `local/`; the run scripts recreate `runs/`.

## License and credits

The code is released under the GNU General Public License v3.0 ([LICENSE](LICENSE)), because the block definitions in `src/models.py` follow the official benchmark code, which is GPL-3.0. Copyright (C) 2026 Yuhang Liu.

The data are not redistributed. PTB-XL and PTB-XL+ are open access on PhysioNet under CC BY 4.0.

- N. Strodthoff, P. Wagner, T. Schaeffter, W. Samek. Deep learning for ECG analysis: benchmarks and insights from PTB-XL. *IEEE Journal of Biomedical and Health Informatics* 25(5):1519–1528, 2021. Code: [helme/ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking) (GPL-3.0), cloned by `setup.sh`.
- P. Wagner et al. PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data* 7:154, 2020.
- N. Strodthoff et al. PTB-XL+, a comprehensive electrocardiographic feature dataset. *Scientific Data* 10:279, 2023.
- T. Mehari, N. Strodthoff. ptbxl_feature_benchmark v1.0.0. Zenodo, 2023, doi:[10.5281/zenodo.7817567](https://doi.org/10.5281/zenodo.7817567). It is not included and is only needed for the released Random Forest benchmark.
- A. L. Goldberger et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215–e220, 2000.

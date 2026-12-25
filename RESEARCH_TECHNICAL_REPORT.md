# Research Technical Report

## *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB‑XL* (Strodthoff et al., 2021) and its reproduction

**Scope.** A static investigation of:
- the benchmark paper
- the PTB‑XL dataset documentation
- the official code
- the independent reproduction (Singstad et al.) in this workspace

**What was not done.**
- No clinical data was downloaded.
- Nothing was installed.
- No model was trained.
- The original implementation was not modified.

The only computations were cheap CPU re-analyses of files the original authors committed under `output/exp0/`: stored labels, predictions and the checkpoint. These are tagged *Code-verified (artifact)* or *Derived*. They are **not** a reproduction.

**Evidence tags:** Published · Documented · Code-verified · Derived · Estimated · Interpretation · Requires execution. They are defined in [15_references.md](docs/research/15_references.md#evidence-categories).

---

## 1. The research in one page

**Problem.** ECG deep-learning results were not comparable, because of small private datasets and ad-hoc evaluation. PTB‑XL is a large open dataset with predefined patient-wise folds. The paper turns it into a benchmark [Published §I].

**Design.**

| Element | Choice |
|---|---|
| Independent variables | Model architecture × label granularity (6 tasks) |
| Dependent variable | Macro AUROC on fold 10 |
| Controlled | Data, 100 Hz input, patient-wise split (folds 1–8 / 9 / 10), one global standardizer fit on train, one shared training recipe |
| Baselines | Naive (prevalence, AUC 0.5) and Wavelet+NN (handcrafted features) |

See [01_research_overview.md](docs/research/01_research_overview.md).

```text
WFDB 100 Hz (N,1000,12) ─▶ SCP codes → task labels → multi-hot (N,C)
  ─▶ split by strat_fold ─▶ global z-score (train stats) ─▶ random 2.5 s crops (train)
  ─▶ CNN/RNN + concat-pool head ─▶ BCE-with-logits, AdamW, one-cycle, 50 epochs
  ─▶ predict: 7 windows → sigmoid → max ─▶ macro AUC + bootstrap interval ─▶ leaderboard
```

**Headline results** (macro AUC, arXiv Table II) [Published]:

| Task | Best single model | Top-group range | Weakest deep model | Wavelet+NN |
|---|---|---|---|---|
| all (71 labels) | inception1d / xresnet1d101 0.925 | 0.918–0.925 | lstm 0.907 | 0.849 |
| diagnostic (44) | xresnet1d101 0.937 | 0.926–0.937 | fcn 0.926 | 0.855 |
| subdiagnostic (23/24) | inception1d 0.930 | 0.923–0.930 | lstm_bidir 0.923 | 0.859 |
| superdiagnostic (5) | resnet1d_wang 0.930 | 0.921–0.930 | inception/bidir 0.921 | 0.874 |
| form (19) | inception1d 0.899 | 0.851–0.899 | lstm 0.851 | 0.757 |
| rhythm (12) | xresnet1d101 0.957 | 0.931–0.957 | fcn 0.931 | 0.890 |

The ensemble is best on every task, by 0.004–0.008. The independent reproduction matched 46 of 48 values within the original intervals [Published-repro].

**Supported conclusions:**
- End-to-end deep models beat the feature baseline by 0.05–0.14 AUC.
- A top group of CNNs (xresnet1d101, inception1d, resnet1d_wang) is consistently strong.
- RNNs lag on form statements.
- Transfer from PTB‑XL helps small target datasets.

**Not supported:**
- A strict ranking inside the top group.
- External generalization.
- Calibration or clinical readiness.

---

## 2. Most important findings

### 2.1 The evaluation statistics differ from how they are described
**Paper (App. A):** 1,000 bootstrap iterations and a 95% CI.

**Code:**
- **100** resamples (`reproduce_results.py:48`).
- **5th/95th percentiles**, i.e. a 90% interval (`scp_experiment.py:208-209`).
- Reported as ±max(upper−point, point−lower), **truncated** to 3 decimals (`utils.py:374-376`).
- Upstream `evaluate()` defaults to *no* bootstrapping.
- Resampling is by record, not by patient.
- There is no paired test.

I re-scored the stored exp0 predictions with the stored bootstrap indices and reproduced `te_results.csv` exactly (0.92544, interval [0.91852, 0.93148]). The true 95% percentile interval is about 15% wider [Code-verified + Derived]. See [10_model_evaluation.md §10.5](docs/research/10_model_evaluation.md#105-statistical-evaluation).

### 2.2 Training randomness is as large as many model differences
No seeds are set anywhere except ICBEB fold creation. The reproduction's 3 repeated runs vary by up to 0.008 AUC on `all` and up to 0.021 on `form` (resnet1d_wang). That is as large as many gaps in the published leaderboard [Published-repro; Code-verified]. Conclusion: rankings inside the top group are not established. See [10 §10.5](docs/research/10_model_evaluation.md#run-to-run-variation-reproduction-3-independent-trainings).

### 2.3 High AUC does not mean good classification or calibration
For the authors' stored xresnet1d101 (`all` task) [Derived]:

| Measure | Value |
|---|---|
| Macro AUC | 0.925 |
| Micro AUC | 0.978 |
| Macro AUPRC | **0.371** |
| Macro sensitivity at 0.5 threshold | **0.26** |
| Exact-match accuracy | 0.37 |

Probabilities are overconfident above 0.5: predicted 0.75 corresponds to 0.57 observed. Max-aggregation over 7 windows inflates scores. 14 of 71 classes have ≤ 3 test positives; for example TAB_ has AUC 0.48 on 3 positives. See [10 §10.4, §10.8–10.9](docs/research/10_model_evaluation.md).

### 2.4 Several preprocessing choices drive results
- **Single global z-score.** One scalar μ = −0.00078 mV and σ = 0.239 mV, fit on train only, so there is no leakage. It preserves inter-lead amplitude ratios.
- **No filtering.** Raw signals go straight to the networks.
- **2.5 s random crops** are the only augmentation.
- **7-window max-aggregation** at test time.
- **No rare-label exclusion**, because `min_samples=0`.
- **Annotation likelihood ignored.** "Unlikely" statements are positives.
- **No class weighting.**

See [04_preprocessing.md](docs/research/04_preprocessing.md) and [05_label_construction.md](docs/research/05_label_construction.md).

### 2.5 Dataset version and environment are the main reproducibility traps
**Data version.** The paper and the stored artifacts use **v1.0.1** (21,837 records = 17,441 + 2,193 + 2,203, Code-verified). PhysioNet now serves **v1.0.3** (21,799 records; 38 duplicates removed; some labels changed; folds 9–10 affected). The reproduction downloads v1.0.3 but cites the v1.0.1 numbers.

**Folder-name check.** `load_dataset` only accepts a folder literally named `…-1.0.1` (`utils.py:117`). Neither `get_datasets.sh` (`data/ptbxl/`) nor the Colab notebook (`…-1.0.3/`) satisfies it, so loading fails with `UnboundLocalError` unless you add a symlink [Code-verified].

**Environment.** fastai 1.0.61 needs torch 1.x; Colab now runs Python 3.12. A faithful micromamba environment plan is given in [02_environment.md](docs/research/02_environment.md).

### 2.6 Implementation discrepancies

All are Code-verified. Their effects **Require execution**.

| # | Discrepancy | Location |
|---|---|---|
| 1 | Bootstrap: 100 resamples / 90% interval vs. the paper's 1,000 / 95% | `reproduce_results.py:48`, `scp_experiment.py:208-209` |
| 2 | Fmax reported in arXiv v1 but removed from the code (2020‑08). The `early_stopping="fmax"` path is broken (`KeyError`). | `fastai_model.py:93-94` |
| 3 | `ICBEBE_table` uses `.ix`, which was removed in pandas 1.0. It fails even in the original environment (pandas 1.1.4). | `utils.py:425-426` |
| 4 | Bidirectional LSTM pooling takes the wrong "last state" slice | `rnn1d.py:21-22` |
| 5 | `weight_init` overwrites xresnet's zero-initialized residual BatchNorm | `fastai_model.py:227` |
| 6 | Wavelet: code uses db6; the paper text reportedly says db4. The "entropy" feature is near-constant. The checkpoint criterion changed from val-AUC to val-loss. | `wavelet.py` |
| 7 | This fork's ensemble averages 14 models (adds 7 TF Inception variants), not the paper's 7 | `reproduce_results.py:12-27`, `scp_experiment.py:136` |
| 8 | TF Inception LR scheduler divides the LR by 10 at epoch 0. "wbce" is actually focal loss. | `your_model.py:18-19, 115-119` |
| 9 | Validation fold is unused for deep-model selection (last epoch used). `lr_find` runs but does not set the LR. | `fastai_model.py:235-236` |
| 10 | Reproduction states 40 diagnostic and 70 "all" classes; the code gives 44 and 71 | `content.tex:92` vs. `mlb.pkl` |
| 11 | Stored `standard_scaler.pkl` was fit on 500 Hz data (n = 17,441 × 5,000 × 12) | `output/exp0/data/` |

### 2.7 Most "insight" experiments are not in the repository
**Present:** transfer-learning mechanics and ICBEB from scratch.

**Absent:**
- age and sex prediction
- signal quality
- hierarchical propagation
- hidden stratification
- the uncertainty ensemble
- LRP interpretability
- the 500 Hz and random-split configurations
- the transfer-learning size sweep

The reproduction added a noise-robustness study and a task-tuned TF InceptionTime. The tuned model did not beat the untuned originals; it was worse on form (0.840 vs 0.899). See [11_additional_experiments.md](docs/research/11_additional_experiments.md).

### 2.8 Architectures and cost
Parameter counts at C = 71 [Derived; xresnet Code-verified from the checkpoint]:

| Model | Parameters |
|---|---|
| fcn_wang | 0.32 M |
| resnet1d_wang | 0.48 M |
| inception1d | 0.52 M |
| lstm | 0.91 M |
| lstm_bidir | 2.34 M |
| **xresnet1d101** | **3.65 M** |
| Wavelet+NN | 0.12 M |

A 0.48 M-parameter ResNet ties the 3.65 M xresnet on superdiagnostic. Everything fits easily on a T4. The full original benchmark is estimated at 3–8 h on a T4, plus 5–12 h if this fork's TF models are left in [Estimated]. See [07_model_architectures.md](docs/research/07_model_architectures.md) and [09_computational_resources.md](docs/research/09_computational_resources.md).

---

## 3. What can and cannot be known before running anything

| Component | Status |
|---|---|
| Variables, label construction, preprocessing, split logic, architectures, hyperparameters, metrics | Established from code and documents |
| Published results | Extracted (arXiv v1; the JBHI intervals may differ) |
| Stored-model per-class performance, calibration, thresholds (exp0, v1.0.1) | Derived from committed predictions |
| v1.0.3 per-task sample counts and patient separation | **Requires execution** ([06 §6.5](docs/research/06_data_partitioning.md#65-verification-code-to-run-after-downloading-the-data) has the scripts) |
| Runtime, memory, environment compatibility on modern Colab | **Requires execution** |
| Whether the code-level discrepancies change results | **Requires execution** |

## 4. Recommended path

1. Read [01](docs/research/01_research_overview.md) → [05](docs/research/05_label_construction.md) to understand the data and targets.
2. Read [10](docs/research/10_model_evaluation.md); it is the most important chapter.
3. Do **E0/E4** in [14](docs/research/14_research_opportunities.md) on the stored predictions. These are CPU-only statistical re-analyses.
4. Follow the 10-stage Colab plan in [13](docs/research/13_reproduction_guide.md). Calibrate the time and memory estimates at Stage 7.
5. Run your first controlled experiment, E1 (aggregation and calibration) or E2 (window length), with ≥ 3 seeds and paired bootstrap comparisons, recorded as in [12 §12.3](docs/research/12_experiment_management.md#123-keeping-a-reproducible-record-of-your-own-experiments).

## 5. Document index

| # | Document | Contents |
|---|---|---|
| 01 | [Research overview](docs/research/01_research_overview.md) | Objectives, RQs, variables, workflow diagram, code map |
| 02 | [Environment](docs/research/02_environment.md) | Dependency table, seeds, dataset-version trap, Colab plan |
| 03 | [Clinical data](docs/research/03_clinical_data.md) | Dataset facts, 28-column data dictionary, variable roles, published statistics |
| 04 | [Preprocessing](docs/research/04_preprocessing.md) | Every operation traced with shapes, leakage audit, illustrative trace |
| 05 | [Label construction](docs/research/05_label_construction.md) | SCP codes → 6 tasks, multi-label rationale, label order, task table |
| 06 | [Data partitioning](docs/research/06_data_partitioning.md) | Patient-wise folds, split usage, verification scripts |
| 07 | [Model architectures](docs/research/07_model_architectures.md) | Layer-by-layer shapes, parameter counts, comparison |
| 08 | [Training](docs/research/08_training.md) | Hyperparameter table, training loop, fine-tuning, grid search, fairness |
| 09 | [Computational resources](docs/research/09_computational_resources.md) | Storage, RAM, GPU, time estimates, Colab feasibility |
| 10 | [Model evaluation](docs/research/10_model_evaluation.md) | Metrics, thresholds, bootstrap, published tables, per-class analysis |
| 11 | [Additional experiments](docs/research/11_additional_experiments.md) | Transfer, age/sex, quality, stratification, uncertainty, LRP, noise |
| 12 | [Experiment management](docs/research/12_experiment_management.md) | Config/registry/output layout, how-tos, reproducible records |
| 13 | [Reproduction guide](docs/research/13_reproduction_guide.md) | 10-stage Colab plan with code and checks |
| 14 | [Research opportunities](docs/research/14_research_opportunities.md) | Limitations audit, 8 focused experiments |
| 15 | [References](docs/research/15_references.md) | Sources, access notes, evidence tags, re-analysis method |

### Source access notes
- The *Scientific Data* article returned a login redirect, so the PhysioNet mirror was used.
- medRxiv returned 403, so the reproduction's LaTeX in `paper/source files/` was used.
- The arXiv PDF was unreadable, so the arXiv HTML (v1) was used; it has no page numbers.
- The published JBHI version was not accessed.

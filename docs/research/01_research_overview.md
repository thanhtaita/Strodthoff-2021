# 01 — Research Overview and Experimental Design

> Part of the [Research Technical Report](../../RESEARCH_TECHNICAL_REPORT.md). Evidence tags are defined in [15_references.md](15_references.md#evidence-categories).

## 1.1 What problem is being studied?

A 12‑lead electrocardiogram (ECG) records the heart's electrical activity from 12 viewpoints ("leads") for about 10 seconds. Cardiologists read it and write a report made of *statements*. Examples are "sinus rhythm", "anterior myocardial infarction" and "left ventricular hypertrophy". Automating that reading is a multi-label time-series classification problem.

The paper *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB‑XL* (Strodthoff, Wagner, Schaeffter, Samek; arXiv:2004.13701, published in IEEE JBHI 25(5):1519–1528, 2021) says the field had two bottlenecks:

1. Few large, open datasets.
2. No agreed benchmark tasks and evaluation procedure. Without them, numbers from different papers cannot be compared. [Published, §I]

The authors use the newly released PTB‑XL dataset, which comes with predefined patient-wise splits, to define those benchmarks and to report first baseline results. [Published, §I]

## 1.2 Research objectives

The paper lists no formal research questions. The objectives below are reconstructed from §I and the paper's structure.


| #   | Objective                                                                                                                                    | Where addressed           | Evidence               |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------- | ---------------------- |
| O1  | Define standardized benchmark tasks on PTB‑XL with a fixed split and metric                                                                  | §II, §III‑A, Table I      | Published              |
| O2  | Provide baseline performance of modern time-series classifiers (CNNs, ResNets, Inception, LSTMs, a feature-based baseline)                   | §III‑A, Table II          | Published              |
| O3  | Test whether PTB‑XL pretraining transfers to another dataset (ICBEB2018), especially with little target data                                 | §III‑B, Fig. 4, Table III | Published              |
| O4  | Show the breadth of tasks PTB‑XL supports: age regression, sex classification, signal-quality detection                                      | §III‑C/D, Tables IV–V     | Published              |
| O5  | Go beyond aggregate scores: hierarchical label consistency, hidden stratification, uncertainty versus annotator likelihood, interpretability | §IV, Figs. 5–8            | Published              |
| O6  | Release code, trained models and predictions so results are reproducible and extensible                                                      | §V, GitHub README         | Published / Documented |


The independent reproduction (Singstad et al.) restates the original claims as four. It tests only the first two: reproducibility, and ease of adding a new model. [Published, reproduction paper `paper/source files/content.tex` §2, lines 31–40]

## 1.3 Research questions and hypotheses

These are implicit in the paper. The wording below is an **[Interpretation]**.


| RQ                                                                           | Implicit hypothesis                                                                                                                  | Test used                                                         |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------- |
| RQ1: Which architecture family is best for 12‑lead ECG statement prediction? | Deep end-to-end models beat a handcrafted-feature baseline. Among deep models, CNNs (ResNet/Inception) are at least as good as RNNs. | Macro AUC on fold 10, with bootstrap intervals                    |
| RQ2: Does task granularity change the ranking?                               | Rankings are broadly stable across the 6 tasks. Form statements are hardest.                                                         | Same metric across 6 label sets                                   |
| RQ3: Does PTB‑XL pretraining help another dataset?                           | Pretraining helps most when target data is scarce.                                                                                   | AUC versus training-set size on ICBEB2018, pretrained vs. scratch |
| RQ4: Does model uncertainty track annotator uncertainty?                     | Ensemble spread is larger for statements annotated with lower likelihood.                                                            | Ensemble std grouped by likelihood bin                            |
| RQ5: Do aggregate scores hide failing subgroups?                             | Some classes, e.g. IVCD, have clinically distinct subgroups with very different performance.                                         | Clustering of outputs, per-cluster AUC                            |




## 1.4 Experimental tasks and variables



### Core benchmark (the part implemented in this repository)


| Element                  | Value                                                                                                                                                                                                                           | Evidence                                                                                       |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| **Independent variable** | Model architecture: `lstm`, `lstm_bidir`, `fcn_wang`, `resnet1d_wang`, `xresnet1d101`, `inception1d`, `Wavelet+NN`, plus `ensemble` and `naive`                                                                                 | Code-verified: `code/reproduce_results.py:12-27`                                               |
| **Second factor**        | Task, i.e. label set: `all`, `diagnostic`, `subdiagnostic`, `superdiagnostic`, `form`, `rhythm`                                                                                                                                 | Code-verified: `code/reproduce_results.py:33-40`                                               |
| **Dependent variable**   | Macro-averaged area under the receiver operating characteristic curve (macro AUC) on test fold 10                                                                                                                               | Code-verified: `code/utils/utils.py:35`                                                        |
| **Controlled variables** | Same data version, 100 Hz sampling, same patient-wise folds (1–8 train, 9 val, 10 test), same global standardization, same training recipe for all fastai models (except a lower learning rate for LSTMs), same evaluation code | Code-verified: `code/experiments/scp_experiment.py:15,50-60`; `code/configs/fastai_configs.py` |
| **Baselines**            | `naive`, which predicts training-set label prevalence for every record (AUC = 0.5 by construction), and `Wavelet+NN`, a classical feature-based pipeline                                                                        | Code-verified: `scp_experiment.py:73-85`; `code/models/wavelet.py`                             |


**Why the comparison is meaningful.** Every model sees the same records, the same split and the same preprocessing, and is scored by the same function. The ranking metric is threshold-free, so it does not depend on how each model's outputs are calibrated. The split is patient-wise, so no patient appears in both training and test. [Interpretation built on code-verified facts]

**What counts as success.** A model "wins" when it has the highest macro AUC point estimate. The authors treat models whose bootstrap intervals overlap the best model's interval as "compatible" with it. No formal significance test is used. [Published, App. A]

### Auxiliary experiments

The paper also reports transfer learning, age/sex prediction, signal quality, hidden stratification, uncertainty and interpretability. See [11_additional_experiments.md](11_additional_experiments.md). Most of these are **not** implemented in this repository. [Code-verified by absence]

## 1.5 End-to-end workflow

```mermaid
flowchart TD
    A["Data collection (PTB, 1989-1996)<br/>Schiller AG devices, 12-lead, 10 s, 500 Hz<br/>cardiologist reports -> SCP-ECG codes + likelihood"] --> B["PhysioNet release<br/>records100/ & records500/ (WFDB)<br/>ptbxl_database.csv, scp_statements.csv<br/>strat_fold 1..10 (patient-wise)"]
    B --> C["load_dataset()<br/>utils.py:116 -> wfdb.rdsamp per record<br/>X: (N,1000,12) float64 @100 Hz; cache raw100.npy"]
    B --> D["metadata: scp_codes parsed with ast.literal_eval"]
    D --> E["compute_label_aggregations(task)<br/>utils.py:171 -> map codes to task label set"]
    C --> F
    E --> F["select_data()<br/>utils.py:247 -> drop records w/o task label<br/>MultiLabelBinarizer -> Y: (N,C) multi-hot"]
    F --> G["split by strat_fold<br/>scp_experiment.py:50-57<br/>train<=8, val=9, test=10"]
    G --> H["preprocess_signals()<br/>utils.py:317 -> one global StandardScaler fit on TRAIN"]
    H --> I["perform(): per model<br/>fastai_model / WaveletModel / inception_time_model<br/>fit(X_train,y_train,X_val,y_val)"]
    I --> J["training: random 2.5 s crops, BCE-with-logits,<br/>AdamW (fastai), one-cycle LR, 50 epochs"]
    J --> K["predict(): sliding 2.5 s windows, stride 1.25 s<br/>sigmoid -> max over windows<br/>dump y_*_pred.npy"]
    K --> L["ensemble = mean of all model predictions<br/>naive = train prevalence"]
    L --> M["evaluate(): macro AUC on fold 10<br/>+ 100 bootstrap resamples -> 5th/95th pct<br/>te_results.csv"]
    M --> N["generate_ptbxl_summary_table()<br/>results_ptbxl.csv + markdown leaderboard"]
    N --> O["Interpretation: ranking, overlap of intervals,<br/>per-task difficulty"]
```





## 1.6 Source-code map


| Stage                         | File                                                                                                                                            | Key symbols                                                                                                                                                                                                                                                     |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Orchestration                 | `code/reproduce_results.py`                                                                                                                     | `main()`; lists of models and experiments                                                                                                                                                                                                                       |
| Experiment lifecycle          | `code/experiments/scp_experiment.py`                                                                                                            | `SCP_Experiment.__init__`, `prepare`, `perform`, `evaluate`                                                                                                                                                                                                     |
| Data, labels, metrics         | `code/utils/utils.py`                                                                                                                           | `load_dataset`, `load_raw_data_ptbxl`, `compute_label_aggregations`, `select_data`, `preprocess_signals`, `apply_standardizer`, `evaluate_experiment`, `challenge_metrics`, `get_appropriate_bootstrap_samples`, `generate_ptbxl_summary_table`, `ICBEBE_table` |
| Deep-model wrapper            | `code/models/fastai_model.py`                                                                                                                   | `fastai_model.fit/predict/_get_learner`, `metric_func`, `lr_find_plot`, `losses_plot`                                                                                                                                                                           |
| Data pipeline for deep models | `code/models/timeseries_utils.py`                                                                                                               | `TimeseriesDatasetCrops`, `ToTensor`, `aggregate_predictions`                                                                                                                                                                                                   |
| Architectures                 | `code/models/{basic_conv1d,resnet1d,xresnet1d,inception1d,rnn1d}.py`                                                                            | `fcn_wang`, `resnet1d_wang`, `xresnet1d101`, `inception1d`, `RNN1d`, `create_head1d`, `weight_init`                                                                                                                                                             |
| Feature baseline              | `code/models/wavelet.py`                                                                                                                        | `get_single_ecg_features`, `WaveletModel`                                                                                                                                                                                                                       |
| Reproduction's new model      | `code/models/your_model.py`, `code/configs/your_configs.py`                                                                                     | `inception_time_model`, `build_model`, `scheduler`                                                                                                                                                                                                              |
| Configs                       | `code/configs/fastai_configs.py`, `wavelet_configs.py`                                                                                          | `conf_fastai_*`, `conf_wavelet_standard_nn`                                                                                                                                                                                                                     |
| Fold construction (ICBEB)     | `code/utils/stratisfy.py`, `code/utils/convert_ICBEB.py`                                                                                        | `stratisfy_df`, `stratify`                                                                                                                                                                                                                                      |
| Notebooks                     | `PTB_XL_experiments.ipynb`, `Gridsearch.ipynb`, `make_gridsearch_file.ipynb`, `code/Finetuning-Example.ipynb`, `noise/explore_noise_data.ipynb` | Colab driver, grid search, finetuning demo, noise plots                                                                                                                                                                                                         |




## 1.7 What / How / Why / Evidence / Implications / Experimentation


| Dimension       | Answer                                                                                                                                                                                        |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| What            | A benchmark harness: 6 label sets × 7 models, one split, one metric                                                                                                                           |
| How             | `SCP_Experiment` runs prepare → perform → evaluate for each task, and writes predictions and results to disk                                                                                  |
| Why             | To make published ECG results comparable and reproducible [Published §I]                                                                                                                      |
| Evidence        | `code/reproduce_results.py`, `code/experiments/scp_experiment.py`; paper Table II                                                                                                             |
| Implications    | Conclusions hold only for this dataset, split, 100 Hz input and metric. External validity is not tested, apart from ICBEB transfer.                                                           |
| Experimentation | Change one factor at a time (architecture, crop length, sampling rate, normalization, loss) and keep everything else fixed. See [14_research_opportunities.md](14_research_opportunities.md). |



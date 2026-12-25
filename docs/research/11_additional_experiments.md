# 11 — Additional Research Experiments

> Paper sections and figures refer to arXiv:2004.13701v1. Figures are images and were not read numerically. Values quoted are those given in the text.
>
> Repository status:
> - ✅ implemented
> - ◐ partially implemented
> - ❌ not in this repository (Code-verified by searching `code/` and the notebooks)

## Summary

| Experiment | Paper location | In repo? |
|---|---|---|
| Transfer learning PTB‑XL → ICBEB2018 | §III‑B, Fig. 4 | ◐ Fine-tuning code (`fastai_model.py:238-283`) and `Finetuning-Example.ipynb` exist. The training-size sweep and pretrained ICBEB configs do not. ICBEB data host is gone. |
| ICBEB from scratch | §III‑B, Table III | ✅ `reproduce_results.py:57-63`. `ICBEBE_table` is broken (`.ix`). |
| Age regression | §III‑C, Table IV | ◐ Only the `nll_regression`/`mse` losses exist in `fastai_model.py:99-114,312-319`. No age targets or config. |
| Sex classification | §III‑C, Table V | ❌ |
| Signal quality | §III‑D | ❌ |
| Hierarchical consistency | §IV‑A, Fig. 5 | ❌ |
| Hidden stratification | §IV‑B, Figs. 5–6 | ❌ |
| Uncertainty vs. annotation likelihood | §IV‑C, Fig. 7 | ❌ No 10-seed ensemble code |
| Interpretability (ε-LRP) | §IV‑D, Fig. 8 | ❌ No LRP code. `cd_adaptiveconcatpool`/`attrib` hooks in `basic_conv1d.py:40-56` hint at attribution tooling that is not included. |
| Ensembling | §III‑A | ✅ Mean of predictions |
| 500 Hz / random split | App. B, Table VI | ◐ `sampling_frequency=500` and `folds_type` parameters exist. No config sets them, and `folds_type` is unused. |
| Noise robustness (reproduction) | Reproduction §4.2 | ✅ `prepare(add_noise=...)`. Plots in `noise/`. |
| New model + grid search (reproduction) | Reproduction §4.2 | ✅ `your_model.py`, `Gridsearch.ipynb`, `gridsearch/` |

---

## 11.1 Transfer learning (PTB‑XL → ICBEB2018)

| Dimension | Content |
|---|---|
| Research question | Do representations learned on PTB‑XL help a different 12‑lead dataset, especially when its labelled set is small? |
| Hypothesis | Pretraining helps most in the small-data regime, by analogy with ImageNet pretraining [Published §I] |
| Independent variable | Initialization (PTB‑XL `all`-task pretrained vs. random) × ICBEB training size (1/8 fold ≈ 85 samples up to 8 folds ≈ 5,500) |
| Dependent variable | Macro AUC on the ICBEB test fold |
| Controlled | Architecture (xresnet1d101), ICBEB split, preprocessing |
| Baseline | The same architecture trained from scratch on the same subset |
| Methodology | Replace the output layer. Gradual unfreezing (head first) then discriminative LRs, as described in [08](08_training.md#fine-tuning-branch-transfer-learning). |
| Evaluation | Macro AUC with error bars. Fig. 4 plots AUC against training size. |
| Results | At full size, pretrained and scratch are "compatible within error bars" (possibly slightly worse). At small sizes pretraining is clearly better. At 85 samples the fine-tuned AUC drops by "about 10%" relative to training on a 64× larger set [Published] |
| Implications | PTB‑XL can serve as an ECG "foundation" for small clinical datasets |
| Limitations | One target dataset; one architecture; numbers only in a figure; ICBEB was downsampled 500 → 100 Hz with `zoom` and no anti-aliasing |
| Reproducibility | ◐ The mechanism exists, but the size-sweep script does not, and ICBEB must come from Kaggle (CPSC2018). The fine-tuning branch hard-codes `.cuda()`. |

## 11.2 Age regression and sex classification

| Dimension | Content |
|---|---|
| Research question | Can demographics be predicted from the ECG alone? |
| Hypothesis | Yes, approaching Attia et al., who used ~750k ECGs, with only ~20k |
| IV / DV | Architecture / age MAE and R²; sex ACC and AUC; each reported for all, "healthy" (NORM-only) and non-healthy subsets |
| Results | Best age MAE ≈ 7.12 y (ensemble) and 7.16 (inception1d); R² ≈ 0.73. Healthy MAE 6.80 vs. non-healthy 7.37. Best sex AUC 0.928 (ensemble) and 0.920 (xresnet). Healthy AUC 0.962 vs. non-healthy 0.894 [Published Tables IV–V] |
| Controlled | Same split and pipeline; **mean** (not max) window aggregation |
| Limitations | No significance tests; "healthy" defined only by the NORM label; ages > 89 are coded 300 and need handling |
| Reproducibility | ❌ Targets, configs and loss wiring for age/sex are absent. The `nll_regression` loss exists. |

## 11.3 Signal-quality prediction

| Dimension | Content |
|---|---|
| Question | Can a model flag noisy or drifting recordings? |
| Target | Binary: any `static_noise`/`burst_noise`/`baseline_drift` annotation (≈22% positive) |
| Result | Mean AUC ≈ 0.81, lower than the statement tasks. The authors blame label noise and suggest pre-screening use [Published §III‑D]. |
| Limitations | Binary and noisy labels; annotation is per lead but the target is per record |
| Reproducibility | ❌ |

## 11.4 Hierarchical label consistency

| Dimension | Content |
|---|---|
| Question | Is it better to train on fine labels and aggregate, or to train on coarse labels directly? |
| Method | Propagate fine-level probabilities upward by summing the children, capped at 1 |
| Result | Coarse models are "largely compatible" with, or slightly inferior to, fine-level models plus propagation. Max vs. mean propagation had "only minor impact" [Published §IV‑A, Fig. 5]. |
| Reproducibility | ❌. Easy to add using `scp_statements.csv` and stored predictions. |

## 11.5 Hidden stratification

| Dimension | Content |
|---|---|
| Research question | Does a class contain clinically distinct subgroups with very different performance? |
| Hypothesis | Weakly performing classes mix subpopulations |
| Methodology | Cluster the model's output probabilities for the samples of a class, then compute AUC per cluster |
| Result | IVCD: overall AUC 0.74. Cluster 1 (mostly co-labelled NORM) 0.59; cluster 2 (mostly not NORM) 0.91. Other weak classes discussed: NST_, LAO/LAE [Published §IV‑B, Figs. 5–6]. |
| Implication | Some labels may be inconsistent annotations, e.g. "normal ECG" together with "IVCD". Aggregate metrics hide this. |
| Limitations | Exploratory; one model; labels are annotations, not ground truth |
| Reproducibility | ❌. The stored exp0 predictions are enough to begin (IVCD has 79 test positives; stored AUC 0.738 matches the paper's 0.74 [Derived]). |

## 11.6 Model uncertainty vs. annotation likelihood

| Dimension | Content |
|---|---|
| Question | Is the model less certain where cardiologists were less certain? |
| Independent variable | Annotated likelihood bin (15, 35, 50, 80, 100) |
| Dependent variable | Predictive uncertainty: SD across a deep ensemble of 10 models with different random initializations (Lakshminarayanan et al., without the adversarial-training step) |
| Result | Monotonic relation, except for likelihood 100, which has many high-uncertainty outliers. The authors suggest annotator overconfidence. No correlation coefficient is given [Published §IV‑C, Fig. 7]. |
| Limitations | Qualitative; one architecture; the likelihood comes from keyword extraction |
| Reproducibility | ❌. Costs 10× training. |

## 11.7 Interpretability (ε-LRP)

| Dimension | Content |
|---|---|
| Question | Do models attend to physiologically meaningful signal parts? |
| Method | Layer-wise relevance propagation, ε rule (ε = 0.1), on a ResNet |
| Result | PVC: relevance concentrates on the extrasystole across all leads. PACE: relevance aligns with pacemaker spikes before each QRS [Published §IV‑D, Fig. 8]. |
| Limitations | Two hand-picked examples, no quantitative evaluation. Pacemaker spikes are partly lost at 100 Hz. |
| Reproducibility | ❌. Could be replicated with Captum (Integrated Gradients, LRP) on the stored exp0 model. |

## 11.8 Ensembling
Unweighted mean of all models' probabilities. It is best on every task by 0.004–0.008, but usually within error bars. The authors call it "only supposed to serve as rough orientation" [Published]. Implemented, but note the inclusion caveat in this fork (14 models; see [07](07_model_architectures.md#ensemble-and-naive)).

## 11.9 Noise robustness (reproduction study)

| Dimension | Content |
|---|---|
| Question | How does AUC degrade when Gaussian noise is added to test ECGs? |
| IV | Noise SD k·σ_test with k ∈ {0, 0.1, 0.5, 1.0}. Noise is added **after** standardization, with σ the SD of the standardized test set (≈1) (`scp_experiment.py:64-66`). The reproduction paper describes "upper and lower boundaries", but the code uses `np.random.normal`, i.e. unbounded Gaussian noise. |
| DV | Macro AUC per task |
| Controlled | Trained models; training data is clean (distribution shift only at test time) |
| Results (`all`) | k = 0 / 0.1 / 0.5 / 1.0: xresnet1d101 .922 / .924 / .895 / .821; inception1d .926 / .921 / .861 / .783; lstm_bidir .914 / .915 / .873 / .842; Wavelet+NN .844 / .732 / .574 / .530; ensemble .926 / .927 / .901 / .844 [Code-verified CSVs `noise/results_ptbxl_*.csv`] |
| Interpretation | CNNs and RNNs barely change at 0.1σ. All degrade by 0.5σ. lstm_bidir is the most robust at 1σ on several tasks. Wavelet features collapse at 0.1σ. The authors speculate that conv layers act as learned filters [Published-repro]. |
| Limitations | One seed; white noise is not the realistic ECG noise of baseline wander, EMG and powerline; no training-time augmentation tested. `reproduce_results.py` calls `prepare()` without noise, so the call has to be edited for each level. |
| Reproducibility | ✅ code, ◐ procedure. Noise is unseeded. |

## 11.10 New model + grid search (reproduction study)
See [07](07_model_architectures.md#reproductions-tf-inception-time-codemodelsyour_modelpy) and [08 §8.5](08_training.md#85-grid-search-reproduction-only).

**Outcome:** the task-tuned TF Inception matched but did not exceed the untuned original models, and it was clearly worse on form (0.840 vs 0.899).

**Lesson:** a fixed, sensible recipe is a strong baseline. Small-subset grid searches transfer imperfectly to full-data training.

## 11.11 Experiments described but not fully implemented

Age, sex, signal quality, hierarchical propagation, hidden stratification, the uncertainty ensemble, LRP interpretability, the transfer-learning size sweep, 500 Hz configs, the random-split comparison and the `F_max` metric. These are the natural targets for your own replication work (see [14](14_research_opportunities.md)).

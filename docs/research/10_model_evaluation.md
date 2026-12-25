# 10 — Model Evaluation and Comparison

> This chapter separates three kinds of evidence:
>
> - **(a) published results**, copied from the papers
> - **(b) code behaviour**, i.e. what the evaluation code actually computes
> - **(c) re-analysis of stored artifacts.** The original authors committed test predictions of `fastai_xresnet1d101` for the `all` task (v1.0.1). These were re-scored here on CPU with numpy. This is **not** a reproduction, because no model was trained; it only re-scores predictions that already exist in the repository.

## 10.1 Metrics inventory


| Metric                                       | Implemented in code?                                                                                        | Reported where                                       | Role                         |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- | ---------------------------- |
| Macro AUROC                                  | **Yes**, `roc_auc_score(..., average='macro')`, `code/utils/utils.py:35`                                    | Paper Tables II, III, VI; README; reproduction       | **Primary benchmark metric** |
| Fmax (sample-centric, CAFA-style)            | **Removed** in upstream commit `6f566dc` (2020‑08‑19); still referenced by `fastai_model.py:93-94` (broken) | arXiv v1 Table II, Table III                         | Secondary in arXiv v1        |
| F_β (β=2), macro, sample-weighted            | Yes, `challenge_metrics`, `utils.py:40-66`; ICBEB only                                                      | Table III                                            | Threshold-based ICBEB metric |
| G_β (β=2), macro, sample-weighted            | Yes, same function                                                                                          | Table III                                            | Threshold-based ICBEB metric |
| AUPRC / average precision                    | **No** (only a TF monitoring metric `AUC(curve='PR')` in `your_model.py:104-110`)                           | —                                                    | —                            |
| Accuracy, precision, recall, specificity, F1 | **No** (TF `BinaryAccuracy` for monitoring only)                                                            | Sex classification ACC in Table V (code not in repo) | —                            |
| Calibration (Brier, ECE, reliability)        | **No**                                                                                                      | —                                                    | —                            |
| MAE, R² (age)                                | No (not in repo)                                                                                            | Table IV                                             | Auxiliary task               |




## 10.2 Metric explanations

Notation: for one label, y ∈ {0,1} is the truth and s ∈ [0,1] is the model score. TP, FP, TN and FN are counted at a threshold t.

### AUROC: area under the ROC curve

1. **Measures** ranking quality: the probability that a randomly chosen positive record scores higher than a randomly chosen negative one.
2. **Definition:** AUC = P(s⁺ > s⁻) + ½·P(s⁺ = s⁻). Equivalently, the area under the curve of TPR = TP/(TP+FN) against FPR = FP/(FP+TN) over all thresholds.
3. **Inputs:** labels and continuous scores per class.
4. **Code:** `sklearn.metrics.roc_auc_score(y_true, y_pred, average='macro')` (`utils.py:35`). It raises an error if a class has no positives, which is why bootstrap samples must contain every class (`utils.py:68-76`).
5. **Threshold-dependent?** No.
6. **Why appropriate here:** models output uncalibrated, max-aggregated scores, and AUC ignores scale. It also needs no threshold choice, so it is a "fair" benchmark across models.
7. **Limitations:** says nothing about calibration or any operating point; it can look excellent while precision is poor for rare classes.
8. **Class imbalance:** AUC is insensitive to prevalence. With 1 positive among 2,203 test records, AUC still ranges 0–1, but it is decided by where *one* record ranks, which makes it extremely noisy.
9. **Interpretation:** 1.0 is perfect ranking and 0.5 is random (the naive model). Below 0.5 means systematically inverted.
10. **Fails to capture:** false-alarm burden, decision usefulness, probability correctness.

**Worked example.** One label, 5 records:


| record | y   | score |
| ------ | --- | ----- |
| a      | 1   | 0.9   |
| b      | 1   | 0.4   |
| c      | 0   | 0.7   |
| d      | 0   | 0.2   |
| e      | 0   | 0.1   |


There are 2 × 3 = 6 positive–negative pairs. The positive wins in (a,c), (a,d), (a,e), (b,d) and (b,e); it loses in (b,c). AUC = 5/6 = **0.833**.

### AUPRC / average precision (AP)

- **Measures** how precise the model is across recall levels. It focuses on the positive class.
- **Definition:** AP = Σₖ (Rₖ − Rₖ₋₁)·Pₖ over the ranked list, where P = TP/(TP+FP) and R = TP/(TP+FN).
- **Threshold-free.** Its baseline equals prevalence, so it is very sensitive to imbalance, which is the point of using it.
- **Example:** with the same 5 records, the ranking is a(1), c(0), b(1). Precision at a = 1/1 and at b = 2/3, so AP = (1 + 0.667)/2 = **0.833**. Here AP and AUC happen to agree; for a 1% prevalence label they diverge sharply.
- **Not implemented** in the benchmark. It is computed below from the stored predictions.



### Accuracy, precision, recall (sensitivity), specificity, F1

All of these require a threshold t:

- Accuracy = (TP+TN)/N
- Precision (PPV) = TP/(TP+FP)
- Recall = sensitivity = TPR = TP/(TP+FN)
- Specificity = TN/(TN+FP)
- F1 = 2TP/(2TP+FP+FN)

Accuracy is misleading under imbalance: predicting "absent" for a 0.1%-prevalence label gives 99.9% accuracy. **Exact-match (subset) accuracy** for multi-label data requires every one of the C labels to be correct. None of these is part of the benchmark.

**Example** at t = 0.5 with the 5 records: predicted positives are a and c, so TP = 1, FP = 1, FN = 1, TN = 2. Precision 0.5, recall 0.5, specificity 0.667, F1 0.5, accuracy 0.6.

### F_β and G_β (ICBEB, PhysioNet/CinC 2020 style)

- Code (`utils.py:40-66`):
  - F_β = (1+β²)TP / ((1+β²)TP + FP + β²FN)
  - G_β = TP / (TP + FP + β·FN)
  - with β = 2, which penalizes false negatives more, i.e. favours recall
- Counts are **sample-weighted**: each record contributes 1/(its number of true labels), so multi-label records do not dominate. The per-class values are then macro-averaged.
- **Example:** TP = 8, FP = 4, FN = 2 (unweighted) gives F₂ = 5·8/(5·8 + 4 + 4·2) = 40/52 = **0.769** and G₂ = 8/(8 + 4 + 2·2) = 8/16 = **0.500**.



### Fmax (arXiv v1)

Sample-centric: for each threshold t, compute precision and recall *per record* (over its labels), average them over records, then F = 2PR/(P+R). Fmax is the maximum over t. The arXiv text says the threshold is "optimized on the respective test set" [Published §II‑C]. That makes Fmax optimistically biased. It was later removed from the code (commit message: "removed sample centric metric Fmax, now inline with publication"), and the README leaderboard reports AUC only.

### Calibration

- Calibration asks whether a score of 0.7 means a 70% chance.
- Brier score = mean (s − y)².
- Expected calibration error (ECE) = Σ_bins (n_b/N)·|mean s − observed frequency|.
- Not implemented. It matters a great deal here because max-aggregation over windows inflates scores. See §10.8.



## 10.3 Averaging schemes


| Scheme       | How                                                    | Used in this project?                                                                                                                                     |
| ------------ | ------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Per-class    | One value per label                                    | Not reported in the paper tables; computed in §10.9                                                                                                       |
| **Macro**    | Unweighted mean over labels                            | **Yes, the benchmark metric** (`average='macro'`). Every class counts equally, including those with 1–3 test positives.                                   |
| Micro        | Pool all (record, label) pairs into one binary problem | No. For the stored xresnet1d101: **micro AUC 0.978 vs. macro 0.925** [Derived from stored predictions]. Micro is dominated by frequent labels (SR, NORM). |
| Weighted     | Mean over labels weighted by support                   | No                                                                                                                                                        |
| Sample-based | Per-record metric, then mean                           | Fmax (arXiv v1); sample-weighting inside F_β/G_β                                                                                                          |




## 10.4 From outputs to predictions: thresholds


| Step                   | Implementation                                                                                                                                                                                                                                                             |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Logits → probabilities | Sigmoid per label. fastai's `get_preds` maps the loss `binary_cross_entropy_with_logits` to `torch.sigmoid` [fastai v1 behaviour]. The stored predictions lie in [0,1] [Code-verified artifact]. Keras models use a sigmoid output layer.                                  |
| Window → record        | Element-wise max over 7 windows (`fastai_model.py:299`)                                                                                                                                                                                                                    |
| Probabilities → binary | **PTB‑XL benchmark: never** (AUC needs no threshold). ICBEB: per-label thresholds.                                                                                                                                                                                         |
| ICBEB thresholds       | For each label separately: scan 100 thresholds in [0,1] and choose the one that maximizes G_β on **training-set** predictions (`find_optimal_cutoff_thresholds_for_Gbeta`, `utils.py:90-98`; called at `scp_experiment.py:183-187`). These are label-specific, not global. |
| Fallback               | If no label exceeds its threshold for a record, the argmax label is set to 1 (`apply_thresholds`, `utils.py:100-112`), so every record gets at least one diagnosis                                                                                                         |
| Fmax (arXiv)           | One global threshold chosen on the test set                                                                                                                                                                                                                                |


**Threshold trade-off from the stored predictions** (xresnet1d101, `all`, fold 10, macro over 71 labels) [Derived]:


| Global threshold | Macro sensitivity | Macro specificity | Macro precision | Macro F1 | Micro F1 | Exact-match accuracy |
| ---------------- | ----------------- | ----------------- | --------------- | -------- | -------- | -------------------- |
| 0.5              | 0.262             | 0.984             | 0.384           | 0.278    | 0.724    | 0.374                |
| 0.3              | 0.348             | 0.974             | 0.315           | 0.313    | 0.703    | 0.324                |
| 0.1              | 0.533             | 0.941             | 0.227           | 0.303    | 0.573    | 0.176                |


A model with macro AUC 0.925 detects only about a quarter of positives per label at the conventional 0.5 cut-off. **High AUC does not mean good classification at a fixed threshold.** Label-specific thresholds chosen on validation data would be needed for any clinical use.

## 10.5 Statistical evaluation


| Aspect               | Paper (arXiv v1, App. A)                                                           | Code (this repo and upstream)                                                                                                                                                                                                 |
| -------------------- | ---------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Method               | Empirical bootstrap on the test set                                                | `get_appropriate_bootstrap_samples` (`utils.py:68-76`)                                                                                                                                                                        |
| Iterations           | **1,000**                                                                          | **100** (`n_bootstraping_samples=100`, `reproduce_results.py:48`; upstream default is also 100, and upstream `evaluate()` defaults to `bootstrap_eval=False`, i.e. no CI at all)                                              |
| Sample size          | —                                                                                  | n = test size, drawn with replacement                                                                                                                                                                                         |
| Resampling unit      | —                                                                                  | **Record**, not patient. Fold 10 contains patients with several ECGs, so the intervals are probably slightly too narrow [Interpretation].                                                                                     |
| Degenerate samples   | Discarded if a class lacks positives                                               | Same: rejection loop `while True` until each class has ≥ 1 positive. This conditions the bootstrap distribution. For classes with 1–2 positives, many draws are rejected and the retained draws over-represent those records. |
| Interval             | "95% CI"                                                                           | **5th and 95th percentiles, i.e. a 90% interval** (`scp_experiment.py:208-209`)                                                                                                                                               |
| Reported number      | "0.743(09)" = 0.743 ± 0.009                                                        | Point estimate on the full test set; uncertainty = max(upper − point, point − lower), **truncated** (not rounded) to 3 decimals (`utils.py:374-376`, `int(unc1*1000)`)                                                        |
| Significance testing | None. Overlapping intervals are treated as "compatible within error bars".         | None                                                                                                                                                                                                                          |
| Multiple runs        | Single training run per model. Uncertainty from 10-model ensembles only for §IV‑C. | Single run. The reproduction repeated 3×.                                                                                                                                                                                     |


**Check against the stored artifact** [Code-verified]: re-scoring the stored exp0 predictions with the stored bootstrap indices (100 × 2,203) reproduces `te_results.csv` exactly: point 0.92544, lower 0.91852 (5th pct), upper 0.93148 (95th pct). The true 2.5/97.5 percentiles of the same resamples are 0.91804 and 0.93338, about 15% wider.

**Version note.**

- The arXiv v1 Table II intervals differ from the README leaderboard intervals, although the point estimates are identical (e.g. lstm `all`: .907(10) on arXiv vs 0.907(08) in the README).
- This is consistent with the 2020‑08 commit "updated bootstrapping…now inline with publication". The published JBHI version may therefore report the README-style intervals.
- The JBHI full text was not accessed; verify against the published PDF.



### Run-to-run variation (reproduction, 3 independent trainings) [Published-repro appendix]


| Model         | `all`: run1 / run2 / run3 (range) | `form`: run1 / run2 / run3 (range) | `rhythm`: range   |
| ------------- | --------------------------------- | ---------------------------------- | ----------------- |
| inception1d   | .927 / .925 / .926 (0.002)        | .892 / .886 / .895 (0.009)         | .947–.960 (0.013) |
| xresnet1d101  | .928 / .926 / .922 (0.006)        | .891 / .902 / .901 (0.011)         | .957–.961 (0.004) |
| resnet1d_wang | .918 / .916 / .924 (0.008)        | .881 / .860 / .879 (0.021)         | .941–.946 (0.005) |
| fcn_wang      | .914 / .916 / .910 (0.006)        | .876 / .872 / .856 (0.020)         | .925–.932 (0.007) |
| lstm          | .907 / .907 / .904 (0.003)        | .853 / .851 / .842 (0.011)         | .948–.952 (0.004) |
| lstm_bidir    | .917 / .915 / .914 (0.003)        | .850 / .856 / .862 (0.012)         | .945–.953 (0.008) |
| Wavelet+NN    | .834 / .834 / .844 (0.010)        | .763 / .779 / .752 (0.027)         | .876–.883 (0.007) |


The bootstrap interval captures only **test-sampling** uncertainty. **Training** randomness (initialization, crops, shuffling) adds a comparable amount: up to 0.02 on `form`. A between-model difference is scientifically meaningful only if it survives both.

Recommended practice, not done by the authors:

- several seeds per model (≥ 5)
- a **paired** bootstrap of the *difference* in macro AUC on shared resamples (the code already shares indices across models)
- DeLong tests for individual labels
- patient-level (cluster) resampling
- correction for multiple comparisons when ranking many models



## 10.6 Published benchmark results



### PTB‑XL macro AUC, arXiv v1 Table II [Published]

The point estimates match the README leaderboard. Intervals (±, ×10⁻³) are from arXiv v1.


| Model         | all          | diagnostic   | subdiagnostic | superdiagnostic | form         | rhythm       |
| ------------- | ------------ | ------------ | ------------- | --------------- | ------------ | ------------ |
| lstm          | .907(10)     | .927(09)     | .928(10)      | .927(05)        | .851(19)     | .953(10)     |
| inception1d   | **.925**(08) | .931(10)     | **.930**(10)  | .921(06)        | **.899**(21) | .953(11)     |
| lstm_bidir    | .914(09)     | .932(08)     | .923(12)      | .921(06)        | .876(18)     | .949(11)     |
| resnet1d_wang | .919(08)     | .936(08)     | .928(10)      | **.930**(06)    | .880(19)     | .946(10)     |
| fcn_wang      | .918(08)     | .926(11)     | .927(11)      | .925(06)        | .869(15)     | .931(09)     |
| xresnet1d101  | **.925**(08) | **.937**(08) | .929(13)      | .928(06)        | .896(12)     | **.957**(15) |
| Wavelet+NN    | .849(13)     | .855(16)     | .859(17)      | .874(08)        | .757(32)     | .890(25)     |
| ensemble      | .929(08)     | .939(09)     | .933(12)      | .934(05)        | .907(14)     | .965(07)     |
| naive         | .500         | .500         | .500          | .500            | .500         | .500         |


```mermaid
xychart-beta
    title "Macro AUC, task 'all' (arXiv v1 Table II)"
    x-axis [lstm, lstm_bidir, fcn, resnet_wang, inception, xresnet101, ensemble, wavelet]
    y-axis "macro AUC" 0.84 --> 0.94
    bar [0.907, 0.914, 0.918, 0.919, 0.925, 0.925, 0.929, 0.849]
```





### Reproduction (mean of 3 runs; v1.0.3 data per notebook) [Published-repro Table 1]


| Model         | all   | diag  | subdiag | superdiag | form  | rhythm |
| ------------- | ----- | ----- | ------- | --------- | ----- | ------ |
| inception1d   | 0.926 | 0.930 | 0.930   | 0.918     | 0.891 | 0.953  |
| xresnet1d101  | 0.925 | 0.934 | 0.926   | 0.929     | 0.898 | 0.959  |
| resnet1d_wang | 0.919 | 0.932 | 0.932   | 0.929     | 0.873 | 0.943  |
| fcn_wang      | 0.913 | 0.927 | 0.922   | 0.926     | 0.868 | 0.928  |
| lstm          | 0.906 | 0.926 | 0.928   | 0.927     | 0.849 | 0.950  |
| lstm_bidir    | 0.915 | 0.929 | 0.924   | 0.924     | 0.856 | 0.949  |
| Wavelet+NN    | 0.837 | 0.834 | 0.847   | 0.871     | 0.765 | 0.879  |
| ensemble      | 0.927 | 0.937 | 0.935   | 0.934     | 0.901 | 0.966  |


The reproduction reports 46 of 48 values inside the original intervals. The two outside are lstm_bidir/form and Wavelet+NN/diagnostic.

Caveats on that comparison:

- the "95% CI" it compares against is really a 90% percentile interval (or ±max deviation)
- the data version differs (v1.0.3 vs v1.0.1)
- its ensemble may include extra TF models (see [07](07_model_architectures.md#ensemble-and-naive))

TF Inception (reproduction, tuned per task): all 0.926(08), diagnostic 0.929(09), subdiagnostic 0.927(08), superdiagnostic 0.922(06), form 0.840(11), rhythm 0.923(32) [Published-repro Table 3].

### ICBEB2018 (arXiv v1 Table III)


| Model         | AUC   | F_β=2 | G_β=2 |
| ------------- | ----- | ----- | ----- |
| xresnet1d101  | 0.974 | 0.819 | 0.602 |
| resnet1d_wang | 0.969 | 0.803 | 0.586 |
| lstm          | 0.964 | 0.790 | 0.561 |
| inception1d   | 0.963 | 0.807 | 0.594 |
| lstm_bidir    | 0.959 | 0.796 | 0.573 |
| fcn_wang      | 0.957 | 0.787 | 0.563 |
| Wavelet+NN    | 0.905 | 0.665 | 0.405 |
| ensemble      | 0.975 | 0.819 | 0.608 |




## 10.7 Task-by-task interpretation

Comparisons use arXiv point estimates. "Compatible" means the intervals overlap, the paper's own criterion.


| Task                  | Best single model                 | Gap to the weakest deep model | Supported?                                                                                                       | Notes                                                                      |
| --------------------- | --------------------------------- | ----------------------------- | ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| all (71)              | inception1d = xresnet1d101 (.925) | .018 (lstm .907)              | Best vs lstm: gap > 2× the interval half-widths, so likely real. inception vs xresnet vs resnet/fcn: compatible. | Rare classes dominate the noise                                            |
| diagnostic (44)       | xresnet1d101 (.937)               | .011 (fcn .926)               | All deep models compatible                                                                                       | —                                                                          |
| subdiagnostic (23/24) | inception1d (.930)                | .007                          | All compatible                                                                                                   | —                                                                          |
| superdiagnostic (5)   | resnet1d_wang (.930)              | .009 (inception, bidir .921)  | Borderline; mostly compatible                                                                                    | Easiest to interpret clinically; small intervals (±.005–.006)              |
| form (19)             | inception1d (.899)                | .048 (lstm .851)              | CNNs vs LSTMs likely real; inception vs xresnet compatible                                                       | **Hardest task:** morphology needs fine waveform detail; few records (≈9k) |
| rhythm (12)           | xresnet1d101 (.957)               | .026 (fcn .931)               | xresnet/inception/lstm compatible; fcn lower                                                                     | **Easiest task.** LSTMs are competitive here (temporal patterns).          |


**Across tasks:**

- every deep model beats Wavelet+NN by 0.05–0.14
- the ensemble is best everywhere, by about 0.004–0.008, which is usually within error bars
- the authors call ensembles only a "rough orientation" [Published]

**Cost vs. performance:**

- fcn_wang (0.32 M params) trails xresnet1d101 (3.65 M) by 0.007 on `all` and 0.026 on `rhythm`.
- resnet1d_wang (0.48 M) ties or beats xresnet1d101 on superdiagnostic.
- Bigger is not reliably better on these tasks [Interpretation].

**Which categories are easy or hard** (stored xresnet1d101, `all`) [Derived]:

- **Easiest:** conduction blocks with distinctive QRS morphology (CLBBB 0.998, CRBBB 0.997), STACH 0.994 (rate), PVC 0.991, INJAS 0.993, AFIB 0.986, LAFB 0.987.
- **Hardest with adequate support:** IVCD 0.738 (79 test positives), LAO/LAE 0.822 (42), QWAVE 0.850 (55), ABQRS 0.855 (322), SR 0.862 (1,678), NST_ 0.871, STD_ 0.887.
- **Unreliable:** TAB_ 0.477 and STE_ 0.489 have just 3 test positives each.
- IVCD, LAO/LAE and NST_ are exactly the classes the paper singles out in its hidden-stratification analysis [Published §IV‑B].

**What the results support:**

- Deep end-to-end models clearly outperform the wavelet-feature baseline.
- Good CNNs (xresnet, inception, resnet) form a top group on most tasks.
- RNNs lag on form statements.

**What they cannot establish:**

- A strict ranking within the top group.
- Generalization to other hospitals or devices.
- Clinical utility at any operating point.
- Calibration.
- Superiority of 100 Hz over 500 Hz input (App. B is inconclusive).
- Any causal statement about architectural features, because only one training recipe was used.



## 10.8 Discrimination, classification, calibration, clinical reliability


| Concept                 | Question                                                       | Evidence here                                                                                                                                                                                                                                                                                                                                                                          |
| ----------------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Discrimination          | Does the model rank positives above negatives?                 | Macro AUC 0.925 [Code-verified artifact]                                                                                                                                                                                                                                                                                                                                               |
| Classification accuracy | At a chosen threshold, how many decisions are right?           | Macro sensitivity 0.26 at t = 0.5 (§10.4)                                                                                                                                                                                                                                                                                                                                              |
| Calibration             | Are probabilities trustworthy?                                 | Pooled reliability (all labels, fold 10): bins with mean prediction 0.55, 0.65, 0.75 and 0.86 have observed frequencies 0.39, 0.50, 0.57 and 0.67, so the model is **overconfident** in the upper range. Pooled ECE 0.009 looks tiny only because about 94% of pairs sit near 0. Brier 0.0164 vs naive 0.0268. [Derived] Max-aggregation over windows inflates scores by construction. |
| Clinical reliability    | Would decisions be safe across patients, sites and conditions? | Not assessed: no prospective or external validation, no subgroup reporting beyond the exploratory analyses                                                                                                                                                                                                                                                                             |
| Imbalance view          | How does performance look in precision terms?                  | Macro AP 0.371 vs. macro AUC 0.925. Mean AP by test support: 1–9 positives 0.168 (22 classes); 10–49 0.312 (25); 50–199 0.564 (18); ≥ 200 0.779 (6) [Derived]                                                                                                                                                                                                                          |


**Why strong aggregate performance can hide poor subgroup performance:**

- Macro AUC averages 71 numbers, so a weak class is diluted.
- AUC within a class pools heterogeneous patients. The paper shows IVCD's overall AUC of 0.74 splits into clusters with AUC 0.59 and 0.91 [Published §IV‑B].
- Age and sex models do worse on non-healthy patients [Published Tables IV–V].
- Rare-label performance is estimated from 1–3 positives.
- The test fold is drawn from the same institution and era as training.



## 10.9 Per-class results from stored artifacts

These come from the original authors' stored `fastai_xresnet1d101` predictions for exp0 `all`, v1.0.1, fold 10, re-scored here.

- Columns are the number of positives per split, training prevalence, test AUC, and test average precision (AP).
- `prevAP` is the AP of a random ranking, which equals test prevalence.
- Rows are sorted by training support.
- **Derived.** Not a reproduction.


| Class   | Train + | Val + | Test + | Train prevalence | Test AUC | Test AP | prevAP |
| ------- | ------- | ----- | ------ | ---------------- | -------- | ------- | ------ |
| SR      | 13426   | 1678  | 1678   | 0.7698           | 0.862    | 0.929   | 0.762  |
| NORM    | 7607    | 957   | 964    | 0.4362           | 0.951    | 0.929   | 0.438  |
| ABQRS   | 2683    | 322   | 322    | 0.1538           | 0.855    | 0.553   | 0.146  |
| IMI     | 2148    | 269   | 268    | 0.1232           | 0.941    | 0.685   | 0.122  |
| ASMI    | 1890    | 237   | 236    | 0.1084           | 0.976    | 0.843   | 0.107  |
| LVH     | 1710    | 213   | 214    | 0.0980           | 0.949    | 0.738   | 0.097  |
| NDT     | 1463    | 183   | 183    | 0.0839           | 0.930    | 0.542   | 0.083  |
| LAFB    | 1300    | 163   | 163    | 0.0745           | 0.987    | 0.858   | 0.074  |
| AFIB    | 1211    | 151   | 152    | 0.0694           | 0.986    | 0.921   | 0.069  |
| ISC_    | 1020    | 127   | 128    | 0.0585           | 0.963    | 0.692   | 0.058  |
| PVC     | 916     | 115   | 115    | 0.0525           | 0.991    | 0.784   | 0.052  |
| IRBBB   | 894     | 112   | 112    | 0.0513           | 0.980    | 0.776   | 0.051  |
| STD_    | 807     | 101   | 101    | 0.0463           | 0.887    | 0.257   | 0.046  |
| VCLVH   | 701     | 87    | 87     | 0.0402           | 0.919    | 0.337   | 0.039  |
| STACH   | 661     | 83    | 82     | 0.0379           | 0.994    | 0.911   | 0.037  |
| 1AVB    | 637     | 80    | 80     | 0.0365           | 0.978    | 0.624   | 0.036  |
| IVCD    | 631     | 79    | 79     | 0.0362           | 0.738    | 0.159   | 0.036  |
| SARRH   | 618     | 77    | 77     | 0.0354           | 0.906    | 0.240   | 0.035  |
| NST_    | 616     | 77    | 77     | 0.0353           | 0.871    | 0.176   | 0.035  |
| ISCAL   | 528     | 66    | 66     | 0.0303           | 0.948    | 0.313   | 0.030  |
| SBRAD   | 509     | 64    | 64     | 0.0292           | 0.946    | 0.583   | 0.029  |
| QWAVE   | 438     | 55    | 55     | 0.0251           | 0.850    | 0.202   | 0.025  |
| CRBBB   | 433     | 55    | 54     | 0.0248           | 0.997    | 0.863   | 0.025  |
| CLBBB   | 428     | 54    | 54     | 0.0245           | 0.998    | 0.906   | 0.025  |
| ILMI    | 383     | 48    | 48     | 0.0220           | 0.959    | 0.552   | 0.022  |
| LOWT    | 350     | 44    | 44     | 0.0201           | 0.929    | 0.195   | 0.020  |
| LAO/LAE | 342     | 43    | 42     | 0.0196           | 0.822    | 0.102   | 0.019  |
| NT_     | 340     | 42    | 42     | 0.0195           | 0.938    | 0.356   | 0.019  |
| PAC     | 318     | 40    | 40     | 0.0182           | 0.956    | 0.475   | 0.018  |
| AMI     | 283     | 36    | 35     | 0.0162           | 0.915    | 0.172   | 0.016  |
| LPR     | 272     | 34    | 34     | 0.0156           | 0.982    | 0.407   | 0.015  |
| PACE    | 237     | 30    | 29     | 0.0136           | 0.979    | 0.791   | 0.013  |
| INVT    | 235     | 30    | 29     | 0.0135           | 0.950    | 0.216   | 0.013  |
| ALMI    | 232     | 29    | 29     | 0.0133           | 0.958    | 0.455   | 0.013  |
| ISCIN   | 175     | 22    | 22     | 0.0100           | 0.891    | 0.201   | 0.010  |
| INJAS   | 172     | 21    | 22     | 0.0099           | 0.993    | 0.634   | 0.010  |
| LMI     | 161     | 20    | 20     | 0.0092           | 0.880    | 0.078   | 0.009  |
| DIG     | 145     | 18    | 18     | 0.0083           | 0.928    | 0.163   | 0.008  |
| LVOLT   | 145     | 19    | 18     | 0.0083           | 0.910    | 0.104   | 0.008  |
| ISCIL   | 143     | 18    | 18     | 0.0082           | 0.923    | 0.177   | 0.008  |
| LPFB    | 141     | 18    | 18     | 0.0081           | 0.946    | 0.461   | 0.008  |
| ISCAS   | 136     | 17    | 17     | 0.0078           | 0.956    | 0.243   | 0.008  |
| SVARR   | 128     | 15    | 14     | 0.0073           | 0.966    | 0.404   | 0.006  |
| INJAL   | 119     | 15    | 14     | 0.0068           | 0.988    | 0.647   | 0.006  |
| ISCLA   | 114     | 14    | 14     | 0.0065           | 0.931    | 0.175   | 0.006  |
| RVH     | 102     | 12    | 12     | 0.0058           | 0.952    | 0.241   | 0.005  |
| LNGQT   | 95      | 12    | 11     | 0.0054           | 0.892    | 0.114   | 0.005  |
| ANEUR   | 84      | 10    | 10     | 0.0048           | 0.931    | 0.240   | 0.005  |
| RAO/RAE | 79      | 10    | 10     | 0.0045           | 0.930    | 0.187   | 0.005  |
| EL      | 78      | 10    | 9      | 0.0045           | 0.906    | 0.061   | 0.004  |
| BIGU    | 66      | 8     | 8      | 0.0038           | 0.965    | 0.252   | 0.004  |
| WPW     | 64      | 8     | 8      | 0.0037           | 0.856    | 0.628   | 0.004  |
| ILBBB   | 62      | 7     | 8      | 0.0036           | 0.933    | 0.244   | 0.004  |
| AFLT    | 59      | 7     | 7      | 0.0034           | 0.959    | 0.616   | 0.003  |
| HVOLT   | 49      | 7     | 6      | 0.0028           | 0.956    | 0.094   | 0.003  |
| IPLMI   | 41      | 5     | 5      | 0.0024           | 0.808    | 0.137   | 0.002  |
| ISCAN   | 35      | 5     | 4      | 0.0020           | 0.883    | 0.015   | 0.002  |
| TAB_    | 28      | 4     | 3      | 0.0016           | 0.477    | 0.002   | 0.001  |
| IPMI    | 26      | 4     | 3      | 0.0015           | 0.935    | 0.026   | 0.001  |
| SEHYP   | 24      | 3     | 3      | 0.0014           | 0.999    | 0.411   | 0.001  |
| STE_    | 22      | 3     | 3      | 0.0013           | 0.489    | 0.002   | 0.001  |
| SVTAC   | 21      | 3     | 3      | 0.0012           | 0.983    | 0.106   | 0.001  |
| PSVT    | 19      | 3     | 2      | 0.0011           | 0.998    | 0.268   | 0.001  |
| TRIGU   | 16      | 2     | 2      | 0.0009           | 0.971    | 0.091   | 0.001  |
| INJIN   | 14      | 2     | 2      | 0.0008           | 0.994    | 0.094   | 0.001  |
| INJLA   | 13      | 2     | 2      | 0.0007           | 0.870    | 0.005   | 0.001  |
| PMI     | 13      | 2     | 2      | 0.0007           | 0.982    | 0.263   | 0.001  |
| 2AVB    | 12      | 1     | 1      | 0.0007           | 0.970    | 0.015   | 0.000  |
| 3AVB    | 12      | 2     | 2      | 0.0007           | 0.993    | 0.157   | 0.001  |
| INJIL   | 11      | 2     | 2      | 0.0006           | 0.991    | 0.191   | 0.001  |
| PRC(S)  | 8       | 1     | 1      | 0.0005           | 0.980    | 0.022   | 0.000  |


Summary: macro AUC 0.9254 (matches `te_results.csv` point), macro AP 0.3706, micro AUC 0.978, micro AP 0.780.
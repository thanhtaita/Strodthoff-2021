# 14 — Research Limitations and Opportunities

## 14.1 Critical assessment

| Area | Limitation | Evidence | Severity |
|---|---|---|---|
| Clinical data quality | Some reports were started from automatic device interpretation. Labels are annotations, not clinical ground truth. | Documented; Published §IV‑B | High for "accuracy" claims |
| Representativeness | One German institution (PTB), Schiller devices, 1989–1996, hospital population. No ethnicity data. | Documented | High for generalization |
| Annotation reliability | Likelihood ignored by the targets, so "unlikely" statements count as positives. Folds 9–10 are cleaner than training folds. | Code-verified; Documented | Medium |
| Class imbalance | Prevalence ranges 0.05%–77%. 14 classes have ≤ 3 test positives in `all`. Macro AUC is noisy, and macro AP is only 0.37 for the stored best model. | Code-verified artifact | High for rare-class claims |
| Data leakage | Patient-wise split, train-only scaler: OK. Fmax threshold set on test in arXiv v1 (later removed). The reproduction's grid search split was not patient-wise. | Code-verified; Published | Low for the main benchmark |
| Model generalization | No external validation except ICBEB transfer. Run-to-run variance is not reported in the original. | Published | High |
| Calibration | Never evaluated. Max-aggregation inflates probabilities; the stored model is overconfident above 0.5. | Derived | High for clinical use |
| Subgroup performance | Not reported systematically by age, sex or device. Healthy vs. non-healthy only for the age/sex tasks. | Published | Medium–High |
| Signal noise | Raw signals, no filtering. Robustness to *realistic* noise (baseline wander, EMG, electrode motion) is untested. The reproduction used white noise only. | Published; Code-verified | Medium |
| Missing channels | Every model assumes all 12 leads. Reduced-lead settings (e.g. wearables) are untested. | Code-verified | Medium |
| Statistical reliability | 100 bootstrap resamples (paper: 1,000); 90% percentile interval labelled as a 95% CI; record-level resampling; no paired tests; single training run. | Code-verified | Medium–High for ranking claims |
| Computational reproducibility | No seeds; fastai v1 obsolete; hard-coded folder check; broken `ICBEBE_table`/`fmax`; the dataset version changed (v1.0.3); ICBEB host deleted; the ensemble in this fork includes extra models. | Code-verified | High for exact replication |
| Implementation fidelity | xresnet BN zero-init overwritten; bidirectional LSTM pooling bug; TF scheduler cuts the LR at epoch 0; "wbce" is actually focal loss; Wavelet "entropy" feature nearly constant; db6 (code) vs. db4 (reported text). | Code-verified | Low–Medium |

## 14.2 Proposed focused experiments

All of these use PTB‑XL plus the existing code or the stored predictions, and fit in 1–2 days on a Colab T4. Durations are **[Estimated]**. Before claiming novelty, search the literature: PTB‑XL has become a heavily used benchmark (e.g. follow-up work by the same group on self-supervised ECG representation learning and on "PTB‑XL+" features).

### E0 — Statistical re-analysis of existing predictions (≈2–4 h, CPU only)
- **Question:** Does the published ranking survive proper statistics?
- **Hypothesis:** Differences within the top group (xresnet1d101, inception1d, resnet1d_wang) are not statistically distinguishable.
- **Baseline:** Published intervals.
- **IV:** Statistical procedure: percentile 90% vs. 95%; 100 vs. 2,000 resamples; record- vs. patient-level resampling; paired vs. unpaired.
- **DV:** CI width; paired ΔAUC CIs; rank stability (how often each model ranks first across resamples).
- **Controlled:** Predictions. Use the stored exp0, or the authors' published `output/` archive if available.
- **Method:** Paired bootstrap ([12 §12.2](12_experiment_management.md#compare-a-new-experiment-against-the-original-baseline)); patient-cluster bootstrap using `patient_id` for fold‑10 records.
- **Metrics:** Macro AUC, macro AUPRC.
- **Contribution:** Shows how much of a leaderboard is noise. Methodological education.
- **Literature:** Bootstrap for AUC comparison (DeLong 1988; Efron & Tibshirani); ML benchmark-noise studies (e.g. Bouthillier et al. 2021, "Accounting for variance in ML benchmarks").

### E1 — Window aggregation and calibration (≈4–8 h, T4)
- **Question:** Does max-aggregation trade calibration for discrimination?
- **Hypothesis:** Mean aggregation gives similar AUC but lower Brier score and ECE. Max is better only for transient classes (PVC, PAC).
- **Baseline:** `aggregate_fn="max"`.
- **IV:** Aggregation: max, mean, or log-mean-exp. Optionally add post-hoc temperature scaling fit on fold 9.
- **DV:** Macro AUC, AUPRC, Brier, ECE, per-class AUC for transient vs. persistent classes.
- **Controlled:** Weights (re-predict only), data, split.
- **Contribution:** A practical recommendation for clinical deployment of crop-based ECG models.
- **Literature:** Guo et al. 2017 (calibration of modern NNs); multiple-instance learning pooling.

### E2 — Input window length (≈1 day, T4)
- **Question:** How much temporal context does each task need?
- **Hypothesis:** Rhythm improves with longer windows (≥ 5 s); form and diagnostic saturate at about 2.5 s.
- **Baseline:** `input_size=2.5`.
- **IV:** Window length: 1.25 / 2.5 / 5 / 10 s.
- **DV:** Macro AUC per task, and training time.
- **Controlled:** Architecture (resnet1d_wang, cheap), epochs, LR, seeds (3).
- **Method:** New configs `dict(input_size=x)`. Rhythm + superdiagnostic tasks only, to fit in a day.
- **Contribution:** Quantifies the context/augmentation trade-off.
- **Literature:** The paper's §II‑B window discussion; Mehari & Strodthoff (self-supervised ECG) and other follow-ups.

### E3 — Label likelihood as soft labels or filters (≈1 day)
- **Question:** Does respecting annotator uncertainty improve learning or evaluation?
- **Hypothesis:** Dropping or downweighting likelihood < 50 positives during *training* improves test AUC on the cleaner folds 9/10.
- **Baseline:** Current rule (any mention = positive).
- **IV:** Target rule: binary-any; binary ≥ 50; soft target = likelihood/100.
- **DV:** Macro AUC (diagnostic and superdiagnostic), calibration.
- **Controlled:** The test labels stay with the original rule, for comparability.
- **Method:** Subclass the experiment to rebuild `y_train` (requires keeping the likelihood dicts).
- **Contribution:** Label-noise handling in clinical annotations.
- **Literature:** Learning with noisy labels (e.g. Northcutt et al., confident learning); the paper's §IV‑C.

### E4 — Rare-class threshold and macro-AUC sensitivity (≈2 h, CPU)
- **Question:** How much do rare classes drive macro AUC and model ranking?
- **IV:** `min_samples` threshold applied at evaluation: 0, 5, 10, 50 test positives.
- **DV:** Macro AUC, ranking changes, CI width.
- **Method:** Post-hoc on stored predictions. No retraining is needed for evaluation-only filtering.
- **Contribution:** Guidance for reporting on long-tailed label sets.

### E5 — Realistic noise robustness and noise augmentation (≈1 day)
- **Question:** Are the models robust to *physiological* noise, and does training-time augmentation help?
- **Hypothesis:** Baseline wander and electrode-motion noise hurt more than white noise at matched SNR. Noise augmentation recovers most of the loss.
- **Baseline:** Clean-trained model; the reproduction's white-noise results.
- **IV:** Noise type (white, baseline wander, EMG/electrode motion from the MIT‑BIH Noise Stress Test DB) × SNR × augmentation (on/off).
- **DV:** Macro AUC per task.
- **Controlled:** Architecture, seeds, split.
- **Contribution:** Extends the reproduction's noise study to clinically realistic conditions.
- **Literature:** MIT‑BIH NSTDB (Moody et al. 1984); ECG augmentation surveys.

### E6 — Reduced-lead robustness (≈1 day)
- **Question:** How much performance is retained with 1, 2, 3 or 6 leads?
- **IV:** Lead subset. Zero-out at test time vs. retrain with the subset (`input_channels` follows the data shape).
- **DV:** Macro AUC on superdiagnostic and rhythm.
- **Contribution:** Relevance to wearables.
- **Literature:** PhysioNet/CinC Challenge 2021 (reduced-lead ECG classification).

### E7 — Subgroup and hidden-stratification audit (≈4–8 h, CPU + one trained model)
- **Question:** Do errors concentrate by age, sex, device or label co-occurrence?
- **Method:** Join fold‑10 predictions with metadata. Per-subgroup AUC with bootstrap CIs. Replicate the IVCD clustering (stored AUC 0.738 matches the paper's 0.74).
- **Contribution:** A fairness/robustness report that the original lacks.
- **Literature:** Oakden-Rayner et al. 2020 (hidden stratification); subgroup-fairness reviews for medical AI.

### E8 — Seed variance and fair-tuning check (≈1–2 days)
- **Question:** How stable is the architecture ranking across seeds and with light per-model LR tuning on fold 9?
- **IV:** Seed (5) × LR (3 values, chosen on fold 9) for 3 architectures on superdiagnostic.
- **DV:** Test macro AUC distribution and rank frequency.
- **Contribution:** Tests the fairness of the "one recipe" comparison.
- **Literature:** Melis et al. 2018; Bouthillier et al. 2021.

### Prioritization
- **Start with E0 and E4.** They need no GPU, use data already in the repo, and teach the statistics.
- **Then E1 and E7.** They need one trained model.
- **Then E2, E3 and E5 as GPU experiments.**

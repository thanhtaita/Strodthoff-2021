# 06 — Data Partitioning

## 6.1 Strategy

| Aspect | Value | Evidence |
|---|---|---|
| Unit of partitioning | **Patient.** All ECGs of a patient are in the same fold. | Documented (PhysioNet: "stratified … patient-wise"); Published §III‑A |
| Folds | 10 predefined folds in the `strat_fold` column | Documented |
| Stratification | Multi-label iterative stratification (Sechidis et al. 2011) over each patient's statements plus sex and age bins (<20, 20–40, 40–60, 60–80, ≥80) | Code-verified for the algorithm shipped in `code/utils/stratisfy.py:5-53` (used here for ICBEB). For PTB‑XL, the dataset authors describe the folds as stratified and patient-wise [Documented]. That `stratisfy.py` is the exact procedure used for PTB‑XL is a likely **Interpretation** (same authors), not verified. |
| Label-quality constraint | Folds 9 and 10 "underwent at least one human evaluation and are therefore of a particularly high label quality" | Documented. `stratisfy.py` implements this via `nr_clean_folds`/`validated_by_human` (`lines 10-13, 125-127`). |
| Train / val / test | Folds 1–8 / 9 / 10 | Code-verified: `scp_experiment.py:15` (`train_fold=8, val_fold=9, test_fold=10`), `50-57` |
| Proportions | ≈80 / 10 / 10 % | Derived |
| Published counts, `all` task, v1.0.1 | 17,441 / 2,193 / 2,203 records (79.9 / 10.0 / 10.1 %) | Code-verified artifact (`output/exp0/data/y_*.npy`) |
| Other tasks | Smaller because label-less records are dropped first (see [05](05_label_construction.md#56-task-comparison-table)) | **Requires execution** |
| Cross-validation | **None** for the PTB‑XL benchmark: one fixed split. The ICBEB experiment also uses only fold 10 as test in code, although the paper's Table III caption mentions 10-fold stratification of ICBEB. | Code-verified (`reproduce_results.py:57-60` uses the same `SCP_Experiment` defaults) |

## 6.2 How the split is applied in code

```python
# code/experiments/scp_experiment.py:50-57
self.X_test  = self.data[self.labels.strat_fold == self.test_fold]   # == 10
self.y_test  = self.Y   [self.labels.strat_fold == self.test_fold]
self.X_val   = self.data[self.labels.strat_fold == self.val_fold]    # == 9
self.y_val   = self.Y   [self.labels.strat_fold == self.val_fold]
self.X_train = self.data[self.labels.strat_fold <= self.train_fold]  # <= 8
self.y_train = self.Y   [self.labels.strat_fold <= self.train_fold]
```

The split happens **after** record selection and label encoding, and **before** standardization. Standardization is therefore fit on folds 1–8 only.

### How each split is actually used

| Split | Deep fastai models | Wavelet+NN | Naive | Reproduction TF Inception |
|---|---|---|---|---|
| Train (1–8) | Weight updates; `lr_find` | Feature scaler and NN fit | Label prevalence | Fit |
| Validation (9) | **Only monitored.** Loss curves (`losses.png`); no early stopping, no checkpoint selection (`early_stopping=None`) | **Checkpoint selection** (best `val_loss`, `wavelet.py:135-137`) | — | Monitored only (`validation_data=`) |
| Test (10) | Final evaluation only | Final evaluation only | Final evaluation only | Final evaluation only |

The validation fold is therefore barely used by the main models. Fixed hyperparameters and a fixed epoch count stand in for validation-driven model selection [Code-verified]. *Interpretation:* this is defensible for a benchmark, because no model is tuned on the test set. But it also means no model was individually tuned at all (see [08](08_training.md#86-were-hyperparameters-tuned-per-architecture)).

## 6.3 Why patient-wise splitting matters

A patient's repeat ECGs look alike: same anatomy, same electrode placement habits, often the same diagnosis. If the same patient appears in both train and test, the model can partly *recognize the patient* rather than the disease, and test scores rise without any real gain in generalization.

The authors measured this directly in App. B / Table VI on the superdiagnostic task. A random record-wise split gives slightly *higher* AUCs than the stratified patient-wise split for most models (e.g. ensemble 0.937 vs 0.934; resnet1d_wang 0.934 vs 0.930). They attribute the gap to patient leakage [Published]. The differences are within error bars, but the direction is consistent.

## 6.4 Are all architectures compared under identical conditions?

| Condition | Identical? | Evidence |
|---|---|---|
| Records and split | Yes. `prepare()` runs once per task, and every model in `perform()` receives the same arrays. | `scp_experiment.py:87-124` |
| Standardization | Yes (shared scaler) | `scp_experiment.py:60` |
| Input view | **No.** fastai models see 2.5 s crops and aggregate 7 windows. Wavelet+NN sees the whole 10 s via features. TF Inception sees the full 10 s directly. | Code-verified |
| Training recipe | Same for all fastai models except the LSTMs (lr 1e‑3 instead of 1e‑2, gradient clipping 0.25) | `fastai_configs.py:115,121`; `fastai_model.py:403-404` |
| Random seeds | Not controlled for any model | [02](02_environment.md#23-random-seeds-and-determinism) |
| Bootstrap resamples | Shared across models within one `evaluate()` call. The same `test_samples` indices are used for every model. | `scp_experiment.py:155-169, 173-211` |

The shared bootstrap indices make between-model comparisons *paired*, which reduces noise in differences. The code does not, however, compute paired differences (see [10](10_model_evaluation.md)).

## 6.5 Verification code to run AFTER downloading the data

These checks have **not** been run here. They are read-only and do not modify the original implementation.

```python
# verify_partitions.py  — run from repo root after download
import ast, numpy as np, pandas as pd

PATH = "data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/"  # adjust
df = pd.read_csv(PATH + "ptbxl_database.csv", index_col="ecg_id")
df["scp_codes"] = df.scp_codes.apply(ast.literal_eval)
stm = pd.read_csv(PATH + "scp_statements.csv", index_col=0)

# 1) Basic size / version check
print("records:", len(df), "patients:", df.patient_id.nunique())   # expect 21799 / 18869 for v1.0.3

# 2) Patient separation: each patient must appear in exactly one fold
folds_per_patient = df.groupby("patient_id").strat_fold.nunique()
assert (folds_per_patient == 1).all(), folds_per_patient[folds_per_patient > 1]
split = np.where(df.strat_fold <= 8, "train", np.where(df.strat_fold == 9, "val", "test"))
df["split"] = split
pats = {s: set(df.loc[df.split == s, "patient_id"]) for s in ["train", "val", "test"]}
for a in pats:
    for b in pats:
        if a < b:
            print(a, b, "shared patients:", len(pats[a] & pats[b]))  # expect 0

# 3) Human-validation property of folds 9/10
print(df.groupby("strat_fold").validated_by_human.mean().round(3))

# 4) Label distribution per split (superdiagnostic)
diag = stm[stm.diagnostic == 1]
def superclasses(d):
    return sorted({diag.loc[k].diagnostic_class for k in d if k in diag.index})
df["super"] = df.scp_codes.apply(superclasses)
ex = df[df.super.str.len() > 0].explode("super")
tab = pd.crosstab(ex.super, ex.split, normalize="columns").round(3)
print(tab)   # prevalences should be close across train/val/test

# 5) Demographics per split
print(df.groupby("split").agg(n=("age", "size"), age_median=("age", lambda a: a[a < 300].median()),
                              male_frac=("sex", lambda s: (s == 0).mean())))  # check sex coding first

# 6) ECGs per patient
print(df.patient_id.value_counts().value_counts().sort_index().head(10))

# 7) Likelihood distribution (annotation reliability)
lik = pd.Series([v for d in df.scp_codes for v in d.values()])
print(lik.value_counts().sort_index())
```

Expected outcomes, as hypotheses to check: zero shared patients; folds 9 and 10 with `validated_by_human` close to 1; superclass prevalences within about 1–2 percentage points across splits.

## 6.6 Implications for validity and generalization

- **Internal validity: good.** Patient-wise folds, train-only normalization and an untouched test fold.
- **Statistical precision: limited by test size.** About 2,200 test records, and many classes have very few positives (14 classes with ≤ 3 in the `all` task), so per-class AUCs and macro AUC carry large sampling error.
- **External validity: untested** apart from ICBEB transfer. All data comes from one institution, one era (1989–96) and one device vendor. Performance on modern devices, other populations or other annotation practices is unknown [Interpretation].
- **Test-fold quality:** folds 9 and 10 have *better* labels than training. That is good for evaluation, but it creates a deliberate train/test distribution difference in label noise.

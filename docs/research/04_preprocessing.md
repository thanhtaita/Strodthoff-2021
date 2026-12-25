# 04 — Data Preparation and Preprocessing

> Traced through the code; nothing was executed. Shapes are for the 100 Hz pipeline and the `all` task with v1.0.1 (17,441 / 2,193 / 2,203 records; counts from the stored `output/exp0/data/y_*.npy`).

## 4.1 Pipeline at a glance

```text
WFDB files ──load──▶ X (N,1000,12) float64 mV
                     │ select records with ≥1 task label
                     ▼
              split by strat_fold ──▶ X_train / X_val / X_test
                     │ StandardScaler fit on X_train (ONE scalar mean/std)
                     ▼
              standardized float64 arrays (same shapes)
                     │  [deep models]                         [Wavelet+NN]
                     ▼                                         ▼
     cast float32; TimeseriesDatasetCrops              wavedec features (N,864)
     train: random 250-sample crop/epoch                StandardScaler #2 (train)
     eval : 7 windows of 250, stride 125                 Dense net
     ToTensor: (250,12) -> (12,250)
     DataBunch bs=128 -> (128,12,250) float32
```

## 4.2 Operation by operation

### (1) Raw waveform loading
1. **What:** each record is read with `wfdb.rdsamp(path + filename_lr)` and only the signal array is kept.
2. **Affects:** all 12 leads.
3. **Where:** `load_raw_data_ptbxl`, `code/utils/utils.py:154-169`.
4. **Dimensions:** per record (1000, 12) → stacked `np.array` (N, 1000, 12) float64.
5. **Transform:** digital-to-physical conversion (ADC counts ÷ gain → mV) happens inside wfdb.
6. **Parameters:** `sampling_rate` 100 → `filename_lr`; 500 → `filename_hr`.
7. **Why:** this produces model-ready numbers in clinical units.
8. **If changed:** using 500 Hz gives 5× longer inputs and 5× more RAM (≈10.5 GB float64 for all records). The paper's App. B shows no clear gain [Published, Table VI].

**Caching:** the first run pickles the array to `<datafolder>/raw100.npy` (≈2.1 GB). Despite the `.npy` name it is a pickle, which `np.load(allow_pickle=True)` reads back. **If you change the data version, delete this cache.** Otherwise the old waveforms are silently reused even though the CSV changed, and X and Y become misaligned. [Code-verified, `utils.py:156-161`]

### (2) Metadata loading
`pd.read_csv('ptbxl_database.csv', index_col='ecg_id')`; `scp_codes` is parsed from string to dict with `ast.literal_eval` (`utils.py:119-120`). Rows keep the CSV order, so the waveform list (built by iterating `df.filename_lr`) is aligned row-for-row with the metadata.

### (3) Variable and recording selection
- **Variables:** only `scp_codes`, `strat_fold` and the filename are used (see [03](03_clinical_data.md)).
- **Recordings:** `select_data` keeps only records with at least one label in the task's label set (`utils.py:252-306`, e.g. `X = XX[YY.form_len > 0]`).
  - `form` drops 12,849 of 21,837 records.
  - `rhythm` drops 771.
  - the diagnostic tasks drop 407.
  - `all` drops none.
  - [Derived from paper Table I; exact v1.0.3 counts Require execution]
- **Why:** a record with an all-zero target vector carries no positive information for the task. *Interpretation:* it also avoids treating "no form statement written" as "normal form", which may not be clinically true.
- **If removed:** keeping label-less records would add many all-negative samples. That changes prevalence, may teach the model "silence = negative", and changes AUC.

### (4) Rare-label exclusion
`min_samples=0` by default (`scp_experiment.py:15`), so the filter `counts[counts > 0]` removes nothing. **No rare labels are excluded.** The paper confirms this: "We deliberately decided not to exclude sparsely populated classes" [Published, App. A]. The `diagnostic` branch does not even apply the filter (`utils.py:251-255`). [Code-verified]

### (5) Missing values
No missing-value handling exists. Waveforms are assumed complete. Metadata columns with missing values (height/weight) are never used. [Code-verified by absence]

### (6) Sampling frequency and resampling
- PTB‑XL: no resampling in code. The 100 Hz files were produced by the dataset creators.
- ICBEB: downsampled 500 → 100 Hz with `scipy.ndimage.zoom(channel, .2)` (`code/utils/convert_ICBEB.py:53`). This is spline interpolation with no anti-aliasing low-pass filter.
- *Interpretation:* at 100 Hz the Nyquist frequency is 50 Hz. QRS energy lies mostly below about 40 Hz, but pacemaker spikes and high-frequency QRS details are attenuated or aliased.

### (7) Normalization / standardization
- **What:** z-scoring with **one scalar** mean and one scalar standard deviation shared by all 12 leads and all time steps.
- **Where:** `preprocess_signals` / `apply_standardizer`, `utils.py:317-334`.
- **Math:** `x' = (x − μ) / σ`, where μ and σ are computed over every sample of every lead of every *training* record, i.e. `np.vstack(X_train).flatten()`.
- **Stored values (v1.0.1, `all` task):** μ = −0.000777 mV, σ = 0.2390 mV (var 0.05710) [Code-verified artifact `standard_scaler.pkl`].
  - Note: that scaler reports `n_samples_seen_ = 1,046,460,000` = 17,441 × **5,000** × 12, i.e. it was fit on **500 Hz** data, so it was probably overwritten by the authors' App. B 500 Hz run [Derived]. The mean and SD should be nearly identical at 100 Hz.
- **Why a single scalar:** *Interpretation* — it preserves the relative amplitudes *between* leads, which carry diagnostic information (e.g. voltage criteria for hypertrophy). Per-lead z-scoring would erase that.
- **Leakage check:** μ and σ come from training folds 1–8 only. Validation and test are transformed with the training scaler. **No leakage.** [Code-verified, `scp_experiment.py:60`]
- **If removed:** raw mV values (σ ≈ 0.24) would sit far from unit scale. That changes the effective learning rate and weight-decay strength, so with the fixed LR = 1e‑2 training could be slower or unstable. Two inputs whose values differ only by a constant would map to different points.

### (8) Filtering and noise removal
**None.** The Butterworth helpers (`butter_filter`, `ButterFilter` in `timeseries_utils.py:21-43, 466-490`) are never used in the pipeline (`tfms_ptb_xl = [ToTensor()]`, `fastai_model.py:305`). The paper states the deep models use raw signals without baseline-wander removal [Published §II‑B]. Baseline wander and powerline noise are therefore left for the network to handle.

### (9) Padding and truncation
None is needed for PTB‑XL, because every record has exactly 1,000 samples at 100 Hz. The fastai pipeline drops tail windows shorter than 250 samples (`timeseries_utils.py:203-208`). The TF Inception model assumes a fixed length of `sampling_frequency*10` = 1000 (`your_model.py:21`).

### (10) Segmentation: the most important preprocessing choice
`input_size = 2.5 s × 100 Hz = 250` samples (`fastai_model.py:159,167`).

| Phase | Setting | Windows per record | Code |
|---|---|---|---|
| Training | `chunkify_train=False` → whole record is one item; a **random crop** of 250 samples taken on each access | 1 random crop per epoch | `fastai_model.py:170,307`; `timeseries_utils.py:226-230` |
| Validation / prediction | `chunkify_valid=True`, chunk 250, stride 125 → starts 0, 125, …, 750 | **7** fixed windows (the window at 875 is dropped as too short) | `fastai_model.py:174,179,308`; `timeseries_utils.py:196-208` |

- Crop start = `random.randint(0, 1000−250−1)` ∈ [0, 749]. The last valid start, 750, is never drawn (a harmless off-by-one) [Code-verified].
- At prediction time the 7 window outputs are combined with an **element-wise maximum** (`aggregate_fn="max"`, `fastai_model.py:299`; `timeseries_utils.py:534-561`).
- **Why:** random crops are data augmentation (shift invariance, ≈750 distinct views per record), and they lower compute. Max aggregation means "a finding present anywhere in the 10 s counts", which suits intermittent events such as PVCs [Interpretation; the paper describes crops as augmentation, App. A].
- **If modified:** see Experiment E2 in [14](14_research_opportunities.md). Longer windows give more context per decision (rhythm irregularity needs several beats) but fewer augmented views. Mean aggregation is smoother and better calibrated, but may dilute short events.

### (11) Data augmentation
The random crop is the **only** augmentation used. `GaussianNoise`, `Rescale`, `ChannelFilter` and `Normalize` exist but are unused (`timeseries_utils.py:374-464`).

### (12) Tensor conversion and dimension ordering
`ToTensor(transpose_data1d=True)` turns a (250, 12) window into a (12, 250) tensor, i.e. channels-first for `nn.Conv1d` (`timeseries_utils.py:406-432`). Labels become float32 tensors of length C. Signals are cast to float32 in `fit`/`predict` (`fastai_model.py:211-214, 288`).

RNNs internally transpose to (time, batch, channels) (`rnn1d.py:31-32`). The TF model is channels-last, (batch, 1000, 12).

### (13) Batch construction
`DataBunch.create(ds_train, ds_valid, bs=128)` (`fastai_model.py:310`). The training loader shuffles; by fastai v1 defaults it drops the last incomplete batch, and the validation batch size equals `bs` [library behaviour; verify]. Batch tensor: (128, 12, 250) float32, labels (128, C).

## 4.3 Preprocessing summary table

| Operation | Input | Output | Parameters | Implementation | Scientific purpose |
|---|---|---|---|---|---|
| Load waveforms | WFDB files | (N,1000,12) float64 mV | `sampling_frequency=100` | `utils.py:154-169` | Physical-unit signals |
| Parse labels | CSV string | dict | — | `utils.py:119-120` | Structured annotations |
| Map labels to task | dict | list of task labels | task name | `utils.py:171-245` | Define the prediction target |
| Select records | (N,…) | (N_task,…) | `min_samples=0` | `utils.py:247-315` | Drop records with no task label |
| Multi-hot encode | lists | (N_task, C) int | `MultiLabelBinarizer` (alphabetical classes) | `utils.py:249, 305-306` | Numeric target |
| Split | arrays | train/val/test | folds ≤8 / 9 / 10 | `scp_experiment.py:50-57` | Patient-wise held-out evaluation |
| Standardize | float64 | float64 z-scores | one global μ,σ from train | `utils.py:317-334` | Numerical conditioning without leakage |
| Cast | float64 | float32 | — | `fastai_model.py:211-214` | GPU efficiency |
| Random crop (train) | (1000,12) | (250,12) | 2.5 s | `timeseries_utils.py:226-233` | Augmentation, shift invariance |
| Sliding windows (eval) | (1000,12) | 7×(250,12) | stride 125 | `timeseries_utils.py:196-214` | Cover the whole record |
| Transpose | (250,12) | (12,250) | — | `timeseries_utils.py:413-414` | Conv1d layout |
| Batch | items | (128,12,250) | bs=128 | `fastai_model.py:310` | SGD mini-batches |
| Aggregate windows | (7,C) per record | (C,) | max | `timeseries_utils.py:534-561` | Record-level prediction |
| Wavelet features (baseline only) | (1000,12) | (864,) | db6, level 5, 12 stats per sub-band | `wavelet.py:58-83` | Handcrafted representation |
| Test noise (reproduction only) | standardized X_test | X_test + N(0,(k·σ_test)²) | k ∈ {0.1,0.5,1.0}, off by default | `scp_experiment.py:64-66` | Robustness probe |

**Implemented but unused:** Butterworth filtering, per-channel `Normalize`, `ChannelFilter`, `GaussianNoise`, `Rescale`, memmap loading, `chunkify_train=True`, the `copies` oversampling option and `get_sampling_weights` (class-balanced sampling).

## 4.4 Leakage assessment

| Possible leakage path | Status |
|---|---|
| Normalization statistics | Fit on train only. **OK** [Code-verified] |
| Patients across splits | Prevented by patient-wise `strat_fold` [Documented]. Verify with the code in [06](06_data_partitioning.md). |
| Model selection on test | Deep models: the final epoch is used and no test information is consulted. Wavelet+NN checkpoints on **validation** loss. **OK** |
| Threshold tuning (ICBEB) | Thresholds tuned on **training** predictions. No test leakage, but optimistic for the training set. |
| Fmax (arXiv v1) | The paper says its threshold was "optimized on the respective test set" [Published §II‑C], which is optimistic. Fmax was later removed from the code (commit `6f566dc`). |
| Reproduction noise | Noise SD uses `X_test.std()`, a test-set statistic, but only to *corrupt* the data, not to fit anything. Harmless. |
| Reproduction grid search | Uses folds 1–9, so it includes **validation fold 9**. It splits records randomly (`train_test_split`, `StratifiedKFold` on `argmax` of the label vector), which is **not patient-wise**, so a patient's ECGs can fall on both sides of an internal CV split. Fold 10 is untouched, so there is no test leakage. [Code-verified, `Gridsearch.ipynb` cells 9, 11, 22] |
| Stale cache | `raw100.npy` reused across dataset versions. Risk of silent misalignment. |

## 4.5 Illustrative trace (HYPOTHETICAL values, not patient data)

```text
Record ecg_id=12345 (hypothetical), strat_fold=3 → training set
scp_codes = {'IMI': 50.0, 'ABQRS': 0.0, 'SR': 0.0}

1. load: X[i] shape (1000,12); e.g. lead II sample 400 = 1.12 mV (hypothetical)
2. task 'superdiagnostic': IMI → diagnostic_class 'MI'; ABQRS, SR not diagnostic → ignored
   labels = ['MI']  → kept (len>0)
3. multi-hot over classes ['CD','HYP','MI','NORM','STTC'] → y = [0,0,1,0,0]
4. standardize with μ=-0.00078, σ=0.2390: 1.12 → (1.12+0.00078)/0.2390 ≈ 4.69
5. epoch k: random start s=317 → window X[i,317:567,:] shape (250,12)
6. ToTensor → (12,250); batched with 127 others → (128,12,250)
At test time (if fold 10): 7 windows starting at 0,125,...,750 → 7 sigmoid vectors (7,5)
   e.g. MI scores [0.31,0.62,0.55,0.71,0.48,0.40,0.66] → max = 0.71 (hypothetical)
```

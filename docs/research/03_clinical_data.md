# 03 — Clinical Dataset and Variables

> Sources: PhysioNet PTB‑XL v1.0.3 page and files [Documented], the benchmark paper [Published], and the code. The *Scientific Data* article (Wagner et al. 2020) could **not** be accessed (publisher login redirect). Its text is mirrored on the PhysioNet page, which is the basis here. Section, table and figure numbers of the Nature article are therefore not cited. Nothing here was computed from the raw dataset. The few statistics marked "Code-verified (artifact)" come from label arrays the original authors committed to `output/exp0/`.

## 3.1 Dataset characteristics

| Property | Value | Evidence |
|---|---|---|
| Records | **21,837** in v1.0.0/1.0.1, as used by the paper. **21,799** in v1.0.3. | Published §II‑A; Documented (v1.0.3 page). The arithmetic 21,837 − 38 removed = 21,799 is Derived. |
| Unique patients | 18,885 (v1.0.1); 18,869 (v1.0.3) | Published; Documented |
| Records per patient | ≈1.16 on average (21,837 / 18,885). Some patients have multiple ECGs. | Derived |
| Collection | Schiller AG devices, October 1989 – June 1996, Physikalisch‑Technische Bundesanstalt (PTB) | Documented |
| Population | Clinical patients, so a hospital population (not a screening population). Sex 52% male / 48% female. Age range 0–95, median 62, IQR 22. Ages > 89 stored as **300** for privacy. | Documented |
| Duration | 10 s per record | Documented |
| Channels | 12 standard leads: I, II, III, aVR, aVL, aVF, V1–V6. The PhysioNet text lists them as "I, II, III, AVL, AVR, AVF, V1, …, V6". Confirm the actual channel order from `sig_name` in a `.hea` header. | Documented; channel order **Requires execution** |
| Sampling | 500 Hz original (`records500/`, `*_hr`); 100 Hz downsampled copy (`records100/`, `*_lr`) | Documented |
| Units / resolution | 16‑bit, 1 µV/LSB. `wfdb.rdsamp` returns physical units (mV). | Documented. The training-set mean −0.00078 and SD 0.239 in the stored scaler (`output/exp0/data/standard_scaler.pkl`) are consistent with mV [Code-verified artifact]. |
| Format | WFDB (`.dat` signal + `.hea` header), 1,000 records per sub-folder | Documented |
| Raw dimensions | One record: 1,000 × 12 at 100 Hz or 5,000 × 12 at 500 Hz. Full array at 100 Hz: (21,837, 1000, 12) float64 ≈ 2.1 GB in RAM. | Derived |
| Size | 3.0 GB uncompressed; 1.7 GB ZIP | Documented |
| Annotation | A cardiologist report, or a device-generated report, converted into SCP‑ECG statements with a likelihood. Up to two cardiologists. A large fraction validated by a second cardiologist. All records checked by a technical expert for signal quality. | Documented |
| Statements | 71 SCP‑ECG statements: 44 diagnostic, 19 form, 12 rhythm. 4 statements (NDT, NST_, DIG, LNGQT) are both diagnostic and form, so 44 + 15 + 12 = 71. | Documented; Published |
| Inclusion/exclusion | No explicit clinical inclusion criteria are described on the page. v1.0.2/1.0.3 removed 38 duplicate-waveform records. | Documented |
| License | CC BY 4.0 | Documented |

### What one observation is

One **observation = one ECG record** (`ecg_id`). It joins a waveform file with one row of metadata in `ptbxl_database.csv`. The row points to the waveform through `filename_lr`/`filename_hr`. The labels are the keys of the `scp_codes` dictionary in that row. A patient can contribute several observations; the patient-wise `strat_fold` keeps all of them in the same fold.

```text
ptbxl_database.csv row (ecg_id=k)          records100/0xxxx/k_lr.dat/.hea
┌───────────────────────────────┐          ┌─────────────────────────────┐
│ patient_id, age, sex, ...     │  ──────▶ │ 1000 samples × 12 leads (mV)│
│ scp_codes {'NORM':100,'SR':0} │ filename │                             │
│ strat_fold = 7                │   _lr    └─────────────────────────────┘
└───────────────────────────────┘
```

## 3.2 Data dictionary (`ptbxl_database.csv`, 28 columns)

The column list was verified from the CSV header by the research agent [Documented]. "Used by model?" was traced in code. The only columns the benchmark reads are `scp_codes`, `strat_fold`, `filename_lr`/`filename_hr` and the index `ecg_id` (`utils.py:119-123, 159`; `scp_experiment.py:50-57`).

| Variable | Data type | Description | Clinical meaning | Role in experiment | Used by model? |
|---|---|---|---|---|---|
| `ecg_id` | int (index) | Record identifier | — | Row index; aligns X and Y | Indirectly (ordering) |
| `patient_id` | float/int | Patient identifier | Links repeat ECGs | Used to *create* folds (by dataset authors). Not read by the PTB‑XL pipeline. | No |
| `age` | int | Age in years (>89 → 300) | Strong ECG confounder | Paper: age-regression task and subgroup analysis (Tables IV–V). Stratification factor for folds. | No (not in this repo) |
| `sex` | int (0/1) | Sex | ECG amplitudes and intervals differ by sex | Paper: sex classification task. Fold stratification factor. | No |
| `height` | float (often missing) | Height (cm) | Body habitus affects amplitudes | Excluded | No |
| `weight` | float (often missing) | Weight (kg) | As above | Excluded | No |
| `nurse` | pseudonymized id | Recording nurse | Operator effects | Excluded | No |
| `site` | pseudonymized id | Recording site | Site/batch effects | Excluded | No |
| `device` | string | Device model | Hardware/filters differ | Excluded. Could be a shortcut-learning confounder. | No |
| `recording_date` | datetime (shifted per patient) | Acquisition time | Temporal drift | Excluded | No |
| `report` | string (mostly German) | Free-text report | Source of SCP codes | Excluded | No |
| `scp_codes` | dict `{code: likelihood}` | SCP‑ECG statements with likelihood (observed values 0, 15, 35, 50, 80, 100; 0 = unknown) | Diagnosis, form, rhythm | **Target construction.** Only the *keys* are used; likelihood is ignored (`utils.py:181-184`, `243`). | **Yes (labels)** |
| `heart_axis` | categorical | Electrical axis | Axis deviation | Excluded | No |
| `infarction_stadium1/2` | categorical | MI stage | Acute vs. old MI | Excluded | No |
| `validated_by` | id | Validating cardiologist | Label quality | Excluded | No |
| `second_opinion` | bool | Second opinion flag | Label quality | Excluded | No |
| `initial_autogenerated_report` | bool | Report started from device output | Label noise risk | Excluded | No |
| `validated_by_human` | bool | Human-validated | Label quality | Used to build quality-aware folds (folds 9–10 have ≥1 human evaluation) | No |
| `baseline_drift` | string/empty | Drift annotation | Signal quality | Paper: signal-quality task (§III‑D) | No |
| `static_noise` | string/empty | Static noise annotation | Signal quality | Paper: signal-quality task | No |
| `burst_noise` | string/empty | Burst noise annotation | Signal quality | Paper: signal-quality task | No |
| `electrodes_problems` | string/empty | Electrode issues | Lead swap/missing | Excluded | No |
| `extra_beats` | string/empty | Extra beats count/marker | Ectopy | Excluded | No |
| `pacemaker` | string/empty | Pacemaker present | Paced rhythm | Excluded (PACE is also an SCP rhythm code) | No |
| `strat_fold` | int 1–10 | Recommended stratified, patient-wise fold | — | **Partitioning** (`scp_experiment.py:50-57`) | **Yes (split)** |
| `filename_lr` | path | 100 Hz record path | — | **Input loading** (`utils.py:159`) | **Yes (input)** |
| `filename_hr` | path | 500 Hz record path | — | Input loading if `sampling_frequency=500` (`utils.py:166`) | Optional |

`scp_statements.csv` (index = SCP code; columns `description, diagnostic, form, rhythm, diagnostic_class, diagnostic_subclass, Statement Category, SCP-ECG Statement Description, AHA code, aECG REFID, CDISC Code, DICOM Code`) [Documented]. The code reads only `diagnostic`, `form`, `rhythm`, `diagnostic_class` and `diagnostic_subclass` (`utils.py:175-229`).

### Roles summarized

| Role | Variables |
|---|---|
| Direct model input | 12-lead waveform from `filename_lr` (100 Hz) |
| Target construction | `scp_codes` keys and `scp_statements.csv` flags/class mappings |
| Partitioning | `strat_fold` |
| Subgroup analysis (paper, not in repo) | `age`, `sex`, NORM-only "healthy" subset, IVCD clusters |
| Signal-quality assessment (paper, not in repo) | `baseline_drift`, `static_noise`, `burst_noise` |
| Available but excluded | `height`, `weight`, `nurse`, `site`, `device`, `recording_date`, `report`, `heart_axis`, `infarction_stadium*`, `validated_by`, `second_opinion`, `initial_autogenerated_report`, `electrodes_problems`, `extra_beats`, `pacemaker`, and the `scp_codes` likelihood values |

### Why these selections?

- **Signal-only input.** The paper frames the task as end-to-end learning from the raw ECG, as a cardiologist would read it. It explicitly uses no filtering or handcrafted preprocessing for the deep models [Published §II‑B]. The paper does not explain why it leaves out demographics. *Interpretation:* omitting them keeps the benchmark a pure signal-interpretation task and avoids models leaning on age/sex priors.
- **Likelihood ignored.** Not justified in the paper. *Interpretation:* treating any mentioned statement as positive is the simplest consistent rule. The paper instead studies likelihood *afterwards*, against model uncertainty (§IV‑C). A consequence is that statements with likelihood 0 ("unknown") or 15 ("unlikely") count as positive targets **[Code-verified]**.
- **Quality and site columns excluded.** Not discussed. *Interpretation:* they are not available at inference time in a deployment, and they risk leakage or shortcuts.

## 3.3 Published statistics and limitations

| Topic | What is published / documented | What still needs the data |
|---|---|---|
| Demographics | 52% male; age median 62, range 0–95, IQR 22 [Documented] | Age/sex by fold and by superclass; height/weight missingness (in the Nature paper, not extracted here) |
| Superclass distribution (v1.0.3) | NORM 9,514 · MI 5,469 · STTC 5,235 · CD 4,898 · HYP 2,649. The sum exceeds N because of multi-label records. [Documented] | v1.0.1 counts (slightly larger); per-fold counts |
| Labels per record (v1.0.1) | Table I of the paper, e.g. `all`: 0 / 705 / 11,247 / 5,114 / 4,771 records with 0 / 1 / 2 / 3 / ≥4 statements; `form`: 12,849 records have **no** form statement [Published] | — |
| Class imbalance (v1.0.1, `all` task) | Training prevalence ranges from **0.046%** (PRC(S), 8 records) to **77.0%** (SR, 13,426 records). NORM is 43.6%. [Code-verified artifact: `output/exp0/data/y_train.npy`] | Same for other tasks |
| Rare labels in the test fold | 14 of 71 classes have ≤ 3 positives in fold 10: 2AVB 1, PRC(S) 1, 3AVB 2, INJIL 2, INJIN 2, INJLA 2, PMI 2, PSVT 2, TRIGU 2, IPMI 3, SEHYP 3, STE_ 3, SVTAC 3, TAB_ 3 [Code-verified artifact] | — |
| Co-occurrence | Most frequent training pairs: NORM+SR (6,559), ABQRS+SR (2,058), IMI+SR (1,602), ASMI+SR (1,306), LVH+SR (1,221), ABQRS+IMI (1,208) [Code-verified artifact] | Full superclass co-occurrence matrix |
| Multiple recordings per patient | ≈2,950 more records than patients (Derived) | Distribution of ECGs per patient |
| Missing values | Height/weight frequently blank (seen in the first CSV rows) [Documented, anecdotal]. Waveforms: no missing leads reported. | Exact missingness per column; flat-line or missing-lead detection |
| Signal quality | Quality columns exist. Paper's quality task: ≈22% of records carry a noise/drift annotation [Published §III‑D] | Per-type counts; overlap with diagnoses |
| Annotation reliability | Up to two cardiologists; some reports started as automatic device output; folds 9–10 have at least one human evaluation [Documented]. The paper notes the labels are annotations, not clinical ground truth [Published §IV‑B]. | Agreement rates; how `initial_autogenerated_report` relates to likelihood |

Full per-class counts and stored-model AUCs for the `all` task are in [10_model_evaluation.md §10.9](10_model_evaluation.md#109-per-class-results-from-stored-artifacts).

### Statistics that require downloading the data

- per-fold label distributions for all six tasks
- age/sex distribution per label and per fold
- missingness of every metadata column
- ECGs-per-patient histogram
- distribution of likelihood values per statement
- noise-annotation prevalence per lead
- amplitude statistics per lead, and outliers (saturation, flat lines)
- verification that v1.0.3 test-fold membership differs from v1.0.1

Code for these is in [06_data_partitioning.md](06_data_partitioning.md) and [13_reproduction_guide.md](13_reproduction_guide.md).

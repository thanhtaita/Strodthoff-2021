# 05 — Label Processing and Target Construction

## 5.1 The annotation system

PTB‑XL encodes each report as **SCP‑ECG statements**. SCP‑ECG is a European standard vocabulary for ECG interpretation [Documented]. Each record stores a dictionary `scp_codes = {code: likelihood}`:

- **code:** e.g. `NORM` (normal ECG), `IMI` (inferior myocardial infarction), `SR` (sinus rhythm), `PVC` (premature ventricular complex).
- **likelihood:** observed values are 0, 15, 35, 50, 80 and 100. 0 means "unknown/not specified". The paper describes the values as extracted from keywords in the report text, e.g. "probable" or "cannot be excluded" [Published §IV‑C; Documented]. Rhythm and form statements typically carry 0.

`scp_statements.csv` gives each code's metadata:
- flags `diagnostic`, `form` and `rhythm`. These are not exclusive: NDT, NST_, DIG and LNGQT are both diagnostic and form.
- for diagnostic codes, a `diagnostic_subclass` and a `diagnostic_class`, the 5 superclasses NORM, MI, STTC, CD, HYP [Documented].

```text
superclass (5)        subclass (≈23)            diagnostic statement (44)
MI ─────────────────── IMI ───────────────────── IMI, ILMI, IPLMI, IPMI, ...
   └────────────────── AMI ───────────────────── ASMI, AMI, ALMI, ...
CD ─────────────────── CLBBB / CRBBB / _AVB ...  CLBBB, CRBBB, 1AVB, 2AVB, 3AVB, ...
...
```

The example mappings above are illustrative. Read the exact mapping from `scp_statements.csv`.

## 5.2 How each task's targets are built

All tasks start from `compute_label_aggregations(df, folder, task)` (`code/utils/utils.py:171-245`), followed by `select_data` (`utils.py:247-315`).

| Task (`exp`) | Rule in code | Code location |
|---|---|---|
| `all` (exp0) | All keys of `scp_codes` | `utils.py:242-243` |
| `diagnostic` (exp1) | Keys whose `diagnostic == 1` | `utils.py:179-184, 204-207` |
| `subdiagnostic` (exp1.1) | Each diagnostic key → its `diagnostic_subclass`; duplicates removed | `utils.py:186-193, 208-210` |
| `superdiagnostic` (exp1.1.1) | Each diagnostic key → its `diagnostic_class` | `utils.py:195-202, 211-213` |
| `form` (exp2) | Keys whose `form == 1` | `utils.py:214-227` |
| `rhythm` (exp3) | Keys whose `rhythm == 1` | `utils.py:228-241` |

Then, in `select_data`:
1. **Frequency filter.** Keep labels with count > `min_samples` (= 0), i.e. keep all of them.
2. **Record filter.** Keep records with ≥ 1 task label.
3. **Encoding.** `MultiLabelBinarizer().fit(...)` then `.transform(...)` gives an (N, C) 0/1 matrix. Columns are the **alphabetically sorted** label names (`mlb.classes_`).
4. **Persistence.** The binarizer is pickled to `output/<exp>/data/mlb.pkl` so the column order can be recovered later.

### Uncertain annotations

**Likelihood is ignored.** Any code present in the dictionary is a positive label, including codes with likelihood 0 ("unknown") or 15 ("unlikely") [Code-verified: only `y_dic.keys()` is read]. This choice is undocumented in the paper. The paper uses likelihood only in the post-hoc uncertainty analysis [Published §IV‑C]. One consequence is that low-confidence annotations add label noise, which bounds achievable AUC.

### Hierarchy consistency

A record labelled `IMI` is automatically positive for subclass `IMI` and superclass `MI`, because each coarse label is derived from the fine ones. The paper also tests propagating fine-level *predictions* upward: summing child probabilities, capped at 1. That gives results "largely compatible" with models trained directly on coarse labels [Published §IV‑A, Fig. 5]. This propagation is **not** implemented in the repository.

## 5.3 Why this is multi-label, not multiclass

A **multiclass** problem has exactly one correct class per record, so softmax outputs sum to 1. Here a record usually has **several** simultaneous statements:

- the `all` task averages 2.80 labels per record in training [Code-verified artifact].
- the most common pair is NORM + SR (6,559 training records): a normal ECG *and* sinus rhythm.
- in the training set, 550 records have 1 label, 9,005 have 2, 4,014 have 3, 2,138 have 4, and so on, up to 9 labels.

Consequences:
- one **sigmoid** per output and **binary cross-entropy** summed over labels: `F.binary_cross_entropy_with_logits` (`fastai_model.py:312-313`)
- per-label evaluation (macro AUC)
- the Gridsearch notebook stratifies on `y.argmax(axis=1)`, which takes the first positive column. That treats a multi-label problem as multiclass and stratifies only crudely [Code-verified, `Gridsearch.ipynb` cell 22].

## 5.4 Illustrative transformation (HYPOTHETICAL record)

```text
scp_codes = {'ASMI': 80.0, 'IMI': 35.0, 'ABQRS': 0.0, 'SR': 0.0}
scp_statements flags (illustrative):
  ASMI: diagnostic, subclass AMI, class MI
  IMI : diagnostic, subclass IMI, class MI
  ABQRS: form ; SR: rhythm

all            -> ['ABQRS','ASMI','IMI','SR']            → 71-dim vector, ones at those 4 columns
diagnostic     -> ['ASMI','IMI']                         → 44-dim vector, 2 ones
subdiagnostic  -> ['AMI','IMI']                          → ≈23-dim vector, 2 ones
superdiagnostic-> ['MI']                                 → [CD,HYP,MI,NORM,STTC] = [0,0,1,0,0]
form           -> ['ABQRS']                              → 19-dim vector, 1 one
rhythm         -> ['SR']                                 → 12-dim vector, 1 one
(likelihoods 80/35/0/0 are discarded)
```

## 5.5 Final label order

From the stored binarizer of the `all` task [Code-verified, `output/exp0/data/mlb.pkl`]:

`1AVB, 2AVB, 3AVB, ABQRS, AFIB, AFLT, ALMI, AMI, ANEUR, ASMI, BIGU, CLBBB, CRBBB, DIG, EL, HVOLT, ILBBB, ILMI, IMI, INJAL, INJAS, INJIL, INJIN, INJLA, INVT, IPLMI, IPMI, IRBBB, ISCAL, ISCAN, ISCAS, ISCIL, ISCIN, ISCLA, ISC_, IVCD, LAFB, LAO/LAE, LMI, LNGQT, LOWT, LPFB, LPR, LVH, LVOLT, NDT, NORM, NST_, NT_, PAC, PACE, PMI, PRC(S), PSVT, PVC, QWAVE, RAO/RAE, RVH, SARRH, SBRAD, SEHYP, SR, STACH, STD_, STE_, SVARR, SVTAC, TAB_, TRIGU, VCLVH, WPW`

Two subsets are derived from this list and need checking against `scp_statements.csv` [Derived; verify]:
- Rhythm (12): SR, AFIB, STACH, SBRAD, SARRH, PACE, SVARR, BIGU, AFLT, SVTAC, PSVT, TRIGU.
- Form (19): ABQRS, DIG, HVOLT, INVT, LNGQT, LOWT, LPR, LVOLT, NDT, NST_, NT_, PAC, PRC(S), PVC, QWAVE, STD_, STE_, TAB_, VCLVH.

## 5.6 Task comparison table

Sample counts below are **records with ≥ 1 task label** for v1.0.1. They are derived from paper Table I as 21,837 minus the records with 0 labels. Per-split counts need the pipeline to be executed, except for `all`.

| Experimental task | Prediction targets | Number of labels | Published / derived sample count | Clinical objective |
|---|---|---|---|---|
| `all` (exp0) | Every SCP statement | 71 [Code-verified] | 21,837 (train 17,441 / val 2,193 / test 2,203) [Code-verified artifact] | Full report generation |
| `diagnostic` (exp1) | 44 diagnostic statements | 44 [Published; consistent with all 44 present in exp0] | 21,430 [Derived] | Specific diagnoses (e.g. IMI vs. ASMI) |
| `subdiagnostic` (exp1.1) | Diagnostic subclasses | 23 per §IV‑A and README; §II‑A says 24 [Published, inconsistent]. **Requires execution** | 21,430 [Derived] | Mid-level diagnostic grouping |
| `superdiagnostic` (exp1.1.1) | NORM, MI, STTC, CD, HYP | 5 | 21,430 [Derived] | Coarse triage |
| `form` (exp2) | Morphology statements | 19 | 8,988 [Derived] | Waveform-shape abnormalities |
| `rhythm` (exp3) | Rhythm statements | 12 | 21,066 [Derived] | Arrhythmia detection |

**Discrepancy:** the reproduction paper states 40 diagnostic and 70 "all" classes (`content.tex` line 92). The code with `min_samples=0` produces 71 for `all` [Code-verified artifact]. The reproduction's figures look like transcription errors. *Interpretation.*

## 5.7 What / How / Why / Evidence / Implications / Experimentation

| | |
|---|---|
| What | Six multi-hot target matrices derived from one annotation dictionary |
| How | Flag-based filtering plus class mapping via `scp_statements.csv`, then `MultiLabelBinarizer` |
| Why | Clinically meaningful granularities, from coarse triage to a full report [Published §II‑A] |
| Evidence | `utils.py:171-315`; paper Table I |
| Implications | Rare classes (1–3 test positives) make macro AUC noisy. Ignoring likelihood adds label noise. "Form" has far fewer records. |
| Experimentation | Weight targets by likelihood (soft labels) or drop codes with likelihood < 50; set `min_samples` = 10 or 50 to test how rare classes affect macro AUC; add hierarchical consistency |

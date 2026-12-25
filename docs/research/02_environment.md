# 02 — Environment Setup and Reproducibility

> Nothing in this document was installed or executed. Commands are a plan for later use.

## 2.1 Three different environments exist

| Environment | Source | Python | Deep learning stack | Status |
|---|---|---|---|---|
| **A. Original research environment** | `ecg_env.yml` (byte-identical to upstream helme repo) | 3.8.6 | PyTorch 1.4.0, torchvision 0.5.0, cudatoolkit 10.0.130, fastai 1.0.61, TensorFlow 2.3.0 / Keras 2.4.3 | Code-verified (file). Linux-only: pins `ld_impl_linux-64`, `libgcc-ng`. |
| **B. Reproduction's pinned requirements** | `requirements.txt` | Comment says "Tested against Python 3.11" | torch 2.0.1, torchvision 0.15.2, fastai 1.0.61, TensorFlow 2.18.0 | Code-verified (file). Not tested here. |
| **C. Reproduction as actually run (Colab notebook)** | `PTB_XL_experiments.ipynb` | Colab default at the time (≈3.8–3.10) | `pip install fastai==1.0.61` over Colab's preinstalled torch. Uses a patched fastai fork (`github.com/Bsingstad/fastai`) to fix the progress bar. | Published (reproduction §3). The notebook itself only runs `pip install fastai==1.0.61`, so where the patched fork comes in is undocumented. |

### Dependency table

Versions in column 2 come from `ecg_env.yml` (A) and `requirements.txt` (B).

| Dependency | Required version (A / B) | Purpose in this project | Essential or optional | Compatibility concerns |
|---|---|---|---|---|
| Python | 3.8.6 / 3.11 | Runtime | Essential | Colab now ships Python 3.12. torch 2.0.1 has no 3.12 wheels. [Derived from PyTorch wheel availability; verify] |
| numpy | 1.19.4 / 1.26.4 | Arrays; `.dump()`/`np.load(allow_pickle=True)` for every artifact | Essential | numpy ≥1.24 refuses ragged `np.array([...])` without `dtype=object`. This affects ICBEB (variable-length records) in `load_raw_data_icbeb` and `apply_standardizer`. [Code-verified pattern; Requires execution] |
| pandas | 1.1.4 / 2.2.3 | Metadata, label aggregation, result tables | Essential | `ICBEBE_table` uses `DataFrame.ix` (`utils.py:425-426`), which was removed in pandas 1.0. The function fails even in env A (pandas 1.1.4). [Code-verified + Derived] |
| scikit-learn | 0.23.2 / 1.5.2 | `StandardScaler`, `MultiLabelBinarizer`, `roc_auc_score`, `roc_curve` | Essential | Pickled scalers/binarizers in `output/exp0/data/*.pkl` were written by sklearn 0.23.2. Newer versions warn on unpickling and may break. [Code-verified: `_sklearn_version: '0.23.2'` inside the pickle] |
| wfdb | 3.1.1 / 4.1.2 | Reading WFDB `.dat/.hea` waveforms (`wfdb.rdsamp`) | Essential | API is stable for `rdsamp` |
| PyTorch | 1.4.0 / 2.0.1 | Tensors, models, training | Essential for 6 of 7 models | fastai 1.0.61 was built for torch 1.x. Behaviour on torch 2.x is **Requires execution**. |
| torchvision | 0.5.0 / 0.15.2 | Dependency of fastai v1 | Essential (import-time) | Must match the torch version |
| fastai | 1.0.61 / 1.0.61 | `Learner`, `DataBunch`, one-cycle, `lr_find`, `GradientClipping`, `SaveModelCallback` | Essential for 6 of 7 models | fastai v1 is unmaintained. The v2 API is incompatible: `from fastai.basic_train import *` fails in v2. |
| fastprogress | 1.0.0 / 1.0.3 | Progress bars used by fastai | Essential (import-time) | The reproduction patched the progress bar for notebooks [Published] |
| cudatoolkit | 10.0.130 / (bundled) | GPU kernels | Essential for GPU | CUDA 10.0 has no Ampere (A100) support. T4 (Turing, sm_75) is supported. |
| TensorFlow / Keras | 2.3.0 + Keras 2.4.3 / 2.18.0 (Keras 3) | `Wavelet+NN` classifier (`wavelet.py` imports `keras.*`); the reproduction's TF Inception Time | Essential for Wavelet+NN and for `your_model.py` | Keras 3 saves `.h5` as legacy format; `load_model('best_loss_model.h5')` should work. **Requires execution** |
| PyWavelets | 1.1.1 / 1.7.0 | `pywt.wavedec` features | Essential for Wavelet+NN | Stable |
| scipy | 1.5.3 / 1.13.1 | Stats features, Butterworth helpers (unused), `zoom` (ICBEB conversion) | Essential | — |
| scikit-image | 0.17.2 / 0.24.0 | `transform.resize` in an unused `Rescale` transform (`timeseries_utils.py`) | Import-time only | — |
| tqdm | 4.54.0 / 4.66.5 | Progress | Optional | — |
| matplotlib | 3.3.2 / 3.9.2 | `lr_find.png`, `losses.png`, `plt.show()` inside `perform()` | Import-time | — |
| GitPython, wget, seaborn | — / pinned | Colab notebooks only | Optional | — |

Most of `ecg_env.yml` (mayavi, vtk, mne, dipy, spacy…) is never imported by the benchmark code. The reproduction's `requirements.txt` comment says it lists only imported packages, which matches what `grep import` shows.

## 2.2 Hardware

| Item | Value | Evidence |
|---|---|---|
| Authors' hardware | Not stated in the arXiv text read | Published (absence) |
| Original README | "will take up to several hours" for all experiments | Documented (upstream README) |
| Reproduction hardware | Google Colab Pro, 32 GB RAM, 1× NVIDIA P100 or 1× NVIDIA T4 | Published (reproduction summary, `paper/source files/summary.tex`) |
| Reproduction runtimes | **Not reported** | Published (absence) |
| GPU required? | Practically yes for the 6 deep models. The fine-tuning branch hard-codes `.cuda()` (`fastai_model.py:250`). | Code-verified |
| Hardware acceleration config | None explicit. fastai v1 uses `defaults.device` (CUDA if available). No mixed precision (`to_fp16` never called). No multi-GPU. | Code-verified (absence) + fastai v1 library behaviour |
| CPU parallelism | `multiprocessing.Pool(18)` for wavelet features (`wavelet.py:76`); `Pool(20)` for bootstrap evaluation (`scp_experiment.py:189`) | Code-verified |

## 2.3 Random seeds and determinism

| Source of randomness | Seeded? | Location |
|---|---|---|
| PTB‑XL fold assignment | Fixed by the dataset (`strat_fold` column) | Documented |
| ICBEB fold assignment | `np.random.seed(0)` | `code/utils/stratisfy.py:72` |
| Weight initialization (`kaiming_normal_`) | **No** | `basic_conv1d.py:73-86` |
| Random 2.5 s training crops | **No.** Python `random` inside DataLoader workers | `timeseries_utils.py:230` |
| Batch shuffling (fastai DataLoader) | **No** | fastai v1 default |
| Dropout | **No** | — |
| Bootstrap resamples | **No** `np.random.seed`. Indices are dumped to `test_bootstrap_ids.npy` and can be reloaded with `dumped_bootstraps=True`. | `utils.py:68-76`; `scp_experiment.py:155-169` |
| Noise injection (reproduction) | **No** | `scp_experiment.py:64-66` |
| cuDNN algorithm choice | Not set (`torch.backends.cudnn.deterministic` never set) | Code-verified (grep: no `seed`/`deterministic`/`cudnn` in `code/` except `stratisfy.py`) |
| TF Inception, Wavelet+NN (Keras) | **No** | — |

**Consequence.** Two runs of `reproduce_results.py` will give different numbers. The reproduction repeated everything 3 times. For example, xresnet1d101 on `all` gave 0.928, 0.926 and 0.922 [Published, reproduction appendix tables]. This run-to-run spread of ±0.003 is comparable in size to many between-model gaps in Table II. See [10_model_evaluation.md](10_model_evaluation.md).

Nondeterministic GPU operations: cuDNN convolution backward and LSTM kernels may be nondeterministic. Seeds alone would therefore not make runs bit-identical without `torch.use_deterministic_algorithms(True)`. [Derived from PyTorch documentation; verify]

## 2.4 Dataset version: the most important reproducibility trap

| Fact | Evidence |
|---|---|
| The paper used 21,837 records / 18,885 patients, which is PTB‑XL v1.0.0/1.0.1 | Published §II‑A |
| The repository's stored labels total 17,441 + 2,193 + 2,203 = **21,837** records, so they were produced with v1.0.0/1.0.1 | Code-verified (`output/exp0/data/y_*.npy` shapes) |
| The current PhysioNet release v1.0.3 has **21,799** records / 18,869 patients. v1.0.2 removed 36 duplicate-waveform records and changed some labels. v1.0.3 removed 2 more. | Documented (PhysioNet release notes, changelogs) |
| The reproduction notebook downloads **v1.0.3** but the reproduction paper still cites 21,837 / 18,885 | Code-verified (`PTB_XL_experiments.ipynb` cell 4) + Published |
| `load_dataset` recognizes PTB‑XL only if the folder's name is exactly `ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1` (`utils.py:117`). Upstream it was `ptbxl` (changed in commit `d6d0aaa`, 2022‑09‑19). | Code-verified (git history) |
| `get_datasets.sh` in this repo extracts to `data/ptbxl/`, and the Colab notebook passes `.../...-1.0.3/`. **Neither matches the 1.0.1 string.** `load_dataset` then falls through both branches and fails with `UnboundLocalError` on `return X, Y`. | Code-verified logic; Requires execution to observe |

**How to run v1.0.3 without modifying code:** create a symbolic link whose name is the expected 1.0.1 string and that points to the 1.0.3 folder (see §2.6). Record in your lab notes that the data is actually v1.0.3. Test-set results will then not be strictly comparable to the paper. Fold 10 changes slightly because v1.0.2 "preferentially removed" duplicates from folds 9 and 10 [Documented, v1.0.2 changelog].

## 2.5 Known reproduction difficulties

| Difficulty | Source |
|---|---|
| fastai v1 progress bar breaks in Colab/Jupyter, which required a patched fork | Published (reproduction §3) |
| Adding a custom model via the template took longer than expected; configuration details were missed | Published (reproduction §5 "What was difficult") |
| ICBEB2018 download host (Aliyun bucket) has been deleted | Documented (`README.md`, `get_datasets.sh` comments) |
| Hard-coded dataset folder name check (`utils.py:117`) | Code-verified |
| `ICBEBE_table` uses removed `.ix` | Code-verified |
| `metric_func` early-stopping on `"fmax"` reads `evaluate_experiment(...)["Fmax"]` (`fastai_model.py:93-94`), but Fmax was removed from `evaluate_experiment` in upstream commit `6f566dc` (2020‑08‑19). Any `*_fmax_*` config would fail with `KeyError`. | Code-verified (git history) |
| `reproduce_results.py` in this fork requires 3 CLI args; upstream hard-codes `../data/ptbxl/` etc. | Code-verified + upstream file |
| Running everything also trains 7 TensorFlow Inception variants per task (`reproduce_results.py:20-26`), roughly doubling runtime | Code-verified |

## 2.6 Proposed Google Colab configuration (plan only, not executed)

Two options are offered, and both carry the tag **[Estimated / Requires execution]**.

### Option 1 — "Faithful" environment (recommended for reproducing numbers)

Colab's system Python is 3.12, and fastai 1.0.61 needs torch 1.x. Create an isolated Python 3.9 environment with micromamba and run the scripts through it.

```bash
# Cell 1: isolated env (≈5–10 min)
!curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba
!./bin/micromamba create -y -p /content/ecgenv -c conda-forge python=3.9
!/content/ecgenv/bin/pip install "torch==1.13.1+cu117" "torchvision==0.14.1+cu117" \
    --extra-index-url https://download.pytorch.org/whl/cu117
!/content/ecgenv/bin/pip install fastai==1.0.61 fastprogress==1.0.3 "numpy<1.24" "pandas<2" \
    "scikit-learn<1.3" wfdb==4.1.2 PyWavelets scipy scikit-image matplotlib tqdm "tensorflow==2.11.*"
!/content/ecgenv/bin/python -c "import torch, fastai; print(torch.__version__, torch.cuda.is_available(), fastai.__version__)"
```

Rationale:
- torch 1.13.1 is the last 1.x release and ships cu117 wheels that run on Colab's T4 driver.
- numpy < 1.24 keeps ragged-array behaviour.
- pandas < 2 avoids the 2.x deprecations.
- TF 2.11 keeps Keras 2 semantics for `wavelet.py`.

```bash
# Cell 2: code + data
!git clone https://github.com/Bsingstad/Strodthoff-2021.git /content/repo
!mkdir -p /content/data && cd /content/data && \
  wget -q -O ptbxl.zip "https://physionet.org/content/ptb-xl/get-zip/1.0.3/" && unzip -q ptbxl.zip
# Satisfy the hard-coded folder check WITHOUT editing code (utils.py:117):
!ln -s /content/data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 \
       /content/data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1
!ls /content/data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1/ | head
```

```bash
# Cell 3: persistent outputs (optional)
from google.colab import drive; drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/ptbxl_runs/run_001/
```

Directory configuration: the scripts concatenate strings, so **every folder argument must end with `/`**. Imports are relative to `code/`, so always `cd /content/repo/code` before running.

### Option 2 — "Modernized" environment (recommended for your own new experiments)

Use Colab's native Python 3.12 + torch 2.x. Port only what you need into plain PyTorch:
- `TimeseriesDatasetCrops`
- the five architectures, which are plain `nn.Module`s depending only on `fastai.layers.Flatten`/`bn_drop_lin`, both trivial to reimplement
- a one-cycle schedule (`torch.optim.lr_scheduler.OneCycleLR`) with `AdamW(weight_decay=1e-2)`
- the evaluation functions

This is a re-implementation. Before you trust it, validate it against the faithful environment on one task.

### Original vs. modernized: what changes

| Aspect | Original (A) | Modernized (Option 2) | Risk |
|---|---|---|---|
| Optimizer | fastai v1 `Adam` with `true_wd=True` (decoupled weight decay = AdamW), betas (0.9, 0.99) [fastai 1.0.61 defaults; verify] | `torch.optim.AdamW(betas=(0.9,0.99), weight_decay=1e-2)` | Subtle: fastai applies wd as `lr*wd`, the same as AdamW |
| LR schedule | `fit_one_cycle`: div_factor 25, pct_start 0.3, cosine annealing, momentum cycled 0.95→0.85 [fastai v1 defaults; verify] | `OneCycleLR(max_lr, pct_start=0.3, div_factor=25, final_div_factor=1e4, base_momentum=0.85, max_momentum=0.95)` | Small numeric differences |
| Output activation for `predict` | fastai `get_preds` applies sigmoid for `binary_cross_entropy_with_logits` [library behaviour; stored predictions lie in [0,1], Code-verified] | Apply `torch.sigmoid` yourself | Forgetting it leaves AUC unchanged but breaks calibration and threshold metrics |

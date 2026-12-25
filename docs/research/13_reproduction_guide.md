# 13 — Practical Reproduction Guide (Google Colab, staged)

> This is a **plan**; none of it has been executed. It uses the "faithful" environment from [02 §2.6](02_environment.md#26-proposed-google-colab-configuration-plan-only-not-executed): a micromamba env at `/content/ecgenv`, the repo at `/content/repo` and data under `/content/data`.
>
> Run Python as scripts (`%%writefile x.py` then `!/content/ecgenv/bin/python x.py`) from `/content/repo/code`, so the env's interpreter, the relative imports and `multiprocessing` all behave.
>
> Duration estimates are **[Estimated]** (see [09](09_computational_resources.md)).

Common header for the scripts below (`common.py`):
```python
# /content/repo/code/common.py
import os, sys, random, numpy as np
DATA = "/content/data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1/"  # symlink → 1.0.3
OUT  = "/content/drive/MyDrive/ptbxl_runs/run_001/"   # trailing slash required
os.makedirs(OUT, exist_ok=True)
def seed_all(s=0):
    random.seed(s); np.random.seed(s)
    try:
        import torch; torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    except ImportError: pass
```
Seeding from *your* script makes runs more repeatable but not bit-identical, because DataLoader workers and cuDNN still vary.

## Stage 1 — Configure the environment
- **Objective:** a working fastai v1 + torch 1.x + GPU stack.
- **Commands:** Option 1 cells 1–2 in [02 §2.6](02_environment.md#option-1--faithful-environment-recommended-for-reproducing-numbers). Then:

```bash
!/content/ecgenv/bin/python -c "import torch,fastai,wfdb,sklearn,pandas,numpy,pywt,tensorflow as tf; \
print(torch.__version__, torch.cuda.get_device_name(0), fastai.__version__, numpy.__version__, pandas.__version__, tf.__version__)"
!cd /content/repo/code && /content/ecgenv/bin/python -c "from models.fastai_model import fastai_model; print('fastai_model import OK')"
```

- **Files:** `requirements.txt`, `ecg_env.yml`.
- **Inputs/outputs:** none → printed versions.
- **Compute:** CPU; 5–15 min.
- **Verify:** GPU name shows "Tesla T4"; fastai 1.0.61; the import succeeds.
- **Failure modes:**
  - pip resolver conflicts (fastai 1.0.61 pulls spacy and others; pin numpy < 1.24 *after* fastai)
  - `torch.cuda.is_available()` False (runtime type is not GPU)
  - `ImportError` from fastai v1 on newer torch
- **You should be able to answer:**
  - Why can't fastai 1.0.61 run on Colab's default Python/torch?
  - Which packages are import-time only?

## Stage 2 — Download and inspect the dataset
- **Objective:** know what is on disk and which version you have.
- **Commands:** download, unzip and symlink as in [02 §2.6](02_environment.md#26-proposed-google-colab-configuration-plan-only-not-executed). Then:

```python
import pandas as pd, ast
from common import DATA
df = pd.read_csv(DATA+"ptbxl_database.csv", index_col="ecg_id")
print(len(df), df.patient_id.nunique())          # v1.0.3: 21799 / 18869
print(df.columns.tolist())
print(df.strat_fold.value_counts().sort_index())
print(df[["age","sex","height","weight"]].describe(include="all"))
print(df.isna().mean().sort_values(ascending=False).head(10))
stm = pd.read_csv(DATA+"scp_statements.csv", index_col=0)
print(stm[["diagnostic","form","rhythm"]].sum())  # expect 44/19/12
```

Also run the partition checks from [06 §6.5](06_data_partitioning.md#65-verification-code-to-run-after-downloading-the-data).

- **Files:** `get_datasets.sh` (reference only; it extracts to `data/ptbxl/`, which does **not** satisfy `utils.py:117`).
- **Outputs:** about 3.0 GB of files and summary tables.
- **Compute:** 5–10 min (download speed dependent).
- **Verify:**
  - 28 columns
  - 10 folds
  - zero patients shared across folds
  - `validated_by_human` ≈ 1 in folds 9–10
  - 71 statements
- **Failure modes:** PhysioNet throttling (retry, or use `wget -c`); Colab disk filling up (≈80 GB free is fine).
- **Answer:**
  - What is one observation?
  - How many ECGs per patient?
  - Which version are you on, and how does it differ from the paper's?

## Stage 3 — Load and visualize one recording
```python
import wfdb, matplotlib.pyplot as plt, ast
from common import DATA
import pandas as pd
df = pd.read_csv(DATA+"ptbxl_database.csv", index_col="ecg_id")
row = df.iloc[0]
sig, meta = wfdb.rdsamp(DATA + row.filename_lr)
print(sig.shape, meta["sig_name"], meta["units"], meta["fs"])   # (1000,12), lead order, mV, 100
print(ast.literal_eval(row.scp_codes))
fig, axs = plt.subplots(12, 1, figsize=(12, 16), sharex=True)
for i, ax in enumerate(axs): ax.plot(sig[:, i]); ax.set_ylabel(meta["sig_name"][i])
plt.savefig("ecg_example.png")
sig_hr, _ = wfdb.rdsamp(DATA + row.filename_hr); print(sig_hr.shape)  # (5000,12)
```
- **Files:** `utils.load_raw_data_ptbxl` (`utils.py:154`).
- **Compute:** seconds.
- **Verify:** lead order (it determines channel indices); amplitudes in the mV range (QRS about 0.5–2 mV).
- **Failure modes:** a path without `filename_lr` prefix handling (the filename already includes `records100/...`).
- **Answer:**
  - What does 2.5 s (250 samples) contain?
  - What is lost going from 500 to 100 Hz?

## Stage 4 — Prepare model inputs and targets
```python
from utils import utils
from common import DATA, OUT
data, raw = utils.load_dataset(DATA, 100)                 # first run ~3-10 min; creates DATA/raw100.npy
for task in ["superdiagnostic","rhythm","form"]:
    lab = utils.compute_label_aggregations(raw.copy(), DATA, task)
    X, Y, y, mlb = utils.select_data(data, lab, task, 0, OUT)
    print(task, X.shape, y.shape, list(mlb.classes_)[:10], y.sum(0)[:5], y.sum(1).mean())
```
- **Files:** `utils.py:116-315`.
- **Outputs:** `(N,1000,12)`, `(N,C)` and `mlb.pkl`. Note: `select_data` writes `mlb.pkl` into `OUT`.
- **Compute:** about 2 GB RAM per copy.
- **Verify:** C = 5 / 12 / 19; N close to the [05 §5.6](05_label_construction.md#56-task-comparison-table) values (lower on v1.0.3); labels per record > 1 for `all`.
- **Failure modes:**
  - `UnboundLocalError` in `load_dataset` (folder-name check; use the symlink)
  - stale `raw100.npy` from another version (delete it)
  - RAM exhaustion (free tier)
- **Answer:**
  - Why multi-label?
  - Which records were dropped, and why?
  - What happens to likelihood values?

## Stage 5 — Construct train/val/test partitions
```python
from experiments.scp_experiment import SCP_Experiment
from common import DATA, OUT
e = SCP_Experiment("exp1.1.1", "superdiagnostic", DATA, OUT, models=[])
e.prepare()
print(e.X_train.shape, e.X_val.shape, e.X_test.shape)
print(e.y_train.mean(0).round(3), e.y_val.mean(0).round(3), e.y_test.mean(0).round(3))
print("train mean/std after scaling:", e.X_train.mean().round(4), e.X_train.std().round(4))
import pickle; ss = pickle.load(open(OUT+"exp1.1.1/data/standard_scaler.pkl","rb")); print(ss.mean_, ss.scale_)
```
- **Files:** `scp_experiment.py:38-85`, `utils.py:317-334`.
- **Outputs:** `exp1.1.1/data/*`, plus the naive predictions.
- **Verify:**
  - roughly 80/10/10 split
  - prevalences within about 1–2 points across splits
  - train mean ≈ 0, SD ≈ 1
  - val/test SD close to 1 but not exactly 1
  - μ ≈ −0.0008 and σ ≈ 0.24 mV
- **Answer:**
  - Why fit the scaler on train only?
  - Why is the split patient-wise?
  - What is fold 9 used for by the deep models? (Almost nothing.)

## Stage 6 — Inspect one model and do a forward pass
```python
import torch
from models.xresnet1d import xresnet1d101
from models.resnet1d import resnet1d_wang
from models.basic_conv1d import weight_init
for name, m in [("resnet1d_wang", resnet1d_wang(num_classes=5, input_channels=12, kernel_size=5, ps_head=0.5, lin_ftrs_head=[128])),
                ("xresnet1d101", xresnet1d101(num_classes=5, input_channels=12, kernel_size=5, ps_head=0.5, lin_ftrs_head=[128]))]:
    m.apply(weight_init); m.eval()
    x = torch.randn(4, 12, 250)
    hooks = [l.register_forward_hook(lambda mod, i, o, n=n: print(n, tuple(o.shape)))
             for n, l in m.named_children()]
    with torch.no_grad(): out = m(x)
    print(name, "params", sum(p.numel() for p in m.parameters()), "out", tuple(out.shape))
    for h in hooks: h.remove()
```
- **Verify:**
  - parameter counts 472,704 + 129·5 = 473,349 (resnet1d_wang) and 3,641,856 + 645 = 3,642,501 (xresnet1d101), from [07](07_model_architectures.md)
  - output `(4,5)` logits
  - intermediate lengths 250 → 125 → 63 (resnet) and 125 → 63 → 63 → 32 → 16 → 8 (xresnet)
- **Compute:** CPU; seconds.
- **Answer:**
  - Where does the time dimension disappear?
  - Why can the same model take 250 or 1,000 samples?

## Stage 7 — Miniature training experiment
```python
from experiments.scp_experiment import SCP_Experiment
from common import DATA, OUT, seed_all
import time, torch
seed_all(0)
conf = {'modelname':'fastai_resnet1d_wang_ep5', 'modeltype':'fastai_model', 'parameters':dict(epochs=5)}
e = SCP_Experiment("mini_superdiag", "superdiagnostic", DATA, OUT, [conf])
t=time.perf_counter(); e.prepare(); print("prepare s", time.perf_counter()-t)
t=time.perf_counter(); e.perform(); print("perform s", time.perf_counter()-t,
      "peak GPU MB", torch.cuda.max_memory_allocated()/2**20)
```
- **Files:** `fastai_model.py`, `timeseries_utils.py`.
- **Outputs:** `lr_find.png`, `losses.png`, `.pth`, `y_*_pred.npy`, and an ensemble folder (here it equals this one model).
- **Compute:** T4, roughly 2–5 min. **Record the real time and memory**; this calibrates every estimate in [09](09_computational_resources.md).
- **Verify:**
  - training loss decreases
  - validation loss is reasonable
  - predictions lie in [0,1] with shape (N_test, 5)
- **Failure modes:** CUDA OOM (unlikely); fastprogress display errors in notebooks (run as a script); `KeyError` if `early_stopping="fmax"`.
- **Answer:**
  - What does one-cycle do to the LR?
  - Why is validation evaluated on 7 windows?

## Stage 8 — Evaluate
```python
e.evaluate(n_bootstraping_samples=100, bootstrap_eval=True, dumped_bootstraps=False)
import pandas as pd
print(pd.read_csv(OUT+"mini_superdiag/models/fastai_resnet1d_wang_ep5/results/te_results.csv", index_col=0))
# extra metrics on the same predictions:
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
y = np.load(OUT+"mini_superdiag/data/y_test.npy", allow_pickle=True)
p = np.load(OUT+"mini_superdiag/models/fastai_resnet1d_wang_ep5/y_test_pred.npy", allow_pickle=True)
print("per-class AUC", roc_auc_score(y, p, average=None).round(3))
print("macro AUPRC", average_precision_score(y, p, average="macro").round(3))
```
- **Verify:** naive = 0.5; `lower ≤ point ≤ upper`; remember these are 5th/95th percentiles.
- **Answer:**
  - Why is AUC threshold-free?
  - Why does the bootstrap reject some resamples?
  - Is this a 95% interval?

## Stage 9 — Reproduce one published benchmark
- **Target:** `superdiagnostic` × `resnet1d_wang`, the paper's best on this task: 0.930, interval ±0.005–0.006.
```python
from configs.fastai_configs import conf_fastai_resnet1d_wang
e = SCP_Experiment("exp1.1.1", "superdiagnostic", DATA, OUT, [conf_fastai_resnet1d_wang])
e.prepare(); e.perform(); e.evaluate(n_bootstraping_samples=100, bootstrap_eval=True, dumped_bootstraps=False)
```
- Repeat with 3 seeds in separate output roots.
- **Compute:** about 5–15 min per run on a T4.
- **Verify:** the mean over seeds is roughly within 0.925–0.935.
- **Interpretation rule:** with v1.0.3 data, a difference of ≤ 0.005 is expected noise. Report the version.
- **Failure modes:** much lower AUC, which suggests a stale cache, a misaligned X/Y, wrong LR, or a CPU-only run that never finished.
- **Answer:**
  - Is my result consistent within run-to-run *and* bootstrap variability?
  - Which differences in my environment could matter?

## Stage 10 — Modify one variable and compare
- **Example:** window aggregation **max vs. mean** (Experiment E1 in [14](14_research_opportunities.md)), with no code edits:
```python
base = {'modelname':'fastai_resnet1d_wang', 'modeltype':'fastai_model', 'parameters':dict()}
alt  = {'modelname':'fastai_resnet1d_wang_mean', 'modeltype':'fastai_model', 'parameters':dict(aggregate_fn="mean")}
```
- Train each in its own output root with the same seeds (3–5 each).
- Compare with the paired bootstrap script in [12 §12.2](12_experiment_management.md#compare-a-new-experiment-against-the-original-baseline).
- Additionally compute AUPRC, Brier score and a reliability diagram.
- A cheaper variant: the aggregation function only matters at prediction time, so no retraining is needed. Instantiate `fastai_model('fastai_resnet1d_wang', C, 100, <trained model folder>, e.input_shape, aggregate_fn='mean')` and call `.predict(e.X_test)`. It loads `<name>.pth` from that folder and averages the 7 window outputs instead of taking their max.
- **Compute:** about 1–2 h for 2 arms × 3 seeds.
- **Verify:** identical `y_test` across arms; the CI of ΔAUC is reported.
- **Answer:**
  - Does the change affect discrimination, calibration or both?
  - Is the effect larger than seed-to-seed variation?

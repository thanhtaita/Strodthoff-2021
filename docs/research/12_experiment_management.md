# 12 — Experiment Management

## 12.1 How experiments are configured and run

| Concern | Mechanism | Location |
|---|---|---|
| Configuration | Python dicts: `{'modelname': str, 'modeltype': 'fastai_model'|'WAVELET'|'inception_time_model', 'parameters': dict(...)}`. `parameters` become keyword arguments of the model constructor. | `code/configs/*.py` |
| Model registration | Two levels: (1) `modeltype` dispatch in `SCP_Experiment.perform` (`scp_experiment.py:103-115`); (2) for fastai models, a **name-prefix** `if/elif` chain in `fastai_model._get_learner` (`fastai_model.py:330-399`). Order matters: `fastai_lstm_bidir` must be tested before `fastai_lstm`. | — |
| Task selection | `experiments = [('exp0','all'), ...]` | `reproduce_results.py:33-40` |
| Hyperparameters | Constructor defaults (`fastai_model.py:159`), overridden by config `parameters` | — |
| Logging | `print()` to stdout, plus fastai progress bars. No log files and no metrics history saved. | — |
| Training history | Only plots: `lr_find.png` and `losses.png` per model folder | `fastai_model.py:116-156` |
| Checkpoints | `output/<exp>/models/<modelname>/models/<modelname>.pth` (final epoch) and `tmp.pth` (from `lr_find`). Keras: `best_loss_model.h5`, `last_model.h5`. | `fastai_model.py:285`; `wavelet.py:135-138` |
| Predictions | `y_train_pred.npy`, `y_val_pred.npy`, `y_test_pred.npy` (pickled ndarrays via `.dump`) | `scp_experiment.py:120-124` |
| Labels and transforms | `output/<exp>/data/{y_train,y_val,y_test}.npy`, `mlb.pkl`, `standard_scaler.pkl` | `scp_experiment.py:69-71`; `utils.py:312-313,323-324` |
| Evaluation results | `output/<exp>/models/<m>/results/te_results.csv` (rows: point, mean, lower, upper) | `scp_experiment.py:229` |
| Bootstrap indices | `output/<exp>/test_bootstrap_ids.npy` | `scp_experiment.py:169` |
| Benchmark table | `generate_ptbxl_summary_table` writes `<output>/results_ptbxl.csv` and prints markdown. It scans every model folder, so stale folders appear in the table. | `utils.py:339-407` |
| Reproduction | `python reproduce_results.py <data>/ <icbeb>/ <output>/` (all paths need a trailing `/`) | `reproduce_results.py:65-69` |
| Resumption | **None.** `perform()` retrains every model. `evaluate(dumped_bootstraps=True)` can re-score saved predictions with the same bootstrap indices. `reproduce_results.py` passes `dumped_bootstraps=False`, so a fresh set is drawn each time. | — |

Output tree:

```text
<output>/
├── results_ptbxl.csv
├── exp0/                       # task 'all'
│   ├── data/ {mlb.pkl, standard_scaler.pkl, y_train.npy, y_val.npy, y_test.npy}
│   ├── test_bootstrap_ids.npy
│   └── models/
│       ├── naive/ {y_*_pred.npy, results/te_results.csv}
│       ├── ensemble/ {...}
│       └── fastai_xresnet1d101/
│           ├── models/{fastai_xresnet1d101.pth, tmp.pth}
│           ├── lr_find.png, losses.png
│           ├── y_train_pred.npy, y_val_pred.npy, y_test_pred.npy
│           └── results/te_results.csv
├── exp1/ ... exp3/, exp_ICBEB/
```

### Pitfalls (Code-verified)
- An unknown `modeltype` hits `else: assert(True); break` (`scp_experiment.py:113-115`). That **silently stops** training all *remaining* models in the list. `assert(True)` never fails.
- An unknown fastai model name prints "Model not found." and leaves `model` undefined, so you get a `NameError` (`fastai_model.py:397-399`).
- `ensemble` averages *every* folder in `models/`. Leftover folders from earlier experiments contaminate it.
- `perform()` calls `plt.show()` on every model (`scp_experiment.py:122-123`). This is harmless in scripts and opens a figure in notebooks.

## 12.2 How-to examples (do these in **your own branch or copy**; keep the original untouched)

### Add a new architecture (fastai route)
1. Create `code/models/mynet1d.py` with `def mynet1d(num_classes, input_channels, **kw) -> nn.Module`.
   - Implement `get_layer_groups()`, `get_output_layer()` and `set_output_layer()` if you want fine-tuning to work.
   - Reuse `create_head1d` for comparability.
2. In `code/models/fastai_model.py`, import it and add a branch **before** any branch whose prefix would capture it:
   ```python
   elif(self.name.startswith("fastai_mynet1d")):
       model = mynet1d(num_classes=num_classes, input_channels=self.input_channels,
                       ps_head=self.ps_head, lin_ftrs_head=self.lin_ftrs_head)
   ```
3. In `code/configs/fastai_configs.py` (or a new `my_configs.py`):
   ```python
   conf_fastai_mynet1d = {'modelname':'fastai_mynet1d', 'modeltype':'fastai_model', 'parameters':dict()}
   ```
4. Add it to `models` in your copy of `reproduce_results.py`.

### Add a new architecture (stand-alone route, as the reproduction did)
Subclass `ClassificationModel` (`code/models/base_model.py`) and implement `fit(X_train, y_train, X_val, y_val)` and `predict(X) -> (N, C) probabilities`. Add a `modeltype` branch in `perform()`. The model receives **standardized** (N, 1000, 12) float64 arrays.

### Change a hyperparameter
Add a *new* config so that the baseline stays intact:
```python
conf_fastai_xresnet1d101_lr3e3 = {'modelname':'fastai_xresnet1d101_lr3e3', 'modeltype':'fastai_model',
                                  'parameters':dict(lr=3e-3)}
```
The name prefix still selects xresnet1d101, and the unique name gives it its own output folder. Existing examples: `conf_fastai_xresnet1d50_ep30`, `conf_fastai_inception1d_input512` (`fastai_configs.py`).

### Introduce a new experimental variable

| Variable | Where it already exists |
|---|---|
| Window length | `input_size` (seconds) |
| Window aggregation | `aggregate_fn="mean"` |
| Early stopping | `early_stopping="valid_loss"` or `"macro_auc"` |
| Training crops | `chunkify_train=True` |
| Train on train+val | `concat_train_val=True` |
| Sampling rate | `SCP_Experiment(..., sampling_frequency=500)` |
| Rare-label filter | `SCP_Experiment(..., min_samples=k)` |

Anything else, such as class weights, needs a new constructor argument and its use in `_get_learner`, e.g. `loss = partial(F.binary_cross_entropy_with_logits, pos_weight=w)`.

### Modify data preprocessing
Prefer a subclass over editing `utils.py`:
```python
class MyExperiment(SCP_Experiment):
    def prepare(self, **kw):
        super().prepare(**kw)
        # e.g. per-lead standardization fit on train only
        mu = self.X_train.mean(axis=(0,1)); sd = self.X_train.std(axis=(0,1))
        self.X_train, self.X_val, self.X_test = [(x-mu)/sd for x in (self.X_train, self.X_val, self.X_test)]
```
Note: `super().prepare()` has already applied the global scaler, so undo it first or reimplement `prepare`. Delete the `raw100.npy` cache whenever the loading step changes.

### Add an evaluation metric
In your copy of `evaluate_experiment` (`utils.py:23-38`):
```python
from sklearn.metrics import average_precision_score
results['macro_auprc'] = average_precision_score(y_true, y_pred, average='macro')
```
Every bootstrap replicate then computes it, and it appears in `te_results.csv`. `generate_ptbxl_summary_table` only reads `macro_auc` (`metric1`, `utils.py:342`), so extend it as well.

### Create a new experimental task
1. Add a branch in `compute_label_aggregations` (e.g. `ctype == 'superdiag_plus_rhythm'`) that builds `df['<task>']` and `df['<task>_len']`.
2. Add a matching branch in `select_data` that filters and binarizes.
3. Append `('exp4', '<task>')` to the experiments list.
- Non-SCP targets such as age need `select_data` to return a float target, and the model needs `loss="mse"` or `"nll_regression"`.

### Compare a new experiment against the original baseline
Use a **separate output root** so ensembles do not mix. Then run a paired bootstrap over the same test records:
```python
# paired_compare.py — both runs must use identical data version/split (check y_test equality)
import numpy as np
from sklearn.metrics import roc_auc_score
yA = np.load("runs/base/exp1.1.1/data/y_test.npy", allow_pickle=True)
yB = np.load("runs/new/exp1.1.1/data/y_test.npy",  allow_pickle=True); assert (yA == yB).all()
pA = np.load("runs/base/exp1.1.1/models/fastai_xresnet1d101/y_test_pred.npy", allow_pickle=True)
pB = np.load("runs/new/exp1.1.1/models/fastai_xresnet1d101_lr3e3/y_test_pred.npy", allow_pickle=True)
rng = np.random.default_rng(0); d = []
for _ in range(1000):
    i = rng.integers(0, len(yA), len(yA))
    if yA[i].sum(0).min() == 0: continue
    d.append(roc_auc_score(yA[i], pB[i], average='macro') - roc_auc_score(yA[i], pA[i], average='macro'))
d = np.array(d); print("ΔAUC", d.mean(), "95% CI", np.percentile(d, [2.5, 97.5]), "P(Δ<=0)", (d <= 0).mean())
```
Repeat with ≥ 3–5 training seeds per arm and report the spread across seeds alongside the bootstrap CI.

## 12.3 Keeping a reproducible record of your own experiments

Make one folder per run (e.g. on Google Drive) containing:

```python
# run_manifest.py — call at the start of every run
import json, hashlib, platform, subprocess, sys, time, importlib
def sha256(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()
def manifest(run_dir, data_dir, configs, seed, notes=""):
    pkgs = {m: getattr(importlib.import_module(m), "__version__", "?")
            for m in ["numpy","pandas","sklearn","torch","fastai","wfdb"]}
    m = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), python=sys.version, platform=platform.platform(),
             git_commit=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip(),
             git_dirty=bool(subprocess.run(["git","status","--porcelain"],capture_output=True,text=True).stdout),
             packages=pkgs, data_dir=data_dir,
             data_csv_sha256=sha256(data_dir+"ptbxl_database.csv"),   # identifies the PTB-XL version
             configs=configs, seed=seed, notes=notes)
    try:
        import torch; m["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception: pass
    json.dump(m, open(run_dir+"manifest.json","w"), indent=2, default=str)
```

Checklist:
1. Commit your code changes before running and store the commit hash.
2. Store the data CSV hash. It distinguishes v1.0.1 from v1.0.3.
3. Seed `random`, `numpy` and `torch`, record the seed, and run ≥ 3 seeds.
4. Copy the config dicts into the manifest.
5. Save `pip freeze`.
6. Log wall time and peak memory.
7. Keep `y_*_pred.npy`, so any new metric can be computed later without retraining.
8. Keep a markdown lab notebook with each run's hypothesis, what changed and the result.
9. Optionally, use MLflow or Weights & Biases for automatic tracking.

# 09 — Computational Resources

> **Nothing here was measured.** Each value is tagged with its origin.
> - Authors: [Published]/[Documented]
> - Reproduction: [Published-repro]
> - Code-derived: [Code-verified]/[Derived]
> - Back-of-envelope: [Estimated]
>
> Treat every [Estimated] number as an order of magnitude, to be replaced with measurements.

## 9.1 What is reported

| Item | Authors | Reproduction |
|---|---|---|
| Hardware | Not stated (arXiv text) | Colab Pro, 32 GB RAM, 1× P100 or 1× T4 [Published-repro] |
| Runtime | "up to several hours" for all experiments [Documented, upstream README] | Not reported |
| GPU memory | Not reported | Not reported |

## 9.2 Storage

| Item | Size | Origin |
|---|---|---|
| PTB‑XL ZIP / uncompressed | 1.7 GB / 3.0 GB (both 100 and 500 Hz) | Documented |
| `raw100.npy` cache (21,837 × 1000 × 12 × 8 B) | ≈2.1 GB | Derived |
| `raw500.npy` cache | ≈10.5 GB | Derived |
| Labels per task (`y_train.npy` etc., int64) | ≈10 MB train for `all` (observed 9.9 MB) | Code-verified artifact |
| Predictions per model per task (3 splits) | ≈7–12 MB for `all` | Derived from shapes |
| Checkpoint `fastai_xresnet1d101.pth` (weights + optimizer state) | 23.0 MB (observed); weights alone ≈14.6 MB (3.65 M × 4 B) | Code-verified artifact |
| Smaller fastai checkpoints | ≈1.5–30 MB (0.32–2.34 M params, ×≈2 with optimizer state) | Derived |
| `tmp.pth` left by `lr_find` | one per model folder | Code-verified artifact |
| Whole `output/` for 6 tasks × 7 models | ≈0.5–1 GB; ≈1–2 GB with this fork's TF models | Estimated |

## 9.3 System memory (RAM), 100 Hz pipeline

`prepare()` keeps several full copies alive at the same time:
- the selected data array
- the train/val/test splits
- the `vstack(...).flatten().astype(float)` temporaries inside `StandardScaler.fit` (each ≈1.7 GB for the `all` training set)
- the standardized copies
- float32 copies inside `fit()`/`TimeseriesDatasetCrops`, plus another during `predict(X_train)`

| Phase | Estimated peak RAM | Origin |
|---|---|---|
| `prepare()` (standardization) | ≈8–10 GB | Estimated from array sizes |
| Training a fastai model | ≈5–7 GB steady | Estimated |
| 500 Hz pipeline | ≈40–50 GB | Estimated (5× the above). **Not feasible on Colab.** |

Colab free tier (≈12–13 GB RAM) should be enough for the 100 Hz pipeline, but tight. The reproduction used Pro (32 GB).

## 9.4 GPU memory and compute per architecture

Per-window forward cost (multiply-accumulates, MACs) [Estimated from layer shapes]:

| Model | Params (C=71) | ≈MACs per 2.5 s window | GPU memory at bs=128 | Notes |
|---|---|---|---|---|
| fcn_wang | 0.32 M | ≈60 M | < 1 GB | No downsampling, so 249-length maps throughout |
| resnet1d_wang | 0.48 M | ≈45 M | < 1 GB | |
| xresnet1d101 | 3.65 M (verified) | ≈40 M | ≈1–2 GB | Deep but heavily downsampled |
| inception1d | 0.52 M | ≈110 M | ≈1–2 GB | Full 250 length, 128 channels, 6 blocks |
| lstm | 0.91 M | ≈200 M (250 steps × 2 layers) | < 1 GB | Sequential over time, so latency-bound |
| lstm_bidir | 2.34 M | ≈500 M | ≈1 GB | |
| Wavelet+NN | 0.12 M | negligible (feature extraction is CPU-bound) | — | `Pool(18)`, but Colab has 2 vCPUs |
| TF Inception (repro, full 10 s) | ≈0.5–1.5 M | ≈0.5 G per record (depth 6, k = 40) | ≈2–6 GB at bs ≤ 64 | 4× longer input than the fastai models |

All of these fit comfortably in a T4's 16 GB [Estimated]. Memory scales linearly with batch size and window length. At 500 Hz, use 1,250-sample windows (App. B uses 5 s × 500 Hz = 2,500 timesteps with 5× kernels [Published]), which multiplies activations by 5–10×. That is still likely within 16 GB at bs = 128 for the CNNs [Estimated].

## 9.5 Duration estimates (T4, 100 Hz)

Assumptions [Estimated]:
- `all` task: 17,441 training records
- 50 epochs × 1 crop per record ≈ 870k window presentations
- backward pass ≈ 2× forward
- effective T4 throughput for small 1‑D convolutions ≈ 1.5–3 TFLOP/s
- DataLoader overhead per item ≈ 30–60 µs (pandas `iloc` per item, `timeseries_utils.py:251`) on 2 vCPUs
- plus `lr_find` (≈100 iterations) and prediction on train/val/test (7 windows per record)

| Unit of work | Estimated wall time on T4 | Main bottleneck |
|---|---|---|
| Load 21.8k WFDB files the first time | 3–10 min (then cached) | Disk I/O, Python loop |
| Standardization | 1–3 min | numpy copies |
| fcn_wang / resnet1d_wang / inception1d, one task | 3–10 min each | DataLoader + GPU |
| xresnet1d101, one task | 5–15 min | GPU (33 blocks) |
| lstm / lstm_bidir, one task | 5–20 min | Sequential cuDNN LSTM |
| Wavelet+NN, one task | 3–15 min | CPU feature extraction (computed twice for train and val) |
| Evaluation (100 bootstraps × ~9 models) | 1–5 min | `roc_auc_score` × 71 labels; Pool(20) on 2 cores |
| **Original 7 models × 6 tasks** | **≈3–8 h** | Consistent with "several hours" [Documented] |
| This fork's extra 7 TF Inception models × 6 tasks | ≈5–12 h more | Full-length input, up to 30 epochs |

Inference: once the model is loaded, predicting the ≈2,200 test records takes seconds on a T4 (≈15k windows) [Estimated]. The CPU-only re-evaluation of the stored exp0 predictions done for this report took a few seconds, using numpy rank-based AUC with no sklearn [Measured informally in this investigation; trivial cost].

## 9.6 Parallelism, caching, pretrained models

- **Parallelism:** one GPU, no DDP, no mixed precision (fp16 is not enabled). `multiprocessing.Pool` for wavelet features and bootstrap evaluation. The DataLoader uses fastai's default worker count [fastai v1 default].
- **Caching:**
  - `raw100.npy` caches the waveforms.
  - Predictions and labels are dumped per experiment, so `evaluate()` and the summary tables can be re-run without retraining.
  - There is **no** resume logic: `perform()` retrains every model in the list.
- **Pretrained models:**
  - This repo contains **only** exp0 `fastai_xresnet1d101` (weights + predictions) plus `naive` predictions [Code-verified].
  - The upstream README links a full `output/` archive on a Fraunhofer HHI datacloud. Its availability was not checked [Documented].

## 9.7 Scenario feasibility on Colab T4 (16 GB GPU)

| Scenario | Data required | Hardware | Estimated memory | Estimated duration | Feasible on Colab T4? |
|---|---|---|---|---|---|
| Pipeline verification (load, labels, split, scaler, one forward pass) | PTB‑XL (1.7 GB download) | CPU is enough; T4 optional | RAM ≈ 8–10 GB; GPU < 1 GB | 15–30 min including download | **Yes** (free tier, tight RAM) |
| Small training experiment (e.g. superdiagnostic, resnet1d_wang, 5 epochs, or 10% of train) | PTB‑XL | T4 | RAM ≈ 6–8 GB; GPU < 1 GB | 2–10 min training | **Yes** |
| Pretrained model evaluation (stored exp0 xresnet1d101) | Stored predictions only, or PTB‑XL v1.0.1 to re-predict | CPU (predictions) / T4 (re-predict) | < 1 GB / ≈ 8 GB RAM | Seconds / ≈ 15 min | **Yes.** Note: weights expect v1.0.1 ordering and scaler. Re-predicting on v1.0.3 changes the test set. |
| Full training of one architecture on one task (50 epochs) | PTB‑XL | T4 | RAM ≈ 8–10 GB; GPU 1–2 GB | 5–20 min | **Yes** |
| Full training of one architecture on all 6 tasks | PTB‑XL | T4 | same | 0.5–2 h | **Yes** |
| Complete benchmark reproduction (7 models × 6 tasks + eval) | PTB‑XL | T4 | same | 3–8 h (+5–12 h if TF models left in) | **Borderline.** Free sessions can disconnect. Use Pro, or run one task per session with output on Google Drive. Remove the `conf_tf_inception*` entries only if your experiment design allows it (that modifies the original; do it in your own copy). |
| ICBEB experiment | CPSC2018 from Kaggle (original host is gone) | T4 | ≈ 4–8 GB | 0.5–2 h | Data-dependent; needs ragged-array fixes on modern numpy |
| 500 Hz variant | PTB‑XL 500 Hz | T4 + high RAM | RAM ≈ 40–50 GB | 5–10× longer | **No** on standard Colab |

**Values that need runtime measurement:** every duration, peak RAM, GPU memory per model, DataLoader throughput, and the cost of `lr_find`.

Instrument the runs with `time.perf_counter()`, `torch.cuda.max_memory_allocated()` and `psutil.Process().memory_info().rss` (see Stage 7 in [13](13_reproduction_guide.md)).

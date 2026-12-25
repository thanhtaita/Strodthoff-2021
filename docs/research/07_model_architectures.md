# 07 — Model Architectures

> Shapes use B = batch size and C = number of labels. Deep models see a 2.5 s window, `(B, 12, 250)` at 100 Hz.
>
> Parameter counts are **Derived** analytically from the code, except xresnet1d101. That one is **Code-verified** by counting the tensors in the committed checkpoint `output/exp0/models/fastai_xresnet1d101/models/fastai_xresnet1d101.pth`: 3,651,015 parameters for C = 71, which matches the analytic formula.
>
> Formula: params = base + 129·C. The 129·C term comes from the final `Linear(128, C)`.

## 7.1 Shared building blocks

### Classification head (`create_head1d`, `code/models/basic_conv1d.py:88-98`)

Every fastai CNN uses this head, with `lin_ftrs_head=[128]` and `ps_head=0.5` (defaults set in `fastai_model.py:159`):

```text
features (B, nf, L)
 → AdaptiveConcatPool1d: [max over time ‖ mean over time]   (B, 2nf)
 → Flatten
 → BatchNorm1d(2nf) → Dropout(0.25) → Linear(2nf,128) → ReLU
 → BatchNorm1d(128) → Dropout(0.5)  → Linear(128, C)          (logits, B×C)
```

The dropout pattern `[p/2]*(n-1) + [p]` gives 0.25 and then 0.5, as described in App. A of the paper [Published + Code-verified]. **Concat pooling** makes the head length-agnostic: any window length yields `2nf` features. Max pooling answers "did a pattern occur anywhere?"; average pooling answers "how much of it was there?".

### Initialization (`weight_init`, `basic_conv1d.py:73-86`)

`fastai_model.fit` applies this to *every* model trained from scratch (`fastai_model.py:227`):
- Kaiming-normal weights for Conv1d and Linear.
- Zero biases.
- BatchNorm weight 1, bias 0.

**Side effect (Code-verified):** for xresnet1d101 this overwrites the architecture's own "zero-init the last BatchNorm in each residual block" (`xresnet1d.py:104`, `NormType.BatchZero`). That trick is part of the "bag of tricks" design xresnet comes from. Its loss here is undocumented. Whether it matters is **Requires execution**.

## 7.2 Architecture-by-architecture

### fcn_wang: fully convolutional network (Wang et al. 2017)
`basic_conv1d.py:155-156` builds `basic_conv1d(filters=[128,256,128], kernel_size=[8,5,3], stride=1, pool=0)`.

| Layer | Op | Output shape |
|---|---|---|
| input | — | (B,12,250) |
| conv1 | Conv1d(12→128, k=8, pad=3, no bias) + BN + ReLU | (B,128,249) |
| conv2 | Conv1d(128→256, k=5, pad=2) + BN + ReLU | (B,256,249) |
| conv3 | Conv1d(256→128, k=3, pad=1) + BN + ReLU | (B,128,249) |
| head | concat-pool (B,256) → 128 → C | (B,C) |

The even kernel 8 with padding 3 shortens the length by one sample. Params: 309,120 + 129·C (= **318,279** at C = 71).

Receptive field: 8 + 4 + 2 = **14 samples (0.14 s)** [Derived]. Each feature sees less than one QRS complex, so all the temporal integration happens in global pooling.

### resnet1d_wang: shallow 1-D ResNet (Wang et al. 2017)
`resnet1d.py:176-190`: `BasicBlock1d` × [1,1,1], `inplanes=128`, stem kernel 7, stride 1, no stem pooling, block kernels [5,3]. `fix_feature_dim=True`, so every stage keeps 128 channels.

| Layer | Op | Output |
|---|---|---|
| stem | Conv(12→128,k7,s1) + BN + ReLU | (B,128,250) |
| block1 | [Conv k5 → BN → ReLU → Conv k3 → BN] + identity → ReLU | (B,128,250) |
| block2 | as above with stride 2; shortcut = Conv1×1 s2 + BN | (B,128,125) |
| block3 | same | (B,128,63) |
| head | concat-pool 256 → 128 → C | (B,C) |

Params: 472,704 + 129·C (= **481,863**). Receptive field ≈ 37 samples (0.37 s) [Derived, approximate].

### xresnet1d101: deep "bag-of-tricks" ResNet (He et al. 2019, adapted)
`xresnet1d.py:136-184`: bottleneck `ResBlock` (expansion 4), layers [3,4,23,3]. The kernel size is 5 for both the stem and the blocks (passed from `fastai_model.kernel_size=5`). Channel widths are reduced from ImageNet: `block_szs=[16,64,64,64,64]`, so stages output 256 channels (`xresnet1d.py:146-147`).

| Stage | Op | Output |
|---|---|---|
| stem | 3× ConvLayer k5: 12→32 (s2), 32→32, 32→64; each Conv→BN→ReLU | (B,64,125) |
| pool | MaxPool k3 s2 | (B,64,63) |
| stage1 | 3 bottlenecks (1×1→64, k5→64, 1×1→256), stride 1 | (B,256,63) |
| stage2 | 4 bottlenecks, first stride 2 (shortcut: AvgPool2 + 1×1 conv) | (B,256,32) |
| stage3 | 23 bottlenecks, stride 2 | (B,256,16) |
| stage4 | 3 bottlenecks, stride 2 | (B,256,8) |
| head | concat-pool 512 → 128 → C | (B,C) |

Params: **3,651,015** at C = 71 [Code-verified checkpoint]. The receptive field covers the whole window [Derived]. "xresnet" tweaks used here:
- a 3-convolution stem instead of one large convolution
- an average-pool shortcut on downsampling, instead of a strided 1×1 convolution
- zero-init of the last BN, which `weight_init` overrides (see above)

### inception1d: InceptionTime (Ismail Fawaz et al. 2020)
`inception1d.py:21-107`; `fastai_model.py:374` passes `kernel_size = 8×5 = 40`, which becomes odd kernels **[39, 19, 9]**. Depth 6, 32 filters per branch, bottleneck 32, residual shortcut every 3 blocks.

```text
x (B,ni,L) ─┬─ 1×1 conv → 32 ─┬─ conv k39 → 32 ─┐
            │                 ├─ conv k19 → 32 ─┤ concat (B,128,L) → BN → ReLU
            │                 └─ conv k9  → 32 ─┤
            └─ MaxPool k3 s1 → 1×1 conv → 32 ───┘
every 3rd block: out = ReLU(out + BN(Conv1×1(block_input_3_ago)))
```

The length is preserved (250) throughout. Output is (B,128,250), then the head. Params: 507,008 + 129·C (= **516,167**). Receptive field ≈ 6 × 38 + 1 ≈ 229 samples (2.3 s) [Derived]. Multi-scale kernels capture short features (QRS, about 0.1 s) and longer ones (ST‑T, about 0.3–0.4 s) at the same time.

### lstm / lstm_bidir: recurrent networks
`rnn1d.py:26-67`: 2-layer `nn.LSTM`, hidden size 256.

| Step | Shape |
|---|---|
| input | (B,12,250) → transpose to (250,B,12) |
| LSTM ×2 | (250,B,256) uni / (250,B,512) bi |
| back to | (B,256,250) / (B,512,250) |
| AdaptiveConcatPoolRNN | [avg ‖ max ‖ last step] → (B,768) / (B,1536) |
| head | BN → Drop .25 → Linear(→128) → ReLU → BN → Drop .5 → Linear(→C) |

Params: lstm 903,040 + 129·C (= **912,199**); lstm_bidir 2,329,984 + 129·C (= **2,339,143**). Training uses lr 1e‑3 and gradient clipping 0.25 (`fastai_configs.py:115,121`; `fastai_model.py:403-404`).

**Bug in the bidirectional pooling (Code-verified, `rnn1d.py:21-22`):**
- `channels = x.size()[1]` is the *full* 512, so `x[:,:channels,-1]` takes all 512 channels at the last time step, and `x[:,channels:,0]` is empty.
- The intended feature was the forward direction's last state plus the backward direction's state at t = 0. What is used instead is the backward direction's output at t = 249, which has seen only one time step.
- The size still works out to 1,536, so nothing crashes.
- *Interpretation:* the effect is probably small, because average and max pooling still summarize the backward direction. But `lstm_bidir` is not exactly the model described.

### Wavelet+NN: handcrafted-feature baseline (Sharma et al. 2018 style)
`wavelet.py:58-140`. This is not end-to-end; it runs in two stages.

1. **Features.** For each of the 12 leads of the *full 10 s* standardized record:
   - `pywt.wavedec(channel, 'db6', level=5)` gives 6 coefficient arrays (A5, D5…D1).
   - 12 statistics are computed per array: entropy, zero crossings, mean crossings, 5th/25th/75th/95th percentiles, median, mean, SD, variance, RMS.
   - That is 12 × 6 × 12 = **864 features**.
2. **Classifier.** StandardScaler (fit on train features) → Dense(128, ReLU) → Dropout(0.25) → Dense(C, sigmoid). Optimizer Adamax, BCE loss, 30 epochs, batch 128. The checkpoint with the best validation loss is used for prediction.

Params: 864·128 + 128 + 129·C (= **119,879**).

Two notes:
- **Wavelet name:** the code uses `db6`. The research agent reported the arXiv text as describing db4. Check the paper wording; this is a paper–code discrepancy.
- **Entropy feature:** `calculate_entropy` builds a `Counter` over raw float coefficients. Almost all such values are unique, so the "entropy" is roughly log(n) per sub-band, nearly a constant [Derived]. The feature is effectively uninformative.
- **Checkpoint history:** the original initial commit loaded a checkpoint chosen by validation macro AUC (`best_score_model.h5`). The current code loads the best validation-loss checkpoint (git diff `ff776de..HEAD`) [Code-verified].

### ensemble and naive
- `ensemble`: the unweighted mean of the prediction arrays of *every* model folder in `output/<exp>/models/` except `naive` and `ensemble` (`scp_experiment.py:126-145`).
  - **Code-verified caveat:** in this fork, `reproduce_results.py` also trains 7 TF Inception variants per task. The ensemble therefore averages 14 models, not the paper's 7, and leftover folders from earlier runs are included too.
- `naive`: a constant vector equal to training prevalence for every record. AUC = 0.5 by construction (`scp_experiment.py:73-85`).

### Reproduction's TF Inception Time (`code/models/your_model.py`)
Keras InceptionTime:
- input (B, **1000**, 12): the full 10 s, no cropping
- kernels [k, k/2, k/4] (even sizes, 'same' padding)
- `depth` ∈ {6, 9, 12}
- **GlobalAveragePooling only**, followed by Dense(C, sigmoid). No hidden head, no dropout.
- Adam optimizer.
- `loss="wbce"` is actually **focal loss**, `BinaryFocalCrossentropy(apply_class_balancing=True, alpha=0.25, gamma=2)` (`your_model.py:18-19`), although the reproduction paper calls it "weighted BCE".

Scheduler bug (Code-verified, `your_model.py:115-119`): `if epoch % 5 == 0: lr*0.1` also fires at **epoch 0**, so training starts at lr/10. Params ≈ 0.49 M + 129·C for depth 6, k = 40 [Derived, approximate].

## 7.3 Raw-signal vs. handcrafted

| Learns from raw signal | Depends on handcrafted features |
|---|---|
| fcn_wang, resnet1d_wang, xresnet1d101, inception1d, lstm, lstm_bidir, TF Inception | Wavelet+NN (fixed db6 transform + summary statistics) |

## 7.4 Comparison table

| Architecture | Feature extraction mechanism | Temporal modeling | Parameters (C=71) | Strengths | Limitations |
|---|---|---|---|---|---|
| fcn_wang | 3 conv layers, no downsampling | Very local (0.14 s RF) + global pooling | 0.32 M | Small, fast, strong baseline | Cannot model long-range relations within the window except via pooling |
| resnet1d_wang | 3 residual blocks, 2 downsamplings | ≈0.37 s RF + pooling | 0.48 M | Simple, efficient; top or near-top on superdiagnostic | Shallow |
| xresnet1d101 | 33 bottleneck blocks, stride 32 overall | RF spans the window | 3.65 M | Best or near-best on most tasks; robust | Largest CNN; slowest; BN zero-init lost |
| inception1d | Multi-scale parallel convs (k 39/19/9), residual | ≈2.3 s RF at full temporal resolution | 0.52 M | Multi-scale morphology; best on `all`/`form` | Full-length feature maps are memory-heavy at 500 Hz |
| lstm | 2-layer LSTM, 256 units | Sequential, unbounded in principle | 0.91 M | Competitive on rhythm | Sequential, so slower; weaker on form |
| lstm_bidir | 2-layer BiLSTM | Both directions | 2.34 M | Context from both sides | Pooling bug; most RNN parameters |
| Wavelet+NN | db6 DWT statistics → MLP | Implicit via sub-band statistics | 0.12 M | Interpretable features, CPU-friendly | Much lower AUC (≈0.85); sensitive to noise (reproduction noise study) |
| TF Inception (repro) | Keras InceptionTime on full 10 s | Full record | ≈0.5–1.5 M (depends on depth/k) | Task-tuned via grid search | Not better than the original; scheduler bug |

## 7.5 Why these families suit physiological time series

*Interpretation, grounded in the paper's discussion and the architecture properties.*

- **CNNs** exploit translation invariance, since a heartbeat pattern means the same thing anywhere in the window. They also exploit the locality of ECG waves (P, QRS, T). Max pooling gives "presence anywhere" detection. Combined with random-crop training this is natural for ECG.
- **ResNets/xResNets** add depth without degradation, so they build hierarchical features: waves → beats → beat-to-beat relations.
- **InceptionTime** handles waves of very different durations within one layer.
- **RNNs** model ordering and rhythm, e.g. irregular RR intervals in AFIB. They train more slowly and, per the paper, are "competitive for most prediction tasks" but trail the best CNNs, especially on form [Published §V].
- **Handcrafted features** encode prior knowledge cheaply but lose fine morphology. They also proved brittle under additive noise in the reproduction (Wavelet+NN AUC on `all` fell from 0.844 to 0.530 at noise level 1.0 σ) [Published reproduction; Code-verified CSV `noise/results_ptbxl_noise1.csv`].

## 7.6 Architecture diagram (generic data path)

```text
(B,12,250) ─▶ [backbone: FCN | ResNet | xResNet | Inception | LSTM] ─▶ (B,nf,L')
          ─▶ concat pool [max‖avg(‖last)] ─▶ BN-Drop-Lin(128)-ReLU-BN-Drop-Lin(C) ─▶ logits
training: BCEWithLogits(logits, y) ; inference: sigmoid → max over 7 windows → (C,)
```

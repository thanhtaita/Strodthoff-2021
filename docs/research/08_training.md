# 08 — Model Training and Optimization

> Values tagged **[fastai v1 default]** come from library defaults of fastai 1.0.61, which this repository does not override. They are stated from the library's documented behaviour; verify them in the installed package (e.g. `inspect.signature(Learner.fit_one_cycle)`).

## 8.1 Hyperparameter table

| Hyperparameter | Actual value | Applicable architecture | Source location | Purpose |
|---|---|---|---|---|
| Input window | 2.5 s = 250 samples | fastai models | `fastai_model.py:159,167` (`input_size=2.5`) | Crop length for augmentation/inference |
| Eval windows | stride 125, 7 windows, max-aggregated | fastai models | `fastai_model.py:174,179,299` | Whole-record prediction |
| Batch size | 128 | fastai models | `fastai_model.py:159` (`bs=128`) | Gradient noise / memory |
| Epochs | 50 | fastai models | `fastai_model.py:159` (`epochs=50`) | Training length |
| Max learning rate | 1e‑2 | CNNs | `fastai_model.py:159` (`lr=1e-2`) | Step size |
| Max learning rate | 1e‑3 | lstm, lstm_bidir | `fastai_configs.py:115,121` | RNNs need smaller steps |
| LR schedule | One-cycle: warm-up then cosine annealing; div_factor 25, pct_start 0.3, final_div 25e4 **[fastai v1 default]** | fastai models | `fastai_model.py:236` (`learn.fit_one_cycle(self.epochs,self.lr)`) | Fast convergence, regularization |
| Momentum | Cycled 0.95 → 0.85 → 0.95 **[fastai v1 default]** | fastai models | same | Paired with one-cycle |
| Optimizer | Adam, betas (0.9, 0.99), decoupled weight decay (`true_wd=True`), i.e. AdamW **[fastai v1 default]** | fastai models | `Learner(...)`, `fastai_model.py:401` | Paper: "AdamW" [Published App. A] |
| Weight decay | 1e‑2 | fastai models | `fastai_model.py:159` (`wd=1e-2`), passed at `:401` | L2-type regularization |
| Loss | `F.binary_cross_entropy_with_logits`, mean over labels and batch | fastai models | `fastai_model.py:312-313` | Multi-label objective |
| Class weighting | **None** (`pos_weight` unset; `get_sampling_weights` unused) | all | Code-verified by absence | — |
| Head dropout | 0.25 (first FC), 0.5 (second FC) | fastai models | `fastai_model.py:159` (`ps_head=0.5`); `basic_conv1d.py:92` | Regularize head |
| Head width | 128 | fastai models | `lin_ftrs_head=[128]` | — |
| Kernel size | 5 (ResNets, xResNet); 8×5 = 40 → [39,19,9] for Inception | CNNs | `fastai_model.py:159,374` | Temporal resolution of filters |
| Gradient clipping | 0.25 (global norm) | lstm, lstm_bidir | `fastai_model.py:403-404` | Prevent exploding gradients |
| Early stopping | **None** (`early_stopping=None`) | fastai models | `fastai_model.py:159,406` | — |
| Checkpointing | Weights after the final epoch saved as `models/<name>.pth` | fastai models | `fastai_model.py:285` | Model used for prediction |
| Initialization | Kaiming normal (conv/linear), BN = (1,0) | fastai models | `fastai_model.py:227`; `basic_conv1d.py:73-86` | Stable start |
| Pretrained weights | None for the benchmark (`pretrained=False`) | — | `fastai_model.py:159` | — |
| Random seed | **None** | all | — | — |
| LR finder | Run but **not used** to set lr; saves `lr_find.png` and leaves `tmp.pth` | fastai models | `fastai_model.py:235` | Diagnostic only |
| Wavelet+NN | Adamax (Keras default lr), BCE, 30 epochs, batch 128, dropout 0.25, best val_loss checkpoint | Wavelet+NN | `wavelet.py:98-103,133-137` | — |
| TF Inception (repro) | Per task, from grid search: epochs 15–25, batch 16–64, lr 1e‑3, depth 6–12, kernels 20/40/60, BCE or focal | TF Inception | `code/configs/your_configs.py:1-21` | — |

## 8.2 What each major hyperparameter controls

| Hyperparameter | What it controls | Why it matters here | How changing it may affect results |
|---|---|---|---|
| Learning rate (1e‑2 / 1e‑3) | Size of each update at the peak of one-cycle | 1e‑2 is high for Adam, made workable by warm-up plus BatchNorm. LSTMs have no BN and diverge more easily, hence 1e‑3 and clipping. | Too high: unstable or poor minima. Too low: underfits in 50 epochs. |
| One-cycle schedule | LR rises for the first 30% of iterations, then anneals to ≈lr/25e4 | Annealing to nearly 0 makes the *final* epoch a good checkpoint without early stopping | Replacing with constant LR would likely require early stopping |
| Epochs (50) | ≈17.4k crops × 50 ≈ 870k sample presentations for `all` | Random crops mean each epoch shows new views | More epochs: more overfitting risk on small classes; fewer: underfitting |
| Weight decay (1e‑2) | Shrinks weights each step | Main regularizer, together with dropout and crop augmentation | Raise it for small datasets (e.g. fine-tuning) |
| Batch size (128) | Gradient noise; BN statistics | BN needs reasonable batch sizes | Smaller batches: noisier BN; may need a lower LR |
| Window (2.5 s) | Context per prediction | Rhythm statements need several beats; 2.5 s ≈ 2–4 beats | See Experiment E2 in [14](14_research_opportunities.md) |
| Aggregation (max) | How windows combine | Max: sensitive to transient events; inflates probabilities | Mean: better calibration, possibly lower AUC for transient events |
| Dropout (0.25/0.5) | Head regularization | Head has about 33k–200k parameters | Minor effect |
| Gradient clipping (0.25) | Caps gradient norm | RNN stability | Removing it may cause LSTM divergence |

## 8.3 The training loop, step by step (fastai model, from scratch)

```text
fastai_model.fit(X_train, y_train, X_val, y_val)                      fastai_model.py:209
 1. cast X,y to float32 lists                                         :211-214
 2. _get_learner(): build TimeseriesDatasetCrops(train, random crops) :307
                    build TimeseriesDatasetCrops(valid, 7 windows)    :308
                    DataBunch(bs=128); choose loss; build model by name prefix :310-399
                    Learner(db, model, loss_func, wd=1e-2)            :401
                    (+GradientClipping for LSTMs)                     :403-404
 3. model.apply(weight_init)                                          :227
 4. lr_find_plot(): LR range test, saves lr_find.png (lr NOT changed) :235
 5. learn.fit_one_cycle(50, lr):                                      :236
      for epoch in 1..50:
        for batch (128,12,250), y (128,C) in shuffled train loader:
          logits = model(x)                       # forward
          loss = BCEWithLogits(logits, y)         # mean over 128×C
          loss.backward()                         # backprop
          [clip grad norm 0.25 if LSTM]
          opt.step() with lr_t, mom_t from one-cycle; decoupled wd   # update
          opt.zero_grad()
        validation pass over all 7×N_val windows → valid_loss (no metrics configured)
 6. losses_plot(): train/valid loss curve → losses.png                :237
 7. learn.save(name) → models/<name>.pth  (final-epoch weights)       :285

predict(X):                                                           :287-299
 build learner with X as "valid" set (7 windows each), load weights,
 get_preds() → sigmoid probabilities (fastai maps BCE-with-logits → sigmoid),
 aggregate_predictions(max over windows of the same record) → (N, C)
```

### How the best model is chosen
There is no selection: the **last epoch** is used. The validation set produces a loss curve (`losses.png`) for human inspection only. The `early_stopping` options (`valid_loss`, `macro_auc`, `fmax`) exist but are off. The `fmax` option is broken (see [02](02_environment.md#25-known-reproduction-difficulties)).

### How convergence and overfitting are monitored
- Visually, through `losses.png` (train vs. validation loss per batch/epoch).
- The commit history shows the authors once wrote `tr_results.csv` and `val_results.csv`. These files are still present for exp0 xresnet1d101:
  - train macro AUC 0.969
  - validation 0.928
  - test 0.925 [Code-verified artifact]
- The train–validation gap of about 0.04 AUC indicates moderate overfitting. The validation–test agreement is good.

### Fine-tuning branch (transfer learning)
Used when `pretrainedfolder` is set (`fastai_model.py:238-283`):
1. Load the exp0 weights (71 outputs).
2. Replace the final Linear with a new `Linear(128, C)` (Kaiming init, `.cuda()`).
3. Split into layer groups (`get_layer_groups`).
4. **Frozen phase:** `freeze()` and train the head for `epochs_finetuning` = 30 epochs at `lr`.
5. **Unfrozen phase:** `unfreeze()` and train 30 more epochs with discriminative LRs `slice(lr/1000, lr/10)`.

This implements the "gradual unfreezing and discriminative learning rates" of the paper [Published App. A].

Two caveats:
- The frozen phase was hard-coded to 30 epochs in the original commit and now uses `epochs_finetuning` (git diff) [Code-verified].
- `layer_groups` is referenced at line 281 but defined only when `discriminative_lrs=True`.

## 8.4 Reproduction's TF Inception training
`model.fit(X_train, y_train, epochs, batch_size, validation_data=(X_val,y_val))`:
- full 10 s input, no augmentation
- Adam
- optional `LearningRateScheduler`, ÷10 at epochs 0, 5, 10, …; the epoch‑0 drop is a bug
- no checkpoint selection

## 8.5 Grid search (reproduction only)
- **Grid:** epochs {15,20,25} × batch {16,32,64} × lr {1e‑3,1e‑4,1e‑5} × LR-reduction {yes,no} × depth {6,9,12} × loss {BCE, focal} × kernels {(20,10,5),(40,20,10),(60,30,15)} = **972 configurations** per task. All 972 were evaluated for all 6 tasks (`gridsearch/*.csv`, 972 rows each) [Code-verified].
- **Data:** a random 10% of folds 1–9 (`train_test_split(test_size=0.10, random_state=42)`), then 3-fold `StratifiedKFold` on `argmax(y)`. Each configuration's score is the mean AUC over the 3 folds, run on a TPU.
- **Best configurations and CV AUC:** all 0.887; diagnostic 0.870; subdiagnostic 0.878; superdiagnostic 0.895; form 0.801; rhythm 0.915 [Published; matches CSVs].
- **Every winning configuration used lr = 1e‑3, the largest value in the grid.** The optimum may lie outside the grid [Derived].
- **Spread of CV AUC within a task:** for example, superdiagnostic ranges 0.451–0.895 with median 0.854 [Code-verified CSV]. Configuration choice matters a lot on 10% of the data.

## 8.6 Were hyperparameters tuned per architecture?
- **Original benchmark: no.** One shared recipe, with LSTMs at a lower LR. The paper says experiments used "identical hyperparameters" and that architectures follow their original publications [Published]. The README warns that fold‑10 scores "should not be used for hyperparameter tuning or model selection" [Documented].
- **Fairness implication** [Interpretation]: a shared recipe avoids test-set overfitting. It may, however, favour architectures that happen to suit lr = 1e‑2 / 50 epochs / 2.5 s windows (BN-equipped CNNs). Rankings separated by less than the run-to-run noise (about ±0.003–0.005) should not be read as architectural superiority.
- **Reproduction:** tuned *only* its own model, on 10% of the data. Its tuned model did not beat the untuned originals: `all` 0.926 vs. inception1d 0.925; form 0.840 vs. 0.899 [Published reproduction Table 3].

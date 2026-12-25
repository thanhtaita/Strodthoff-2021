# 15 — References, Sources and Evidence Conventions

## Evidence categories

| Tag | Meaning |
|---|---|
| **Published** | Explicitly reported in a research publication (benchmark paper or reproduction paper) |
| **Documented** | Described in official dataset documentation (PhysioNet page, changelogs, `example_physionet.py`) or an official README |
| **Code-verified** | Directly confirmed by reading source code or git history in this workspace. "(artifact)" means confirmed from files the authors committed under `output/exp0/`. |
| **Derived** | Calculated logically or mathematically from the above, e.g. parameter counts, or re-scoring the stored predictions |
| **Estimated** | Approximate value under stated assumptions |
| **Interpretation** | The author's explanation of an undocumented methodological decision |
| **Requires execution** | Cannot be verified without downloading data or running code |
| **fastai v1 default** | Behaviour inherited from library defaults of fastai 1.0.61; stated from library knowledge and needs checking in the installed package |

## Primary sources

1. Strodthoff N., Wagner P., Schaeffter T., Samek W. *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB‑XL.* arXiv:2004.13701v1 (28 Apr 2020); published in IEEE J. Biomed. Health Inform. 25(5):1519–1528, 2021, doi:10.1109/JBHI.2020.3022989.
   - **Read:** the arXiv v1 LaTeXML HTML (https://arxiv.org/html/2004.13701v1). It has no page numbers, so citations here use section, table and figure numbers.
   - **Not read:** the published JBHI version. It may differ, especially in the bootstrap intervals (see upstream commit `6f566dc`).
   - **Not available in the text:** exact LR, epochs and batch size. Those come from the code.
2. Wagner P. et al. *PTB‑XL, a large publicly available electrocardiography dataset.* Scientific Data 7:154 (2020), doi:10.1038/s41597-020-0495-6. **Not accessible** (publisher login redirect); its text was used via the PhysioNet mirror.
3. PhysioNet PTB‑XL v1.0.3: https://physionet.org/content/ptb-xl/1.0.3/
   - Read: the page, `scp_statements.csv`, `ptbxl_v102_changelog.txt`, `ptbxl_v103_changelog.txt`, `example_physionet.py`, and the header plus about 175 rows of `ptbxl_database.csv`.
4. Official source code: https://github.com/helme/ecg_ptbxl_benchmarking.
   - Read: README, `reproduce_results.py`, `experiments/scp_experiment.py`, `utils/utils.py` and `ecg_env.yml` at `master`.
   - The local workspace contains the full upstream history up to `c1efb02` (2021‑01‑04), followed by the reproduction's commits.

## Supplementary sources

5. Singstad B.‑J. et al. *[Re] Deep Learning for ECG Analysis: Benchmarks and Insights from PTB‑XL.* medRxiv 10.1101/2025.01.27.25321112.
   - The medRxiv page returned **HTTP 403**.
   - The LaTeX source in this workspace (`paper/source files/content.tex`, `summary.tex`, `appendix.tex`) was used instead. It may differ from the posted version.
   - `paper/manuscript.pdf` exists but was not parsed.
6. Reproduction implementation: https://github.com/Bsingstad/Strodthoff-2021 (this workspace). The Colab notebook clones a *different* fork, `github.com/Bsingstad/ecg_ptbxl_benchmarking`, whose `utils.py` was also read.

## Method references (cited by the paper or used for explanations)

- Wang Z., Yan W., Oates T. *Time series classification from scratch with deep neural networks: a strong baseline.* IJCNN 2017. (fcn_wang, resnet1d_wang)
- He K. et al. *Deep residual learning.* CVPR 2016; He T. et al. *Bag of tricks for image classification with CNNs.* CVPR 2019. (xresnet)
- Ismail Fawaz H. et al. *InceptionTime.* Data Min. Knowl. Disc. 2020.
- Hochreiter S., Schmidhuber J. *Long short-term memory.* 1997.
- Sharma M. et al. (2018) wavelet-based MI detection. (Wavelet+NN baseline)
- Loshchilov I., Hutter F. *Decoupled weight decay regularization (AdamW).* ICLR 2019.
- Smith L. N. *Super-convergence / 1cycle policy.* 2018.
- Howard J., Ruder S. *ULMFiT (gradual unfreezing, discriminative LRs).* ACL 2018.
- Sechidis K. et al. *On the stratification of multi-label data.* ECML‑PKDD 2011. (`stratisfy.py`)
- Lakshminarayanan B. et al. *Deep ensembles.* NeurIPS 2017.
- Bach S. et al. *Layer-wise relevance propagation.* PLoS ONE 2015.
- Oakden-Rayner L. et al. *Hidden stratification.* ACM CHIL 2020.
- Attia Z. I. et al. *Age and sex estimation using AI from standard 12-lead ECGs.* Circ. Arrhythm. Electrophysiol. 2019.
- Perez Alday E. A. et al. *Classification of 12-lead ECGs: the PhysioNet/CinC Challenge 2020.* (F_β/G_β metrics)
- DeLong E. R. et al. *Comparing areas under correlated ROC curves.* Biometrics 1988.
- Guo C. et al. *On calibration of modern neural networks.* ICML 2017.

## Workspace files examined

`code/reproduce_results.py`, `code/experiments/scp_experiment.py`, `code/utils/{utils,stratisfy,convert_ICBEB}.py`, `code/models/{fastai_model,timeseries_utils,base_model,basic_conv1d,resnet1d,xresnet1d,inception1d,rnn1d,wavelet,your_model}.py`, `code/configs/{fastai_configs,wavelet_configs,your_configs}.py`, `PTB_XL_experiments.ipynb`, `Gridsearch.ipynb`, `make_gridsearch_file.ipynb`, `code/Finetuning-Example.ipynb`, `noise/explore_noise_data.ipynb`, `gridsearch/*.ipynb`, `gridsearch/*.csv`, `gridsearch_params.csv`, `noise/results_ptbxl_*.csv`, `output/exp0/**` (labels, predictions, scaler, binarizer, checkpoint tensor shapes, results CSVs, bootstrap IDs), `ecg_env.yml`, `requirements.txt`, `get_datasets.sh`, `README.md`, `paper/source files/*.tex`, and git history (`git log`, `git show 6f566dc`, `git diff ff776de HEAD`).

## How artifact-derived numbers were produced

Python 3.12 with numpy, and no sklearn or torch, which were unavailable:
- **sklearn pickles** (`mlb.pkl`, `standard_scaler.pkl`) were read with a stub unpickler.
- **AUC** was computed by the rank-sum (Mann–Whitney) formula with tie handling. It reproduced `te_results.csv` to every printed digit.
- **AP** was computed as the mean precision at each positive in the ranked list.
- **Checkpoint parameters** were counted by intercepting `torch._utils._rebuild_tensor_v2` during unpickling.
- **No dataset was downloaded and no model was trained.**

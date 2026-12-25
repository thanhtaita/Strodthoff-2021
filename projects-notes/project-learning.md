Understood. You want the coding agent to investigate the **research paper, publicly available dataset documentation, and source code**, without requiring the actual clinical dataset to be downloaded locally.

That makes sense because your current objective is to understand the research methodology before running the experiments.

The agent should extract dataset characteristics from published sources, investigate the implementation to understand how the data is processed, and identify anything that can only be verified by actually running the experiments.

I would also include the original dataset publication, not just the benchmarking paper, because the two papers serve different purposes:

| Source                                                                                                                      | Purpose                                                                    |
| --------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| [Benchmarking research paper](https://arxiv.org/abs/2004.13701?utm_source=chatgpt.com)                                      | Research methodology, experimental design, model architectures and results |
| [Original PTB-XL dataset paper](https://www.nature.com/articles/s41597-020-0495-6?utm_source=chatgpt.com)                   | Data collection, clinical annotations, variables and dataset construction  |
| [PhysioNet dataset documentation](https://physionet.org/content/ptb-xl/1.0.3/?utm_source=chatgpt.com)                       | Dataset structure, file formats, metadata and version information          |
| [Official source code](https://github.com/helme/ecg_ptbxl_benchmarking?utm_source=chatgpt.com)                              | Actual implementation and experimental configurations                      |
| [Independent reproduction study](https://www.medrxiv.org/content/10.1101/2025.01.27.25321112v1.full?utm_source=chatgpt.com) | Reproducibility, implementation difficulties and additional experiments    |

The official repository explicitly references the original dataset paper and provides a framework for reproducing and extending the experiments.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



Here is the revised prompt.

# **Prompt: Technical Investigation of a Clinical Machine Learning Research Project**

## **1. Background and objective**

I am studying the research paper *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL*.

My background is in software engineering and computer science, and I want to develop a practical understanding of how clinical machine learning research is conducted.

My objective is not simply to understand the paper's conclusions or reproduce its results. I want to understand the specific technical and scientific decisions made throughout the research process so that I can independently design, implement, and evaluate new experiments.

The source code is available in my workspace. However, **the actual clinical dataset is not available locally**.

Conduct this investigation using the local source code and the following publicly available resources.

## **2. Research sources**

Primary sources:

- Original benchmarking paper: [https://arxiv.org/abs/2004.13701](https://arxiv.org/abs/2004.13701?utm_source=chatgpt.com)
- Original dataset publication: [https://www.nature.com/articles/s41597-020-0495-6](https://www.nature.com/articles/s41597-020-0495-6?utm_source=chatgpt.com)
- Official dataset documentation: [https://physionet.org/content/ptb-xl/1.0.3/](https://physionet.org/content/ptb-xl/1.0.3/?utm_source=chatgpt.com)
- Official source code: [https://github.com/helme/ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking?utm_source=chatgpt.com)

Supplementary sources:

- Independent reproduction study: [https://www.medrxiv.org/content/10.1101/2025.01.27.25321112v1.full](https://www.medrxiv.org/content/10.1101/2025.01.27.25321112v1.full?utm_source=chatgpt.com)
- Reproduction study implementation: [https://github.com/Bsingstad/Strodthoff-2021](https://github.com/Bsingstad/Strodthoff-2021?utm_source=chatgpt.com)

Read the relevant publications in full, including their methodology, tables, figures, supplementary materials, and results.

Use the original publications and source code as the primary evidence. Use supplementary sources to investigate reproducibility issues, clarify implementation details, and identify limitations.

Do not download the clinical dataset or initiate model training during this investigation.

## **3. Research overview and experimental design**

Explain the overall research problem and how the authors address it.

Investigate:

- What are the primary research objectives?
- What research questions are being investigated?
- What hypotheses are being tested?
- What are the different experimental tasks?
- What are the independent, dependent, and controlled variables in each experiment?
- What are the baseline conditions?
- What constitutes a successful experimental result?
- What makes the experimental comparisons scientifically meaningful?

Provide an end-to-end workflow diagram showing the relationship between data collection, preprocessing, label construction, model training, prediction, evaluation, and interpretation.

Identify the corresponding files, functions, and classes in the source code.

## **4. Environment setup and reproducibility**

Investigate the computational environment required to reproduce the experiments.

Specifically identify:

- Programming language and version.
- Required libraries and their versions.
- Purpose of each major dependency.
- Hardware requirements.
- Graphics processing unit (GPU) requirements.
- Hardware acceleration configuration.
- Random seed management.
- Deterministic and nondeterministic operations.
- Original dataset version.
- Compatibility with modern Python and PyTorch environments.
- Known reproduction difficulties documented by other researchers.

Create a dependency table:

| Dependency | Required version | Purpose | Essential or optional | Compatibility concerns |
| ---------- | ---------------- | ------- | --------------------- | ---------------------- |

Explain how I would configure Google Colab to run the project, including installation commands, dataset acquisition, directory configuration, and potential compatibility modifications.

Distinguish between the original research environment and your proposed modernized environment.

Do not execute the installation.

## **5. Clinical dataset and variables**

Use the original dataset publication and official dataset documentation to explain the clinical data.

### **Dataset characteristics**

Investigate:

- Number of recordings.
- Number of unique patients.
- Data collection methodology.
- Patient population.
- Recording duration.
- Number of signal channels.
- Sampling frequencies.
- Measurement units.
- File formats.
- Raw data dimensions.
- Clinical annotation methodology.
- Data quality assessment.
- Dataset inclusion and exclusion criteria.

Explain what one observation represents and how the waveform data relates to its associated clinical metadata.

### **Variable selection**

Identify all relevant variables documented in the dataset.

Create a data dictionary:

| Variable | Data type | Description | Clinical meaning | Role in experiment | Used by model? |
| -------- | --------- | ----------- | ---------------- | ------------------ | -------------- |

Specifically distinguish between:

- Variables directly used as model inputs.
- Variables used to construct prediction targets.
- Variables used for data partitioning.
- Variables used for subgroup analysis.
- Variables used for signal quality assessment.
- Variables available but excluded from the experiments.

Trace the source code to determine exactly which variables are selected, where they are selected, and how they are used.

Explain why the researchers selected or excluded particular variables. If the justification is not documented, clearly identify your explanation as an interpretation.

### **Dataset characteristics and limitations**

Extract published statistics concerning:

- Patient demographics.
- Diagnostic label distributions.
- Missing values.
- Class imbalance.
- Multiple recordings from individual patients.
- Co-occurring clinical conditions.
- Signal quality.
- Annotation reliability.

Do not claim to have independently calculated these statistics because the dataset is not available locally.

Identify any additional statistics that would require downloading and analyzing the dataset.

## **6. Data preparation and preprocessing**

Trace the actual implementation from raw clinical recordings to model-ready tensors.

Investigate:

- Raw waveform loading.
- Metadata loading.
- Variable selection.
- Recording selection.
- Sample exclusion.
- Missing value handling.
- Sampling frequency selection.
- Resampling.
- Normalization and standardization.
- Signal filtering.
- Noise removal.
- Padding and truncation.
- Segmentation.
- Data augmentation.
- Tensor conversion.
- Dimension ordering.
- Batch construction.

For each operation, explain:

1. What operation is performed?
2. Which variables or signals are affected?
3. Where is it implemented?
4. What are the input and output dimensions?
5. What mathematical transformations are applied?
6. What parameters are used?
7. Why is the operation necessary?
8. What could happen if the operation were removed or modified?

Create a preprocessing summary table:

| Operation | Input | Output | Parameters | Implementation | Scientific purpose |
| --------- | ----- | ------ | ---------- | -------------- | ------------------ |

Identify which preprocessing operations are actually implemented and which are not used.

Investigate whether normalization statistics are calculated exclusively from training data or from the entire dataset. Explain the potential implications for data leakage.

Provide an illustrative example tracing a recording through the preprocessing pipeline using the documented data structure.

Clearly label illustrative values as hypothetical rather than actual patient measurements.

## **7. Label processing and target construction**

Explain how the original clinical annotations become machine learning prediction targets.

Investigate:

- The clinical annotation system.
- Original annotation format.
- Annotation confidence and likelihood values.
- Diagnostic label selection.
- Diagnostic superclass construction.
- Diagnostic subclass construction.
- Rhythm classification.
- Waveform-form classification.
- Rare label exclusion.
- Label frequency thresholds.
- Handling of uncertain annotations.
- Multi-label target construction.
- Final label ordering.
- Target dimensions for each experimental task.

Explain why this is a multi-label classification problem rather than a multiclass classification problem.

Provide an illustrative example showing how original clinical annotations are transformed into numerical target vectors.

Create a comparison table for the benchmark tasks:

| Experimental task | Prediction targets | Number of labels | Published sample count | Clinical objective |
| ----------------- | ------------------ | ---------------- | ---------------------- | ------------------ |

Use published statistics where available. If exact sample counts cannot be determined without executing the preprocessing pipeline, state that explicitly.

## **8. Data partitioning**

Investigate how the researchers construct the training, validation, and testing datasets.

Explain:

- The partitioning strategy.
- Predefined dataset folds.
- Training, validation, and testing proportions.
- Published sample counts.
- Patient-level versus recording-level partitioning.
- Stratification methodology.
- Handling of multiple recordings from the same patient.
- Maintenance of label distributions.
- Data leakage prevention.
- Cross-validation, if applicable.
- Validation dataset usage.
- Test dataset usage.

Trace the source code responsible for constructing these partitions.

Explain how the partitioning strategy influences experimental validity and model generalization.

Determine whether all architectures are evaluated using identical partitions and preprocessing conditions.

Provide verification code that I could execute after downloading the dataset to confirm patient separation and label distributions. Do not claim these checks have already been performed.

## **9. Model architectures**

Identify every machine learning and deep learning architecture implemented in the project.

For each architecture, investigate:

- Architectural principles.
- Actual layer structure.
- Input and output dimensions.
- Number of trainable parameters, where determinable.
- Convolution kernel sizes.
- Strides and padding.
- Activation functions.
- Pooling operations.
- Residual connections.
- Normalization layers.
- Dropout.
- Temporal feature extraction.
- Classification layers.

Explain how each architecture transforms a 12-lead electrocardiogram (ECG) recording into diagnostic predictions.

Trace the tensor dimensions through the major layers.

Explain why different architectures may be suitable for physiological time-series data, including their expected strengths and weaknesses.

Create an architecture comparison table:

| Architecture | Feature extraction mechanism | Temporal modeling | Parameters | Strengths | Limitations |
| ------------ | ---------------------------- | ----------------- | ---------- | --------- | ----------- |

Distinguish between models that learn directly from raw signals and models that depend on handcrafted features.

Provide architecture diagrams where useful.

## **10. Model training and optimization**

Trace the complete training process from model initialization to checkpoint selection.

Extract actual hyperparameters from the source code and configuration files.

Investigate:

- Weight initialization.
- Pretrained weights.
- Batch size.
- Number of training epochs.
- Learning rate.
- Learning rate scheduling.
- Optimizer.
- Loss function.
- Weight decay.
- Dropout.
- Class weighting.
- Gradient clipping.
- Early stopping.
- Checkpointing.
- Random seeds.

Create a hyperparameter comparison table:

| Hyperparameter | Actual value | Applicable architecture | Source location | Purpose |
| -------------- | ------------ | ----------------------- | --------------- | ------- |

For each major hyperparameter, explain:

- What it controls.
- Why it matters.
- How it is configured in this project.
- How changing it could influence experimental results.

Explain the training loop step by step, from loading a batch through forward propagation, loss calculation, backpropagation, parameter updates, validation, and checkpoint selection.

Determine how the best model is selected and how the researchers monitor convergence and overfitting.

Explain whether hyperparameters are independently optimized for different architectures and whether this affects the fairness of model comparisons.

## **11. Computational resources**

Investigate the computational requirements of the experiments using the source code, published information, and theoretical estimates.

Explain:

- Dataset storage requirements.
- System memory requirements.
- GPU memory requirements.
- Model parameter counts.
- Computational complexity.
- Batch size and memory relationships.
- Training duration.
- Inference duration.
- Parallel processing.
- Data caching.
- Checkpoint storage.
- Availability of pretrained models.

Estimate the resources required for the following scenarios:

| Scenario                          | Data required | Hardware | Estimated memory | Estimated duration |
| --------------------------------- | ------------- | -------- | ---------------- | ------------------ |
| Pipeline verification             |               |          |                  |                    |
| Small training experiment         |               |          |                  |                    |
| Pretrained model evaluation       |               |          |                  |                    |
| Full training of one architecture |               |          |                  |                    |
| Complete benchmark reproduction   |               |          |                  |                    |

Assess whether each scenario is feasible using Google Colab with an NVIDIA T4 GPU and 16 gigabytes of GPU memory.

Clearly distinguish between:

- Requirements reported by the authors.
- Requirements reported by independent reproduction studies.
- Values derived from the implementation.
- Your theoretical estimates.
- Values that require actual runtime measurement.

Do not present estimated computational requirements as experimentally verified results.

## **12. Model evaluation and comparison**

This is a particularly important section.

I want to understand exactly how researchers evaluate their models and determine whether one architecture performs better than another.

### **Evaluation metrics**

Identify every evaluation metric implemented or reported in the project, including where applicable:

- Area Under the Receiver Operating Characteristic Curve (AUROC).
- Area Under the Precision-Recall Curve (AUPRC).
- Accuracy.
- Precision.
- Recall.
- Sensitivity.
- Specificity.
- F1 score.
- Calibration metrics.

For each metric, explain:

1. What does the metric measure?
2. What is its mathematical definition?
3. What inputs are required to calculate it?
4. How is it implemented in the source code?
5. Is it threshold-dependent?
6. Why is it appropriate for this classification problem?
7. What are its limitations?
8. How does class imbalance affect it?
9. What does a higher or lower value indicate?
10. What information does the metric fail to capture?

Provide small numerical examples demonstrating how the major metrics are calculated.

Explain macro, micro, weighted, and per-class averaging. Identify which averaging methods are actually used in the paper.

### **Prediction thresholds**

Investigate:

- How model outputs become probabilities.
- How probabilities become binary predictions.
- Whether thresholds are fixed or optimized.
- Whether thresholds are global or label-specific.
- Which dataset is used to determine thresholds.
- How thresholds affect sensitivity and specificity.

### **Statistical evaluation**

Investigate:

- Confidence interval calculation.
- Bootstrapping methodology.
- Number of bootstrap iterations.
- Bootstrap sample size.
- Patient-level versus recording-level resampling.
- Statistical significance testing.
- Variation across independent training runs.
- Random initialization effects.

Explain how researchers determine whether a performance difference is scientifically meaningful rather than simply attributable to random variation.

### **Model comparison and published results**

Extract the actual benchmark results from the research paper and available repository outputs.

For every experimental task, explain:

- Which architectures are compared?
- What metrics are used?
- Which model performs best?
- How large are the performance differences?
- Are those differences statistically supported?
- Which diagnostic categories are easiest or hardest to predict?
- What are the trade-offs between predictive performance and computational cost?
- What conclusions are supported by the results?
- What conclusions cannot be established from the results?

Reconstruct the major benchmark tables and provide visual comparisons where useful.

Explain why a model with stronger aggregate performance might still perform poorly on specific patient populations or clinical conditions.

Distinguish discrimination, classification accuracy, probability calibration, and clinical reliability.

Do not present published results as independently reproduced results.

## **13. Additional research experiments**

Investigate the experiments beyond standard classification, including:

- Transfer learning.
- Hidden stratification.
- Model uncertainty.
- Model interpretability.
- Ensemble learning.
- Other auxiliary prediction tasks described in the paper.

For each experiment, explain:

| Dimension            | Required explanation                          |
| -------------------- | --------------------------------------------- |
| Research question    | What are the researchers trying to discover?  |
| Hypothesis           | What relationship or outcome is being tested? |
| Independent variable | What is deliberately changed?                 |
| Dependent variable   | What outcome is measured?                     |
| Controlled variables | What remains constant?                        |
| Baseline             | What is the comparison condition?             |
| Methodology          | How is the experiment conducted?              |
| Evaluation           | Which metrics are used and why?               |
| Results              | What did the researchers discover?            |
| Implications         | Why do the findings matter?                   |
| Limitations          | What cannot be concluded?                     |
| Reproducibility      | Is the necessary implementation available?    |

Identify any experiments described in the paper that are not fully implemented in the repository.

## **14. Experiment management**

Investigate how experiments are configured, executed, organized, and tracked.

Explain:

- Experiment configuration structure.
- Model registration.
- Experimental task selection.
- Hyperparameter management.
- Logging.
- Training history storage.
- Model checkpoint organization.
- Prediction storage.
- Evaluation result storage.
- Benchmark table generation.
- Experiment reproduction.
- Experiment resumption.

Provide concrete examples showing which files and configurations I would need to modify to:

- Add a new architecture.
- Change a hyperparameter.
- Introduce a new experimental variable.
- Modify data preprocessing.
- Add an evaluation metric.
- Create a new experimental task.
- Compare a new experiment against the original baseline.

Explain how I could maintain a reproducible record of my own experiments.

## **15. Practical reproduction guide**

Develop a staged execution plan that I can follow later in Google Colab.

| Stage | Objective                                              |
| ----- | ------------------------------------------------------ |
| 1     | Configure the computational environment                |
| 2     | Download and inspect the clinical dataset              |
| 3     | Load and visualize one recording                       |
| 4     | Prepare model inputs and prediction targets            |
| 5     | Construct training, validation, and testing partitions |
| 6     | Inspect one model and perform a forward pass           |
| 7     | Run a miniature training experiment                    |
| 8     | Evaluate the model                                     |
| 9     | Reproduce one published benchmark                      |
| 10    | Modify an experimental variable and compare results    |

For every stage, provide:

- Learning objective.
- Exact commands or code.
- Relevant source files.
- Expected inputs and outputs.
- Estimated computational requirements.
- Verification checks.
- Common failure scenarios.
- Questions I should be able to answer after completing the stage.

The purpose of this section is to prepare me to execute the research independently later.

Do not actually download the dataset, install dependencies, or launch training jobs.

## **16. Research limitations and opportunities**

Critically assess the research methodology.

Investigate potential limitations involving:

- Clinical data quality.
- Dataset representativeness.
- Annotation reliability.
- Class imbalance.
- Data leakage.
- Model generalization.
- Probability calibration.
- Demographic subgroup performance.
- Signal noise.
- Missing signal channels.
- Statistical reliability.
- Computational reproducibility.

Propose several focused experiments that could extend the original research.

For each proposed experiment, provide:

- Research question.
- Testable hypothesis.
- Baseline.
- Independent variable.
- Dependent variable.
- Controlled variables.
- Experimental methodology.
- Evaluation metrics.
- Expected computational requirements.
- Potential scientific contribution.
- Relevant literature that should be reviewed before claiming novelty.

Prioritize experiments that can be completed within one or two days using existing datasets and pretrained models.

## **17. Evidence and reporting requirements**

The report must be specific to this research project rather than a generic machine learning tutorial.

For every major technical component, explain:

| Dimension           | Question                                                 |
| ------------------- | -------------------------------------------------------- |
| **What**            | What is actually implemented?                            |
| **How**             | How does it work technically?                            |
| **Why**             | Why is this approach used?                               |
| **Evidence**        | Where is it documented or implemented?                   |
| **Implications**    | How does it affect experimental validity or performance? |
| **Experimentation** | What could I modify to investigate its effect?           |

Follow these requirements throughout:

1. Ground claims in the research publications, official dataset documentation, or actual source code.
2. Cite publication sections, page numbers, tables, and figures where possible.
3. Reference source file paths, function names, class names, and line numbers.
4. Extract actual parameter values rather than relying on generic explanations.
5. Define unfamiliar clinical, statistical, and machine learning terminology.
6. Explain both the technical implementation and its scientific purpose.
7. Investigate discrepancies between the paper and source code.
8. Do not invent experimental results or undocumented methodological justifications.
9. Do not modify the original implementation.
10. Do not download the dataset or execute expensive computations.

Classify important findings using the following evidence categories:

| Evidence category  | Meaning                                                            |
| ------------------ | ------------------------------------------------------------------ |
| Published          | Explicitly reported in a research publication                      |
| Documented         | Described in official dataset documentation                        |
| Code-verified      | Directly confirmed through source code inspection                  |
| Derived            | Calculated logically or mathematically from available information  |
| Estimated          | Approximate value based on stated assumptions                      |
| Interpretation     | Your explanation of a methodological decision                      |
| Requires execution | Cannot be verified without downloading data or running experiments |

If a question cannot be answered from the available resources, explain what information is missing and how I could obtain it later.

## **18. Deliverables**

Save the main report as `RESEARCH_TECHNICAL_REPORT.md`.

Organize the supporting documentation as follows:

```
project-root/
├── RESEARCH_TECHNICAL_REPORT.md
└── docs/
    └── research/
        ├── 01_research_overview.md
        ├── 02_environment.md
        ├── 03_clinical_data.md
        ├── 04_preprocessing.md
        ├── 05_label_construction.md
        ├── 06_data_partitioning.md
        ├── 07_model_architectures.md
        ├── 08_training.md
        ├── 09_computational_resources.md
        ├── 10_model_evaluation.md
        ├── 11_additional_experiments.md
        ├── 12_experiment_management.md
        ├── 13_reproduction_guide.md
        ├── 14_research_opportunities.md
        └── 15_references.md
```

The main report should summarize the research methodology, highlight the most important findings, and link to the detailed supporting documents.

Assume I am comfortable with programming but still developing my knowledge of clinical research, applied statistics, and experimental machine learning.

Prioritize specificity, scientific reasoning, technical accuracy, and educational value.

The final deliverable should enable me to understand the research thoroughly before downloading the dataset and conducting my own experiments.

**End of prompt.**

## **What you can learn without downloading the dataset**

You can still understand a substantial portion of the research through static code analysis and the published documentation.

| Research component                             | Can investigate now? |
| ---------------------------------------------- | -------------------- |
| Clinical variables and their meanings          | Yes                  |
| Published dataset statistics                   | Yes                  |
| Data selection methodology                     | Yes                  |
| Preprocessing algorithms                       | Yes                  |
| Label construction                             | Yes                  |
| Data partitioning methodology                  | Yes                  |
| Model architectures                            | Yes                  |
| Training hyperparameters                       | Yes                  |
| Loss functions and optimizers                  | Yes                  |
| Evaluation metrics                             | Yes                  |
| Published experimental results                 | Yes                  |
| Actual runtime memory consumption              | Requires execution   |
| Independent verification of dataset statistics | Requires data        |
| Independent verification of data leakage       | Requires data        |
| Reproduced experimental results                | Requires execution   |

The main change I made is to separate **understanding the experimental methodology** from **empirically verifying the experiment**.

I also added an evidence classification system to the prompt so the agent does not confuse information extracted from publications with independently verified findings.

This allows you to complete the theoretical and technical investigation first, then use Google Colab primarily for practical learning, verification, and your own research experiments.
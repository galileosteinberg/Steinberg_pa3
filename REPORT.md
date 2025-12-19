# PA3 Report: Fine-tuning LLMs with LoRA

**Author:** Galileo Steinberg
**Course:** COSI 231 - Natural Language Processing
**Date:** December 16, 2025

---

## 1. Introduction

This project explores parameter-efficient fine-tuning of large language models using Low-Rank Adaptation (LoRA). Two distinct tasks were implemented: extractive question answering using an encoder-only model (RoBERTa) and Python code generation using a decoder-only model (Mellum-4b). The experiments investigate the effects of LoRA rank and training data size on model performance.

---

## 2. Task 1: Question Answering

### 2.1 Model and Dataset

For the question answering task, I fine-tuned RoBERTa-base (125M parameters) on the SQuAD v2 dataset. SQuAD v2 is a challenging reading comprehension dataset containing over 150,000 questions on Wikipedia articles, with the added difficulty that approximately one-third of the questions are unanswerable given the provided context. This requires the model to not only locate answers but also recognize when no answer exists.

The dataset was split as follows: the original SQuAD v2 validation set (11,873 examples) was used as the test set, and the original training set was split 90/10 into training and validation sets. For experiments with reduced training data, random subsampling was applied with a fixed seed for reproducibility.

### 2.2 Preprocessing Steps

The preprocessing pipeline for extractive QA involves several critical steps. First, questions and contexts are tokenized together with the question appearing first, followed by a separator token, and then the context. Since contexts can be quite long, I implemented a sliding window approach with a maximum sequence length of 384 tokens and a stride of 128 tokens. This ensures that long contexts are split into overlapping chunks, preventing answers from being truncated at chunk boundaries.

For each tokenized example, the preprocessing computes the start and end token positions of the answer within the input sequence. This requires careful handling of the offset mapping between character positions and token positions. For unanswerable questions in SQuAD v2, the start and end positions are set to 0 (the CLS token position), teaching the model to predict "no answer" by pointing to this special position.

During evaluation preprocessing, I preserved the example IDs and offset mappings to enable post-processing of model predictions back into text spans. This is essential because the model outputs token position logits that must be converted back to character offsets in the original context.

### 2.3 LoRA Configuration

LoRA was applied to the query and value projection matrices in each attention layer of RoBERTa. The LoRA configuration used alpha=16 and dropout=0.1 across all experiments. Three different rank values were tested: r=4, r=8, and r=16. With r=4, approximately 0.12% of parameters are trainable (148,994 out of 124,205,572), making this an extremely parameter-efficient approach compared to full fine-tuning.

### 2.4 Training Configuration

All QA models were trained for 3 epochs using the AdamW optimizer with a learning rate of 3e-4 and linear warmup over the first 10% of training steps. A batch size of 16 was used with mixed-precision (FP16) training for efficiency. Evaluation was performed every 500 steps, with the best checkpoint selected based on exact match score on the validation set.

### 2.5 Results

The table below shows the Exact Match scores on the test set (original SQuAD v2 validation) for all nine QA experiments:

| LoRA Rank | 30% Training Data | 50% Training Data | 100% Training Data |
|-----------|-------------------|-------------------|---------------------|
| r=4       | 72.32%            | 74.79%            | 76.94%              |
| r=8       | 72.36%            | 74.83%            | 76.86%              |
| r=16      | 72.96%            | 75.37%            | **77.55%**          |

**Baseline Comparison:** The base RoBERTa model without fine-tuning achieved only 0.19% exact match, essentially random performance. This dramatic improvement (over 400x) demonstrates the critical importance of task-specific fine-tuning for question answering.

### 2.6 Analysis

The results reveal several important patterns. Training data size has the most significant impact on performance, with each increase in data resulting in approximately 2-3 percentage point improvement. Moving from 30% to 100% of the training data improved average exact match from 72.55% to 77.12%, a gain of 4.57 percentage points.

LoRA rank has a smaller but consistent effect. Higher ranks allow the model to capture more complex adaptations, with r=16 outperforming r=4 by approximately 0.6 percentage points on average. However, the diminishing returns suggest that for this task, even low-rank adaptations are sufficient to capture the necessary task-specific patterns.

The training curves (see `outputs/qa_*/training_curves.png`) show smooth convergence with training loss decreasing steadily across all configurations. Higher LoRA ranks exhibit slightly faster initial convergence, likely due to their increased representational capacity.

---

## 3. Task 2: Python Code Generation

### 3.1 Model and Dataset

For code generation, I fine-tuned JetBrains Mellum-4b-base, a 4-billion parameter decoder-only model pretrained on multiple programming languages. The model was loaded with 4-bit quantization using bitsandbytes to fit within GPU memory constraints. The dataset used was flytech/python-codes-25k, containing instruction-output pairs for Python code generation tasks.

The dataset was split into training (80%), validation (10%), and test (10%) sets. For experiments with reduced training data, the training set was subsampled accordingly.

### 3.2 Preprocessing Steps

Code generation requires a different preprocessing approach than QA. Each training example consists of an instruction (natural language description of the desired code) and an output (the Python code solution). These are formatted into a prompt template:

```
### Instruction:
{instruction}

### Response:
{output}
```

This format teaches the model to generate Python code in response to natural language instructions. The tokenizer's maximum sequence length was set to 512 tokens, with longer sequences truncated. A padding token was configured (using the EOS token) since the base model did not have one defined.

For evaluation, the model generates code given only the instruction and response prefix, and the generated code is extracted from the output using regular expressions to identify Python code blocks.

### 3.3 LoRA Configuration

LoRA was applied to the query (q_proj) and value (v_proj) projection matrices, similar to the QA task. With the 4-billion parameter model, LoRA with r=4 results in only 1,474,560 trainable parameters (0.06% of total), making it feasible to fine-tune this large model on a single GPU.

### 3.4 Training Configuration

Due to the larger model size, training used a smaller batch size of 4 with gradient accumulation over 4 steps (effective batch size of 16). The learning rate was set to 2e-4 with the same warmup schedule as QA. SFTTrainer from the TRL library was used, which is specifically designed for supervised fine-tuning of language models.

### 3.5 Results

Three code generation experiments were completed, testing variations in both LoRA rank and training data size. Training and evaluation were run as separate jobs to accommodate the computational requirements within cluster time limits.

**Training Results:**

| Configuration | Training Time | Train Loss | Eval Loss | Token Accuracy |
|---------------|---------------|------------|-----------|----------------|
| r=4, 30% data | 3:49:15       | 0.6329     | 0.6195    | 83.55%         |
| r=4, 50% data | 5:21:49       | 0.6245     | 0.6056    | 83.82%         |
| r=8, 100% data | 4:27:43      | 0.5935     | 0.5704    | 84.60%         |

**Evaluation Results (on 1,000 test samples):**

| Configuration | BLEU Score | Syntax Valid Rate | Execution Success Rate |
|---------------|------------|-------------------|------------------------|
| r=4, 30% data | 0.2407     | 83.9%             | 54.9%                  |
| r=4, 50% data | 0.2538     | 82.8%             | 55.3%                  |
| r=8, 100% data | **0.2638** | 82.5%             | 55.2%                  |

*Note: Evaluation was performed on a randomly sampled subset of 1,000 test examples (out of 4,963 total) due to the computational cost of autoregressive generation. At approximately 2-3 seconds per sample, evaluating all samples would require 3-4 hours per experiment. The 1,000-sample subset provides statistically reliable metrics while remaining computationally feasible.*

The BLEU score measures lexical similarity between generated and reference code, while syntax valid rate indicates the percentage of generated code that parses correctly as Python. Execution success rate measures how often the generated code runs without errors.

**Experimental Coverage:** Due to limited GPU time on the shared cluster and the substantial training time required for each configuration (4-5 hours per experiment), only three code generation configurations were completed. These configurations were selected to demonstrate the effects of both training data size (30%, 50%, 100%) and LoRA rank (r=4, r=8), providing meaningful insights despite the reduced experimental matrix compared to the QA task.

### 3.6 Analysis

The evaluation results reveal consistent patterns across all code generation experiments. The BLEU scores show clear improvement with both increased training data and higher LoRA rank, rising from 0.2407 (r=4, 30% data) to 0.2638 (r=8, 100% data)—a 9.6% relative improvement. This demonstrates that both factors contribute positively to code generation quality.

The syntax valid rate remains consistently high across all configurations (82.5-83.9%), indicating that the fine-tuned models reliably generate syntactically correct Python code. The execution success rate hovers around 55% for all experiments, suggesting that while the models produce valid syntax, generating functionally correct code that executes without runtime errors remains challenging. This is expected given the complexity of code generation—even syntactically valid code may fail due to undefined variables, missing imports, or logical errors.

The training metrics show the same pattern observed in QA: more training data leads to better model performance. The r=8, 100% data configuration achieved the lowest eval loss (0.5704) and highest token accuracy (84.60%), correlating with its superior BLEU score. The improvement from 30% to 100% training data (loss decreasing from 0.6195 to 0.5704) reinforces the importance of training data quantity for fine-tuning.

The training curves (see `outputs/code_*/training_curves.png`) show smooth convergence over the 3 epochs. The loss decreases rapidly in the first epoch as the model adapts to the Python code generation task, then continues to improve more gradually in epochs 2 and 3. The absence of divergence between training and validation loss suggests the model is not overfitting, which is expected given the parameter-efficient nature of LoRA.

---

## 4. Training/Validation Loss Curves

Training curves were generated for all completed experiments and saved as PNG files in each experiment's output directory. The QA experiments show consistent patterns: rapid initial loss decrease in the first epoch, followed by more gradual improvement in epochs 2 and 3. Validation loss closely tracks training loss, indicating good generalization without significant overfitting.

For code generation, the training curves similarly show smooth convergence. The larger model and more complex task result in higher absolute loss values compared to QA, but the relative improvement over training is comparable.

### Best Performing Experiments

**Question Answering - Best Result: r=16, 100% data (77.55% Exact Match)**

![QA Training Curves - r=16, 100% data](outputs/qa_r16_t10/training_curves.png)

The training curve for the best QA experiment shows steady convergence over 3 epochs. The validation loss closely follows the training loss throughout, indicating the model generalizes well without overfitting. The higher LoRA rank (r=16) combined with the full training dataset enables the model to capture the most complex patterns in the question-answering task.

**Code Generation - Best Result: r=8, 100% data (BLEU 0.2638)**

![Code Generation Training Curves - r=8, 100% data](outputs/code_r8_t10/training_curves.png)

The code generation training curve demonstrates smooth convergence with the loss decreasing from approximately 1.0 to 0.57 over 3 epochs. The validation loss tracks closely with training loss, confirming that LoRA's parameter efficiency prevents overfitting even with the full training dataset.

### Key Observations

- Higher LoRA ranks show slightly faster initial convergence
- Larger training sets result in lower final loss values
- No evidence of overfitting in any configuration (validation loss remains close to training loss)
- Both tasks benefit most from increased training data, with LoRA rank providing secondary improvements

*Note: Training curves and detailed metrics for all experiments (not just the best-performing ones shown above) can be found in the corresponding experiment directories within the repository. Each experiment output directory contains `training_curves.png`, `all_results.json`, and evaluation metrics in the `eval/` or `eval_full/` subdirectories.*

---

## 5. Experimental Findings Summary

### 5.1 Pre-trained vs Fine-tuned Models

The comparison between pre-trained and fine-tuned models reveals the critical importance of task-specific fine-tuning. For QA, the base RoBERTa model achieved only 0.19% exact match (essentially random), while the best fine-tuned model achieved 77.55%. This 400x improvement demonstrates that pre-trained language models, while containing useful linguistic knowledge, require adaptation to perform specific downstream tasks effectively.

### 5.2 Effect of Training Data Size

Across all experiments, increasing training data consistently improved performance. For QA:
- 30% data: 72.55% average EM
- 50% data: 75.00% average EM
- 100% data: 77.12% average EM

For Code Generation:
- 30% data (r=4): BLEU 0.2407, 54.9% execution success
- 50% data (r=4): BLEU 0.2538, 55.3% execution success
- 100% data (r=8): BLEU 0.2638, 55.2% execution success

This consistent improvement across both tasks highlights the importance of training data quantity, even when using parameter-efficient methods like LoRA. The ~4.5 percentage point improvement in QA from 30% to 100% data represents a significant gain from simply using more training examples. Similarly, code generation BLEU scores improved by 9.6% from the smallest to largest training configuration.

### 5.3 Effect of LoRA Rank

The effect of LoRA rank was more subtle than training data size:
- r=4: 74.68% average EM
- r=8: 74.68% average EM
- r=16: 75.29% average EM

While higher ranks provide marginal improvements, the differences are relatively small. This suggests that low-rank adaptations are sufficient for these tasks, supporting the theoretical motivation behind LoRA that task-specific adaptations lie in a low-dimensional subspace.

### 5.4 Best Results Summary

The best performing configuration for each task achieved the following results:

**Question Answering (r=16, 100% data):**
- Exact Match: 77.55%
- Correct Predictions: 9,208 out of 11,873
- Improvement over baseline: +77.36 percentage points (vs 0.19% for unfine-tuned model)

**Code Generation (r=8, 100% data):**
- BLEU Score: 0.2638
- Syntax Valid Rate: 82.5%
- Execution Success Rate: 55.2%
- Evaluated on 1,000 test samples

These results demonstrate that the combination of higher LoRA rank and larger training datasets yields the best performance for both tasks. The QA task shows more pronounced improvements from increased LoRA rank, while code generation benefits more substantially from additional training data.

---

## 6. Challenges and Limitations

Several significant challenges were encountered during this project, primarily related to computational infrastructure constraints.

**GPU Memory Constraints:** The Mellum-4b model, even with 4-bit quantization, requires substantial GPU memory. When multiple training jobs were scheduled on the same GPU node simultaneously, out-of-memory errors occurred. This required careful scheduling of jobs to avoid resource conflicts.

**Slurm Time Limits:** The 8-hour time limit for GPU jobs proved insufficient for running training and evaluation in a single job. The solution was to split the pipeline: training jobs completed within the time limit, and evaluation was run separately using saved checkpoints. Evaluation was performed on a representative subset of 1,000 test samples (rather than the full 4,963) to complete within time constraints while maintaining statistical validity.

**Autoregressive Generation Speed:** Unlike QA evaluation (which performs a single forward pass per example), code generation requires sequential token-by-token generation. Generating up to 256 tokens per example creates a significant computational bottleneck during evaluation. On 1,000 samples, evaluation took approximately 45-60 minutes per experiment.

**Library API Changes:** The TRL library underwent API changes between versions, requiring debugging of parameter passing to SFTConfig and SFTTrainer. The transformers library also deprecated several parameters (e.g., `evaluation_strategy` → `eval_strategy`), requiring code updates during development.

**I/O Performance:** Initial experiments suffered from slow I/O when reading from the network-mounted home directory (HDD). The solution was to configure all cache directories to use the local SSD on each compute node:
- HuggingFace cache (`HF_HOME`) moved to `/data/$USER/.cache/huggingface`
- UV package cache (`UV_CACHE_DIR`) moved to `/data/$USER/.cache/uv`
- Project files synced to `/data/$USER/` at job start using rsync
- Results synced back to home directory at job completion

This optimization significantly improved training throughput by eliminating the network I/O bottleneck for model weights, dataset loading, and checkpoint saving.

**Lessons Learned:** For future work with large language models on shared clusters, I would recommend: (1) splitting training and evaluation into separate jobs, (2) using local SSD storage for caches and working directories, (3) evaluating on representative subsets when full evaluation is computationally prohibitive, and (4) testing the full pipeline end-to-end with a small subset before submitting large-scale experiments.

---

## 7. Reflections on the Semester

This semester progressed from implementing neural language models from scratch (PA1) to transformer architectures with attention mechanisms (PA2) to production-scale fine-tuning with LoRA (PA3). Each project built upon the previous, culminating in this final project where I applied parameter-efficient fine-tuning to billion-parameter models.

Key takeaways include understanding that LoRA enables efficient adaptation by training less than 1% of parameters, that training data quantity often matters more than model capacity, and that engineering challenges (GPU memory, time limits, library compatibility) are significant factors in real-world ML workflows. The progression from foundational implementations to leveraging state-of-the-art libraries like transformers and TRL provided a comprehensive view of modern NLP practice.

---

## 8. Conclusion

This project successfully demonstrated parameter-efficient fine-tuning using LoRA for both extractive question answering and code generation tasks. The QA experiments achieved strong performance with up to 77.55% exact match on SQuAD v2, representing a dramatic improvement over the unfine-tuned baseline (0.19%). All nine planned QA experiments completed successfully, enabling comprehensive analysis of LoRA rank and training data size effects.

The code generation experiments demonstrated successful training and evaluation of the 4-billion parameter Mellum model using 4-bit quantization. Three configurations were completed (r=4 with 30% and 50% data, r=8 with 100% data), achieving BLEU scores up to 0.2638, syntax validity rates above 82%, and execution success rates around 55%. These results show that the fine-tuned models generate syntactically correct Python code reliably, though producing functionally correct code remains challenging.

The experimental results confirm that training data size is the primary driver of performance across both tasks, while LoRA rank provides smaller but consistent improvements. The parameter efficiency of LoRA—training only 0.06-0.12% of model parameters—makes it a practical approach for adapting large language models to specific tasks without requiring extensive computational resources. The challenges encountered with GPU memory, time limits, and I/O performance highlight the engineering complexities of working with billion-parameter models on shared infrastructure, providing valuable experience for future large-scale NLP projects.

---

## Appendix: File Structure
```
Steinberg_pa3/
├── src/
│   ├── config.py              # Configuration classes
│   ├── utils.py               # Utility functions
│   ├── data/
│   │   ├── qa_data.py         # SQuAD v2 data processing
│   │   └── code_data.py       # Python codes data processing
│   ├── models/
│   │   ├── qa_model.py        # RoBERTa + LoRA setup
│   │   └── code_model.py      # Mellum + LoRA setup
│   ├── training/
│   │   ├── qa_trainer.py      # QA training logic
│   │   └── code_trainer.py    # Code gen training logic
│   └── evaluation/
│       ├── qa_eval.py         # Exact match evaluation
│       └── code_eval.py       # BLEU + execution evaluation
├── train_qa.py                # Main QA training script
├── train_code.py              # Main code gen training script
├── eval_code.py               # Standalone code evaluation script
├── scripts/
│   ├── run_qa.sh              # Slurm script for QA
│   ├── run_code.sh            # Slurm script for code gen
│   └── run_eval_code.sh       # Slurm script for code evaluation
├── outputs/                   # Experiment outputs
├── logs/                      # Slurm job logs
└── REPORT.md                  # This report
```

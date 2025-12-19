# Fine-tuning LLMs with LoRA

Parameter-efficient fine-tuning of large language models using Low-Rank Adaptation (LoRA) for Question Answering and Python Code Generation tasks.

**Author:** Galileo Steinberg
**Course:** COSI 231 - Natural Language Processing
**Date:** December 2025

## Overview

This project demonstrates parameter-efficient fine-tuning using LoRA on two distinct NLP tasks:

1. **Question Answering**: Fine-tuning RoBERTa-base (125M parameters) on SQuAD v2 for extractive QA
2. **Code Generation**: Fine-tuning Mellum-4b (4B parameters) on Python code generation

The experiments investigate the effects of LoRA rank (r=4, 8, 16) and training data size (30%, 50%, 100%) on model performance.

## Results Summary

### Question Answering (Best: 77.55% Exact Match)

| LoRA Rank | 30% Data | 50% Data | 100% Data |
|-----------|----------|----------|-----------|
| r=4       | 72.32%   | 74.79%   | 76.94%    |
| r=8       | 72.36%   | 74.83%   | 76.86%    |
| r=16      | 72.96%   | 75.37%   | **77.55%** |

*Baseline (no fine-tuning): 0.19%*

### Code Generation (Best: 0.2638 BLEU)

| Config | BLEU Score | Syntax Valid | Execution Success |
|--------|------------|--------------|-------------------|
| r=4, 30% | 0.2407   | 83.9%        | 54.9%             |
| r=4, 50% | 0.2538   | 82.8%        | 55.3%             |
| r=8, 100% | **0.2638** | 82.5%      | 55.2%             |

## Installation

### Prerequisites
- Python 3.11+
- CUDA-compatible GPU (24GB+ VRAM recommended)
- [uv](https://github.com/astral-sh/uv) package manager

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd Steinberg_pa3

# Install dependencies
uv sync
```

## Usage

### Training

**Question Answering:**
```bash
uv run python train_qa.py \
    --lora_r 8 \
    --train_size 1.0 \
    --output_dir outputs/qa_r8_t10 \
    --num_epochs 3 \
    --batch_size 16
```

**Code Generation:**
```bash
uv run python train_code.py \
    --lora_r 8 \
    --train_size 1.0 \
    --output_dir outputs/code_r8_t10 \
    --num_epochs 3 \
    --batch_size 4 \
    --use_4bit
```

### Evaluation Only (from checkpoint)
```bash
uv run python eval_code.py \
    --checkpoint_dir outputs/code_r8_t10 \
    --eval_samples 1000
```

### Slurm (HPC Cluster)
```bash
# QA experiment
sbatch scripts/run_qa.sh 8 1.0

# Code generation experiment
sbatch scripts/run_code.sh 8 1.0

# Evaluation only
sbatch scripts/run_eval_code.sh outputs/code_r8_t10 1000
```

## Project Structure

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
├── analyze_results.py         # Results analysis script
├── scripts/
│   ├── run_qa.sh              # Slurm script for QA
│   ├── run_code.sh            # Slurm script for code gen
│   └── run_eval_code.sh       # Slurm script for code evaluation
├── outputs/                   # Experiment outputs
│   ├── qa_r{4,8,16}_t{03,05,10}/
│   └── code_r{4,8}_t{03,05,10}/
├── REPORT.md                  # Detailed project report
└── README.md                  # This file
```

## Models and Datasets

### Question Answering
- **Model:** [RoBERTa-base](https://huggingface.co/roberta-base) (125M parameters)
- **Dataset:** [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2) (150k+ questions)
- **Metric:** Exact Match

### Code Generation
- **Model:** [JetBrains Mellum-4b-base](https://huggingface.co/JetBrains/Mellum-4b-base) (4B parameters)
- **Dataset:** [flytech/python-codes-25k](https://huggingface.co/datasets/flytech/python-codes-25k)
- **Metrics:** BLEU score, Syntax validity, Execution success rate

## Key Findings

1. **Training data size is the primary driver of performance** - Moving from 30% to 100% data improved QA exact match by ~5 percentage points.

2. **LoRA rank has a smaller but consistent effect** - Higher ranks (r=16) provide marginal improvements over lower ranks (r=4).

3. **Parameter efficiency** - LoRA enables fine-tuning with only 0.06-0.12% of parameters trainable, making it feasible to fine-tune billion-parameter models on a single GPU.

4. **Code generation challenges** - While syntax validity is high (~83%), execution success plateaus around 55%, indicating the difficulty of generating functionally correct code.

## Dependencies

Key dependencies (see `pyproject.toml` for full list):
- transformers
- peft
- trl
- datasets
- torch
- bitsandbytes
- sacrebleu

## License

This project was developed for COSI 231 at Brandeis University.

## References

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [HuggingFace PEFT](https://huggingface.co/docs/peft)
- [TRL - Transformer Reinforcement Learning](https://huggingface.co/docs/trl)

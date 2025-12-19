"""Configuration classes for PA3 experiments."""

from dataclasses import dataclass, field
from typing import Optional
import os


@dataclass
class BaseConfig:
    """Base configuration for all experiments."""
    seed: int = 42
    output_dir: str = "./outputs"
    cache_dir: str = "./cache"
    logging_dir: str = "./logs"

    # Training data size (fraction of training data to use)
    train_size: float = 1.0  # 0.3, 0.5, or 1.0

    # LoRA configuration
    lora_r: int = 8  # LoRA rank
    lora_alpha: int = 16
    lora_dropout: float = 0.1

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.logging_dir, exist_ok=True)


@dataclass
class QAConfig(BaseConfig):
    """Configuration for Question Answering task (RoBERTa on SQuAD v2)."""
    model_name: str = "roberta-base"
    dataset_name: str = "rajpurkar/squad_v2"

    # Data processing
    max_length: int = 384
    doc_stride: int = 128

    # Training
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1

    # Evaluation
    eval_steps: int = 500
    save_steps: int = 500
    logging_steps: int = 100

    # LoRA target modules for RoBERTa
    lora_target_modules: list = field(default_factory=lambda: ["query", "value"])

    # Test/Val split ratio from training data
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    def get_experiment_name(self) -> str:
        return f"qa_roberta_lora{self.lora_r}_train{self.train_size}"


@dataclass
class CodeGenConfig(BaseConfig):
    """Configuration for Code Generation task (Mellum on Python codes)."""
    model_name: str = "JetBrains/Mellum-4b-base"
    dataset_name: str = "flytech/python-codes-25k"

    # Data processing
    max_length: int = 512

    # Training
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1

    # Evaluation
    eval_steps: int = 200
    save_steps: int = 200
    logging_steps: int = 50

    # LoRA target modules for decoder-only model
    lora_target_modules: list = field(default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"])

    # Generation parameters
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    do_sample: bool = True

    # Test/Val split ratio
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    def get_experiment_name(self) -> str:
        return f"codegen_mellum_lora{self.lora_r}_train{self.train_size}"


# Experiment configurations
LORA_RANKS = [4, 8, 16]  # Three different LoRA ranks to experiment with
TRAIN_SIZES = [0.3, 0.5, 1.0]  # Training data sizes to experiment with

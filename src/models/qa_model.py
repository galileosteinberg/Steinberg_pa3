"""RoBERTa model setup for Question Answering with LoRA."""

from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel
)
from typing import Tuple
import logging
import os

logger = logging.getLogger(__name__)


def load_qa_model(
    model_name: str = "roberta-base",
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    lora_target_modules: list = None,
    cache_dir: str = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """
    Load RoBERTa model for QA with LoRA configuration.

    Args:
        model_name: HuggingFace model identifier
        lora_r: LoRA rank
        lora_alpha: LoRA alpha (scaling)
        lora_dropout: Dropout probability for LoRA layers
        lora_target_modules: Which modules to apply LoRA to
        cache_dir: Directory to cache model files

    Returns:
        Tuple of (model, tokenizer)
    """
    logger.info(f"Loading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
    )

    logger.info(f"Loading model from {model_name}...")
    model = AutoModelForQuestionAnswering.from_pretrained(
        model_name,
        cache_dir=cache_dir,
    )

    # Default target modules for RoBERTa
    if lora_target_modules is None:
        lora_target_modules = ["query", "value"]

    logger.info(f"Configuring LoRA with rank={lora_r}, alpha={lora_alpha}, targets={lora_target_modules}")

    # Configure LoRA
    lora_config = LoraConfig(
        task_type=TaskType.QUESTION_ANS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=lora_target_modules,
        bias="none",
    )

    # Apply LoRA to the model
    model = get_peft_model(model, lora_config)

    # Print trainable parameters
    model.print_trainable_parameters()

    return model, tokenizer


def load_qa_model_for_inference(
    base_model_name: str = "roberta-base",
    adapter_path: str = None,
    cache_dir: str = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """
    Load a fine-tuned QA model for inference.

    Args:
        base_model_name: HuggingFace model identifier for base model
        adapter_path: Path to the LoRA adapter weights
        cache_dir: Directory to cache model files

    Returns:
        Tuple of (model, tokenizer)
    """
    logger.info(f"Loading tokenizer from {base_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name,
        cache_dir=cache_dir,
    )

    logger.info(f"Loading base model from {base_model_name}...")
    model = AutoModelForQuestionAnswering.from_pretrained(
        base_model_name,
        cache_dir=cache_dir,
    )

    if adapter_path and os.path.exists(adapter_path):
        logger.info(f"Loading LoRA adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, adapter_path)
        # Merge LoRA weights for faster inference
        model = model.merge_and_unload()
        logger.info("LoRA weights merged with base model")
    else:
        logger.warning(f"No adapter found at {adapter_path}, using base model only")

    model.eval()

    return model, tokenizer


def load_base_qa_model(
    model_name: str = "roberta-base",
    cache_dir: str = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """
    Load base RoBERTa model without LoRA for comparison.

    Args:
        model_name: HuggingFace model identifier
        cache_dir: Directory to cache model files

    Returns:
        Tuple of (model, tokenizer)
    """
    logger.info(f"Loading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
    )

    logger.info(f"Loading base model from {model_name}...")
    model = AutoModelForQuestionAnswering.from_pretrained(
        model_name,
        cache_dir=cache_dir,
    )

    return model, tokenizer

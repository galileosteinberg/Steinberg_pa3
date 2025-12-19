"""Mellum model setup for Code Generation with LoRA."""

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel,
    prepare_model_for_kbit_training
)
from typing import Tuple, Optional
import logging
import os
import torch

logger = logging.getLogger(__name__)


def load_code_model(
    model_name: str = "JetBrains/Mellum-4b-base",
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    lora_target_modules: list = None,
    cache_dir: str = None,
    use_4bit: bool = False,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """
    Load Mellum model for code generation with LoRA configuration.

    Args:
        model_name: HuggingFace model identifier
        lora_r: LoRA rank
        lora_alpha: LoRA alpha (scaling)
        lora_dropout: Dropout probability for LoRA layers
        lora_target_modules: Which modules to apply LoRA to
        cache_dir: Directory to cache model files
        use_4bit: Whether to use 4-bit quantization

    Returns:
        Tuple of (model, tokenizer)
    """
    logger.info(f"Loading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    # Set pad token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Configure quantization if needed
    quantization_config = None
    if use_4bit:
        logger.info("Using 4-bit quantization...")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    logger.info(f"Loading model from {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
        quantization_config=quantization_config,
        torch_dtype=torch.float16 if not use_4bit else None,
        device_map="auto",
    )

    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    # Default target modules for decoder-only models
    if lora_target_modules is None:
        # Try to detect the correct module names
        lora_target_modules = detect_target_modules(model)

    logger.info(f"Configuring LoRA with rank={lora_r}, alpha={lora_alpha}, targets={lora_target_modules}")

    # Configure LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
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


def detect_target_modules(model: PreTrainedModel) -> list:
    """
    Detect appropriate target modules for LoRA based on model architecture.
    """
    # Get all module names
    module_names = [name for name, _ in model.named_modules()]

    # Common patterns for attention modules
    patterns = [
        ("q_proj", "v_proj"),  # Llama-like
        ("query", "value"),    # BERT-like
        ("q", "v"),            # Some custom models
        ("Wqkv",),             # Some models combine QKV
    ]

    for pattern in patterns:
        found = all(any(p in name for name in module_names) for p in pattern)
        if found:
            logger.info(f"Detected target modules: {list(pattern)}")
            return list(pattern)

    # Default fallback
    logger.warning("Could not detect target modules, using default ['q_proj', 'v_proj']")
    return ["q_proj", "v_proj"]


def load_code_model_for_inference(
    base_model_name: str = "JetBrains/Mellum-4b-base",
    adapter_path: str = None,
    cache_dir: str = None,
    use_4bit: bool = False,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """
    Load a fine-tuned code generation model for inference.

    Args:
        base_model_name: HuggingFace model identifier for base model
        adapter_path: Path to the LoRA adapter weights
        cache_dir: Directory to cache model files
        use_4bit: Whether to use 4-bit quantization

    Returns:
        Tuple of (model, tokenizer)
    """
    logger.info(f"Loading tokenizer from {base_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Configure quantization if needed
    quantization_config = None
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    logger.info(f"Loading base model from {base_model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
        quantization_config=quantization_config,
        torch_dtype=torch.float16 if not use_4bit else None,
        device_map="auto",
    )

    if adapter_path and os.path.exists(adapter_path):
        logger.info(f"Loading LoRA adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, adapter_path)
        logger.info("LoRA adapter loaded")
    else:
        logger.warning(f"No adapter found at {adapter_path}, using base model only")

    model.eval()

    return model, tokenizer


def load_base_code_model(
    model_name: str = "JetBrains/Mellum-4b-base",
    cache_dir: str = None,
    use_4bit: bool = False,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """
    Load base Mellum model without LoRA for comparison.

    Args:
        model_name: HuggingFace model identifier
        cache_dir: Directory to cache model files
        use_4bit: Whether to use 4-bit quantization

    Returns:
        Tuple of (model, tokenizer)
    """
    logger.info(f"Loading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    quantization_config = None
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    logger.info(f"Loading base model from {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
        quantization_config=quantization_config,
        torch_dtype=torch.float16 if not use_4bit else None,
        device_map="auto",
    )

    return model, tokenizer

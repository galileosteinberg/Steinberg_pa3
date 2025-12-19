"""Training logic for Code Generation task using SFTTrainer."""

from trl import SFTTrainer, SFTConfig
from transformers import TrainingArguments
from typing import Dict, Any, Optional
import logging
import os

logger = logging.getLogger(__name__)


def format_instruction(example: Dict[str, Any]) -> str:
    """
    Format a single example for SFT training.
    """
    instruction = example.get("instruction", "")
    output = example.get("output", "")

    return f"""### Instruction:
{instruction}

### Response:
```python
{output}
```"""


def train_code_model(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    output_dir: str,
    num_epochs: int = 3,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    max_seq_length: int = 512,
    eval_steps: int = 200,
    save_steps: int = 200,
    logging_steps: int = 50,
    logging_dir: str = None,
    fp16: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Train the code generation model using SFTTrainer.

    Args:
        model: The model to train (with LoRA)
        tokenizer: The tokenizer
        train_dataset: Raw training dataset (will be formatted)
        eval_dataset: Raw evaluation dataset
        output_dir: Directory to save the model
        num_epochs: Number of training epochs
        batch_size: Training batch size per device
        gradient_accumulation_steps: Gradient accumulation steps
        learning_rate: Learning rate
        weight_decay: Weight decay for regularization
        warmup_ratio: Warmup ratio for learning rate scheduler
        max_seq_length: Maximum sequence length
        eval_steps: Evaluate every N steps
        save_steps: Save checkpoint every N steps
        logging_steps: Log every N steps
        logging_dir: Directory for tensorboard logs
        fp16: Whether to use mixed precision training
        seed: Random seed

    Returns:
        Training history/metrics
    """
    if logging_dir is None:
        logging_dir = os.path.join(output_dir, "logs")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(logging_dir, exist_ok=True)

    # Set tokenizer max length for sequence truncation
    tokenizer.model_max_length = max_seq_length
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Configure SFT training
    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        logging_dir=logging_dir,
        logging_steps=logging_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=fp16,
        seed=seed,
        report_to=["tensorboard"],
        save_total_limit=2,
        packing=False,
        dataset_text_field="text",
    )

    # Format datasets
    def format_dataset(examples):
        texts = []
        for i in range(len(examples["instruction"])):
            text = format_instruction({
                "instruction": examples["instruction"][i],
                "output": examples["output"][i]
            })
            texts.append(text)
        return {"text": texts}

    logger.info("Formatting training dataset...")
    formatted_train = train_dataset.map(
        format_dataset,
        batched=True,
        remove_columns=train_dataset.column_names,
        desc="Formatting train data"
    )

    logger.info("Formatting evaluation dataset...")
    formatted_eval = eval_dataset.map(
        format_dataset,
        batched=True,
        remove_columns=eval_dataset.column_names,
        desc="Formatting eval data"
    )

    # Create SFT trainer
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=formatted_train,
        eval_dataset=formatted_eval,
        processing_class=tokenizer,
    )

    logger.info("Starting training...")
    train_result = trainer.train()

    # Save the model
    logger.info(f"Saving model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    # Evaluate on validation set
    logger.info("Evaluating on validation set...")
    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)

    return {
        "train_metrics": metrics,
        "eval_metrics": eval_metrics,
        "train_history": trainer.state.log_history,
    }

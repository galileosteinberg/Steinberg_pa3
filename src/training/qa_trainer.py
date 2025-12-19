"""Training logic for Question Answering task."""

from transformers import (
    Trainer,
    TrainingArguments,
    EvalPrediction,
    default_data_collator
)
from typing import Dict, Any, Optional
import numpy as np
import logging
import os

logger = logging.getLogger(__name__)


def compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
    """
    Compute metrics for QA evaluation during training.

    Note: This is a simplified metric for training monitoring.
    Full evaluation with Exact Match is done separately.
    """
    predictions = eval_pred.predictions
    labels = eval_pred.label_ids

    # For QA, predictions are (start_logits, end_logits)
    start_logits, end_logits = predictions

    # Labels can be a tuple (start_positions, end_positions) or a 2D array
    if isinstance(labels, tuple):
        start_labels, end_labels = labels
    else:
        start_labels, end_labels = labels[:, 0], labels[:, 1]

    # Compute accuracy for start and end positions
    start_preds = np.argmax(start_logits, axis=1)
    end_preds = np.argmax(end_logits, axis=1)

    start_accuracy = np.mean(start_preds == start_labels)
    end_accuracy = np.mean(end_preds == end_labels)

    # Both positions must be correct for exact match
    exact_match = np.mean((start_preds == start_labels) & (end_preds == end_labels))

    return {
        "start_accuracy": start_accuracy,
        "end_accuracy": end_accuracy,
        "exact_match": exact_match,
    }


def train_qa_model(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    output_dir: str,
    num_epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    eval_steps: int = 500,
    save_steps: int = 500,
    logging_steps: int = 100,
    logging_dir: str = None,
    fp16: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Train the QA model using HuggingFace Trainer.

    Args:
        model: The model to train (with LoRA)
        tokenizer: The tokenizer
        train_dataset: Preprocessed training dataset
        eval_dataset: Preprocessed evaluation dataset
        output_dir: Directory to save the model
        num_epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate
        weight_decay: Weight decay for regularization
        warmup_ratio: Warmup ratio for learning rate scheduler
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

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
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
        metric_for_best_model="exact_match",
        greater_is_better=True,
        fp16=fp16,
        seed=seed,
        report_to=["tensorboard"],
        save_total_limit=2,
        remove_unused_columns=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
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

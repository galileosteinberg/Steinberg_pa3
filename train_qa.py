#!/usr/bin/env python3
"""
Main script for training Question Answering model (RoBERTa with LoRA on SQuAD v2).

Usage:
    python train_qa.py --lora_r 8 --train_size 1.0 --output_dir ./outputs/qa

For experiments:
    python train_qa.py --lora_r 4 --train_size 0.3 --output_dir ./outputs/qa_r4_t30
    python train_qa.py --lora_r 8 --train_size 0.5 --output_dir ./outputs/qa_r8_t50
    python train_qa.py --lora_r 16 --train_size 1.0 --output_dir ./outputs/qa_r16_t100
"""

import argparse
import os
import json
import logging

import torch

from src.config import QAConfig
from src.data.qa_data import (
    load_squad_data,
    preprocess_squad_for_training,
    preprocess_squad_for_evaluation
)
from src.models.qa_model import load_qa_model, load_base_qa_model
from src.training.qa_trainer import train_qa_model
from src.evaluation.qa_eval import evaluate_qa_model
from src.utils import setup_logging, set_seed, plot_training_curves, count_parameters


def parse_args():
    parser = argparse.ArgumentParser(description="Train QA model with LoRA")

    # Model configuration
    parser.add_argument("--model_name", type=str, default="roberta-base",
                        help="HuggingFace model name")
    parser.add_argument("--lora_r", type=int, default=8,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16,
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1,
                        help="LoRA dropout")

    # Data configuration
    parser.add_argument("--train_size", type=float, default=1.0,
                        help="Fraction of training data to use (0.3, 0.5, or 1.0)")
    parser.add_argument("--max_length", type=int, default=384,
                        help="Maximum sequence length")
    parser.add_argument("--doc_stride", type=int, default=128,
                        help="Document stride for chunking")

    # Training configuration
    parser.add_argument("--num_epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="Warmup ratio")

    # Output configuration
    parser.add_argument("--output_dir", type=str, default="./outputs/qa",
                        help="Output directory")
    parser.add_argument("--cache_dir", type=str, default="./cache",
                        help="Cache directory for datasets and models")
    parser.add_argument("--logging_dir", type=str, default=None,
                        help="Logging directory (defaults to output_dir/logs)")

    # Other
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--fp16", action="store_true", default=True,
                        help="Use mixed precision training")
    parser.add_argument("--eval_only", action="store_true",
                        help="Only run evaluation (requires trained model)")
    parser.add_argument("--eval_base", action="store_true",
                        help="Also evaluate base model (for comparison)")

    return parser.parse_args()


def main():
    args = parse_args()

    # Setup
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    if args.logging_dir is None:
        args.logging_dir = os.path.join(args.output_dir, "logs")

    logger = setup_logging(args.logging_dir)
    set_seed(args.seed)

    # Save configuration
    config_path = os.path.join(args.output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2)

    logger.info(f"Configuration saved to {config_path}")
    logger.info(f"Using device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    # Load data
    logger.info("Loading SQuAD v2 dataset...")
    dataset = load_squad_data(
        cache_dir=args.cache_dir,
        train_size=args.train_size,
        seed=args.seed
    )

    # Load model and tokenizer
    logger.info(f"Loading model: {args.model_name} with LoRA (r={args.lora_r})")
    model, tokenizer = load_qa_model(
        model_name=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        cache_dir=args.cache_dir,
    )

    param_info = count_parameters(model)
    logger.info(f"Model parameters: {param_info['total']:,} total, {param_info['trainable']:,} trainable ({param_info['trainable_percent']:.2f}%)")

    # Preprocess data
    logger.info("Preprocessing training data...")
    train_dataset = dataset["train"].map(
        lambda examples: preprocess_squad_for_training(
            examples, tokenizer, args.max_length, args.doc_stride
        ),
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Preprocessing train"
    )

    logger.info("Preprocessing validation data...")
    val_dataset = dataset["validation"].map(
        lambda examples: preprocess_squad_for_training(
            examples, tokenizer, args.max_length, args.doc_stride
        ),
        batched=True,
        remove_columns=dataset["validation"].column_names,
        desc="Preprocessing validation"
    )

    if not args.eval_only:
        # Train
        logger.info("Starting training...")
        train_results = train_qa_model(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            output_dir=args.output_dir,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            logging_dir=args.logging_dir,
            fp16=args.fp16,
            seed=args.seed,
        )

        # Plot training curves
        plot_path = os.path.join(args.output_dir, "training_curves.png")
        plot_training_curves(
            train_results["train_history"],
            plot_path,
            title=f"QA Training (LoRA r={args.lora_r}, train_size={args.train_size})"
        )
        logger.info(f"Training curves saved to {plot_path}")

    # Evaluate on test set
    logger.info("Preprocessing test data for evaluation...")
    test_dataset = dataset["test"].map(
        lambda examples: preprocess_squad_for_evaluation(
            examples, tokenizer, args.max_length, args.doc_stride
        ),
        batched=True,
        remove_columns=dataset["test"].column_names,
        desc="Preprocessing test"
    )

    logger.info("Evaluating on test set...")
    eval_results = evaluate_qa_model(
        model=model,
        tokenizer=tokenizer,
        test_dataset=test_dataset,
        test_examples=dataset["test"],
        output_dir=os.path.join(args.output_dir, "eval"),
    )

    logger.info(f"Test Exact Match: {eval_results['exact_match']:.2f}%")

    # Optionally evaluate base model for comparison
    if args.eval_base:
        logger.info("Evaluating base model for comparison...")
        base_model, base_tokenizer = load_base_qa_model(
            model_name=args.model_name,
            cache_dir=args.cache_dir,
        )

        base_test_dataset = dataset["test"].map(
            lambda examples: preprocess_squad_for_evaluation(
                examples, base_tokenizer, args.max_length, args.doc_stride
            ),
            batched=True,
            remove_columns=dataset["test"].column_names,
            desc="Preprocessing test (base)"
        )

        base_results = evaluate_qa_model(
            model=base_model,
            tokenizer=base_tokenizer,
            test_dataset=base_test_dataset,
            test_examples=dataset["test"],
            output_dir=os.path.join(args.output_dir, "eval_base"),
        )

        logger.info(f"Base Model Exact Match: {base_results['exact_match']:.2f}%")
        logger.info(f"Improvement: {eval_results['exact_match'] - base_results['exact_match']:.2f}%")

    logger.info("Done!")


if __name__ == "__main__":
    main()

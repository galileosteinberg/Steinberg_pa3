#!/usr/bin/env python3
"""
Main script for training Code Generation model (Mellum with LoRA).

Usage:
    python train_code.py --lora_r 8 --train_size 1.0 --output_dir ./outputs/code

For experiments:
    python train_code.py --lora_r 4 --train_size 0.3 --output_dir ./outputs/code_r4_t30
    python train_code.py --lora_r 8 --train_size 0.5 --output_dir ./outputs/code_r8_t50
    python train_code.py --lora_r 16 --train_size 1.0 --output_dir ./outputs/code_r16_t100
"""

import argparse
import os
import json
import logging

import torch

from src.config import CodeGenConfig
from src.data.code_data import load_code_data
from src.models.code_model import load_code_model, load_base_code_model
from src.training.code_trainer import train_code_model
from src.evaluation.code_eval import evaluate_code_model, compare_pretrained_vs_finetuned
from src.utils import setup_logging, set_seed, plot_training_curves, count_parameters


def parse_args():
    parser = argparse.ArgumentParser(description="Train Code Generation model with LoRA")

    # Model configuration
    parser.add_argument("--model_name", type=str, default="JetBrains/Mellum-4b-base",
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
    parser.add_argument("--max_length", type=int, default=512,
                        help="Maximum sequence length")

    # Training configuration
    parser.add_argument("--num_epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Training batch size per device")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4,
                        help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="Warmup ratio")

    # Generation configuration
    parser.add_argument("--max_new_tokens", type=int, default=256,
                        help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.95,
                        help="Nucleus sampling probability")

    # Output configuration
    parser.add_argument("--output_dir", type=str, default="./outputs/code",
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
    parser.add_argument("--use_4bit", action="store_true",
                        help="Use 4-bit quantization (saves memory)")
    parser.add_argument("--eval_only", action="store_true",
                        help="Only run evaluation (requires trained model)")
    parser.add_argument("--eval_base", action="store_true",
                        help="Also evaluate base model (for comparison)")
    parser.add_argument("--eval_samples", type=int, default=None,
                        help="Number of samples for evaluation (None = all)")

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
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Load data
    logger.info("Loading Python codes dataset...")
    dataset = load_code_data(
        cache_dir=args.cache_dir,
        train_size=args.train_size,
        seed=args.seed
    )

    # Load model and tokenizer
    logger.info(f"Loading model: {args.model_name} with LoRA (r={args.lora_r})")
    model, tokenizer = load_code_model(
        model_name=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        cache_dir=args.cache_dir,
        use_4bit=args.use_4bit,
    )

    param_info = count_parameters(model)
    logger.info(f"Model parameters: {param_info['total']:,} total, {param_info['trainable']:,} trainable ({param_info['trainable_percent']:.2f}%)")

    if not args.eval_only:
        # Train
        logger.info("Starting training...")
        train_results = train_code_model(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            output_dir=args.output_dir,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            max_seq_length=args.max_length,
            logging_dir=args.logging_dir,
            fp16=args.fp16,
            seed=args.seed,
        )

        # Plot training curves
        plot_path = os.path.join(args.output_dir, "training_curves.png")
        plot_training_curves(
            train_results["train_history"],
            plot_path,
            title=f"Code Gen Training (LoRA r={args.lora_r}, train_size={args.train_size})"
        )
        logger.info(f"Training curves saved to {plot_path}")

    # Evaluate on test set
    logger.info("Evaluating on test set...")
    eval_results = evaluate_code_model(
        model=model,
        tokenizer=tokenizer,
        test_dataset=dataset["test"],
        output_dir=os.path.join(args.output_dir, "eval"),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        num_samples=args.eval_samples,
    )

    logger.info(f"Test BLEU Score: {eval_results['bleu_score']:.4f}")
    logger.info(f"Syntax Valid Rate: {eval_results['syntax_valid_rate']:.2%}")
    logger.info(f"Execution Success Rate: {eval_results['execution_success_rate']:.2%}")

    # Optionally evaluate base model for comparison
    if args.eval_base:
        logger.info("Evaluating base model for comparison...")
        base_model, base_tokenizer = load_base_code_model(
            model_name=args.model_name,
            cache_dir=args.cache_dir,
            use_4bit=args.use_4bit,
        )

        base_results = evaluate_code_model(
            model=base_model,
            tokenizer=base_tokenizer,
            test_dataset=dataset["test"],
            output_dir=os.path.join(args.output_dir, "eval_base"),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            num_samples=args.eval_samples,
        )

        logger.info(f"Base Model BLEU: {base_results['bleu_score']:.4f}")
        logger.info(f"Base Model Syntax Valid: {base_results['syntax_valid_rate']:.2%}")
        logger.info(f"Improvement - BLEU: {eval_results['bleu_score'] - base_results['bleu_score']:.4f}")

        # Save comparison
        comparison = {
            "finetuned": eval_results,
            "base": base_results,
            "improvement": {
                "bleu": eval_results['bleu_score'] - base_results['bleu_score'],
                "syntax_valid": eval_results['syntax_valid_rate'] - base_results['syntax_valid_rate'],
                "execution": eval_results['execution_success_rate'] - base_results['execution_success_rate'],
            }
        }
        with open(os.path.join(args.output_dir, "comparison.json"), "w") as f:
            json.dump(comparison, f, indent=2)

    logger.info("Done!")


if __name__ == "__main__":
    main()

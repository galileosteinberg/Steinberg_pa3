#!/usr/bin/env python3
"""
Run all experiments for PA3.

This script runs experiments for:
1. Different LoRA ranks (4, 8, 16)
2. Different training sizes (30%, 50%, 100%)
3. Comparison between pretrained and fine-tuned models

Usage:
    python run_experiments.py --task qa      # Run QA experiments
    python run_experiments.py --task code    # Run code generation experiments
    python run_experiments.py --task all     # Run all experiments
"""

import argparse
import os
import json
import subprocess
import sys
from itertools import product
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Experiment configurations
LORA_RANKS = [4, 8, 16]
TRAIN_SIZES = [0.3, 0.5, 1.0]


def run_qa_experiments(output_base: str, cache_dir: str):
    """Run all QA experiments."""
    results = {}

    for lora_r, train_size in product(LORA_RANKS, TRAIN_SIZES):
        exp_name = f"qa_r{lora_r}_t{int(train_size*100)}"
        output_dir = os.path.join(output_base, exp_name)

        logger.info(f"Running QA experiment: {exp_name}")
        logger.info(f"  LoRA rank: {lora_r}, Train size: {train_size*100}%")

        cmd = [
            sys.executable, "train_qa.py",
            "--lora_r", str(lora_r),
            "--train_size", str(train_size),
            "--output_dir", output_dir,
            "--cache_dir", cache_dir,
            "--eval_base",  # Include base model comparison
        ]

        try:
            subprocess.run(cmd, check=True)

            # Load results
            metrics_path = os.path.join(output_dir, "eval", "metrics.json")
            if os.path.exists(metrics_path):
                with open(metrics_path) as f:
                    results[exp_name] = json.load(f)
                logger.info(f"  Exact Match: {results[exp_name].get('exact_match', 'N/A'):.2f}%")
        except subprocess.CalledProcessError as e:
            logger.error(f"  Experiment failed: {e}")
            results[exp_name] = {"error": str(e)}

    return results


def run_code_experiments(output_base: str, cache_dir: str, eval_samples: int = None):
    """Run all code generation experiments."""
    results = {}

    for lora_r, train_size in product(LORA_RANKS, TRAIN_SIZES):
        exp_name = f"code_r{lora_r}_t{int(train_size*100)}"
        output_dir = os.path.join(output_base, exp_name)

        logger.info(f"Running Code Gen experiment: {exp_name}")
        logger.info(f"  LoRA rank: {lora_r}, Train size: {train_size*100}%")

        cmd = [
            sys.executable, "train_code.py",
            "--lora_r", str(lora_r),
            "--train_size", str(train_size),
            "--output_dir", output_dir,
            "--cache_dir", cache_dir,
            "--eval_base",  # Include base model comparison
        ]

        if eval_samples:
            cmd.extend(["--eval_samples", str(eval_samples)])

        try:
            subprocess.run(cmd, check=True)

            # Load results
            metrics_path = os.path.join(output_dir, "eval", "metrics.json")
            if os.path.exists(metrics_path):
                with open(metrics_path) as f:
                    results[exp_name] = json.load(f)
                logger.info(f"  BLEU: {results[exp_name].get('bleu_score', 'N/A'):.4f}")
                logger.info(f"  Syntax Valid: {results[exp_name].get('syntax_valid_rate', 'N/A'):.2%}")
        except subprocess.CalledProcessError as e:
            logger.error(f"  Experiment failed: {e}")
            results[exp_name] = {"error": str(e)}

    return results


def generate_summary_report(qa_results: dict, code_results: dict, output_path: str):
    """Generate a summary report of all experiments."""

    report = []
    report.append("=" * 80)
    report.append("PA3 EXPERIMENT SUMMARY REPORT")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("=" * 80)

    # QA Results
    if qa_results:
        report.append("\n" + "=" * 40)
        report.append("TASK 1: QUESTION ANSWERING (RoBERTa + LoRA)")
        report.append("=" * 40)

        # Table header
        report.append(f"\n{'Experiment':<25} {'Exact Match':<15} {'Total':<10}")
        report.append("-" * 50)

        for exp_name, metrics in sorted(qa_results.items()):
            if "error" in metrics:
                report.append(f"{exp_name:<25} {'ERROR':<15}")
            else:
                em = metrics.get("exact_match", 0)
                total = metrics.get("total_examples", 0)
                report.append(f"{exp_name:<25} {em:>12.2f}% {total:>10}")

        # Analysis by LoRA rank
        report.append("\n\nAnalysis by LoRA Rank:")
        for lora_r in LORA_RANKS:
            exps = [k for k in qa_results if f"_r{lora_r}_" in k and "error" not in qa_results[k]]
            if exps:
                avg_em = sum(qa_results[e]["exact_match"] for e in exps) / len(exps)
                report.append(f"  r={lora_r}: Average EM = {avg_em:.2f}%")

        # Analysis by training size
        report.append("\nAnalysis by Training Size:")
        for train_size in TRAIN_SIZES:
            ts = int(train_size * 100)
            exps = [k for k in qa_results if f"_t{ts}" in k and "error" not in qa_results[k]]
            if exps:
                avg_em = sum(qa_results[e]["exact_match"] for e in exps) / len(exps)
                report.append(f"  {ts}%: Average EM = {avg_em:.2f}%")

    # Code Generation Results
    if code_results:
        report.append("\n" + "=" * 40)
        report.append("TASK 2: CODE GENERATION (Mellum + LoRA)")
        report.append("=" * 40)

        # Table header
        report.append(f"\n{'Experiment':<25} {'BLEU':<10} {'Syntax':<10} {'Exec':<10}")
        report.append("-" * 55)

        for exp_name, metrics in sorted(code_results.items()):
            if "error" in metrics:
                report.append(f"{exp_name:<25} {'ERROR':<10}")
            else:
                bleu = metrics.get("bleu_score", 0)
                syntax = metrics.get("syntax_valid_rate", 0) * 100
                exec_rate = metrics.get("execution_success_rate", 0) * 100
                report.append(f"{exp_name:<25} {bleu:>8.4f} {syntax:>8.1f}% {exec_rate:>8.1f}%")

        # Analysis by LoRA rank
        report.append("\n\nAnalysis by LoRA Rank:")
        for lora_r in LORA_RANKS:
            exps = [k for k in code_results if f"_r{lora_r}_" in k and "error" not in code_results[k]]
            if exps:
                avg_bleu = sum(code_results[e]["bleu_score"] for e in exps) / len(exps)
                avg_syntax = sum(code_results[e]["syntax_valid_rate"] for e in exps) / len(exps)
                report.append(f"  r={lora_r}: Avg BLEU = {avg_bleu:.4f}, Avg Syntax = {avg_syntax:.2%}")

        # Analysis by training size
        report.append("\nAnalysis by Training Size:")
        for train_size in TRAIN_SIZES:
            ts = int(train_size * 100)
            exps = [k for k in code_results if f"_t{ts}" in k and "error" not in code_results[k]]
            if exps:
                avg_bleu = sum(code_results[e]["bleu_score"] for e in exps) / len(exps)
                avg_syntax = sum(code_results[e]["syntax_valid_rate"] for e in exps) / len(exps)
                report.append(f"  {ts}%: Avg BLEU = {avg_bleu:.4f}, Avg Syntax = {avg_syntax:.2%}")

    report.append("\n" + "=" * 80)
    report.append("END OF REPORT")
    report.append("=" * 80)

    report_text = "\n".join(report)

    # Save report
    with open(output_path, "w") as f:
        f.write(report_text)

    # Also print to console
    print(report_text)

    return report_text


def main():
    parser = argparse.ArgumentParser(description="Run PA3 experiments")
    parser.add_argument("--task", type=str, choices=["qa", "code", "all"], default="all",
                        help="Which task to run experiments for")
    parser.add_argument("--output_dir", type=str, default="./experiments",
                        help="Base output directory for experiments")
    parser.add_argument("--cache_dir", type=str, default="./cache",
                        help="Cache directory for datasets and models")
    parser.add_argument("--eval_samples", type=int, default=None,
                        help="Limit evaluation samples for code gen (faster testing)")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    qa_results = {}
    code_results = {}

    if args.task in ["qa", "all"]:
        logger.info("Starting QA experiments...")
        qa_results = run_qa_experiments(
            os.path.join(args.output_dir, "qa"),
            args.cache_dir
        )
        # Save intermediate results
        with open(os.path.join(args.output_dir, "qa_results.json"), "w") as f:
            json.dump(qa_results, f, indent=2)

    if args.task in ["code", "all"]:
        logger.info("Starting Code Generation experiments...")
        code_results = run_code_experiments(
            os.path.join(args.output_dir, "code"),
            args.cache_dir,
            args.eval_samples
        )
        # Save intermediate results
        with open(os.path.join(args.output_dir, "code_results.json"), "w") as f:
            json.dump(code_results, f, indent=2)

    # Generate summary report
    report_path = os.path.join(args.output_dir, "experiment_report.txt")
    generate_summary_report(qa_results, code_results, report_path)
    logger.info(f"Summary report saved to {report_path}")


if __name__ == "__main__":
    main()

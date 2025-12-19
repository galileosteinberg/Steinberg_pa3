"""Utility functions for PA3."""

import os
import json
import logging
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from typing import Dict, Any, List
from datetime import datetime


def setup_logging(log_dir: str = None, log_level: int = logging.INFO) -> logging.Logger:
    """
    Set up logging configuration.
    """
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    root_logger.addHandler(console_handler)

    # Add file handler if log_dir is specified
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f'training_{timestamp}.log')

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    return root_logger


def set_seed(seed: int) -> None:
    """
    Set random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_metrics(metrics: Dict[str, Any], output_path: str) -> None:
    """
    Save metrics to a JSON file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)


def load_metrics(metrics_path: str) -> Dict[str, Any]:
    """
    Load metrics from a JSON file.
    """
    with open(metrics_path, 'r') as f:
        return json.load(f)


def plot_training_curves(
    train_history: List[Dict],
    output_path: str,
    title: str = "Training Curves"
) -> None:
    """
    Plot training and validation loss curves.
    """
    # Extract losses from history
    train_losses = []
    eval_losses = []
    train_steps = []
    eval_steps = []

    for entry in train_history:
        if 'loss' in entry:
            train_losses.append(entry['loss'])
            train_steps.append(entry.get('step', len(train_losses)))
        if 'eval_loss' in entry:
            eval_losses.append(entry['eval_loss'])
            eval_steps.append(entry.get('step', len(eval_losses)))

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))

    if train_losses:
        ax.plot(train_steps, train_losses, label='Training Loss', alpha=0.8)
    if eval_losses:
        ax.plot(eval_steps, eval_losses, label='Validation Loss', alpha=0.8, linestyle='--')

    ax.set_xlabel('Steps')
    ax.set_ylabel('Loss')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Save figure
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_experiment_comparison(
    results: Dict[str, Dict],
    metric_name: str,
    output_path: str,
    title: str = None
) -> None:
    """
    Plot comparison of different experiment configurations.

    Args:
        results: Dictionary mapping experiment names to their metrics
        metric_name: Name of the metric to plot
        output_path: Path to save the plot
        title: Plot title
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    names = list(results.keys())
    values = [results[name].get(metric_name, 0) for name in names]

    bars = ax.bar(range(len(names)), values, color='steelblue', alpha=0.8)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01 * max(values),
            f'{val:.2f}',
            ha='center',
            va='bottom',
            fontsize=9
        )

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_ylabel(metric_name)
    ax.set_title(title or f'Comparison of {metric_name}')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def get_gpu_memory_info() -> Dict[str, Any]:
    """
    Get GPU memory information.
    """
    if not torch.cuda.is_available():
        return {"available": False}

    info = {
        "available": True,
        "device_count": torch.cuda.device_count(),
        "devices": []
    }

    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
        memory_reserved = torch.cuda.memory_reserved(i) / 1024**3
        total_memory = props.total_memory / 1024**3

        info["devices"].append({
            "index": i,
            "name": props.name,
            "total_memory_gb": total_memory,
            "allocated_gb": memory_allocated,
            "reserved_gb": memory_reserved,
            "free_gb": total_memory - memory_reserved,
        })

    return info


def format_time(seconds: float) -> str:
    """
    Format seconds into a human-readable string.
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def count_parameters(model) -> Dict[str, int]:
    """
    Count model parameters.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "trainable_percent": 100 * trainable / total if total > 0 else 0,
    }

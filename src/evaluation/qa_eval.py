"""Evaluation for Question Answering task."""

import torch
from torch.utils.data import DataLoader
from transformers import default_data_collator
from typing import Dict, Any, List, Tuple
from tqdm import tqdm
import numpy as np
import json
import os
import logging

logger = logging.getLogger(__name__)


def evaluate_qa_model(
    model,
    tokenizer,
    test_dataset,
    test_examples,
    output_dir: str,
    batch_size: int = 32,
    max_answer_length: int = 30,
    n_best_size: int = 20,
    device: str = None,
) -> Dict[str, float]:
    """
    Evaluate QA model using Exact Match metric.

    Args:
        model: The trained model
        tokenizer: The tokenizer
        test_dataset: Preprocessed test dataset (tokenized)
        test_examples: Original test examples (for answer extraction)
        output_dir: Directory to save predictions
        batch_size: Evaluation batch size
        max_answer_length: Maximum answer length in tokens
        n_best_size: Number of best answers to consider
        device: Device to run evaluation on

    Returns:
        Dictionary with evaluation metrics
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)
    model.eval()

    # Create dataloader
    # Remove columns that are not needed for model input
    eval_dataset = test_dataset.remove_columns(["example_id", "offset_mapping"])

    dataloader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        collate_fn=default_data_collator,
    )

    # Collect predictions
    all_start_logits = []
    all_end_logits = []

    logger.info("Running inference on test set...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)

            all_start_logits.append(outputs.start_logits.cpu().numpy())
            all_end_logits.append(outputs.end_logits.cpu().numpy())

    all_start_logits = np.concatenate(all_start_logits)
    all_end_logits = np.concatenate(all_end_logits)

    # Post-process predictions
    logger.info("Post-processing predictions...")
    predictions = postprocess_qa_predictions(
        test_examples,
        test_dataset,
        (all_start_logits, all_end_logits),
        tokenizer,
        n_best_size=n_best_size,
        max_answer_length=max_answer_length,
    )

    # Compute Exact Match
    exact_matches = []
    results = []

    for example in test_examples:
        example_id = example["id"]
        predicted_answer = predictions.get(example_id, "")

        # Get ground truth answers
        answers = example["answers"]
        if len(answers["text"]) == 0:
            # Unanswerable question
            is_correct = predicted_answer == ""
        else:
            # Check if prediction matches any of the ground truth answers
            ground_truths = [normalize_answer(ans) for ans in answers["text"]]
            is_correct = normalize_answer(predicted_answer) in ground_truths

        exact_matches.append(is_correct)
        results.append({
            "id": example_id,
            "question": example["question"],
            "context": example["context"][:200] + "..." if len(example["context"]) > 200 else example["context"],
            "predicted_answer": predicted_answer,
            "ground_truth": answers["text"],
            "is_correct": is_correct,
        })

    exact_match_score = np.mean(exact_matches) * 100

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "predictions.json"), "w") as f:
        json.dump(predictions, f, indent=2)

    with open(os.path.join(output_dir, "detailed_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    metrics = {
        "exact_match": exact_match_score,
        "total_examples": len(test_examples),
        "correct_predictions": sum(exact_matches),
    }

    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Exact Match: {exact_match_score:.2f}%")

    return metrics


def postprocess_qa_predictions(
    examples,
    features,
    predictions: Tuple,
    tokenizer,
    n_best_size: int = 20,
    max_answer_length: int = 30,
) -> Dict[str, str]:
    """
    Post-process model predictions to extract answer text.
    """
    all_start_logits, all_end_logits = predictions

    # Build a map from example to its features
    example_to_features = {}
    for idx in range(len(features)):
        example_id = features[idx]["example_id"]
        if example_id not in example_to_features:
            example_to_features[example_id] = []
        example_to_features[example_id].append(idx)

    predictions_dict = {}

    for example in examples:
        example_id = example["id"]
        context = example["context"]

        feature_indices = example_to_features.get(example_id, [])

        if not feature_indices:
            predictions_dict[example_id] = ""
            continue

        min_null_score = float("inf")
        valid_answers = []

        for feature_idx in feature_indices:
            start_logits = all_start_logits[feature_idx]
            end_logits = all_end_logits[feature_idx]
            offset_mapping = features[feature_idx]["offset_mapping"]

            # Get null score (CLS token)
            null_score = start_logits[0] + end_logits[0]
            if null_score < min_null_score:
                min_null_score = null_score

            # Find the best non-null answers
            start_indices = np.argsort(start_logits)[-n_best_size:][::-1]
            end_indices = np.argsort(end_logits)[-n_best_size:][::-1]

            for start_idx in start_indices:
                for end_idx in end_indices:
                    # Skip if indices are invalid
                    if start_idx >= len(offset_mapping) or end_idx >= len(offset_mapping):
                        continue
                    if offset_mapping[start_idx] is None or offset_mapping[end_idx] is None:
                        continue
                    if end_idx < start_idx:
                        continue
                    if end_idx - start_idx + 1 > max_answer_length:
                        continue

                    start_char = offset_mapping[start_idx][0]
                    end_char = offset_mapping[end_idx][1]

                    valid_answers.append({
                        "score": start_logits[start_idx] + end_logits[end_idx],
                        "text": context[start_char:end_char]
                    })

        if valid_answers:
            best_answer = max(valid_answers, key=lambda x: x["score"])
            # Compare with null score (threshold for unanswerable)
            if best_answer["score"] > min_null_score:
                predictions_dict[example_id] = best_answer["text"]
            else:
                predictions_dict[example_id] = ""
        else:
            predictions_dict[example_id] = ""

    return predictions_dict


def normalize_answer(text: str) -> str:
    """
    Normalize answer text for comparison.
    """
    import re
    import string

    def remove_articles(s):
        return re.sub(r"\b(a|an|the)\b", " ", s)

    def white_space_fix(s):
        return " ".join(s.split())

    def remove_punc(s):
        return "".join(ch for ch in s if ch not in string.punctuation)

    def lower(s):
        return s.lower()

    return white_space_fix(remove_articles(remove_punc(lower(text))))

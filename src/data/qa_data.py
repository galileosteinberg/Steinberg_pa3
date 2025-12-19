"""Data processing for SQuAD v2 Question Answering task."""

from datasets import load_dataset, Dataset, DatasetDict
from transformers import PreTrainedTokenizerBase
from typing import Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)


def load_squad_data(
    cache_dir: str,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    train_size: float = 1.0,
    seed: int = 42
) -> DatasetDict:
    """
    Load SQuAD v2 dataset and split into train/val/test.

    Since SQuAD v2 only has train and validation splits, we:
    1. Use the original validation as our test set
    2. Split the original training data into train and validation
    3. Optionally subsample training data based on train_size
    """
    logger.info("Loading SQuAD v2 dataset...")
    dataset = load_dataset("rajpurkar/squad_v2", cache_dir=cache_dir)

    # Original validation becomes our test set
    test_dataset = dataset["validation"]

    # Split original training into train and validation
    train_val_split = dataset["train"].train_test_split(
        test_size=val_ratio,
        seed=seed
    )

    train_dataset = train_val_split["train"]
    val_dataset = train_val_split["test"]

    # Subsample training data if needed
    if train_size < 1.0:
        num_train_samples = int(len(train_dataset) * train_size)
        train_dataset = train_dataset.shuffle(seed=seed).select(range(num_train_samples))
        logger.info(f"Using {train_size*100:.0f}% of training data: {num_train_samples} samples")

    logger.info(f"Dataset sizes - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    return DatasetDict({
        "train": train_dataset,
        "validation": val_dataset,
        "test": test_dataset
    })


def preprocess_squad_for_training(
    examples: Dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 384,
    doc_stride: int = 128,
) -> Dict[str, Any]:
    """
    Preprocess SQuAD examples for training extractive QA.

    This function handles:
    - Tokenization with overflow (long contexts are split into chunks)
    - Finding the start and end positions of answers in tokenized input
    - Handling unanswerable questions (SQuAD v2 feature)
    """
    questions = [q.strip() for q in examples["question"]]
    contexts = examples["context"]

    # Tokenize with truncation and padding
    tokenized = tokenizer(
        questions,
        contexts,
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    # Map from tokenized example index back to original example
    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")

    start_positions = []
    end_positions = []

    for i, offsets in enumerate(offset_mapping):
        sample_idx = sample_mapping[i]
        answers = examples["answers"][sample_idx]

        # If no answer (unanswerable), set positions to CLS token
        if len(answers["answer_start"]) == 0:
            start_positions.append(0)
            end_positions.append(0)
            continue

        # Get the first answer
        answer_start_char = answers["answer_start"][0]
        answer_text = answers["text"][0]
        answer_end_char = answer_start_char + len(answer_text)

        # Find the sequence IDs to determine which part is context
        sequence_ids = tokenized.sequence_ids(i)

        # Find the start and end of the context
        context_start = 0
        while sequence_ids[context_start] != 1:
            context_start += 1
        context_end = len(sequence_ids) - 1
        while sequence_ids[context_end] != 1:
            context_end -= 1

        # Check if the answer is fully within the context span
        if offsets[context_start][0] > answer_end_char or offsets[context_end][1] < answer_start_char:
            # Answer is not in this chunk
            start_positions.append(0)
            end_positions.append(0)
        else:
            # Find token positions
            token_start = context_start
            while token_start <= context_end and offsets[token_start][0] <= answer_start_char:
                token_start += 1
            token_start -= 1

            token_end = context_end
            while token_end >= context_start and offsets[token_end][1] >= answer_end_char:
                token_end -= 1
            token_end += 1

            start_positions.append(token_start)
            end_positions.append(token_end)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions

    return tokenized


def preprocess_squad_for_evaluation(
    examples: Dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 384,
    doc_stride: int = 128,
) -> Dict[str, Any]:
    """
    Preprocess SQuAD examples for evaluation.

    Similar to training preprocessing but keeps example_id and offset_mapping
    for post-processing predictions back to text.
    """
    questions = [q.strip() for q in examples["question"]]
    contexts = examples["context"]

    tokenized = tokenizer(
        questions,
        contexts,
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")

    # Keep track of example IDs for post-processing
    tokenized["example_id"] = []

    for i in range(len(tokenized["input_ids"])):
        sample_idx = sample_mapping[i]
        tokenized["example_id"].append(examples["id"][sample_idx])

        # Set offset_mapping to None for non-context tokens
        sequence_ids = tokenized.sequence_ids(i)
        offset = tokenized["offset_mapping"][i]
        tokenized["offset_mapping"][i] = [
            o if sequence_ids[k] == 1 else None
            for k, o in enumerate(offset)
        ]

    return tokenized


def postprocess_qa_predictions(
    examples: Dataset,
    features: Dataset,
    predictions: Tuple,
    tokenizer: PreTrainedTokenizerBase,
    n_best_size: int = 20,
    max_answer_length: int = 30,
) -> Dict[str, str]:
    """
    Post-process model predictions to extract answer text.

    Handles the case where context is split into multiple chunks
    and selects the best answer across all chunks.
    """
    all_start_logits, all_end_logits = predictions

    # Build a map from example to its features
    example_to_features = {}
    for idx, feature in enumerate(features):
        example_id = feature["example_id"]
        if example_id not in example_to_features:
            example_to_features[example_id] = []
        example_to_features[example_id].append(idx)

    predictions = {}

    for example in examples:
        example_id = example["id"]
        context = example["context"]

        # Get all features for this example
        feature_indices = example_to_features.get(example_id, [])

        if not feature_indices:
            predictions[example_id] = ""
            continue

        min_null_score = None
        valid_answers = []

        for feature_idx in feature_indices:
            start_logits = all_start_logits[feature_idx]
            end_logits = all_end_logits[feature_idx]
            offset_mapping = features[feature_idx]["offset_mapping"]

            # Get null score (CLS token)
            cls_idx = 0
            null_score = start_logits[cls_idx] + end_logits[cls_idx]
            if min_null_score is None or null_score < min_null_score:
                min_null_score = null_score

            # Find the best non-null answers
            start_indices = sorted(range(len(start_logits)), key=lambda x: start_logits[x], reverse=True)[:n_best_size]
            end_indices = sorted(range(len(end_logits)), key=lambda x: end_logits[x], reverse=True)[:n_best_size]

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
            best_answer = sorted(valid_answers, key=lambda x: x["score"], reverse=True)[0]
            # Compare with null score
            if best_answer["score"] > min_null_score:
                predictions[example_id] = best_answer["text"]
            else:
                predictions[example_id] = ""
        else:
            predictions[example_id] = ""

    return predictions

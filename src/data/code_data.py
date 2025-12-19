"""Data processing for Python Code Generation task."""

from datasets import load_dataset, DatasetDict
from typing import Dict, Any
import logging
import re

logger = logging.getLogger(__name__)


def load_code_data(
    cache_dir: str,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    train_size: float = 1.0,
    seed: int = 42
) -> DatasetDict:
    """
    Load Python codes dataset and split into train/val/test.

    The flytech/python-codes-25k dataset only has training data,
    so we need to manually split it.
    """
    logger.info("Loading Python codes dataset...")
    dataset = load_dataset("flytech/python-codes-25k", cache_dir=cache_dir)

    # First split: separate test set
    train_test_split = dataset["train"].train_test_split(
        test_size=test_ratio,
        seed=seed
    )

    # Second split: separate validation from remaining training
    adjusted_val_ratio = val_ratio / (1 - test_ratio)
    train_val_split = train_test_split["train"].train_test_split(
        test_size=adjusted_val_ratio,
        seed=seed
    )

    train_dataset = train_val_split["train"]
    val_dataset = train_val_split["test"]
    test_dataset = train_test_split["test"]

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


def format_code_example(example: Dict[str, Any]) -> Dict[str, str]:
    """
    Format a code example for training.

    Converts instruction-output pairs into a chat-like format
    suitable for causal language model training.
    """
    instruction = example.get("instruction", "")
    output = example.get("output", "")

    # Format as a simple instruction-response format
    # This format works well for code generation
    formatted_text = f"""### Instruction:
{instruction}

### Response:
```python
{output}
```"""

    return {"text": formatted_text}


def format_code_for_inference(instruction: str) -> str:
    """
    Format an instruction for inference (without the response).
    """
    return f"""### Instruction:
{instruction}

### Response:
```python
"""


def extract_python_code(text: str) -> str:
    """
    Extract Python code from model output.

    Handles various formats:
    - Code within ```python ... ``` blocks
    - Code within ``` ... ``` blocks
    - Raw code output
    """
    # Try to find python code block
    python_pattern = r'```python\s*(.*?)\s*```'
    matches = re.findall(python_pattern, text, re.DOTALL)
    if matches:
        return matches[0].strip()

    # Try generic code block
    code_pattern = r'```\s*(.*?)\s*```'
    matches = re.findall(code_pattern, text, re.DOTALL)
    if matches:
        return matches[0].strip()

    # If no code blocks found, try to extract everything after "### Response:"
    if "### Response:" in text:
        response_part = text.split("### Response:")[-1].strip()
        # Remove any markdown formatting
        response_part = re.sub(r'^```python\s*', '', response_part)
        response_part = re.sub(r'\s*```$', '', response_part)
        return response_part.strip()

    # Return the text as-is (might be raw code)
    return text.strip()


def preprocess_code_dataset(
    dataset: DatasetDict,
    tokenizer,
    max_length: int = 512
) -> DatasetDict:
    """
    Preprocess the code dataset for SFT training.

    Applies the formatting function and tokenization.
    """
    def preprocess_function(examples):
        # Format each example
        texts = []
        for i in range(len(examples["instruction"])):
            example = {
                "instruction": examples["instruction"][i],
                "output": examples["output"][i]
            }
            formatted = format_code_example(example)
            texts.append(formatted["text"])

        # Tokenize
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

        tokenized["labels"] = tokenized["input_ids"].copy()

        return tokenized

    processed_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing dataset"
    )

    return processed_dataset


def is_valid_python(code: str) -> bool:
    """
    Check if code is valid Python syntax.
    """
    try:
        compile(code, "<string>", "exec")
        return True
    except SyntaxError:
        return False


def execute_python_code(code: str, timeout: float = 5.0) -> Dict[str, Any]:
    """
    Execute Python code and return results.

    Returns a dict with:
    - success: whether execution completed without errors
    - error: error message if any
    - has_output: whether the code produced any output
    """
    import sys
    from io import StringIO
    import signal

    result = {
        "success": False,
        "error": None,
        "has_output": False,
        "syntax_valid": False
    }

    # First check syntax
    if not is_valid_python(code):
        result["error"] = "Syntax error"
        return result

    result["syntax_valid"] = True

    # Create a restricted execution environment
    restricted_globals = {
        "__builtins__": {
            "print": print,
            "len": len,
            "range": range,
            "str": str,
            "int": int,
            "float": float,
            "list": list,
            "dict": dict,
            "set": set,
            "tuple": tuple,
            "bool": bool,
            "True": True,
            "False": False,
            "None": None,
            "abs": abs,
            "sum": sum,
            "min": min,
            "max": max,
            "sorted": sorted,
            "enumerate": enumerate,
            "zip": zip,
            "map": map,
            "filter": filter,
            "input": lambda x="": "",  # Mock input
        }
    }

    # Capture stdout
    old_stdout = sys.stdout
    sys.stdout = mystdout = StringIO()

    try:
        # Execute with timeout (Unix only)
        exec(code, restricted_globals)
        result["success"] = True
        output = mystdout.getvalue()
        result["has_output"] = len(output) > 0
    except Exception as e:
        result["error"] = str(e)
    finally:
        sys.stdout = old_stdout

    return result

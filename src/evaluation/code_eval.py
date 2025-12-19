"""Evaluation for Code Generation task."""

import torch
from typing import Dict, Any, List
from tqdm import tqdm
import numpy as np
import json
import os
import re
import logging
import tempfile
import subprocess
import sys

logger = logging.getLogger(__name__)


def evaluate_code_model(
    model,
    tokenizer,
    test_dataset,
    output_dir: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.95,
    do_sample: bool = True,
    device: str = None,
    num_samples: int = None,
) -> Dict[str, float]:
    """
    Evaluate code generation model using BLEU and execution accuracy.

    Args:
        model: The trained model
        tokenizer: The tokenizer
        test_dataset: Test dataset with instruction/output pairs
        output_dir: Directory to save predictions
        max_new_tokens: Maximum number of new tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling probability
        do_sample: Whether to use sampling
        device: Device to run evaluation on
        num_samples: Number of samples to evaluate (None = all)

    Returns:
        Dictionary with evaluation metrics
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)
    model.eval()

    # Limit samples if specified
    if num_samples is not None and num_samples < len(test_dataset):
        test_dataset = test_dataset.select(range(num_samples))

    results = []
    generated_codes = []
    reference_codes = []

    logger.info(f"Evaluating on {len(test_dataset)} samples...")

    for i, example in enumerate(tqdm(test_dataset, desc="Generating")):
        instruction = example["instruction"]
        reference = example["output"]

        # Format prompt for generation
        prompt = format_prompt_for_inference(instruction)

        # Generate
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract code from generated text
        generated_code = extract_python_code(generated_text, prompt)

        generated_codes.append(generated_code)
        reference_codes.append(reference)

        results.append({
            "id": i,
            "instruction": instruction,
            "reference": reference,
            "generated": generated_code,
            "full_output": generated_text,
        })

    # Compute BLEU scores
    logger.info("Computing BLEU scores...")
    bleu_scores = compute_bleu_scores(generated_codes, reference_codes)

    # Evaluate code execution
    logger.info("Evaluating code execution...")
    execution_results = evaluate_code_execution(generated_codes)

    # Compile metrics
    metrics = {
        "bleu_score": bleu_scores["bleu"],
        "bleu_1": bleu_scores["bleu_1"],
        "bleu_2": bleu_scores["bleu_2"],
        "bleu_3": bleu_scores["bleu_3"],
        "bleu_4": bleu_scores["bleu_4"],
        "syntax_valid_rate": execution_results["syntax_valid_rate"],
        "execution_success_rate": execution_results["execution_success_rate"],
        "total_samples": len(test_dataset),
    }

    # Add execution results to each result
    for i, result in enumerate(results):
        result["syntax_valid"] = execution_results["details"][i]["syntax_valid"]
        result["execution_success"] = execution_results["details"][i]["success"]
        result["execution_error"] = execution_results["details"][i].get("error", None)

    # Save results
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "predictions.json"), "w") as f:
        json.dump(results, f, indent=2)

    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"BLEU Score: {metrics['bleu_score']:.4f}")
    logger.info(f"Syntax Valid Rate: {metrics['syntax_valid_rate']:.2%}")
    logger.info(f"Execution Success Rate: {metrics['execution_success_rate']:.2%}")

    return metrics


def format_prompt_for_inference(instruction: str) -> str:
    """Format instruction for model inference."""
    return f"""### Instruction:
{instruction}

### Response:
```python
"""


def extract_python_code(text: str, prompt: str = "") -> str:
    """
    Extract Python code from model output.

    Handles various formats:
    - Code within ```python ... ``` blocks
    - Code within ``` ... ``` blocks
    - Raw code output
    """
    # Remove the prompt if present
    if prompt and text.startswith(prompt):
        text = text[len(prompt):]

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

    # If text contains "### Response:", extract everything after it
    if "### Response:" in text:
        response_part = text.split("### Response:")[-1].strip()
        # Remove markdown formatting
        response_part = re.sub(r'^```python\s*', '', response_part)
        response_part = re.sub(r'\s*```.*$', '', response_part, flags=re.DOTALL)
        return response_part.strip()

    # Return the text as-is (might be raw code)
    # But limit to reasonable length and stop at certain markers
    text = text.strip()
    # Stop at common end markers
    for marker in ["### Instruction:", "### End", "\n\n\n"]:
        if marker in text:
            text = text.split(marker)[0].strip()

    return text


def compute_bleu_scores(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """
    Compute BLEU scores for code generation.
    """
    try:
        import sacrebleu

        # sacrebleu expects list of references for each prediction
        refs = [[ref] for ref in references]

        # Compute corpus-level BLEU
        bleu = sacrebleu.corpus_bleu(predictions, list(zip(*refs)))

        # Also compute individual n-gram precisions
        return {
            "bleu": bleu.score / 100,  # Normalize to 0-1
            "bleu_1": bleu.precisions[0] / 100 if len(bleu.precisions) > 0 else 0,
            "bleu_2": bleu.precisions[1] / 100 if len(bleu.precisions) > 1 else 0,
            "bleu_3": bleu.precisions[2] / 100 if len(bleu.precisions) > 2 else 0,
            "bleu_4": bleu.precisions[3] / 100 if len(bleu.precisions) > 3 else 0,
        }
    except Exception as e:
        logger.warning(f"Error computing BLEU: {e}")
        return {
            "bleu": 0.0,
            "bleu_1": 0.0,
            "bleu_2": 0.0,
            "bleu_3": 0.0,
            "bleu_4": 0.0,
        }


def evaluate_code_execution(codes: List[str]) -> Dict[str, Any]:
    """
    Evaluate whether generated codes can be executed.

    Returns:
        Dictionary with execution statistics and details
    """
    details = []
    syntax_valid_count = 0
    execution_success_count = 0

    for code in codes:
        result = execute_code_safely(code)
        details.append(result)

        if result["syntax_valid"]:
            syntax_valid_count += 1
        if result["success"]:
            execution_success_count += 1

    total = len(codes)

    return {
        "syntax_valid_rate": syntax_valid_count / total if total > 0 else 0,
        "execution_success_rate": execution_success_count / total if total > 0 else 0,
        "syntax_valid_count": syntax_valid_count,
        "execution_success_count": execution_success_count,
        "total": total,
        "details": details,
    }


def execute_code_safely(code: str, timeout: float = 5.0) -> Dict[str, Any]:
    """
    Execute Python code safely and return results.

    Uses a subprocess for isolation and timeout handling.
    """
    result = {
        "success": False,
        "syntax_valid": False,
        "error": None,
    }

    # First check syntax
    try:
        compile(code, "<string>", "exec")
        result["syntax_valid"] = True
    except SyntaxError as e:
        result["error"] = f"SyntaxError: {e}"
        return result

    # Execute in a subprocess for safety
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            # Add a wrapper to catch runtime errors
            wrapped_code = f'''
import sys
try:
{chr(10).join("    " + line for line in code.split(chr(10)))}
except Exception as e:
    print(f"RuntimeError: {{e}}", file=sys.stderr)
    sys.exit(1)
'''
            f.write(wrapped_code)
            temp_file = f.name

        try:
            proc = subprocess.run(
                [sys.executable, temp_file],
                capture_output=True,
                text=True,
                timeout=timeout,
            )

            if proc.returncode == 0:
                result["success"] = True
            else:
                result["error"] = proc.stderr.strip() if proc.stderr else "Unknown error"
        except subprocess.TimeoutExpired:
            result["error"] = "Timeout"
        except Exception as e:
            result["error"] = str(e)
        finally:
            os.unlink(temp_file)

    except Exception as e:
        result["error"] = str(e)

    return result


def compare_pretrained_vs_finetuned(
    base_model,
    finetuned_model,
    tokenizer,
    test_dataset,
    output_dir: str,
    **kwargs
) -> Dict[str, Any]:
    """
    Compare pretrained model vs fine-tuned model performance.
    """
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Evaluating base (pretrained) model...")
    base_metrics = evaluate_code_model(
        base_model,
        tokenizer,
        test_dataset,
        os.path.join(output_dir, "base"),
        **kwargs
    )

    logger.info("Evaluating fine-tuned model...")
    finetuned_metrics = evaluate_code_model(
        finetuned_model,
        tokenizer,
        test_dataset,
        os.path.join(output_dir, "finetuned"),
        **kwargs
    )

    comparison = {
        "base": base_metrics,
        "finetuned": finetuned_metrics,
        "improvement": {
            key: finetuned_metrics[key] - base_metrics[key]
            for key in base_metrics if isinstance(base_metrics[key], (int, float))
        }
    }

    with open(os.path.join(output_dir, "comparison.json"), "w") as f:
        json.dump(comparison, f, indent=2)

    return comparison

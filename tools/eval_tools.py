import torch
import time
import psutil
import os
from torch import nn
from transformers import AutoTokenizer
from datasets import load_dataset
from evaluate import load as load_metric

# ─────────────────────────────────────────
# 1. MEASURE MEMORY
# ─────────────────────────────────────────
def get_model_memory_mb(model: nn.Module) -> float:
    """Estimate model memory from parameter count."""
    total_params = sum(p.numel() for p in model.parameters())
    memory_mb = (total_params * 4) / (1024 ** 2)
    return round(memory_mb, 2)


# ─────────────────────────────────────────
# 2. MEASURE LATENCY
# ─────────────────────────────────────────
def measure_latency(model: nn.Module, tokenizer, runs: int = 10) -> float:
    """Average inference latency in milliseconds over N runs."""
    sample_text = "This is a sample sentence for latency measurement."
    inputs = tokenizer(sample_text, return_tensors="pt")

    timings = []
    with torch.no_grad():
        for _ in range(runs):
            start = time.perf_counter()
            model(**inputs)
            end = time.perf_counter()
            timings.append((end - start) * 1000)

    avg_latency = round(sum(timings) / len(timings), 2)
    print(f"[Tool] Avg latency over {runs} runs: {avg_latency} ms")
    return avg_latency


# ─────────────────────────────────────────
# 3. EVALUATE ACCURACY
# ─────────────────────────────────────────
def evaluate_accuracy(model: nn.Module, tokenizer, num_samples: int = 200) -> float:
    """
    Evaluate accuracy on SST-2 (sentiment) from GLUE.
    Uses a small subset for speed on CPU.
    """
    print(f"[Tool] Evaluating accuracy on {num_samples} samples...")

    dataset = load_dataset("glue", "sst2", split="validation")
    dataset = dataset.select(range(num_samples))
    metric = load_metric("accuracy")

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for item in dataset:
            inputs = tokenizer(
                item["sentence"],
                return_tensors="pt",
                truncation=True,
                max_length=128
            )
            outputs = model(**inputs)
            pred = torch.argmax(outputs.logits, dim=-1).item()
            all_preds.append(pred)
            all_labels.append(item["label"])

    result = metric.compute(predictions=all_preds, references=all_labels)
    accuracy = round(result["accuracy"], 4)
    print(f"[Tool] Accuracy: {accuracy}")
    return accuracy


# ─────────────────────────────────────────
# 4. FULL EVALUATION REPORT
# ─────────────────────────────────────────
def evaluate_model(model: nn.Module, tokenizer, num_samples: int = 200) -> dict:
    """Run full evaluation — memory, latency, accuracy."""
    print("[Tool] Running full evaluation...")

    memory = get_model_memory_mb(model)
    latency = measure_latency(model, tokenizer)
    accuracy = evaluate_accuracy(model, tokenizer, num_samples)

    report = {
        "memory_mb": memory,
        "latency_ms": latency,
        "accuracy": accuracy
    }

    print(f"[Tool] Eval report: {report}")
    return report


# ─────────────────────────────────────────
# 5. CONSTRAINT CHECKER
# ─────────────────────────────────────────
def check_constraints(
    eval_report: dict,
    baseline_accuracy: float,
    max_memory_mb: int,
    max_latency_ms: int,
    max_accuracy_drop: float
) -> dict:
    """Check if compressed model meets all hardware constraints."""

    accuracy_drop = round(baseline_accuracy - eval_report["accuracy"], 4)
    memory_ok = eval_report["memory_mb"] <= max_memory_mb
    latency_ok = eval_report["latency_ms"] <= max_latency_ms
    accuracy_ok = accuracy_drop <= max_accuracy_drop

    result = {
        "memory_ok": memory_ok,
        "latency_ok": latency_ok,
        "accuracy_ok": accuracy_ok,
        "accuracy_drop": accuracy_drop,
        "all_constraints_met": memory_ok and latency_ok and accuracy_ok,
        "details": {
            "memory": f"{eval_report['memory_mb']} MB (limit: {max_memory_mb} MB)",
            "latency": f"{eval_report['latency_ms']} ms (limit: {max_latency_ms} ms)",
            "accuracy_drop": f"{accuracy_drop} (limit: {max_accuracy_drop})"
        }
    }

    print(f"[Tool] Constraints met: {result['all_constraints_met']}")
    return result
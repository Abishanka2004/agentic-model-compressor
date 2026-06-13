import json
import os
from datetime import datetime

LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "runs.json")

def save_run(final_state: dict):
    os.makedirs(LOG_DIR, exist_ok=True)

    # Load existing logs
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, encoding="utf-8") as f:
            logs = json.load(f)
    else:
        logs = []

    # Build log entry — exclude non-serializable fields
    entry = {
        "timestamp":        datetime.now().isoformat(),
        "model_path":       final_state["model_path"],
        "user_constraint":  final_state["user_constraint"],
        "constraints": {
            "max_memory_mb":      final_state["max_memory_mb"],
            "max_latency_ms":     final_state["max_latency_ms"],
            "max_accuracy_drop":  final_state["max_accuracy_drop"],
        },
        "compression_plan":    final_state["compression_plan"],
        "strategy_reasoning":  final_state.get("strategy_reasoning"),
        "iterations":          final_state["iteration_count"],
        "final_decision":      final_state["final_decision"],
        "results": {
            "memory_mb":      final_state["eval_report"]["memory_mb"],
            "latency_ms":     final_state["eval_report"]["latency_ms"],
            "accuracy":       final_state["eval_report"]["accuracy"],
            "accuracy_drop":  final_state["constraint_details"]["accuracy_drop"],
        },
        "profile": {
            "total_params":        final_state["profile_report"]["total_params"],
            "original_memory_mb":  final_state["profile_report"]["estimated_memory_mb"],
        }
    }

    logs.append(entry)

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)

    print(f"\n[Logger] Run saved to {LOG_FILE}")
    return entry

def print_summary(entry: dict):
    original_mb = entry["profile"]["original_memory_mb"]
    compressed_mb = entry["results"]["memory_mb"]
    reduction = round((1 - compressed_mb / original_mb) * 100, 1)

    print("\n" + "="*50)
    print(" COMPRESSION SUMMARY")
    print("="*50)
    print(f"  Model       : {entry['model_path']}")
    print(f"  Goal        : {entry['user_constraint']}")
    print(f"  Decision    : {entry['final_decision'].upper()}")
    print(f"  Iterations  : {entry['iterations']}")
    print(f"  Plan        : {entry['compression_plan']}")
    print("-"*50)
    print(f"  Original Size : {original_mb} MB")
    print(f"  Compressed    : {compressed_mb} MB  ({reduction}% reduction)")
    print(f"  Latency       : {entry['results']['latency_ms']} ms")
    print(f"  Accuracy      : {entry['results']['accuracy']}")
    print(f"  Accuracy Drop : {entry['results']['accuracy_drop']}")
    print("="*50)

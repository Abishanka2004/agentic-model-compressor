import torch
from tools.compression_tools import load_model, profile_model, quantize_model, prune_model
from tools.eval_tools import evaluate_model, check_constraints

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

print("\n========== TEST 1: LOAD ==========")
model, tokenizer = load_model(MODEL_NAME)

print("\n========== TEST 2: PROFILE ==========")
profile = profile_model(model)
print(f"Params: {profile['total_params']:,}")
print(f"Memory: {profile['estimated_memory_mb']} MB")

print("\n========== TEST 3: BASELINE EVAL ==========")
baseline = evaluate_model(model, tokenizer, num_samples=100)
print(f"Baseline: {baseline}")

print("\n========== TEST 4: QUANTIZE ==========")
quantized_model = quantize_model(model)
quant_eval = evaluate_model(quantized_model, tokenizer, num_samples=100)
print(f"After quantization: {quant_eval}")

print("\n========== TEST 5: PRUNE ==========")
pruned_model = prune_model(quantized_model, sparsity=0.2)
pruned_eval = evaluate_model(pruned_model, tokenizer, num_samples=100)
print(f"After pruning: {pruned_eval}")

print("\n========== TEST 6: CONSTRAINT CHECK ==========")
result = check_constraints(
    eval_report=pruned_eval,
    baseline_accuracy=baseline["accuracy"],
    max_memory_mb=4096,
    max_latency_ms=500,
    max_accuracy_drop=0.02
)
print(f"Constraints met: {result['all_constraints_met']}")
print(f"Details: {result['details']}")

print("\n✅ Phase 2 Complete!")
from graph.state import GraphState
from tools.compression_tools import quantize_model, prune_model, load_model
import copy

def optimizer_agent(state: GraphState) -> GraphState:
    print("\n[Optimizer Agent] Applying compression plan...")

    plan = state["compression_plan"]

    # Reuse already-loaded model from profiler if available
    # Only reload if compressed_model is None
    if state["compressed_model"] is not None:
        model = copy.deepcopy(state["compressed_model"])
        tokenizer = state["tokenizer"]
    else:
        model, tokenizer = load_model(state["model_path"])

    for technique in plan:
        if technique == "quantize_int8":
            print("[Optimizer Agent] Applying INT8 quantization...")
            model = quantize_model(model)
        elif technique.startswith("prune_"):
            sparsity = float(technique.split("_")[1])
            print(f"[Optimizer Agent] Pruning at {sparsity*100:.0f}% sparsity...")
            model = prune_model(model, sparsity=sparsity)
        else:
            print(f"[Optimizer Agent] Unknown technique: {technique}, skipping.")

    print("[Optimizer Agent] Compression complete.")

    return {
        **state,
        "compressed_model": model,
        "tokenizer": tokenizer
    }

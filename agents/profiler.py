from graph.state import GraphState
from tools.compression_tools import load_model, profile_model

def profiler_agent(state: GraphState) -> GraphState:
    """
    Reads:  model_path
    Writes: profile_report, compressed_model (initial), tokenizer
    """
    print("\n[Profiler Agent] Starting...")

    model_path = state["model_path"]
    model, tokenizer = load_model(model_path)
    profile = profile_model(model)

    print(f"[Profiler Agent] Done — {profile['total_params']:,} params, "
          f"{profile['estimated_memory_mb']} MB")

    return {
        **state,
        "profile_report": profile,
        "compressed_model": model,
        "tokenizer": tokenizer,
        "baseline_accuracy": None,   # filled by evaluator on first run
    }
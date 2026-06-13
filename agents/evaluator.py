from graph.state import GraphState
from tools.eval_tools import evaluate_model, check_constraints

def evaluator_agent(state: GraphState) -> GraphState:
    """
    Reads:  compressed_model, tokenizer, baseline_accuracy, constraints
    Writes: eval_report, baseline_accuracy (first run), constraints_met
    """
    print("\n[Evaluator Agent] Evaluating compressed model...")

    model = state["compressed_model"]
    tokenizer = state["tokenizer"]

    eval_report = evaluate_model(model, tokenizer, num_samples=100)

    # First iteration — set baseline from original model
    baseline_accuracy = state.get("baseline_accuracy")
    if baseline_accuracy is None:
        print("[Evaluator Agent] Setting baseline accuracy from first eval.")
        baseline_accuracy = eval_report["accuracy"]

    constraint_result = check_constraints(
        eval_report=eval_report,
        baseline_accuracy=baseline_accuracy,
        max_memory_mb=state["max_memory_mb"],
        max_latency_ms=state["max_latency_ms"],
        max_accuracy_drop=state["max_accuracy_drop"]
    )

    print(f"[Evaluator Agent] Constraints met: {constraint_result['all_constraints_met']}")
    print(f"[Evaluator Agent] Details: {constraint_result['details']}")

    return {
        **state,
        "eval_report": eval_report,
        "baseline_accuracy": baseline_accuracy,
        "constraints_met": constraint_result["all_constraints_met"],
        "constraint_details": constraint_result
    }
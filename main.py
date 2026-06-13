from graph.workflow import build_graph
from graph.state import GraphState
from logger import save_run, print_summary

def run(model_path: str, user_constraint: str):
    print("\n" + "="*50)
    print(" AGENTIC MODEL COMPRESSOR")
    print("="*50)
    print(f"Model  : {model_path}")
    print(f"Goal   : {user_constraint}")
    print("="*50)

    initial_state: GraphState = {
        "model_path":           model_path,
        "user_constraint":      user_constraint,
        "max_memory_mb":        None,
        "max_latency_ms":       None,
        "max_accuracy_drop":    None,
        "profile_report":       None,
        "compression_plan":     None,
        "strategy_reasoning":   None,
        "compressed_model":     None,
        "tokenizer":            None,
        "baseline_accuracy":    None,
        "eval_report":          None,
        "constraint_details":   None,
        "constraints_met":      None,
        "adversarial_feedback": None,
        "iteration_count":      0,
        "final_decision":       None
    }

    app = build_graph()
    final_state = app.invoke(initial_state)

    entry = save_run(final_state)
    print_summary(entry)

    return final_state

if __name__ == "__main__":
    run(
        model_path="distilbert-base-uncased-finetuned-sst-2-english",
        user_constraint="Must run on under 4GB RAM with less than 2% accuracy drop"
    )

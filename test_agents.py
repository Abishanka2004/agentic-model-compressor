from graph.state import GraphState
from agents.profiler import profiler_agent
from agents.strategy import strategy_agent
from agents.optimizer import optimizer_agent
from agents.evaluator import evaluator_agent
from agents.adversarial import adversarial_agent

# Initial state
state: GraphState = {
    "model_path": "distilbert-base-uncased-finetuned-sst-2-english",
    "user_constraint": "must run under 4GB RAM with less than 2% accuracy drop",
    "max_memory_mb": 4096,
    "max_latency_ms": 500,
    "max_accuracy_drop": 0.02,
    "profile_report": None,
    "compression_plan": None,
    "strategy_reasoning": None,
    "compressed_model": None,
    "tokenizer": None,
    "baseline_accuracy": None,
    "eval_report": None,
    "constraint_details": None,
    "constraints_met": None,
    "adversarial_feedback": None,
    "iteration_count": 0,
    "final_decision": None
}

print("\n========== AGENT 1: PROFILER ==========")
state = profiler_agent(state)
print(f"Memory: {state['profile_report']['estimated_memory_mb']} MB")

print("\n========== AGENT 2: STRATEGY ==========")
state = strategy_agent(state)
print(f"Plan: {state['compression_plan']}")

print("\n========== AGENT 3: OPTIMIZER ==========")
state = optimizer_agent(state)
print("Compressed model ready.")

print("\n========== AGENT 4: EVALUATOR ==========")
state = evaluator_agent(state)
print(f"Constraints met: {state['constraints_met']}")

print("\n========== AGENT 5: ADVERSARIAL ==========")
state = adversarial_agent(state)
print(f"Iteration count: {state['iteration_count']}")

print("\n✅ Phase 3 Complete — all agents working!")
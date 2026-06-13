import os
from langgraph.graph import StateGraph, END
from graph.state import GraphState
from agents.planning import planning_agent
from agents.profiler import profiler_agent
from agents.strategy import strategy_agent
from agents.optimizer import optimizer_agent
from agents.evaluator import evaluator_agent
from agents.adversarial import adversarial_agent

MAX_ITERATIONS = 4

def should_continue(state: GraphState) -> str:
    if state["constraints_met"]:
        print("\n[Router] Constraints met. Finishing.")
        return "end"
    if state["iteration_count"] >= MAX_ITERATIONS:
        print(f"\n[Router] Max iterations ({MAX_ITERATIONS}) reached. Finishing.")
        return "end"
    print(f"\n[Router] Iteration {state['iteration_count']} done. Retrying...")
    return "retry"

def mark_approved(state: GraphState) -> GraphState:
    decision = "approved" if state["constraints_met"] else "failed_max_iterations"
    return {**state, "final_decision": decision}

def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("planning",    planning_agent)
    graph.add_node("profiler",    profiler_agent)
    graph.add_node("strategy",    strategy_agent)
    graph.add_node("optimizer",   optimizer_agent)
    graph.add_node("evaluator",   evaluator_agent)
    graph.add_node("adversarial", adversarial_agent)
    graph.add_node("finish",      mark_approved)

    graph.set_entry_point("planning")
    graph.add_edge("planning",    "profiler")
    graph.add_edge("profiler",    "strategy")
    graph.add_edge("strategy",    "optimizer")
    graph.add_edge("optimizer",   "evaluator")
    graph.add_edge("evaluator",   "adversarial")
    graph.add_edge("finish",       END)

    graph.add_conditional_edges(
        "adversarial",
        should_continue,
        {
            "retry": "strategy",
            "end":   "finish"
        }
    )

    return graph.compile()

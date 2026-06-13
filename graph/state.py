from typing import TypedDict, Any, Optional

class GraphState(TypedDict):
    model_path: str
    user_constraint: str
    max_memory_mb: Optional[int]
    max_latency_ms: Optional[int]
    max_accuracy_drop: Optional[float]
    profile_report: Optional[dict]
    compression_plan: Optional[list]
    strategy_reasoning: Optional[str]
    compressed_model: Optional[Any]
    tokenizer: Optional[Any]
    baseline_accuracy: Optional[float]
    eval_report: Optional[dict]
    constraint_details: Optional[dict]
    constraints_met: Optional[bool]
    adversarial_feedback: Optional[str]
    iteration_count: int
    final_decision: Optional[str]

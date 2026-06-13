import os
import json
from graph.state import GraphState
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

STRATEGY_PROMPT = """
You are an expert ML optimization engineer.
Given a model profile and hardware constraints, decide the best compression strategy.

Model Profile:
{profile}

Hardware Constraints:
- Max Memory: {max_memory_mb} MB
- Max Latency: {max_latency_ms} ms
- Max Accuracy Drop Allowed: {max_accuracy_drop}

Previous Attempt Feedback (if any):
{feedback}

Current Iteration: {iteration} of 4

Respond ONLY with a valid JSON object like this (no explanation, no markdown):
{{
  "techniques": ["quantize_int8", "prune_0.2"],
  "reasoning": "short explanation of why"
}}

Available techniques:
- "quantize_int8" : apply INT8 dynamic quantization
- "prune_0.1"     : prune 10% of weights
- "prune_0.2"     : prune 20% of weights
- "prune_0.3"     : prune 30% of weights
- "prune_0.4"     : prune 40% of weights

Rules:
- On iteration 1, start conservatively (quantize only or light prune)
- On later iterations, be more aggressive if feedback says constraints not met
- Always include "quantize_int8" as it gives the most memory savings
- Never suggest more than 3 techniques total
"""

def strategy_agent(state: GraphState) -> GraphState:
    """
    Reads:  profile_report, constraints, adversarial_feedback, iteration_count
    Writes: compression_plan
    """
    print("\n[Strategy Agent] Thinking...")

    prompt = STRATEGY_PROMPT.format(
        profile=json.dumps(state["profile_report"], indent=2),
        max_memory_mb=state["max_memory_mb"],
        max_latency_ms=state["max_latency_ms"],
        max_accuracy_drop=state["max_accuracy_drop"],
        feedback=state.get("adversarial_feedback") or "None — this is the first attempt.",
        iteration=state["iteration_count"] + 1
    )

    response = llm.invoke(prompt)
    raw = response.content.strip()

    # strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    parsed = json.loads(raw)
    techniques = parsed["techniques"]
    reasoning = parsed["reasoning"]

    print(f"[Strategy Agent] Plan: {techniques}")
    print(f"[Strategy Agent] Reasoning: {reasoning}")

    return {
        **state,
        "compression_plan": techniques,
        "strategy_reasoning": reasoning
    }
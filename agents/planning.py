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

PLANNING_PROMPT = """
You are an ML deployment planner.
Parse the user constraint into a structured JSON spec.

User said: "{user_constraint}"

Respond ONLY with valid JSON (no markdown, no explanation):
{{
  "max_memory_mb": 4096,
  "max_latency_ms": 500,
  "max_accuracy_drop": 0.02
}}

Rules:
- If user says 4GB then max_memory_mb is 4096
- If user says 2GB then max_memory_mb is 2048
- If user says Raspberry Pi then max_memory_mb is 512 and max_latency_ms is 2000
- If user says Jetson Nano then max_memory_mb is 2048 and max_latency_ms is 1000
- If no latency mentioned then default max_latency_ms is 500
- If no accuracy drop mentioned then default max_accuracy_drop is 0.02
"""

def planning_agent(state: GraphState) -> GraphState:
    print("\n[Planning Agent] Parsing user constraint...")

    prompt = PLANNING_PROMPT.format(
        user_constraint=state["user_constraint"]
    )

    response = llm.invoke(prompt)
    raw = response.content.strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    parsed = json.loads(raw)
    print(f"[Planning Agent] Parsed constraints: {parsed}")

    return {
        **state,
        "max_memory_mb":     parsed["max_memory_mb"],
        "max_latency_ms":    parsed["max_latency_ms"],
        "max_accuracy_drop": parsed["max_accuracy_drop"]
    }

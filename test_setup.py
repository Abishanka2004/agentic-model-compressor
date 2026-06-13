import torch
import yaml
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from graph.state import GraphState

load_dotenv()

# Test 1: PyTorch
print("âœ… PyTorch:", torch.__version__)

# Test 2: Config loads
with open("config.yaml") as f:
    config = yaml.safe_load(f)
print("âœ… Config loaded:", config["llm"]["model"])

# Test 3: Groq connection
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)
response = llm.invoke("Reply with just the word READY")
print("âœ… Groq response:", response.content)

# Test 4: State schema
state: GraphState = {
    "model_path": "test",
    "user_constraint": "under 4GB RAM",
    "max_memory_mb": None,
    "max_latency_ms": None,
    "max_accuracy_drop": None,
    "profile_report": None,
    "compression_plan": None,
    "compressed_model": None,
    "compressed_model_path": None,
    "eval_report": None,
    "adversarial_feedback": None,
    "constraints_met": None,
    "iteration_count": 0,
    "final_decision": None
}
print("âœ… State schema OK:", state["user_constraint"])

print("\nðŸŽ‰ Phase 1 Complete â€” all systems go!")

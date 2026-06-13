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

ADVERSARIAL_PROMPT = """
You are a strict ML deployment engineer reviewing a model compression result.
Your job is to critique the result and give precise feedback for the next attempt.

Compression Plan Used:
{plan}

Evaluation Results:
{eval_report}

Constraint Check:
{constraint_details}

Baseline Accuracy: {baseline_accuracy}
Iteration: {iteration} of 4

Write a SHORT, precise critique (2-3 sentences) telling the Strategy Agent:
- What went wrong
- What to try differently next iteration
- Be specific about which constraints failed and by how much

Do not be encouraging. Be direct and critical.
"""

def adversarial_agent(state: GraphState) -> GraphState:
    """
    Reads:  eval_report, constraint_details, compression_plan, iteration_count
    Writes: adversarial_feedback, iteration_count (incremented)
    """
    print("\n[Adversarial Agent] Reviewing results...")

    prompt = ADVERSARIAL_PROMPT.format(
        plan=state["compression_plan"],
        eval_report=json.dumps(state["eval_report"], indent=2),
        constraint_details=json.dumps(state["constraint_details"], indent=2),
        baseline_accuracy=state["baseline_accuracy"],
        iteration=state["iteration_count"] + 1
    )

    response = llm.invoke(prompt)
    feedback = response.content.strip()

    print(f"[Adversarial Agent] Feedback:\n{feedback}")

    return {
        **state,
        "adversarial_feedback": feedback,
        "iteration_count": state["iteration_count"] + 1
    }
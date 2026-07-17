from agent.llm import call_llm
from config import GENERATOR_MODEL

GEN_PROMPT = """Answer the question using ONLY the retrieved content below. If the
content doesn't fully answer it, say what's missing rather than guessing.

Question: {question}

Retrieved content:
{content}

Answer:"""

def generate_node(state):
    content = "\n---\n".join(c["content"] for c in state["chunks"]) or "(nothing retrieved)"
    caveat = ""
    if state["grade_score"] < 0.6:
        caveat = "\n\nNote: retrieved content was graded as low-relevance after retries; treat this answer with caution."

    answer = call_llm(GEN_PROMPT.format(
        question=state["original_query"], content=content), model=GENERATOR_MODEL, max_tokens=500) + caveat

    trace = state.get("trace", [])
    trace.append("[GENERATE] answer produced")
    return {"answer": answer, "trace": trace}
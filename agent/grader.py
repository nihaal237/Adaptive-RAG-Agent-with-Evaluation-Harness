from agent.llm import call_llm, call_llm_json
from config import GRADER_MODEL, GRADE_THRESHOLD, MAX_RETRIES

GRADE_PROMPT = """Question: {query}

Retrieved content:
{content}


Judge ONLY whether this content is topically relevant to the question and directly
addresses it. Do NOT judge whether the content's claims are plausible or consistent
with what you expect to be true — retrieved content may describe events more recent
than your own knowledge, and that is not a sign of an error. Respond ONLY with JSON:
{{"relevant": true|false, "reason": "<one sentence>"}}"""


REWRITE_PROMPT = """The following search query returned insufficient results:
Original query: {query}
Question we're trying to answer: {original}

Rewrite the query to be more likely to retrieve relevant content (different phrasing,
more specific terms, or broader terms if it was too narrow). Respond with ONLY the
rewritten query text."""

def grade_node(state):
    query = state["query"]
    chunks = state["chunks"]
    content = "\n---\n".join(c["content"] for c in chunks) or "(nothing retrieved)"

    parsed = call_llm_json(GRADE_PROMPT.format(query=query, content=content), model=GRADER_MODEL, max_tokens=150)
    relevant = bool(parsed.get("relevant", False))
    reason = parsed.get("reason", "grader output unparseable")

    score = 1.0 if relevant else 0.0
    trace = state.get("trace", [])
    trace.append(f"[GRADE] relevant={relevant} ({reason})")
    return {"grade_score": score, "trace": trace}

def should_retry(state):
    if state["grade_score"] >= GRADE_THRESHOLD:
        return "generate"
    if state["retries"] >= MAX_RETRIES:
        return "generate"
    return "rewrite"

def rewrite_node(state):
    new_query = call_llm(REWRITE_PROMPT.format(
        query=state["query"], original=state["original_query"]), model=GRADER_MODEL, max_tokens=100)

    trace = state.get("trace", [])
    trace.append(f"[REWRITE] '{state['query']}' -> '{new_query}'")

    route = state["route"]
    used_fallback = state.get("used_fallback", False)
    if state["retries"] == 1 and route != "web" and not used_fallback:
        route = "web"
        used_fallback = True
        trace.append("[FALLBACK] switching route to web after repeated grading failure")

    return {
        "query": new_query,
        "retries": state["retries"] + 1,
        "trace": trace,
        "route": route,
        "used_fallback": used_fallback,
    }
from agent.llm import call_llm_json
from config import JUDGE_MODEL

def _judge_call(prompt: str) -> dict:
    result = call_llm_json(prompt, model=JUDGE_MODEL, max_tokens=600)
    # normalize: guarantee "score" and "reason" always exist, regardless of
    # what shape the model actually returned (missing keys, wrong key names, etc.)
    score = result.get("score")
    if score is None:
        return {"score": 0.0, "reason": f"judge output missing 'score' key: {result}"}
    try:
        score = float(score)
    except (TypeError, ValueError):
        return {"score": 0.0, "reason": f"judge 'score' not numeric: {result}"}
    reason = result.get("reason", "no reason provided")
    return {"score": score, "reason": reason}

ROUTING_JUDGE_PROMPT = """A routing system chose to send this query to source "{actual_route}".
The correct source (per domain expert) is "{gold_route}".

Query: {query}

Score 1 if actual_route == gold_route, 0 otherwise.
Respond ONLY with JSON: {{"score": 0 or 1, "reason": "<one sentence>"}}"""

def judge_routing(case, result):
    prompt = ROUTING_JUDGE_PROMPT.format(
        actual_route=result["route"], gold_route=case["gold_route"], query=case["query"])
    return _judge_call(prompt)

FAITHFULNESS_JUDGE_PROMPT = """Given the retrieved content and the generated answer, judge
whether every factual claim in the answer is actually supported by the retrieved content.

Retrieved content:
{content}

Answer:
{answer}

Score from 0.0 (unsupported claims) to 1.0 (fully grounded).
Respond ONLY with JSON: {{"score": <float 0-1>, "reason": "<one sentence>"}}"""

def judge_faithfulness(case, result):
    content = "\n---\n".join(c["content"] for c in result["chunks"])
    prompt = FAITHFULNESS_JUDGE_PROMPT.format(content=content, answer=result["answer"])
    return _judge_call(prompt)

COMPLETENESS_JUDGE_PROMPT = """Question: {query}

Answer given: {answer}

Does this answer fully address what was asked, without major omissions? Score 0.0
(doesn't address the question) to 1.0 (fully complete).
Respond ONLY with JSON: {{"score": <float 0-1>, "reason": "<one sentence>"}}"""

def judge_completeness(case, result):
    prompt = COMPLETENESS_JUDGE_PROMPT.format(query=case["query"], answer=result["answer"])
    return _judge_call(prompt)

def run_all_judges(case, result):
    return {
        "routing": judge_routing(case, result),
        "faithfulness": judge_faithfulness(case, result),
        "completeness": judge_completeness(case, result),
    }
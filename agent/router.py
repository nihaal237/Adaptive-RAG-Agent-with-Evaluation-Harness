from agent.llm import call_llm_json
from config import ROUTER_MODEL

ROUTER_PROMPT = """You route a user question to the correct data source.

Sources:
- "sql": questions about specific customers, orders, amounts, statuses, dates — anything answerable by querying a relational database of customers/orders.
- "docs": questions about product specs, policies (returns, warranty, shipping), account setup — internal knowledge-base content.
- "web": anything requiring current/external information not in our internal data (news, competitor info, general knowledge, prices outside our catalog).

Respond ONLY with JSON: {{"route": "sql"|"docs"|"web", "reasoning": "<one sentence>"}}

Question: {query}"""

def route_query(state):
    query = state["query"]
    parsed = call_llm_json(ROUTER_PROMPT.format(query=query), model=ROUTER_MODEL)
    route = parsed.get("route", "docs")
    reasoning = parsed.get("reasoning", "fallback: router output unparseable")

    trace = state.get("trace", [])
    trace.append(f"[ROUTER] -> {route} ({reasoning})")
    return {"route": route, "trace": trace}
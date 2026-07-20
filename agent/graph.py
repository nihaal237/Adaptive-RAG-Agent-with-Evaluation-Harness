from langgraph.graph import StateGraph, END
from agent.state import AgentState
from agent.router import route_query
from agent.retrievers import retrieve_node
from agent.grader import grade_node, should_retry, rewrite_node
from agent.generator import generate_node

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("router", route_query)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade", grade_node)
    g.add_node("rewrite", rewrite_node)
    g.add_node("generate", generate_node)

    g.set_entry_point("router")
    g.add_edge("router", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", should_retry, {"generate": "generate", "rewrite": "rewrite"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", END)

    return g.compile()

def run_agent(query: str) -> dict:
    graph = build_graph()
    init_state = {
        "query": query,
        "original_query": query,
        "route": "unknown",
        "chunks": [],
        "grade_score": 0.0,
        "retries": 0,
        "answer": "",
        "trace": [],
        "used_fallback": False,
    }
    return graph.invoke(init_state)
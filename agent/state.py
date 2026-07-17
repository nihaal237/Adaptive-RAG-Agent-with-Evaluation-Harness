from typing import TypedDict, List, Literal

class RetrievedChunk(TypedDict):
    content: str
    source: str
    metadata: dict

class AgentState(TypedDict):
    query: str
    original_query: str
    route: Literal["sql", "docs", "web", "unknown"]
    chunks: List[RetrievedChunk]
    grade_score: float
    retries: int
    answer: str
    trace: List[str]
    used_fallback: bool
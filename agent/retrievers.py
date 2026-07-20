import sqlite3
from agent.llm import call_llm
from tavily import TavilyClient
import chromadb
from chromadb.utils import embedding_functions
from config import ROUTER_MODEL, SQLITE_PATH, CHROMA_PATH, CHROMA_COLLECTION, TAVILY_API_KEY

SQL_SCHEMA_HINT = """
Tables:
customers(id, name, region, signup_date)
orders(id, customer_id, product, amount, order_date, status)
"""

def sql_retriever(query: str):
    prompt = f"""Given this schema:
{SQL_SCHEMA_HINT}
Write ONE read-only SQLite query that answers: "{query}"
Respond with ONLY the SQL, no explanation, no markdown fences."""
    sql = call_llm(prompt, model=ROUTER_MODEL, max_tokens=300)
    sql = sql.strip("`").replace("sql\n", "").strip()

    if not sql.lower().lstrip().startswith("select"):
        return [{"content": "Query rejected: non-SELECT statement.", "source": "sql", "metadata": {}}]

    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(sql).fetchall()
        content = "\n".join(str(dict(r)) for r in rows) or "No rows returned."
    except Exception as e:
        content = f"SQL error: {e}"
    conn.close()
    return [{"content": content, "source": "sql", "metadata": {"query": sql}}]

_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
_client = chromadb.PersistentClient(path=CHROMA_PATH)

def doc_retriever(query: str, k: int = 4):
    coll = _client.get_collection(CHROMA_COLLECTION, embedding_function=_ef)
    res = coll.query(query_texts=[query], n_results=k)
    chunks = []
    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        chunks.append({"content": doc, "source": "docs", "metadata": meta})
    return chunks

_tavily = TavilyClient(api_key=TAVILY_API_KEY)

def web_retriever(query: str, k: int = 4):
    try:
        res = _tavily.search(query=query, max_results=k)
        results = res.get("results", [])
    except Exception as e:
        return [{"content": f"Web search temporarily unavailable ({e}). Answer based on other context if available.",
                  "source": "web", "metadata": {}}]

    if not results:
        return [{"content": "Web search returned no results for this query.", "source": "web", "metadata": {}}]

    chunks = []
    for r in results:
        chunks.append({
            "content": f"{r.get('title','')}: {r.get('content','')}",
            "source": "web",
            "metadata": {"url": r.get("url", "")},
        })
    return chunks

RETRIEVERS = {"sql": sql_retriever, "docs": doc_retriever, "web": web_retriever}

def retrieve_node(state):
    route = state["route"]
    fn = RETRIEVERS.get(route, doc_retriever)
    chunks = fn(state["query"])
    trace = state.get("trace", [])
    trace.append(f"[RETRIEVE:{route}] {len(chunks)} chunks")
    return {"chunks": chunks, "trace": trace}
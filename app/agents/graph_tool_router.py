"""
graph_tool_router.py
---------------------
LangGraph workflow that decides whether to call:
- weather agent
- news agent
- semantic search

FLOW:
START → classify → (weather | news | search) → END
"""

from typing import TypedDict, Literal,List
from langgraph.graph import StateGraph, START, END

from app.services.llm_service import llm_service
from app.services.agent_services import weather_agent, news_agent
from app.services.embedding_service import embedding_service
from app.services.vector_service import vector_store
from app.services.session_memory import load_memory,save_memory


# ---------------------------------------------------------
# STATE STRUCTURE
# ---------------------------------------------------------
class RouterState(TypedDict):
    query: str
    decision: Literal["weather", "news", "search"]
    memory: List[dict]
    result: str


def load_memory_node(state: RouterState) -> RouterState:
    history = load_memory(state["session_id"])
    return {**state, "memory": history}


# ---------------------------------------------------------
# NODE 1 — CLASSIFIER (LLM chooses which tool to run)
# ---------------------------------------------------------
def classify_node(state: RouterState) -> RouterState:
    """Use LLM to classify user query as weather/news/search."""

    question = state["query"]

    prompt = f"""
Classify the user's intent into EXACTLY one of the following categories:

1. "weather"  - if asking about temperature, climate, weather, forecast.
2. "news"     - if asking for recent news, headlines, updates.
3. "search"   - if asking for explanation, concept, factual info or document retrieval.

Respond with ONLY ONE WORD: weather, news, or search.

User question:
{question}
"""

    decision = llm_service.generate(prompt).strip().lower()

    # Fallback safety
    if decision not in ["weather", "news", "search"]:
        decision = "search"

    return {
        "query": question,
        "decision": decision,
        "result": ""
    }


# ---------------------------------------------------------
# NODE 2A — WEATHER TOOL
# ---------------------------------------------------------
def weather_node(state: RouterState) -> RouterState:
    output = weather_agent(state["query"])
    return {**state, "result": str(output)}


# ---------------------------------------------------------
# NODE 2B — NEWS TOOL
# ---------------------------------------------------------
def news_node(state: RouterState) -> RouterState:
    output = news_agent(state["query"])
    return {**state, "result": str(output)}


# ---------------------------------------------------------
# NODE 2C — SEMANTIC SEARCH TOOL
# ---------------------------------------------------------
def search_node(state: RouterState) -> RouterState:
    query = state["query"]
    emb = embedding_service.embed_text(query)
    chunks = vector_store.query(query, emb, top_k=4)

    texts = [c["text"] for c in chunks]
    result = "\n\n".join(texts) if texts else "No relevant documents found."

    return {**state, "result": result}

# ---------------------------------------------------------
# NODE 3 — Save Memory
# ---------------------------------------------------------
def save_memory_node(state: RouterState) -> RouterState:
    session_id = state["session_id"]

    new_entry_user = {"role": "user", "text": state["query"]}
    new_entry_ai = {"role": "assistant", "text": state["result"]}

    updated = state["memory"] + [new_entry_user, new_entry_ai]

    save_memory(session_id, updated)

    return {**state, "memory": updated}


# ---------------------------------------------------------
# BUILD THE GRAPH
# ---------------------------------------------------------
def build_tool_router_graph():
    graph = StateGraph(RouterState)

    # Add nodes
    graph.add_node("classify", classify_node)
    graph.add_node("weather", weather_node)
    graph.add_node("news", news_node)
    graph.add_node("search", search_node)

    # Flow: START → classify
    graph.add_edge(START, "classify")

    # Conditional routing based on LLM classification
    graph.add_conditional_edges(
        "classify",
        lambda state: state["decision"],
        {
            "weather": "weather",
            "news": "news",
            "search": "search",
        }
    )

    # End nodes
    graph.add_edge("weather", END)
    graph.add_edge("news", END)
    graph.add_edge("search", END)

    return graph.compile()

"""
tools.py
---------
LangChain Tools that the agent can call.
These wrap:
- Weather agent
- News agent
- RAG retriever
"""

from langchain.tools import tool
from app.services.agent_services import weather_agent, news_agent
from app.services.embedding_service import embedding_service
from app.services.vector_service import vector_store


@tool("weather")
def weather_lookup(city: str) -> str:
    """Get real-time weather for a city."""
    return str(weather_agent(city))


@tool("news")
def news_lookup(topic: str) -> str:
    """Get latest news headlines for a topic."""
    return str(news_agent(topic))


@tool("semantic-search")
def semantic_search(query: str) -> str:
    """Perform RAG vector search and return relevant context."""
    q_emb = embedding_service.embed_text(query)
    results = vector_store.query(query_text=query, query_embedding=q_emb, top_k=4)
    texts = [r["text"] for r in results]
    return "\n\n".join(texts) if texts else "No relevant documents found."

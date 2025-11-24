"""
chat.py
--------
Conversational RAG endpoint with session-based memory.

Flow:
1. Track conversation history per session_id
2. Embed user message → retrieve top-k chunks
3. Build conversational RAG prompt (history + context)
4. Generate response via LLM (Ollama)
5. Save assistant reply into memory
"""

import logging
from fastapi import APIRouter, HTTPException, Query

from app.core.config import settings
from app.services.embedding_service import embedding_service
from app.services.vector_service import vector_store
from app.services.rag_service import build_rag_prompt
from app.services.llm_service import llm_service

from app.models.schemas import QueryResponse, RetrievedChunk

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["Chat"])


# ---------------------------------------------------------
# Simple in-memory session store
# In production, replace with Redis
# ---------------------------------------------------------
SESSION_MEMORY = {}   # { session_id: [ {"role": "user/assistant", "text": "..."} ] }


def get_session_history(session_id: str):
    """Return existing session history or create new."""
    return SESSION_MEMORY.setdefault(session_id, [])


def add_to_session(session_id: str, role: str, text: str):
    SESSION_MEMORY.setdefault(session_id, []).append({"role": role, "text": text})


# ---------------------------------------------------------
# Chat Endpoint
# ---------------------------------------------------------
@router.post("/", response_model=QueryResponse)
async def chat(
    session_id: str = Query(..., description="Unique chat session ID"),
    message: str = Query(..., description="User message"),
    top_k: int = Query(settings.TOP_K, description="Number of retrieved chunks")
):
    """
    Conversational RAG:
    - Uses session memory
    - Retrieves relevant chunks
    - Builds conversational prompt with memory + context
    """

    try:
        logger.info(f"💬 Chat message (session={session_id}): {message}")

        # Restore session memory
        history = get_session_history(session_id)

        # Save the new user message to memory
        add_to_session(session_id, "user", message)

        # ---------------------------------------------------------
        # 1. Embed query
        # ---------------------------------------------------------
        query_vector = embedding_service.embed_text(message)
        if not query_vector:
            raise HTTPException(500, "Failed to generate query embeddings.")

        # ---------------------------------------------------------
        # 2. Retrieve chunks
        # ---------------------------------------------------------
        retrieved = vector_store.query(
            query_text=message,
            query_embedding=query_vector,
            top_k=top_k
        )

        # If empty, respond anyway
        if not retrieved:
            answer = "I don't have relevant information in the documents for that."
            add_to_session(session_id, "assistant", answer)
            return QueryResponse(
                query=message,
                answer=answer,
                retrieved_chunks=0,
                results=[]
            )

        # ---------------------------------------------------------
        # 3. Build conversational RAG prompt
        # ---------------------------------------------------------
        prompt = build_conversational_prompt(message, history, retrieved)

        # ---------------------------------------------------------
        # 4. Generate answer via LLM
        # ---------------------------------------------------------
        answer = llm_service.generate(prompt)

        # Save assistant reply to memory
        add_to_session(session_id, "assistant", answer)

        # Format chunks
        retrieved_models = [RetrievedChunk(**chunk) for chunk in retrieved]

        return QueryResponse(
            query=message,
            answer=answer,
            retrieved_chunks=len(retrieved_models),
            results=retrieved_models
        )

    except Exception as e:
        logger.exception("❌ Chat RAG error")
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------
# Helper: Conversational RAG Prompt
# ---------------------------------------------------------
def build_conversational_prompt(message: str, history, retrieved_chunks):
    """
    Combine:
    - memory history
    - retrieved chunk context
    - latest user message
    """

    # Format history
    formatted_history = ""
    for turn in history:
        formatted_history += f"{turn['role'].upper()}: {turn['text']}\n"

    # Format context using rag_service helper
    context_prompt = build_rag_prompt(message, retrieved_chunks)

    # Final combined prompt
    full_prompt = f"""
You are a helpful conversational AI assistant with memory and access to retrieved context.

================ HISTORY ================
{formatted_history}

=============== CONTEXT ================
(This is retrieved from documents. Use only if relevant.)
{context_prompt}

=============== USER MESSAGE =============
{message}

=============== ANSWER ==================
Provide a helpful, conversational response.
"""

    return full_prompt.strip()

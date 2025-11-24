"""
query.py
---------
RAG Query endpoint:
1. Embed user question
2. Retrieve top-k relevant chunks
3. Build context prompt
4. Query LLM (Ollama)
5. Return final answer + retrieved chunks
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

router = APIRouter(prefix="/query", tags=["Query"])

@router.post("/", response_model=QueryResponse)
async def rag_query(
    question: str = Query(..., description="User question for the RAG system"),
    top_k: int = Query(settings.TOP_K, description="Number of retrieved chunks")
):
    """
    Perform similarity search + LLM generation.
    """
    try:
        logger.info(f"🔍 Query received: '{question}' (top_k={top_k})")

        # ---------------------------------------------------------
        # 1. Embed query
        # ---------------------------------------------------------
        query_vector = embedding_service.embed_text(question)
        if not query_vector:
            raise HTTPException(500, "Failed to generate query embeddings.")

        # ---------------------------------------------------------
        # 2. Retrieve similar chunks
        # ---------------------------------------------------------
        retrieved = vector_store.query(
            query_text=question,
            query_embedding=query_vector,
            top_k=top_k
        )

        if not retrieved:
            logger.warning("⚠️ No matching chunks returned by vector search.")
            return QueryResponse(
                query=question,
                answer="No relevant information found.",
                retrieved_chunks=0,
                results=[]
            )
                # ---------------------------------------------------------
        # 3. Build final prompt (context + question)
        # ---------------------------------------------------------
        prompt = build_rag_prompt(question, retrieved)

        # ---------------------------------------------------------
        # 4. Generate LLM answer (Ollama)
        # ---------------------------------------------------------
        answer = llm_service.generate(prompt)

        # ---------------------------------------------------------
        # Format retrieved chunks for response
        # ---------------------------------------------------------
        result_models = [RetrievedChunk(**chunk) for chunk in retrieved]

        return QueryResponse(
            query=question,
            answer=answer,
            retrieved_chunks=len(result_models),
            results=result_models
        )
    except Exception as e:
        logger.exception("❌ Error during RAG query.")
        raise HTTPException(status_code=500, detail=str(e))
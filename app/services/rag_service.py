"""
rag_service.py
----------------
Handles RAG prompt construction:
- Formats retrieved chunks
- Avoids prompt injection
- Builds final prompt used by LLM
"""

import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# Public API
# ---------------------------------------------------------
def build_rag_prompt(question: str, retrieved_chunks: List[Dict]) -> str:
    """
    Construct the RAG prompt using retrieved document chunks.
    Expected format:
        - Context section with chunk text
        - User question at the bottom
    """

    logger.info("🧩 Building RAG prompt using retrieved chunks...")

    context_blocks = []

    for chunk in retrieved_chunks:
        safe_text = sanitize_text(chunk["text"])
        block = f"<chunk id={chunk['chunk_id']} doc={chunk['doc_id']}>\n{safe_text}\n</chunk>"
        context_blocks.append(block)

    context_section = "\n\n".join(context_blocks)

    prompt = f"""
You are a helpful AI assistant with access to relevant information from documents.
Use ONLY the context provided below to answer the question.
If the answer is not in the context, reply: "I don't have enough information to answer that."

====================== CONTEXT ======================
{context_section}

====================== QUESTION =====================
{question}

====================== ANSWER =======================
Provide a concise and accurate response based on the context.
"""

    return prompt.strip()


# ---------------------------------------------------------
# Sanitization Helpers
# ---------------------------------------------------------
def sanitize_text(text: str) -> str:
    """
    Removes harmful characters, markdown injection, and excessive whitespace.
    """
    if not text:
        return ""

    # Prevent prompt injection via """ or ``` or HTML tags
    text = text.replace("```", "`").replace('"""', '"')
    text = text.replace("<", "&lt;").replace(">", "&gt;")

    # Remove weird whitespace
    return " ".join(text.split())

"""
service for generating embedding for a single query and multiple chunks.
- embed_text(text)
- embed_chunks(chunks: List[Dict])
"""

import logging
from typing import List, Dict, Optional

from sentence_transformers import SentenceTransformer
from app.core.config import settings

logger=logging.getLogger(__name__)

class EmbeddingService:
    def __init__(self):
        """
        Load SentenceTransformer embedding model.
        Only loads once
        """
        model_name=(settings.EMBEDDING_MODEL_PATH if settings.EMBEDDING_MODEL_PATH 
                    else settings.EMBEDDING_MODEL)
        
        logger.info(f"Loading SentenceTransformer model: {model_name} model")
        try:
            self.model=SentenceTransformer(model_name)
            logger.info("✅Embedding model loaded successfully.")
        except Exception as e:
            logger.exception("❌ Failed to load embedding model: {e}")
            raise RuntimeError(f"Unable to load embedding model: {e}")
        

def embed_text(self, text:str)->List[float]:
    """
    Embed a single string into a vector"""
    try:
        vector=self.model.encode(text,convert_to_numpy=True).tolist()
        return vector
    except Exception as e:
        logger.error(f"❌ Failed to embed text: {e}")
        return []

def embed_chunks(self, chunks: List[Dict]) -> List[List[float]]:
    """
    Embed list of chunks.
    """
    texts=[chunk["text"] for chunk in chunks]

    try:
        logger.info(f" Generating Embeddings for {len(texts)} chunks...")
        embeddings=self.model.encode(texts,convert_to_numpy=True)
        return embeddings.tolist()
    except Exception as e:
        logger.error(f"❌ Failed to embed chunks: {e}")
        return []
    

embedding_service=EmbeddingService()
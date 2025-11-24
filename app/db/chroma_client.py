"""
chroma_client.py
----------------
Creates and exposes a singleton ChromaDB client.
Ensures persistence directory is loaded from environment variables.
Uses the NEW ChromaDB PersistentClient API (2024+).
"""

import logging
from pathlib import Path
import chromadb

from app.core.config import settings

logger = logging.getLogger(__name__)


class ChromaClientSingleton:
    _client = None

    @classmethod
    def get_client(cls):
        """
        Returns a singleton ChromaDB client instance.
        Initializes PersistentClient using the modern API.
        """
        if cls._client is None:
            logger.info("🔧 Initializing ChromaDB client...")

            # Persistence directory (from .env)
            persist_dir = Path(settings.CHROMA_DB_DIR)
            persist_dir.mkdir(parents=True, exist_ok=True)

            try:
                # ✔ Correct modern Chroma client
                cls._client = chromadb.PersistentClient(
                    path=str(persist_dir)
                )

                logger.info(f"✅ ChromaDB client initialized at {persist_dir.resolve()}")

            except Exception as e:
                logger.exception("❌ Failed to initialize ChromaDB client.")
                raise RuntimeError(f"ChromaDB initialization failed: {e}")

        return cls._client


def get_chroma_client():
    """Helper for importing elsewhere."""
    return ChromaClientSingleton.get_client()

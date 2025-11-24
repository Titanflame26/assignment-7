"""
llm_service.py
----------------
Handles LLM generation using local Ollama models.
Works with llama3 (or any Ollama model) for RAG final answers.
"""

import logging
import httpx
from app.core.config import settings

logger = logging.getLogger(__name__)


class LLMService:
    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        self.model = settings.OLLAMA_MODEL

        logger.info(f"🤖 LLM Service initialized using Ollama model: {self.model}")

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------
    def generate(self, prompt: str) -> str:
        """
        Generate a completion using the configured Ollama model.
        Blocking, non-streaming response.
        """

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }

        try:
            logger.info("📨 Sending request to Ollama LLM...")
            response = httpx.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=60  # seconds
            )

            if response.status_code != 200:
                logger.error(f"❌ Ollama error: {response.text}")
                raise RuntimeError(f"Ollama returned error: {response.text}")

            data = response.json()
            answer = data.get("response", "").strip()

            if not answer:
                logger.warning("⚠️ Ollama returned empty response.")

            return answer

        except Exception as e:
            logger.exception("❌ Failed to generate LLM response.")
            raise RuntimeError(f"LLM generation failed: {e}")

    # ---------------------------------------------------------
    # Optional: Streaming Version
    # ---------------------------------------------------------
    async def generate_stream(self, prompt: str):
        """
        Async generator for streaming LLM responses token by token.
        """

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True
        }

        try:
            logger.info("📨 Streaming request to Ollama...")
            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/api/generate",
                    json=payload
                ) as stream:

                    async for line in stream.aiter_lines():
                        if not line.strip():
                            continue

                        try:
                            item = httpx.Response(200, content=line).json()
                            token = item.get("response", "")
                            if token:
                                yield token
                        except Exception:
                            continue

        except Exception as e:
            logger.exception("❌ Streaming LLM generation failed.")
            raise RuntimeError(f"Streaming generation failed: {e}")


# Singleton instance
llm_service = LLMService()

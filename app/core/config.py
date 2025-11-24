import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / '.env')

class Settings:
    """Application configuration settings loaded from environment variables."""

    #--App Info---
    APP_NAME: str = os.getenv('APP_NAME', 'RAG-Assistant')
    ENVIRONMENT: str = os.getenv('ENVIRONMENT', 'development')
    HOST: str = os.getenv('HOST', "0.0.0.0")
    PORT: int = int(os.getenv('PORT', 8000))

    #--Embeddings---
    EMBEDDING_MODEL: str = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
    EMBEDDING_MODEL_PATH: str | None = os.getenv('EMBEDDING_MODEL_PATH') or None

    #---LLM / Ollama---
    OLLAMA_BASE_URL: str = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
    OLLAMA_MODEL: str = os.getenv('OLLAMA_MODEL', 'llama3')

    #--ChromaDB---
    CHROMA_DB_DIR: Path = Path(os.getenv('CHROMA_DB_DIR', './data/chroma'))
    CHROMA_COLLECTION: str = os.getenv('CHROMA_COLLECTION', 'rag_documents')

    #--RAG Settings--
    CHUNK_SIZE: int = int(os.getenv('CHUNK_SIZE', '1000'))
    CHUNK_OVERLAP: int = int(os.getenv('CHUNK_OVERLAP', '200'))
    TOP_K: int = int(os.getenv('TOP_K', '4'))
    
    #--External Tools--
    WEATHER_API_KEY: str | None = os.getenv('WEATHER_API_KEY') or None
    NEWS_API_KEY: str | None = os.getenv('NEWS_API_KEY') or None

    #--logging--
    LOG_LEVEL: str = os.getenv('LOG_LEVEL', 'INFO')

settings=Settings()
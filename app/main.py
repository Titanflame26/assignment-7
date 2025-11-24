"""
main.py
--------
Application entrypoint for FastAPI.
Loads routers, logging, and startup events.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.logging import configure_logging
from app.core.config import settings
from app.api.v1.upload import router as upload_router
from app.api.v1.query import router as query_router
from app.api.v1.chat import router as chat_router
from app.api.v1.documents import router as documents_router
from app.api.v1.agents import router as agents_router


# ---------------------------------------------------------
# Initialize Logging
# ---------------------------------------------------------
configure_logging()


# ---------------------------------------------------------
# Create FastAPI app
# ---------------------------------------------------------
app = FastAPI(
    title=settings.APP_NAME,
    description="Production-ready RAG + Agents + LangGraph API",
    version="1.0.0",
)


# ---------------------------------------------------------
# CORS (Optional)
# ---------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # change for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Routers
# ---------------------------------------------------------
app.include_router(upload_router, prefix="/api/v1")
app.include_router(query_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(documents_router, prefix="/api/v1")
app.include_router(agents_router, prefix="/api/v1")





# ---------------------------------------------------------
# Root Endpoint
# ---------------------------------------------------------
@app.get("/")
def root():
    return {
        "message": "RAG + Agents + LangGraph API is running",
        "routes": [
            "/api/v1/upload",
            "/api/v1/query",
            "/api/v1/chat",
            "/api/v1/documents",
            "/api/v1/agents/run"
        ]
    }

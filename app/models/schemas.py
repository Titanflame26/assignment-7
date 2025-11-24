"""
schemas.py
-----------
Pydantic models for API request and response validation.
"""

from typing import List, Optional
from pydantic import BaseModel


# ---------------------------------------------------------
# Upload Response
# ---------------------------------------------------------
class UploadResponse(BaseModel):
    filename: str
    extension: str
    total_chunks: int
    embedding_dimension: int
    document_id: str
    message: str


# ---------------------------------------------------------
# Retrieved Chunk Schema
# ---------------------------------------------------------
class RetrievedChunk(BaseModel):
    text: str
    score: float
    doc_id: str
    chunk_id: int
    source: Optional[str] = None


# ---------------------------------------------------------
# Query Response
# ---------------------------------------------------------
class QueryResponse(BaseModel):
    query: str
    answer: str
    retrieved_chunks: int
    results: List[RetrievedChunk]


# ---------------------------------------------------------
# Document Listing
# ---------------------------------------------------------
class DocumentInfo(BaseModel):
    doc_id: str
    source: str
    chunks: int


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]


# ---------------------------------------------------------
# Document Delete Response
# ---------------------------------------------------------
class DocumentDeleteResponse(BaseModel):
    message: str


class AgentResponse(BaseModel):
    agent: str
    query: str
    result: dict | str


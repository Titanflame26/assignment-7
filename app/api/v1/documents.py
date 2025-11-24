"""
documents.py
-------------
Routes for listing and deleting documents stored in ChromaDB.
"""

import logging
from fastapi import APIRouter, HTTPException

from app.services.vector_service import vector_store
from app.models.schemas import DocumentListResponse, DocumentInfo, DocumentDeleteResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])


# ---------------------------------------------------------
# List Documents
# ---------------------------------------------------------
@router.get("/", response_model=DocumentListResponse)
async def list_documents():
    """
    Return all unique documents stored in ChromaDB.
    """
    try:
        docs = vector_store.list_documents()

        return DocumentListResponse(
            documents=[DocumentInfo(**doc) for doc in docs]
        )

    except Exception as e:
        logger.exception("❌ Failed to list documents.")
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------
# Delete Document
# ---------------------------------------------------------
@router.delete("/{doc_id}", response_model=DocumentDeleteResponse)
async def delete_document(doc_id: str):
    """
    Delete document and all its associated chunks from ChromaDB.
    """
    try:
        success = vector_store.delete_document(doc_id)

        if not success:
            raise HTTPException(
                status_code=404,
                detail=f"No document found with ID '{doc_id}'."
            )

        return DocumentDeleteResponse(
            message=f"Document '{doc_id}' deleted successfully."
        )

    except HTTPException:
        raise

    except Exception as e:
        logger.exception("❌ Failed to delete document.")
        raise HTTPException(status_code=500, detail=str(e))

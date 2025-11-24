"""
Upload API

Handles:
1. File upload
2. Text extraction
3. Chunking
4. Embedding chunks
5. Storing embedded chunks in ChromaDB
"""

import os
import tempfile
import logging
from fastapi import APIRouter, UploadFile, File, HTTPException

from app.services.file_readers import extract_text_from_file
from app.services.docs_service import process_document_chunks
from app.services.embedding_service import embedding_service
from app.services.vector_service import vector_store
from app.models.schemas import UploadResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/upload", tags=["Upload"])

@router.post("/", response_model=UploadResponse)
async def upload_document(file: UploadFile=File(...)):
    """
    Upload a document(PDF, TXT, DOCX), extract text, chunk it, embed it, store in chromadb
    """
    filename=file.filename
    logger.info(f"Received upload request for file: {filename}")
    ext=os.path.splitext(filename)[1].lower()
    allowed={".pdf",".txt",".docx"}
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'. Allowed: {allowed}",)
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            path=os.path.join(tmpdir, filename)
            content = await file.read()
            with open(path, "wb") as f:
                f.write(content)

            logger.info(f"Uploaded file saved temporarily:{filename}")

            #Extract text
            text=extract_text_from_file(path)
            if not text.strip():
                raise HTTPException(400, "Could not extract readable text from document.")
            
            #chunking pipeline
            chunks=process_document_chunks(text)

            if not chunks:
                raise HTTPException(400,"Failed to cread chunks")
            
            logger.info(f"created {len(chunks)} for document:{filename}")

            #embeddings
            vectors = embedding_service.embed_chunks(chunks)

            logging.info(f"Generated embeddings for {len(vectors)} chunks")

            #store in Chromadb

            doc_id = vector_store.add_document(source=filename,
                                               chunks=chunks,
                                               embeddings=vectors)
            logger.info(f"stored document {filename} in ChromaDB with ID={doc_id}")

            return UploadResponse(
                filename=filename,
                extension=ext,
                total_chunks=len(chunks),
                embedding_dimension=len(vectors[0]),
                document_id=doc_id,
                message="File processed and indexed successfully"
            )
    except Exception as e:
        logger.exception(" error during file upload")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
"""
docs_service.py

Handles:
1.Text chunking
2.Chunking using RecursiveCharacterTextSplitter
3. Metadata generation
"""

import re
import uuid
import logging
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.config import settings
logger=logging.getLogger(__name__)

# Public API

def process_document_chunks(text: str)-> List[Dict]:
    """
    Clean text,chunk it and attach metadata.
    Returns a list of dictonaries:{"text":...,"chunk_id": ..., "doc_id":...}
    """
    cleaned = clean_text(text)
    chunks=chunk_text(cleaned)

    if not chunks:
        logger.warning("XX No chunks were created")
        return []
    
    doc_id = str(uuid.uuid4())

    logger.info(f" Created {len(chunks)} chunks for doc_id={doc_id}")

    return [
        {
            "text": chunk,
            "chunk_id": idx,
            "doc_id": doc_id,
        }
        for idx,chunk in enumerate(chunks)
    ]

#Text cleaning

def clean_text(text: str)-> str:
    """
    Basic text cleaning:
    - remove extra spaces
    - normalize line breaks
     - remove non-printable characters
     """
    
    if not text:
        return ""
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove weird non-printable chars
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7F]", " ", text)

    return text.strip()

def chunk_text(text:str)-> List[str]:
    """
    chunk text using RecursiveCharacterTextSplitter.
    Uses settings from config"""
    
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", "",". "],
    )

    chunks=splitter.split_text(text)

    logger.info(f"Chunked text into {len(chunks)} chunks")
    return chunks
    
    
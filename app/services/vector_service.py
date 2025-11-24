"""
vector_service.py

------------

Wrapper arounf chromadb for:
- storing documents(embedded chunks)
- stroing metadata
- Quering top-k similar chunks
- Listing indexed documents
- Deleting a document and rebuilding collection
"""

import uuid
import logging
from typing import List, Dict

import chromadb
from chromadb.config import Settings
from app.core.config import settings
from app.db.chroma_client import get_chroma_client

logger=logging.getLogger(__name__)

class VectorService:
    def __init__(self):
        """
        Initialize ChromaDB client +collection.
        """
        self.client=get_chroma_client()
        self.collection= self.client.get_or_create_collection(
        name=settings.CHROMA_COLLECTION,
        metadata={"hnsw:space":"cosine"}
        )
        logger.info(
        f"✅ ChromaDB collection ready: '{settings.CHROMA_COLLECTION}'"
        f"(dir: {settings.CHROMA_DB_DIR})"
        )

    def add_document(self, source: str, chunks: List[Dict], embeddings: List[List[float]]) -> str:
        """
        Add a new document to ChromaDB.

        Args:
            source: filename or source string
            chunks: list of dicts containing {text, chunk_id, doc_id}
            embeddings: vector list aligned with chunks
        Returns:
            document_id (str)
        """
        if not chunks or not embeddings:
            raise ValueError("Chunks or embeddings cannot be empty")
        
        doc_id=chunks[0]["doc_id"]
        logger.info(f"📝Storing document {source} with doc_id={doc_id}")

        ids=[f"{doc_id}_{c['chunk_id']}" for c in chunks]

        metadatas=[
            {
                "doc_id": c["doc_id"],
                "chunk_id": c["chunk_id"],
                "source": source,
            }
            for c in chunks
        ]

        texts=[c["text"] for c in chunks]

        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            logger.info(f"✅ Added {len(chunks)} chunks to ChromaDB(doc_id)")
            self.client.persist()
            return doc_id
        except Exception as e:
            logger.exception("❌ Failed to add document to ChromaDB.")
            raise RuntimeError(e)
        
    def query(self, query_text: str, query_embedding: List[float], top_k: int) -> List[Dict]:
        """
        Query ChromaDB using embedding.

        Returns list of:
        {
            "text": ...,
            "score": ...,
            "doc_id": ...,
            "chunk_id": ...
        }
        """

        try:
            res = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )

            results = []

            for i in range(len(res["ids"][0])):
                metadata = res["metadatas"][0][i]
                results.append(
                    {
                        "text": res["documents"][0][i],
                        "score": res["distances"][0][i],
                        "doc_id": metadata["doc_id"],
                        "chunk_id": metadata["chunk_id"],
                        "source": metadata.get("source"),
                    }
                )

            logger.info(f"🔍 Retrieved {len(results)} results from ChromaDB.")
            return results

        except Exception as e:
            logger.exception("❌ ChromaDB query failed.")
            raise RuntimeError(e)

   #List Documents
    def list_documents(self)-> List[Dict]:
        """Return list of unique documents stored in collection"""

        try:
            all_metas=self.collection.get()["metadatas"]
            docs={}

            for meta in all_metas:
                doc_id = meta["doc_id"]
                docs.setdefault(
                    doc_id,
                    {"doc_id":doc_id,"source": meta["source"], "chunks": 0}
                )
                docs[doc_id]["chunks"] +=1
            return list(docs.values())
        except Exception as e:
            logger.error("❌ Failed to list documents.")
            return []
    #Delete Document + Rebuild

    def delete_document(self, doc_id: str) -> bool:
        """
        Delete all chunks belonging to a document.
        """

        try:
            # find IDs belonging to doc
            data = self.collection.get()
            ids_to_delete = [
                id_
                for id_, meta in zip(data["ids"], data["metadatas"])
                if meta["doc_id"] == doc_id
            ]

            if not ids_to_delete:
                logger.warning(f"⚠️ No chunks found for doc_id={doc_id}")
                return False

            self.collection.delete(ids=ids_to_delete)
            self.client.persist()

            logger.info(
                f"🗑️ Deleted doc_id={doc_id} ({len(ids_to_delete)} chunks removed)"
            )

            return True

        except Exception as e:
            logger.exception("❌ Failed to delete document.")
            raise RuntimeError(e)

vector_store=VectorService()
        


        

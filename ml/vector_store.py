"""
ChromaDB vector store for message embeddings.

Provides persistence and similarity search for ingested messages.
"""

from typing import Any, cast

import chromadb
from chromadb.config import Settings as ChromaSettings

from core.config import config
from core.logger import logger


class VectorStore:
    """
    Wrapper around ChromaDB for storing and searching message embeddings.
    """

    def __init__(self) -> None:
        self._client: Any | None = None
        self._collection: Any | None = None
        self._persist_dir = config.vector_store.persist_dir
        self._collection_name = config.vector_store.collection_name

    def _get_client(self) -> Any:
        """Lazy load ChromaDB client."""
        if self._client is None:
            logger.info("Initializing ChromaDB...", persist_dir=self._persist_dir)
            try:
                self._client = chromadb.PersistentClient(
                    path=self._persist_dir, settings=ChromaSettings(allow_reset=True)
                )
            except Exception as e:
                logger.error("Failed to initialize ChromaDB", error=str(e))
                raise
        return self._client

    def _get_collection(self) -> Any:
        """Lazy load or create collection."""
        if self._collection is None:
            client = self._get_client()
            try:
                self._collection = client.get_or_create_collection(
                    name=self._collection_name,
                    metadata={"hnsw:space": "cosine"},  # Use cosine similarity
                )
                logger.debug("ChromaDB collection initialized", name=self._collection_name)
            except Exception as e:
                logger.error(
                    "Failed to get/create collection", name=self._collection_name, error=str(e)
                )
                raise
        return self._collection

    def add_message(
        self,
        message_id: str,
        content: str,
        embedding: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Add a message to the vector store.

        Args:
            message_id: Unique identifier for the message
            content: Original text content
            embedding: Vector embedding
            metadata: Additional metadata (e.g., source, timestamp)
        """
        try:
            collection = self._get_collection()

            # Add created_at to metadata for time filtering
            from datetime import datetime

            if metadata is None:
                metadata = {}
            if "created_at" not in metadata:
                metadata["created_at"] = datetime.utcnow().timestamp()

            # ChromaDB doesn't accept None values in metadata
            # Convert None to empty string or remove None values
            clean_metadata: dict[str, str | int | float | bool] | None = None
            if metadata:
                clean_metadata = {}
                for key, value in metadata.items():
                    if value is None:
                        clean_metadata[key] = ""  # Convert None to empty string
                    elif isinstance(value, (str, int, float, bool)):
                        clean_metadata[key] = value
                    else:
                        # Convert other types to string
                        clean_metadata[key] = str(value)

            collection.add(
                ids=[message_id],
                embeddings=[embedding],
                documents=[content],
                metadatas=[clean_metadata] if clean_metadata else None,
            )
            logger.debug("Message added to vector store", id=message_id)
        except Exception as e:
            logger.error(
                "Failed to add message to vector store",
                id=message_id,
                error=str(e),
                error_type=type(e).__name__,
            )

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Perform similarity search.

        Args:
            query_embedding: Embedding vector to search with
            n_results: Number of results to return
            where: Metadata filter

        Returns:
            Dictionary with results (ids, distances, metadatas, documents)
        """
        try:
            collection = self._get_collection()
            results = collection.query(
                query_embeddings=[query_embedding], n_results=n_results, where=where
            )
            return cast(dict[str, Any], results)
        except Exception as e:
            logger.error("Similarity search failed", error=str(e))
            return {"ids": [[]], "distances": [[]], "metadatas": [[]], "documents": [[]]}

    def get_embeddings_by_ids(self, message_ids: list[str]) -> dict[str, list[float]]:
        """
        Retrieve stored embeddings for message IDs from vector store.

        Args:
            message_ids: List of message identifiers

        Returns:
            Dictionary mapping message_id to normalized embedding vector
        """
        if not message_ids:
            return {}
        try:
            collection = self._get_collection()
            results = collection.get(ids=message_ids, include=["embeddings"])
            embeddings = results.get("embeddings") if results else None
            ids = results.get("ids") if results else None
            if not ids or embeddings is None or len(embeddings) == 0:
                return {}
            ret: dict[str, list[float]] = {}
            for msg_id, emb in zip(ids, embeddings):
                if emb is not None:
                    ret[msg_id] = [float(x) for x in emb]
            return ret
        except Exception as e:
            logger.warning("Failed to retrieve embeddings from vector store", error=str(e))
            return {}


# Global singleton instance
vector_store = VectorStore()

__all__ = ["VectorStore", "vector_store"]

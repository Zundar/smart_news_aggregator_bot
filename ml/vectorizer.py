"""
Text vectorizer with lazy loading.

The sentence-transformers model is NOT loaded at import time.
It loads only on first call to get_embedding(), improving startup speed.

Usage:
    from ml.vectorizer import vectorizer

    # Model loads here (first call)
    embedding = vectorizer.get_embedding("Some text")

    # Subsequent calls use cached model
    batch = vectorizer.get_embeddings(["text1", "text2"])
"""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from core.config import config
from core.exceptions import VectorizerError
from core.logger import logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class TextVectorizer:
    """
    Lazy-loading text vectorizer using sentence-transformers.

    The model is loaded only on first use to avoid slow startup times.
    All returned vectors are L2-normalized for efficient cosine similarity
    computation via dot product.
    """

    def __init__(self, model_name: str | None = None) -> None:
        """
        Initialize vectorizer configuration.

        Args:
            model_name: Optional model override (defaults to config)
        """
        self._model_name = model_name or config.vector_store.embeddings.model
        self._revision = config.vector_store.embeddings.revision if not model_name else None
        self._model: SentenceTransformer | None = None
        self._dimension = config.vector_store.embeddings.dimension

    @property
    def model(self) -> "SentenceTransformer":
        """
        Lazy-load the sentence-transformers model.

        Returns:
            Loaded SentenceTransformer model

        Raises:
            VectorizerError: If model loading fails
        """
        if self._model is None:
            try:
                import time

                start_time = time.perf_counter()
                logger.info(
                    f"Loading embedding model ({self._model_name})...", model=self._model_name
                )
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(
                    self._model_name,
                    revision=self._revision,
                    local_files_only=config.models.local_files_only,
                )

                # Calculate metrics
                load_time = time.perf_counter() - start_time
                model_size = sum(p.numel() * p.element_size() for p in self._model.parameters())
                size_mb = model_size / (1024 * 1024)

                logger.info(
                    f"Embedding model loaded: {self._model_name}",
                    model=self._model_name,
                    version="unknown",  # SentenceTransformers doesn't expose strict versioning per model instance easily
                    dimension=self._dimension,
                    load_time_seconds=round(load_time, 3),
                    size_mb=round(size_mb, 2),
                )
            except Exception as e:
                logger.error("Failed to load embedding model", error=str(e))
                raise VectorizerError(
                    message="Failed to load embedding model",
                    details={"model": self._model_name, "error": str(e)},
                ) from e
        return self._model

    @property
    def dimension(self) -> int:
        """Return embedding dimension."""
        return self._dimension

    def _normalize(self, vectors: NDArray[np.float32]) -> NDArray[np.float32]:
        """
        L2-normalize vectors for cosine similarity via dot product.

        Args:
            vectors: Input vectors (1D or 2D array)

        Returns:
            L2-normalized vectors
        """
        if vectors.ndim == 1:
            norm = np.linalg.norm(vectors)
            result = vectors / norm if norm > 0 else vectors
            return np.asarray(result, dtype=np.float32)
        else:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            # Avoid division by zero
            norms = np.where(norms > 0, norms, 1)
            result = vectors / norms
            return np.asarray(result, dtype=np.float32)

    def get_embedding(self, text: str, normalize: bool = True) -> NDArray[np.float32]:
        """
        Get embedding vector for a single text.

        Args:
            text: Input text to vectorize
            normalize: Whether to L2-normalize the output (default True)

        Returns:
            Embedding vector as numpy array

        Raises:
            VectorizerError: If encoding fails
        """
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding")
            # Return zero vector for empty text
            return np.zeros(self._dimension, dtype=np.float32)

        try:
            embedding = self.model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
            )
            embedding_array: NDArray[np.float32] = np.asarray(embedding, dtype=np.float32)
            return embedding_array
        except Exception as e:
            logger.error("Embedding generation failed", text_len=len(text), error=str(e))
            raise VectorizerError(
                message="Failed to generate embedding",
                details={"text_length": len(text), "error": str(e)},
            ) from e

    def get_embeddings(
        self,
        texts: list[str],
        normalize: bool = True,
        batch_size: int = 32,
    ) -> NDArray[np.float32]:
        """
        Get embedding vectors for multiple texts.

        Args:
            texts: List of texts to vectorize
            normalize: Whether to L2-normalize outputs (default True)
            batch_size: Batch size for encoding

        Returns:
            2D array of embeddings (n_texts x dimension)

        Raises:
            VectorizerError: If encoding fails
        """
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)

        # Handle empty strings
        processed_texts = [t if t and t.strip() else "" for t in texts]

        try:
            embeddings = self.model.encode(
                processed_texts,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                batch_size=batch_size,
                show_progress_bar=False,
            )
            embeddings_array: NDArray[np.float32] = np.asarray(embeddings, dtype=np.float32)
            return embeddings_array
        except Exception as e:
            logger.error("Batch embedding generation failed", count=len(texts), error=str(e))
            raise VectorizerError(
                message="Failed to generate batch embeddings",
                details={"count": len(texts), "error": str(e)},
            ) from e

    def is_loaded(self) -> bool:
        """Check if model is already loaded."""
        return self._model is not None


# Module-level singleton instance
# Model loads lazily on first use of get_embedding()
vectorizer = TextVectorizer()

__all__ = ["TextVectorizer", "vectorizer"]

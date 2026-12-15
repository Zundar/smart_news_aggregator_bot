"""
Recommendation system service.

Provides content recommendations based on user preference vectors.
Uses cosine similarity (via dot product on normalized vectors) for matching.

No aiogram/pyrogram imports allowed here - pure business logic.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from core.config import config
from core.exceptions import RecommendationError
from core.logger import logger
from ml.vectorizer import vectorizer


@dataclass
class RecommendationScore:
    """Score for a single recommendation."""

    content_id: str
    similarity: float
    matched_preference_idx: int


@dataclass
class InterestBreakdown:
    """Interest components for one content item."""

    positive: float
    negative: float
    final: float

    @property
    def category(self) -> str:
        return RecommendationService.get_match_category(self.final)

    @property
    def emoji(self) -> str:
        return RecommendationService.get_match_emoji(self.final)

    def format_display(self) -> str:
        return f"{self.emoji} {self.final:+.2f} · 👍{self.positive:.2f} / 👎{self.negative:.2f}"


class RecommendationService:
    """
    Service for content recommendations.

    Uses pre-computed user preference vectors (stored in User.cached_preferences)
    and computes similarity with content embeddings.

    Note: All vectors are assumed to be L2-normalized.
    Cosine similarity = dot product for normalized vectors.
    """

    def __init__(
        self,
        similarity_threshold: float | None = None,
        max_user_vectors: int | None = None,
        max_user_avoidances: int | None = None,
        positive_top_k: int | None = None,
        negative_top_k: int | None = None,
        negative_penalty_weight: float | None = None,
    ):
        """
        Initialize recommendation service.

        Args:
            similarity_threshold: Minimum similarity for recommendations
            max_user_vectors: Maximum preference vectors per user
        """
        interest_params = config.recommendations.interest
        default_max_avoidances = int(interest_params.max_user_avoidances)
        default_positive_top_k = int(interest_params.positive_top_k)
        default_negative_top_k = int(interest_params.negative_top_k)
        default_negative_penalty_weight = float(interest_params.negative_penalty_weight)

        self.similarity_threshold = (
            config.recommendations.similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )
        self.max_user_vectors = (
            config.recommendations.max_user_vectors
            if max_user_vectors is None
            else max_user_vectors
        )
        self.max_user_avoidances = (
            default_max_avoidances if max_user_avoidances is None else max_user_avoidances
        )
        self.positive_top_k = default_positive_top_k if positive_top_k is None else positive_top_k
        self.negative_top_k = default_negative_top_k if negative_top_k is None else negative_top_k
        self.negative_penalty_weight = (
            default_negative_penalty_weight
            if negative_penalty_weight is None
            else negative_penalty_weight
        )
        logger.info(
            "RecommendationService initialized",
            similarity_threshold=self.similarity_threshold,
            max_user_vectors=self.max_user_vectors,
            max_user_avoidances=self.max_user_avoidances,
            positive_top_k=self.positive_top_k,
            negative_top_k=self.negative_top_k,
            negative_penalty_weight=self.negative_penalty_weight,
        )

    def _compute_similarities(
        self,
        content_vector: NDArray[np.float32],
        user_vectors: list[list[float]],
    ) -> NDArray[np.float32]:
        """
        Compute cosine similarities between one content vector and many user vectors.

        Assumes vectors are already normalized.
        """
        user_matrix = np.array(user_vectors, dtype=np.float32)
        if content_vector.ndim > 1:
            content_vector = content_vector.flatten()

        similarities: NDArray[np.float32] = np.dot(user_matrix, content_vector)
        return similarities

    def compute_top_k_mean_similarity(
        self,
        content_vector: NDArray[np.float32],
        user_vectors: list[list[float]],
        top_k: int,
    ) -> float:
        """
        Compute mean similarity of top-k nearest vectors.

        This is less noisy than pure max similarity.
        """
        if not user_vectors:
            return 0.0

        try:
            similarities = self._compute_similarities(content_vector, user_vectors)
            k = max(1, min(top_k, similarities.size))
            top_values = np.partition(similarities, -k)[-k:]
            return float(np.mean(top_values))
        except Exception as e:
            logger.error("Top-k similarity computation failed", error=str(e), top_k=top_k)
            raise RecommendationError(
                message="Failed to compute top-k similarity",
                details={"error": str(e), "top_k": top_k},
            ) from e

    def compute_max_similarity(
        self,
        content_vector: NDArray[np.float32],
        user_vectors: list[list[float]],
    ) -> tuple[float, int]:
        """
        Compute maximum cosine similarity between content and user preferences.

        Since all vectors are normalized (L2 norm = 1),
        cosine similarity = dot product.

        Args:
            content_vector: Normalized content embedding
            user_vectors: List of normalized user preference vectors

        Returns:
            Tuple of (max_similarity, index of best matching preference)

        Raises:
            RecommendationError: If computation fails
        """
        if not user_vectors:
            return 0.0, -1

        try:
            similarities = self._compute_similarities(content_vector, user_vectors)

            # Find max
            max_idx = int(np.argmax(similarities))
            max_sim = float(similarities[max_idx])

            return max_sim, max_idx

        except Exception as e:
            logger.error("Similarity computation failed", error=str(e))
            raise RecommendationError(
                message="Failed to compute similarity",
                details={"error": str(e)},
            ) from e

    @staticmethod
    def _match_band(score: float) -> tuple[str, str]:
        """
        Return (emoji, category_label) for a symmetric match score.

        Categories:
            +0.60 .. +1.00   🔥 Strong match
            +0.30 .. +0.60   🟢 Match
            -0.30 .. +0.30   ⚪ Neutral / mixed
            -0.60 .. -0.30   🟠 Not interesting
            -1.00 .. -0.60   🔴 Strong dislike
        """
        if score >= 0.60:
            return "🔥", "🔥 Strong match"
        if score >= 0.30:
            return "🟢", "🟢 Match"
        if score >= -0.30:
            return "⚪", "⚪ Neutral / mixed"
        if score >= -0.60:
            return "🟠", "🟠 Not interesting"
        return "🔴", "🔴 Strong dislike"

    @classmethod
    def get_match_category(cls, score: float) -> str:
        """Categorize symmetric match score."""
        return cls._match_band(score)[1]

    @classmethod
    def get_match_emoji(cls, score: float) -> str:
        """Get category emoji for score."""
        return cls._match_band(score)[0]

    @staticmethod
    def format_match_display(score: InterestBreakdown | None) -> str:
        """Format match display string: '🟢 +0.42 · 👍0.76 / 👎0.34' or '—'."""
        if score is None:
            return "—"
        return score.format_display()

    def compute_interest_score(
        self,
        content_vector: NDArray[np.float32],
        user_vectors: list[list[float]],
        avoidance_vectors: list[list[float]] | None = None,
    ) -> InterestBreakdown:
        """
        Compute final interest score from positive and negative profiles.

        Symmetric match: match = positive - (negative_penalty_weight * negative)
        where:
          positive = max(0.0, mean(top-3 positive similarities)) ∈ [0, 1]
          negative = max(0.0, mean(top-2 negative similarities)) ∈ [0, 1]
          negative_penalty_weight = 1.0 (default)
          final ∈ [-1, 1]
        """
        raw_positive = self.compute_top_k_mean_similarity(
            content_vector=content_vector,
            user_vectors=user_vectors,
            top_k=self.positive_top_k,
        )
        raw_negative = self.compute_top_k_mean_similarity(
            content_vector=content_vector,
            user_vectors=avoidance_vectors or [],
            top_k=self.negative_top_k,
        )
        positive = max(0.0, float(raw_positive))
        negative = max(0.0, float(raw_negative))
        final = positive - (self.negative_penalty_weight * negative)
        return InterestBreakdown(positive=positive, negative=negative, final=final)

    def should_recommend(
        self,
        content_vector: NDArray[np.float32],
        user_vectors: list[list[float]],
        avoidance_vectors: list[list[float]] | None = None,
    ) -> tuple[bool, float]:
        """
        Determine if content should be recommended to user.

        Args:
            content_vector: Normalized content embedding
            user_vectors: User's preference vectors from cached_preferences
            avoidance_vectors: User's negative vectors from cached_avoidances

        Returns:
            Tuple of (should_recommend, final_interest_score)
        """
        if not user_vectors and not (avoidance_vectors or []):
            # No profile yet - recommend everything (cold start)
            logger.debug("Cold start - no user preferences")
            return True, 0.0

        score = self.compute_interest_score(
            content_vector=content_vector,
            user_vectors=user_vectors,
            avoidance_vectors=avoidance_vectors,
        )
        should_rec = score.final >= self.similarity_threshold

        logger.debug(
            "Recommendation decision",
            positive_similarity=round(score.positive, 3),
            negative_similarity=round(score.negative, 3),
            final_score=round(score.final, 3),
            threshold=self.similarity_threshold,
            penalty_weight=self.negative_penalty_weight,
            recommend=should_rec,
        )

        return should_rec, score.final

    def get_content_embedding(self, content: str) -> NDArray[np.float32]:
        """
        Get normalized embedding for content.

        Wrapper around vectorizer for convenience.

        Args:
            content: Text content

        Returns:
            Normalized embedding vector
        """
        return vectorizer.get_embedding(content, normalize=True)

    def update_user_preferences(
        self,
        current_preferences: list[list[float]],
        new_vector: NDArray[np.float32] | list[float],
    ) -> list[list[float]]:
        """
        Update user preference vectors with new interaction.

        Implements a simple FIFO strategy: if max vectors reached,
        remove oldest and add new.

        Args:
            current_preferences: Current preference vectors
            new_vector: New preference vector to add

        Returns:
            Updated preference list (capped at max_user_vectors)
        """
        # Convert numpy to list if needed
        if isinstance(new_vector, np.ndarray):
            new_vector_list: list[float] = new_vector.tolist()
        else:
            new_vector_list = new_vector

        # Ensure it's normalized (should already be, but double-check)
        vec_array = np.array(new_vector_list, dtype=np.float32)
        norm = np.linalg.norm(vec_array)
        if norm > 0:
            vec_array = vec_array / norm
            new_vector_list = vec_array.tolist()

        # Add new vector
        updated = current_preferences.copy()
        updated.append(new_vector_list)

        # Trim if exceeded max
        if len(updated) > self.max_user_vectors:
            # FIFO: remove oldest
            updated = updated[-self.max_user_vectors :]
            logger.debug(
                "Trimmed user preferences",
                new_count=len(updated),
                max=self.max_user_vectors,
            )

        return updated

    def rank_content(
        self,
        content_vectors: list[tuple[str, NDArray[np.float32]]],
        user_vectors: list[list[float]],
        top_k: int = 10,
    ) -> list[RecommendationScore]:
        """
        Rank multiple content items by relevance to user.

        Args:
            content_vectors: List of (content_id, embedding) tuples
            user_vectors: User's preference vectors
            top_k: Number of top results to return

        Returns:
            Sorted list of RecommendationScore (highest first)
        """
        if not content_vectors:
            return []

        if not user_vectors:
            # Cold start - return all with zero similarity
            return [
                RecommendationScore(
                    content_id=cid,
                    similarity=0.0,
                    matched_preference_idx=-1,
                )
                for cid, _ in content_vectors[:top_k]
            ]

        scores: list[RecommendationScore] = []

        for content_id, content_vec in content_vectors:
            try:
                max_sim, best_idx = self.compute_max_similarity(content_vec, user_vectors)
                scores.append(
                    RecommendationScore(
                        content_id=content_id,
                        similarity=max_sim,
                        matched_preference_idx=best_idx,
                    )
                )
            except Exception as e:
                logger.warning("Ranking failed for content", content_id=content_id, error=str(e))
                continue

        # Sort by similarity descending
        scores.sort(key=lambda x: x.similarity, reverse=True)

        return scores[:top_k]


__all__ = ["RecommendationService", "RecommendationScore", "InterestBreakdown"]

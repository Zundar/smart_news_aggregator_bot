"""
User service for managing user profiles and preferences.

Handles:
- User registration/retrieval
- Preference vector storage (for RecSys)
- Like/dislike tracking
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import config
from core.logger import logger
from database.models import Source, Subscription, User
from database.session import get_session
from ml.vectorizer import vectorizer
from services.utils import normalize_analysis_text

if TYPE_CHECKING:
    from services.sources import SourceInfo


@dataclass
class UserProfile:
    """User profile information."""

    id: int
    user_id: int
    username: str | None
    is_active: bool
    preference_count: int
    likes_count: int
    dislikes_count: int
    filter_non_russian: bool


class PreferenceStats(TypedDict):
    total_vectors: int
    total_avoidances: int
    total_likes: int
    vectors_sample: list[list[float]]
    avoidances_sample: list[list[float]]
    has_preferences: bool


class UserService:
    """Service for managing user profiles and preferences."""

    def __init__(self, max_vectors: int | None = None, max_avoidances: int | None = None):
        """
        Initialize user service.

        Args:
            max_vectors: Maximum preference vectors per user
            max_avoidances: Maximum avoidance vectors per user
        """
        interest_params = config.recommendations.interest
        default_max_avoidances = int(interest_params.max_user_avoidances)
        self.max_vectors = max_vectors or config.recommendations.max_user_vectors
        self.max_avoidances = default_max_avoidances if max_avoidances is None else max_avoidances
        self.avoidance_duplicate_threshold = float(interest_params.avoidance_duplicate_threshold)
        self.preference_duplicate_threshold = float(interest_params.preference_duplicate_threshold)

    @staticmethod
    def _update_vector_profile(
        existing_vectors: list[list[float]],
        new_vector: list[float],
        max_capacity: int,
        duplicate_threshold: float,
    ) -> tuple[list[list[float]], bool, bool]:
        """
        Update a vector profile with duplicate suppression and FIFO trimming.

        Args:
            existing_vectors: List of existing sanitized vectors
            new_vector: New normalized vector
            max_capacity: Maximum number of vectors to retain
            duplicate_threshold: Cosine similarity threshold to consider vectors duplicate

        Returns:
            Tuple of (updated_vectors, added_new, refreshed_existing)
        """
        vectors = list(existing_vectors)
        if vectors:
            existing_matrix = np.array(vectors, dtype=np.float32)
            new_vec = np.array(new_vector, dtype=np.float32)
            similarities = np.dot(existing_matrix, new_vec)
            best_idx = int(np.argmax(similarities))
            best_sim = float(similarities[best_idx])

            if best_sim >= duplicate_threshold:
                refreshed = vectors.pop(best_idx)
                vectors.append(refreshed)
                return vectors, False, True

        vectors.append(new_vector)
        if len(vectors) > max_capacity:
            vectors = vectors[-max_capacity:]

        return vectors, True, False

    @staticmethod
    def _sanitize_vectors(
        vectors: list[Any], expected_dimension: int
    ) -> tuple[list[list[float]], int]:
        """
        Keep only vectors with expected dimensionality and numeric values.

        Returns:
            Tuple of (sanitized_vectors, dropped_count)
        """
        sanitized: list[list[float]] = []
        dropped = 0

        for raw_vector in vectors:
            if not isinstance(raw_vector, list) or len(raw_vector) != expected_dimension:
                dropped += 1
                continue
            try:
                sanitized.append([float(value) for value in raw_vector])
            except (TypeError, ValueError):
                dropped += 1

        return sanitized, dropped

    async def get_or_create_user(
        self,
        user_id: int,
        username: str | None = None,
    ) -> User:
        """
        Get existing user or create new one.

        Args:
            user_id: Telegram user ID
            username: Telegram username (optional)

        Returns:
            User model instance
        """
        async with get_session() as session:
            stmt = select(User).where(User.user_id == user_id)
            result = await session.execute(stmt)
            user = result.scalar_one_or_none()

            if user:
                # Update username if changed
                if username and user.username != username:
                    user.username = username
                    await session.flush()
                return user

            # Create new user
            user = User(
                user_id=user_id,
                username=username,
                is_active=True,
                cached_preferences=[],
                cached_avoidances=[],
            )
            session.add(user)
            await session.flush()

            logger.info("New user created", user_id=user_id, username=username)
            return user

    async def get_user_preferences(self, user_id: int) -> list[list[float]]:
        """
        Get user's preference vectors.

        Args:
            user_id: Telegram user ID

        Returns:
            List of normalized embedding vectors
        """
        async with get_session() as session:
            stmt = select(User.cached_preferences).where(User.user_id == user_id)
            result = await session.execute(stmt)
            prefs = result.scalar_one_or_none()
            raw_prefs = list(prefs or [])
            sanitized, dropped = self._sanitize_vectors(
                raw_prefs, config.vector_store.embeddings.dimension
            )
            if dropped:
                logger.warning(
                    "Dropped stale preference vectors with incompatible dimension",
                    user_id=user_id,
                    dropped=dropped,
                    expected_dimension=config.vector_store.embeddings.dimension,
                )
            return sanitized

    async def get_user_avoidances(self, user_id: int) -> list[list[float]]:
        """
        Get user's negative preference vectors.

        Args:
            user_id: Telegram user ID

        Returns:
            List of normalized negative embedding vectors
        """
        async with get_session() as session:
            stmt = select(User.cached_avoidances).where(User.user_id == user_id)
            result = await session.execute(stmt)
            avoidances = result.scalar_one_or_none()
            raw_avoidances = list(avoidances or [])
            sanitized, dropped = self._sanitize_vectors(
                raw_avoidances, config.vector_store.embeddings.dimension
            )
            if dropped:
                logger.warning(
                    "Dropped stale avoidance vectors with incompatible dimension",
                    user_id=user_id,
                    dropped=dropped,
                    expected_dimension=config.vector_store.embeddings.dimension,
                )
            return sanitized

    async def add_preference(
        self,
        user_id: int,
        content: str,
        is_positive: bool = True,
        session: AsyncSession | None = None,
    ) -> tuple[int, bool, bool]:
        """
        Add content preference to user profile in a single atomic transaction.

        Generates embedding from content and adds to user's preference vectors.
        Positive preferences (likes) are weighted higher.

        Args:
            user_id: Telegram user ID
            content: Content text to vectorize
            is_positive: True for like, False for dislike
            session: Optional existing database session

        Returns:
            Tuple of (likes_count, added_new, refreshed_existing)
        """
        # For dislikes, we could store negative or just not store
        # For now, only store positive preferences (likes)
        if not is_positive:
            logger.debug("Dislike recorded but not stored in preferences", user_id=user_id)
            if session:
                stmt = select(User).where(User.user_id == user_id)
                user = (await session.execute(stmt)).scalar_one_or_none()
                return (
                    (user.likes_count if user and user.likes_count is not None else 0),
                    False,
                    False,
                )
            return await self._get_likes_count(user_id), False, False

        # Check minimum length BEFORE generating embedding (optimization)
        clean_text = normalize_analysis_text(content or "")
        content_len = len(clean_text)
        if content_len < config.recommendations.min_preference_length:
            logger.info(
                "Preference skipped: content too short for training",
                user_id=user_id,
                length=content_len,
                min_required=config.recommendations.min_preference_length,
            )
            if session:
                stmt = select(User).where(User.user_id == user_id)
                user = (await session.execute(stmt)).scalar_one_or_none()
                return (
                    (user.likes_count if user and user.likes_count is not None else 0),
                    False,
                    False,
                )
            return await self._get_likes_count(user_id), False, False

        # Generate embedding only if content is long enough
        embedding = vectorizer.get_embedding(clean_text, normalize=True)

        if session:
            return await self._add_preference_with_session(user_id, embedding, session)

        async with get_session() as new_session:
            return await self._add_preference_with_session(user_id, embedding, new_session)

    async def _add_preference_with_session(
        self,
        user_id: int,
        embedding: NDArray[np.float32] | list[float],
        session: AsyncSession,
    ) -> tuple[int, bool, bool]:
        """Internal helper to add preference vector and increment likes count in ONE transaction."""
        if isinstance(embedding, np.ndarray):
            vector_list = embedding.astype(np.float32).tolist()
        else:
            vector_list = embedding

        vec_array = np.array(vector_list, dtype=np.float32)
        norm = np.linalg.norm(vec_array)
        if norm > 0:
            vec_array = vec_array / norm
            vector_list = vec_array.tolist()

        _, added_new, refreshed_existing = await self._add_preference_vector_with_session(
            user_id, vector_list, session
        )
        await self._increment_likes_count_with_session(user_id, session)

        stmt = select(User).where(User.user_id == user_id)
        user = (await session.execute(stmt)).scalar_one_or_none()
        likes_count = user.likes_count if user and user.likes_count is not None else 0

        return likes_count, added_new, refreshed_existing

    async def add_avoidance(
        self,
        user_id: int,
        content: str,
    ) -> tuple[int, bool, bool]:
        """
        Add content to user negative profile.

        Args:
            user_id: Telegram user ID
            content: Content text to vectorize

        Returns:
            Tuple of (avoidances_count, embedding_added, refreshed_existing)
        """
        clean_text = normalize_analysis_text(content or "")
        content_len = len(clean_text)
        if content_len < config.recommendations.min_preference_length:
            logger.info(
                "Avoidance skipped: content too short for training",
                user_id=user_id,
                length=content_len,
                min_required=config.recommendations.min_preference_length,
            )
            return len(await self.get_user_avoidances(user_id)), False, False

        embedding = vectorizer.get_embedding(clean_text, normalize=True)
        return await self.add_avoidance_vector(user_id, embedding)

    async def add_preference_vector(
        self,
        user_id: int,
        vector: NDArray[np.float32] | list[float],
        session: AsyncSession | None = None,
    ) -> tuple[int, bool, bool]:
        """
        Add preference vector directly to user profile.

        Uses duplicate suppression: if new vector is too similar to an existing
        preference vector, the existing one is moved to the end (freshness update).

        Args:
            user_id: Telegram user ID
            vector: Normalized embedding vector
            session: Optional existing database session

        Returns:
            Tuple of (total_preferences, added_new, refreshed_existing)
        """
        if isinstance(vector, np.ndarray):
            vector_list: list[float] = vector.astype(np.float32).tolist()
        else:
            vector_list = vector

        vec_array = np.array(vector_list, dtype=np.float32)
        norm = np.linalg.norm(vec_array)
        if norm > 0:
            vec_array = vec_array / norm
            vector_list = vec_array.tolist()

        if session:
            return await self._add_preference_vector_with_session(user_id, vector_list, session)

        async with get_session() as session:
            return await self._add_preference_vector_with_session(user_id, vector_list, session)

    async def add_avoidance_vector(
        self,
        user_id: int,
        vector: NDArray[np.float32] | list[float],
        session: AsyncSession | None = None,
    ) -> tuple[int, bool, bool]:
        """
        Add negative preference vector directly to user profile.

        Uses duplicate suppression: if new vector is too similar to an existing
        negative vector, the existing one is moved to the end (freshness update).

        Args:
            user_id: Telegram user ID
            vector: Normalized embedding vector
            session: Optional existing database session

        Returns:
            Tuple of (total_avoidances, added_new, refreshed_existing)
        """
        if isinstance(vector, np.ndarray):
            vector_list: list[float] = vector.astype(np.float32).tolist()
        else:
            vector_list = vector

        vec_array = np.array(vector_list, dtype=np.float32)
        norm = np.linalg.norm(vec_array)
        if norm > 0:
            vec_array = vec_array / norm
            vector_list = vec_array.tolist()

        if session:
            return await self._add_avoidance_vector_with_session(user_id, vector_list, session)

        async with get_session() as session:
            return await self._add_avoidance_vector_with_session(user_id, vector_list, session)

    async def _add_avoidance_vector_with_session(
        self, user_id: int, vector: list[float], session: AsyncSession
    ) -> tuple[int, bool, bool]:
        """Internal helper to add negative vector using a provided session."""
        stmt = select(User).where(User.user_id == user_id)
        result = await session.execute(stmt)
        user = result.scalar_one_or_none()

        if not user:
            user = User(
                user_id=user_id,
                is_active=True,
                cached_preferences=[],
                cached_avoidances=[vector],
            )
            session.add(user)
            await session.flush()
            return 1, True, False

        avoidances_raw = list(user.cached_avoidances or [])
        avoidances, dropped = self._sanitize_vectors(avoidances_raw, len(vector))
        if dropped:
            logger.info(
                "Removed legacy avoidance vectors before update",
                user_id=user_id,
                dropped=dropped,
                expected_dimension=len(vector),
            )

        updated_avoidances, added_new, refreshed_existing = self._update_vector_profile(
            existing_vectors=avoidances,
            new_vector=vector,
            max_capacity=self.max_avoidances,
            duplicate_threshold=self.avoidance_duplicate_threshold,
        )

        user.cached_avoidances = list(updated_avoidances)
        await session.flush()

        if refreshed_existing:
            logger.debug(
                "Avoidance refreshed (duplicate detected)",
                user_id=user_id,
                total_avoidances=len(updated_avoidances),
            )
        else:
            logger.debug(
                "Avoidance added",
                user_id=user_id,
                total_avoidances=len(updated_avoidances),
            )

        return len(updated_avoidances), added_new, refreshed_existing

    async def _add_preference_vector_with_session(
        self, user_id: int, vector: list[float], session: AsyncSession
    ) -> tuple[int, bool, bool]:
        """Internal helper to add preference vector using a provided session."""
        stmt = select(User).where(User.user_id == user_id)
        result = await session.execute(stmt)
        user = result.scalar_one_or_none()

        if not user:
            user = User(
                user_id=user_id,
                is_active=True,
                cached_preferences=[vector],
                cached_avoidances=[],
            )
            session.add(user)
            await session.flush()
            return 1, True, False

        prefs_raw = list(user.cached_preferences or [])
        prefs, dropped = self._sanitize_vectors(prefs_raw, len(vector))
        if dropped:
            logger.info(
                "Removed legacy preference vectors before update",
                user_id=user_id,
                dropped=dropped,
                expected_dimension=len(vector),
            )

        updated_prefs, added_new, refreshed_existing = self._update_vector_profile(
            existing_vectors=prefs,
            new_vector=vector,
            max_capacity=self.max_vectors,
            duplicate_threshold=self.preference_duplicate_threshold,
        )

        user.cached_preferences = list(updated_prefs)
        await session.flush()

        if refreshed_existing:
            logger.debug(
                "Preference refreshed (duplicate detected)",
                user_id=user_id,
                total_prefs=len(updated_prefs),
            )
        else:
            logger.debug(
                "Preference added",
                user_id=user_id,
                total_prefs=len(updated_prefs),
            )

        return len(updated_prefs), added_new, refreshed_existing

    async def _increment_likes_count(
        self, user_id: int, session: AsyncSession | None = None
    ) -> None:
        """Increment likes count for user."""
        if session:
            await self._increment_likes_count_with_session(user_id, session)
        else:
            async with get_session() as session:
                await self._increment_likes_count_with_session(user_id, session)

    async def _increment_likes_count_with_session(
        self, user_id: int, session: AsyncSession
    ) -> None:
        """Internal helper to increment likes using a provided session."""
        stmt = select(User).where(User.user_id == user_id)
        result = await session.execute(stmt)
        user = result.scalar_one_or_none()

        if user:
            user.likes_count = (user.likes_count or 0) + 1
        else:
            # Create user with 1 like
            user = User(
                user_id=user_id,
                is_active=True,
                likes_count=1,
                cached_preferences=[],
                cached_avoidances=[],
            )
            session.add(user)
        await session.flush()

    async def _get_likes_count(self, user_id: int) -> int:
        """Get likes count for user."""
        async with get_session() as session:
            stmt = select(User).where(User.user_id == user_id)
            result = await session.execute(stmt)
            user = result.scalar_one_or_none()
            return user.likes_count if user and user.likes_count is not None else 0

    async def _get_preference_count(self, user_id: int) -> int:
        """Get count of user preferences."""
        prefs = await self.get_user_preferences(user_id)
        return len(prefs)

    async def set_flood_control(self, user_id: int, until_timestamp: datetime) -> None:
        """Set flood control timeout for user."""
        async with get_session() as session:
            stmt = select(User).where(User.user_id == user_id)
            result = await session.execute(stmt)
            user = result.scalar_one_or_none()

            if user:
                user.flood_control_until = until_timestamp
                await session.commit()
            else:
                # Create user with flood control
                user = User(
                    user_id=user_id,
                    is_active=True,
                    flood_control_until=until_timestamp,
                    cached_preferences=[],
                    cached_avoidances=[],
                )
                session.add(user)
                await session.commit()

    async def is_flood_controlled(self, user_id: int) -> bool:
        """Check if user is currently under flood control."""
        async with get_session() as session:
            stmt = select(User.flood_control_until).where(User.user_id == user_id)
            result = await session.execute(stmt)
            flood_until = result.scalar_one_or_none()

            if flood_until is None:
                return False

            # If flood control time has passed, clear it
            if flood_until < datetime.utcnow():
                await self.clear_flood_control(user_id)
                return False

            return True

    async def clear_flood_control(self, user_id: int) -> None:
        """Clear flood control status for user."""
        async with get_session() as session:
            stmt = select(User).where(User.user_id == user_id)
            result = await session.execute(stmt)
            user = result.scalar_one_or_none()

            if user:
                user.flood_control_until = None
                await session.commit()

    async def get_preferences_stats(self, user_id: int) -> PreferenceStats:
        """
        Get detailed statistics about user preferences.

        Args:
            user_id: Telegram user ID

        Returns:
            Dict with preference statistics
        """
        prefs = await self.get_user_preferences(user_id)
        avoidances = await self.get_user_avoidances(user_id)
        likes_count = await self._get_likes_count(user_id)

        return {
            "total_vectors": len(prefs),
            "total_avoidances": len(avoidances),
            "total_likes": likes_count,
            "vectors_sample": prefs[:3] if prefs else [],  # First 3 vectors for inspection
            "avoidances_sample": avoidances[:3] if avoidances else [],
            "has_preferences": len(prefs) > 0 or len(avoidances) > 0,
        }

    async def get_profile(self, user_id: int) -> UserProfile | None:
        """
        Get user profile with statistics.

        Args:
            user_id: Telegram user ID

        Returns:
            UserProfile or None if not found
        """
        async with get_session() as session:
            stmt = select(User).where(User.user_id == user_id)
            result = await session.execute(stmt)
            user = result.scalar_one_or_none()

            if not user:
                return None

            prefs, _ = self._sanitize_vectors(
                list(user.cached_preferences or []), config.vector_store.embeddings.dimension
            )
            avoidances, _ = self._sanitize_vectors(
                list(user.cached_avoidances or []), config.vector_store.embeddings.dimension
            )

            return UserProfile(
                id=user.id,
                user_id=user.user_id,
                username=user.username,
                is_active=user.is_active,
                preference_count=len(prefs),
                likes_count=user.likes_count,
                dislikes_count=len(avoidances),
                filter_non_russian=user.filter_non_russian,
            )

    async def clear_preferences(self, user_id: int) -> bool:
        """
        Clear all user preferences.

        Args:
            user_id: Telegram user ID

        Returns:
            True if cleared, False if user not found
        """
        async with get_session() as session:
            stmt = (
                update(User)
                .where(User.user_id == user_id)
                .values(cached_preferences=[], cached_avoidances=[])
            )
            result = await session.execute(stmt)
            cleared = int(getattr(result, "rowcount", 0) or 0)

            if cleared > 0:
                logger.info("User preferences cleared", user_id=user_id)
                return True
            return False

    async def set_subscribed(self, user_id: int, subscribed: bool) -> bool:
        """
        Set user subscription status for auto-notifications.

        Args:
            user_id: Telegram user ID
            subscribed: True to enable, False to disable

        Returns:
            True if updated
        """
        # Ensure user exists
        await self.get_or_create_user(user_id)

        async with get_session() as session:
            stmt = update(User).where(User.user_id == user_id).values(is_subscribed=subscribed)
            await session.execute(stmt)

        logger.info("User subscription updated", user_id=user_id, subscribed=subscribed)
        return True

    async def is_subscribed(self, user_id: int) -> bool:
        """Check if user is subscribed to auto-notifications."""
        async with get_session() as session:
            stmt = select(User.is_subscribed).where(User.user_id == user_id)
            result = await session.execute(stmt)
            return result.scalar_one_or_none() or False

    async def get_filter_non_russian(self, user_id: int) -> bool:
        """Get user's language filter preference."""
        async with get_session() as session:
            stmt = select(User.filter_non_russian).where(User.user_id == user_id)
            result = await session.execute(stmt)
            return result.scalar_one_or_none() or False

    async def set_filter_non_russian(self, user_id: int, value: bool) -> bool:
        """Set user's language filter preference."""
        # Ensure user exists
        await self.get_or_create_user(user_id)

        async with get_session() as session:
            stmt = update(User).where(User.user_id == user_id).values(filter_non_russian=value)
            await session.execute(stmt)

        logger.info("User language filter updated", user_id=user_id, enabled=value)
        return True

    async def get_subscribed_users(self) -> list[int]:
        """
        Get list of all user IDs who have at least one subscription.

        Returns:
            List of Telegram user IDs with active subscriptions
        """
        async with get_session() as session:
            stmt = select(User.user_id).join(Subscription).where(User.is_active).distinct()
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def get_active_subscribers(self, source_id: int | None = None) -> list[int]:
        """
        Get list of active subscriber user IDs for a specific source.

        Args:
            source_id: Optional Telegram channel ID to filter by.
                       If None, returns all active subscribers for any source.

        Returns:
            List of Telegram user IDs
        """
        async with get_session() as session:
            now = datetime.utcnow()
            stmt = select(User.user_id).join(Subscription).join(Source)

            stmt = stmt.where(
                User.is_active,
                (User.flood_control_until.is_(None)) | (User.flood_control_until < now),
            )

            if source_id is not None:
                stmt = stmt.where(Source.id == source_id)

            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def subscribe_to_source(
        self, user_id: int, source_info: Source | SourceInfo
    ) -> tuple[bool, str]:
        """
        Subscribe user to a specific source.

        Args:
            user_id: Telegram user ID
            source_info: SourceInfo object with id and title

        Returns:
            Tuple of (success: bool, message: str)
        """
        # Ensure user exists
        await self.get_or_create_user(user_id)

        async with get_session() as session:
            # Get user's internal ID
            user_id_stmt = select(User.id).where(User.user_id == user_id)
            user_id_result = await session.execute(user_id_stmt)
            internal_user_id = user_id_result.scalar_one_or_none()

            if not internal_user_id:
                return False, "Пользователь не найден"

            # Check if already subscribed
            sub_stmt = select(Subscription).where(
                Subscription.user_fk == internal_user_id, Subscription.source_fk == source_info.id
            )
            sub_result = await session.execute(sub_stmt)
            if sub_result.scalar_one_or_none():
                return False, f"Вы уже подписаны на {source_info.title}"

            # Create subscription
            sub = Subscription(user_fk=internal_user_id, source_fk=source_info.id)
            session.add(sub)

            # Also ensure user is marked as subscribed globally
            user_stmt = select(User).where(User.id == internal_user_id)
            user_result = await session.execute(user_stmt)
            user = user_result.scalar_one_or_none()
            if user and not user.is_subscribed:
                user.is_subscribed = True

            await session.flush()

            logger.info("User subscribed to source", user_id=user_id, source=source_info.title)
            return True, f"Успешная подписка на {source_info.title}"

    async def unsubscribe_from_source(self, user_id: int, source_query: str) -> tuple[bool, str]:
        """
        Unsubscribe user from a source by username, title or part of URL.
        """
        from services.sources import SourceService

        source_service = SourceService()
        source = await source_service.get_source_by_username(source_query)

        if not source:
            return False, f"Источник '{source_query}' не найден в системе"

        async with get_session() as session:
            # Get internal user ID
            user_id_stmt = select(User.id).where(User.user_id == user_id)
            user_id_result = await session.execute(user_id_stmt)
            internal_user_id = user_id_result.scalar_one_or_none()

            if not internal_user_id:
                return False, "Пользователь не найден"

            from sqlalchemy import delete

            delete_stmt = delete(Subscription).where(
                Subscription.user_fk == internal_user_id, Subscription.source_fk == source.id
            )
            res = await session.execute(delete_stmt)

            removed = int(getattr(res, "rowcount", 0) or 0)
            if removed > 0:
                logger.info("User unsubscribed", user_id=user_id, source=source_query)
                return True, f"Вы отписались от {source.title}"

            return False, f"Вы не были подписаны на {source.title}"

    async def get_user_subscribed_sources(self, user_id: int) -> list[dict[str, object]]:
        """
        Get full Source objects for all user subscriptions.

        Returns list of Source model instances (detached).
        """
        async with get_session() as session:
            # First get user's internal ID
            user_id_stmt = select(User.id).where(User.user_id == user_id)
            user_id_result = await session.execute(user_id_stmt)
            internal_user_id = user_id_result.scalar_one_or_none()

            if not internal_user_id:
                return []

            # Get full source objects
            sources_stmt = (
                select(Source)
                .join(Subscription, Subscription.source_fk == Source.id)
                .where(Subscription.user_fk == internal_user_id)
            )
            sources_result = await session.execute(sources_stmt)
            sources = sources_result.scalars().all()

            # Return as list of dicts to avoid detached instance issues
            return [
                {
                    "id": s.id,
                    "title": s.title,
                    "username": s.username,
                    "type": s.type,
                    "feed_url": s.feed_url,
                    "is_active": s.is_active,
                }
                for s in sources
            ]


__all__ = ["UserService", "UserProfile"]

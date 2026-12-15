"""
Message ingestion service.

Handles the full pipeline:
1. Content hash calculation for deduplication
2. Duplicate detection
3. Spam/ad scoring
4. Threshold comparison (business decision)
5. Database persistence
6. Vector storage (optional)

No aiogram/pyrogram imports allowed here - pure business logic.
"""

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from core.config import config
from core.exceptions import DuplicateMessageError, IngestionError
from core.logger import log_metric, logger
from database.models import Message, ModelPrediction, Source
from database.session import get_session
from ml.ad_detector import ad_detector
from ml.scoring import AdScorer, MemeResult, ScoringResult
from ml.vector_store import vector_store
from ml.vectorizer import vectorizer
from services.ingestion_schemas import PostEventType
from services.utils import normalize_analysis_text


@dataclass
class IngestionResult:
    """Result of message ingestion."""

    success: bool
    message_id: int | None = None
    content_hash: str = ""
    is_duplicate: bool = False
    is_spam: bool = False
    spam_score: float = 0.0
    meme_score: float = 0.0
    content_type: str = "text"
    reasons: list[str] | None = None
    ad_reasons: list[str] | None = None
    meme_reasons: list[str] | None = None
    error: str | None = None
    should_advance_offset: bool = False


class IngestionService:
    """
    Service for ingesting messages from Telegram sources.

    Responsible for:
    - Deduplication via content hash
    - Spam detection via AdScorer
    - Threshold-based classification (business decision)
    - Persistence to database
    - Optional vector storage for recommendations
    """

    def __init__(
        self,
        scorer: AdScorer | None = None,
        spam_threshold: float | None = None,
    ):
        """
        Initialize ingestion service.

        Args:
            scorer: Optional scorer override
            spam_threshold: Optional threshold override (defaults to config)
        """
        self.scorer = scorer or AdScorer()
        self.spam_threshold = spam_threshold or config.ad_detection.spam_threshold
        logger.info(
            "IngestionService initialized",
            spam_threshold=self.spam_threshold,
        )

    @staticmethod
    def _normalize_error_type(exc: Exception) -> str:
        """Return low-cardinality error type for metrics."""
        return type(exc).__name__

    def _log_ingestion_outcome(
        self,
        *,
        outcome: str,
        message_id: int,
        source_id: int | None,
        channel: str | None,
        content_type: str | None = None,
        is_spam: bool | None = None,
        is_duplicate: bool | None = None,
        error_type: str | None = None,
    ) -> None:
        """Emit structured ingestion outcome metric."""
        payload: dict[str, Any] = {
            "outcome": outcome,
            "message_id": message_id,
            "source_id": source_id,
            "channel": channel or "unknown",
        }
        if content_type is not None:
            payload["content_type"] = content_type
        if is_spam is not None:
            payload["is_spam"] = is_spam
        if is_duplicate is not None:
            payload["is_duplicate"] = is_duplicate
        if error_type is not None:
            payload["error_type"] = error_type
        log_metric("Ingestion outcome", metric_type="ingestion_outcome", **payload)

    @staticmethod
    def compute_hash(text: str) -> str:
        """
        Compute SHA256 hash of text content.

        Args:
            text: Text to hash

        Returns:
            Hex-encoded SHA256 hash
        """
        normalized = text.strip().lower()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    async def check_semantic_duplicate(
        self, text: str, embedding: list[float]
    ) -> tuple[bool, str | None, float]:
        """
        Check for semantic duplicates using vector search.

        Args:
            text: Message text
            embedding: Message embedding vector

        Returns:
            (is_duplicate, duplicate_id, similarity_score)
        """
        try:
            # Calculate lookback timestamp
            from datetime import datetime, timedelta

            lookback_days = config.duplicates.lookback_days
            timestamp_cutoff = (datetime.utcnow() - timedelta(days=lookback_days)).timestamp()

            # Search for similar messages
            results = vector_store.search(
                query_embedding=embedding,
                n_results=1,
                where={"created_at": {"$gte": timestamp_cutoff}},  # ChromaDB filter operator
            )

            if not results["ids"] or not results["ids"][0]:
                return False, None, 0.0

            # Check similarity threshold (ChromaDB returns distance, transform to similarity if needed or check documentation)
            # Default space is cosine distance: 1.0 - similarity
            # So similarity = 1.0 - distance
            # High similarity = Low distance

            distance = results["distances"][0][0]
            similarity = 1.0 - distance

            threshold = config.duplicates.threshold

            if similarity >= threshold:
                existing_id = results["ids"][0][0]  # msg_ID
                logger.info(
                    "Semantic duplicate found",
                    similarity=f"{similarity:.4f}",
                    threshold=threshold,
                    existing_id=existing_id,
                )
                return True, existing_id, similarity

            return False, None, similarity

        except Exception as e:
            logger.error("Semantic duplicate check failed", error=str(e))
            return False, None, 0.0

    def classify_spam(self, scoring_result: ScoringResult) -> bool:
        """
        Make spam classification decision based on threshold.

        This is where the business decision happens.
        AdScorer only calculates, this method decides.

        Args:
            scoring_result: Result from AdScorer

        Returns:
            True if content should be classified as spam
        """
        return scoring_result.total_score >= self.spam_threshold

    async def analyze_content(
        self,
        content: str,
        photo_data: bytes | None = None,
        photo_count: int = 0,
        source_id: int | None = None,
        source_username: str | None = None,
        message_id: int | None = None,
    ) -> tuple[ScoringResult, MemeResult, str]:
        """
        Unified scoring and classification logic (Ad + Meme + Content type).

        Returns:
            scoring_result: AdScorer result
            meme_result: MemeScorer result
            content_type: str classification
        """
        from ml.scoring import ContentClassifier, MemeScorer

        # Ad/Promo Scoring (pass source_username to skip self-links)
        scoring_result = self.scorer.score(content, source_username=source_username)

        # Meme Scoring
        meme_scorer = MemeScorer()

        # Fetch historical meme ratio if source_id is provided
        historical_ratio = 0.0
        if source_id:
            try:
                async with get_session() as session:
                    stmt = select(Source).where(Source.id == source_id)
                    res = await session.execute(stmt)
                    src = res.scalar_one_or_none()
                    if src:
                        historical_ratio = float(getattr(src, "historical_meme_ratio", 0.0))
            except Exception as e:
                logger.warning(
                    "Failed to fetch source context for scoring", source_id=source_id, error=str(e)
                )

        meme_result = meme_scorer.score(
            content,
            has_image=(photo_data is not None or photo_count > 0),
            photo_count=photo_count,
            historical_meme_ratio=historical_ratio,
        )

        # Content Classification
        content_type = ContentClassifier.classify(
            text=content,
            promo_score=scoring_result.total_score,
            meme_score=meme_result.total_score,
            has_image=(photo_data is not None),
        )

        logger.debug(
            "Content analyzed",
            promo_score=round(scoring_result.total_score, 2),
            meme_score=round(meme_result.total_score, 2),
            type=content_type,
            reasons=scoring_result.reasons + meme_result.reasons,
            channel=source_username,
            post_id=message_id,
        )

        return scoring_result, meme_result, content_type

    async def ingest(
        self,
        content: str,
        message_id: int,
        source_id: int | None = None,
        user_id: int | None = None,
        metadata: dict[str, Any] | None = None,
        store_vector: bool = True,
        photo_data: bytes | None = None,
        photo_count: int = 0,
        video_count: int = 0,
        source_primary_key: int | None = None,
        event_type: PostEventType = "post",
    ) -> IngestionResult:
        """
        Ingest a message through the full pipeline.

        Args:
            content: Message text content
            message_id: Telegram message ID
            source_id: Source (channel) Telegram ID (optional)
            user_id: User Telegram ID who triggered ingestion (optional)
            metadata: Additional metadata to store (optional)
            store_vector: Whether to generate and store embedding (default True)
            photo_data: Photo bytes to cache (optional)
            source_primary_key: Direct internal DB ID of the source (optional, overrides source_id lookup)
        Returns:
            IngestionResult with status and details
        """
        if metadata is None:
            metadata = {}
        metadata["event_type"] = event_type
        is_unsupported_notice = event_type == "unsupported_notice"

        # Validate input - allow empty content if there's media
        has_content = content and content.strip()
        has_media = photo_data is not None or photo_count > 0 or video_count > 0

        if not has_content and not has_media:
            channel_log = metadata.get("channel_username") if metadata else None
            logger.warning(
                "Empty content and no media received", message_id=message_id, channel=channel_log
            )
            self._log_ingestion_outcome(
                outcome="rejected_empty",
                message_id=message_id,
                source_id=source_id,
                channel=channel_log,
                content_type="unknown",
                is_spam=False,
                is_duplicate=False,
            )
            return IngestionResult(
                success=False,
                error="Empty content and no media",
                should_advance_offset=True,
            )

        # Step 1: Compute content hash
        try:
            # If text is empty but we have media, include message_id in hash to avoid collision with other empty posts
            if is_unsupported_notice:
                channel = metadata.get("channel_username") or source_id or "unknown"
                original_post_id = metadata.get("original_post_id") or message_id
                hash_input = f"unsupported_notice:{channel}/{original_post_id}"
            else:
                hash_input = content or f"[MediaOnly:{message_id}]"
            content_hash = self.compute_hash(hash_input)
            logger.debug("Hash computed", hash=content_hash[:16], message_id=message_id)
        except Exception as e:
            channel_log = metadata.get("channel_username") if metadata else None
            error_type = self._normalize_error_type(e)
            logger.error(
                "Hash computation failed",
                message_id=message_id,
                channel=channel_log,
                error=str(e),
                error_type=error_type,
            )
            self._log_ingestion_outcome(
                outcome="failed_hash",
                message_id=message_id,
                source_id=source_id,
                channel=channel_log,
                content_type="unknown",
                is_spam=False,
                is_duplicate=False,
                error_type=error_type,
            )
            return IngestionResult(
                success=False,
                error=f"Hash computation failed: {e}",
            )

        # Step 3: Score content (Promo & Meme)
        channel_username = metadata.get("channel_username") if metadata else None
        if is_unsupported_notice:
            scoring_result = ScoringResult(
                total_score=0.0,
                verdict="not promo",
                reasons=[],
                component_scores={},
            )
            meme_result = MemeResult(total_score=0.0, reasons=[])
            content_type = "unsupported_notice"
        else:
            try:
                scoring_result, meme_result, content_type = await self.analyze_content(
                    content=content,
                    photo_data=photo_data,
                    photo_count=photo_count,
                    source_id=source_id,
                    source_username=channel_username,
                    message_id=message_id,
                )
            except Exception as e:
                channel_log = metadata.get("channel_username") if metadata else None
                logger.error(
                    "Scoring failed", message_id=message_id, channel=channel_log, error=str(e)
                )
                scoring_result = ScoringResult(
                    total_score=0.0,
                    verdict="not promo",
                    reasons=["scoring_error"],
                    component_scores={},
                )
                meme_result = MemeResult(total_score=0.0, reasons=[])
                content_type = "text"

        # Step 4: Make spam decision
        is_spam = False if is_unsupported_notice else self.classify_spam(scoring_result)
        if is_spam:
            log_metric(
                "Spam detected",
                metric_type="spam_detection",
                score=scoring_result.total_score,
                threshold=self.spam_threshold,
                reasons=scoring_result.reasons,
            )

        # Step 5: Generate Embedding & Check Semantic Duplicate
        embedding_id: str | None = None
        embedding: list[float] | None = None
        is_semantic_duplicate = False
        semantic_duplicate_id = None
        similarity_score = 0.0

        # Check if content is meaningful for vectorization
        clean_text = normalize_analysis_text(content)
        is_meaningful = (
            not is_unsupported_notice
            and bool(clean_text)
            and not clean_text.startswith("[Media:")
            and len(clean_text) >= config.recommendations.min_preference_length
        )

        if config.vector_store.embeddings.enabled and is_meaningful:
            try:
                # Generate embedding only on normalized text
                import numpy as np

                emb_array = vectorizer.get_embedding(clean_text)
                embedding = emb_array.tolist() if isinstance(emb_array, np.ndarray) else emb_array

                # Check for semantic duplicate
                (
                    is_semantic_duplicate,
                    semantic_duplicate_id,
                    similarity_score,
                ) = await self.check_semantic_duplicate(clean_text, embedding)

                if is_semantic_duplicate:
                    logger.info(
                        "Duplicate detected",
                        score=f"{similarity_score:.4f}",
                        original_id=semantic_duplicate_id,
                    )

                    # If duplicate filtering is ENABLED, but we want to SHOW them (per config comment "Show duplicates")
                    # we do NOT return success=False. We proceed.
                    # The message is already marked via `is_semantic_duplicate` flag which goes into metadata.
                    # We only return early if we explicitly want to BLOCK them.

                    # NOTE: Previous logic blocked them. New logic allows them through.
                    # Explicitly LOG valid duplicate and continue.
                    logger.info("Duplicate detected but allowed", original_id=semantic_duplicate_id)
                    # If disabled, we continue but mark it
            except Exception as e:
                logger.warning("Vectorization/Duplicate check failed", error=str(e))

        # Step 6: Store Vector (if not spam and meaningful)
        if config.vector_store.embeddings.enabled and store_vector and embedding and not is_spam:
            try:
                # Prepare metadata for vector store
                vec_meta = {
                    "source_id": source_id,
                    "content_type": content_type,
                    "is_spam": is_spam,
                    "created_at": datetime.utcnow().timestamp(),  # Crucial for time filtering
                }
                # Use hash as ID base if db_id not yet known
                vector_store.add_message(
                    message_id=f"msg_{content_hash[:16]}",
                    content=clean_text,
                    embedding=embedding,
                    metadata=vec_meta,
                )
                embedding_id = f"emb_{content_hash[:16]}"
            except Exception as e:
                logger.warning("Embedding storage failed", error=str(e))

        # Step 7.5: ML Ad Prediction
        ml_p_ad = 0.0
        if (
            not is_unsupported_notice
            and config.ad_detection.ml.enabled
            and content
            and len(content.strip()) > 0
        ):
            try:
                ml_p_ad = await ad_detector.predict(content)
                logger.debug("ML Ad Prediction", p_ad=f"{ml_p_ad:.4f}")
            except Exception as e:
                logger.error("ML Prediction failed", error=str(e))

        # Step 8: Persist to database
        photo_size = len(photo_data) if photo_data else 0
        photo_oversized = photo_size > int(config.media.max_photo_size_mb * 1024 * 1024)
        stored_photo = photo_data if (not photo_oversized and config.media.save_to_db) else None

        try:
            async with get_session() as session:
                source_fk = source_primary_key
                if not source_fk and source_id:
                    source_stmt = select(Source.id).where(Source.source_id == source_id)
                    source_result = await session.execute(source_stmt)
                    source_fk = source_result.scalar_one_or_none()

                metadata.update(
                    {
                        "ad_reasons": scoring_result.reasons,
                        "meme_reasons": meme_result.reasons,
                        "semantic_duplicate": is_semantic_duplicate,
                        "similarity_score": similarity_score,
                        "duplicate_of": semantic_duplicate_id,
                    }
                )

                logger.trace(
                    "Ingesting content to DB",
                    content=content,
                    message_id=message_id,
                    channel=channel_username,
                )
                message = Message(
                    message_id=message_id,
                    source_fk=source_fk,
                    content=content,
                    content_hash=content_hash,
                    spam_score=scoring_result.total_score,
                    is_spam=is_spam,
                    meme_score=meme_result.total_score,
                    content_type=content_type,
                    embedding_id=embedding_id,
                    photo_data=stored_photo,
                    photo_count=photo_count,
                    photo_size=photo_size,
                    photo_oversized=photo_oversized,
                    extra_data=metadata,
                )
                session.add(message)

                # Add ML Prediction
                if not is_unsupported_notice:
                    prediction = ModelPrediction(
                        message=message,
                        model_version=config.ad_detection.ml.model_name,
                        p_ad=ml_p_ad,
                    )
                    session.add(prediction)

                await session.commit()
                db_id = message.id

            self._log_ingestion_outcome(
                outcome="persisted",
                message_id=message_id,
                source_id=source_id,
                channel=channel_username,
                content_type=content_type,
                is_spam=is_spam,
                is_duplicate=is_semantic_duplicate,
            )

            return IngestionResult(
                success=True,
                message_id=db_id,
                content_hash=content_hash,
                is_duplicate=is_semantic_duplicate,  # Return the semantic duplicate status
                is_spam=is_spam,
                spam_score=scoring_result.total_score,
                meme_score=meme_result.total_score,
                content_type=content_type,
                reasons=scoring_result.reasons + meme_result.reasons,
                ad_reasons=scoring_result.reasons,
                meme_reasons=meme_result.reasons,
            )

        except IntegrityError as e:
            # Race condition or intentional duplicate processing (FILTER_DUPLICATES=False)
            logger.warning("Duplicate detected on insert", hash=content_hash[:16])

            # Try to recover existing message
            try:
                async with get_session() as session:
                    msg_stmt = select(Message).where(Message.content_hash == content_hash)
                    msg_result = await session.execute(msg_stmt)
                    existing_msg = msg_result.scalar_one_or_none()

                    if existing_msg:
                        logger.info("Recovered existing message", db_id=existing_msg.id)
                        self._log_ingestion_outcome(
                            outcome="duplicate_recovered",
                            message_id=message_id,
                            source_id=source_id,
                            channel=channel_username,
                            content_type=content_type,
                            is_spam=is_spam,
                            is_duplicate=True,
                        )
                        return IngestionResult(
                            success=True,
                            message_id=existing_msg.id,
                            content_hash=content_hash,
                            is_duplicate=True,  # It IS a duplicate in DB terms
                            is_spam=is_spam,
                            spam_score=scoring_result.total_score,
                            meme_score=meme_result.total_score,
                            content_type=content_type,
                            reasons=scoring_result.reasons + meme_result.reasons,
                            ad_reasons=scoring_result.reasons,
                            meme_reasons=meme_result.reasons,
                        )
            except Exception as fetch_err:
                logger.error("Failed to recover duplicate", error=str(fetch_err))

            # If recovery failed, raise original error
            self._log_ingestion_outcome(
                outcome="failed_duplicate_unrecoverable",
                message_id=message_id,
                source_id=source_id,
                channel=channel_username,
                content_type=content_type,
                is_spam=is_spam,
                is_duplicate=True,
                error_type=self._normalize_error_type(e),
            )
            raise DuplicateMessageError(content_hash) from e

        except Exception as e:
            import traceback

            error_details = {
                "message_id": message_id,
                "error": str(e),
                "error_type": type(e).__name__,
                "traceback": traceback.format_exc(),
            }
            logger.error(
                "Database persistence failed",
                **error_details,
            )
            self._log_ingestion_outcome(
                outcome="failed_persistence",
                message_id=message_id,
                source_id=source_id,
                channel=channel_username,
                content_type=content_type,
                is_spam=is_spam,
                is_duplicate=is_semantic_duplicate,
                error_type=self._normalize_error_type(e),
            )
            raise IngestionError(
                message="Failed to persist message",
                details=error_details,
            ) from e


__all__ = ["IngestionService", "IngestionResult"]

"""
RSS polling service.

Manages RSS sources and coordinates ingestion + delivery pipeline.
"""

import asyncio
from datetime import datetime
from typing import TypedDict

import httpx
from sqlalchemy import select

from core.config import config
from core.logger import logger
from database.models import Source
from database.session import get_session
from services.content_sources import ContentSource
from services.generic_rss import GenericRSSSource
from services.ingestion import IngestionService
from services.ingestion_schemas import PollResult
from services.post_delivery import PostDeliveryService
from services.sources import SourceService
from services.telegram_rss import TelegramRSSSource
from services.twitter_rss import TwitterRSSSource
from services.utils import get_numeric_id


class SourceState(TypedDict):
    current_interval: int
    last_poll: datetime


class RSSPollingService:
    """
    Service for polling RSS feeds from multiple sources.

    Coordinates content sources, ingestion, and delivery.
    """

    def __init__(self) -> None:
        self.http_client = httpx.AsyncClient(timeout=10.0, follow_redirects=True)
        self.source_service = SourceService()
        self.ingestion_service = IngestionService()
        self.delivery_service = PostDeliveryService()
        self.sources: list[ContentSource] = []
        self.source_states: dict[str, SourceState] = {}
        # {source_key: {"current_interval": int, "last_poll": datetime}}
        self._running = False

    async def close(self) -> None:
        """Close HTTP client."""
        await self.http_client.aclose()
        await self.delivery_service.close()

    async def _download_media(self, url: str) -> bytes | None:
        """Download media file bytes."""
        try:
            # Check Telegram CDN URLs
            if "cdn" in url or "telesco.pe" in url:
                resp = await self.http_client.get(url)
                if resp.status_code == 200:
                    return resp.content
            return None
        except Exception as e:
            logger.warning("Failed to download media", url=url, error=str(e))
            return None

    async def start_polling(self) -> None:
        """Start RSS polling loop."""
        logger.info("Starting RSS polling service")

        # Initialize sources
        await self._initialize_sources()

        if not self.sources:
            logger.warning("No RSS sources configured")
            return

        self._running = True
        logger.info(f"Starting adaptive polling loop with {len(self.sources)} sources")

        while self._running:
            try:
                await self._poll_due_sources()

                # Check every 10-15 seconds for next round
                import random

                sleep_time = random.uniform(10, 15)

                # Wait in smaller increments or use wait_for with shutdown event if we had one
                # For now, just a small sleep loop or standard sleep is fine if running is checked
                await asyncio.sleep(sleep_time)

            except Exception as e:
                logger.error("Polling iteration failed", error=str(e))
                await asyncio.sleep(60)

    async def stop_polling(self) -> None:
        """Stop RSS polling."""
        logger.info("Stopping RSS polling service")
        self._running = False

    async def refresh_sources(self) -> None:
        """
        Refresh the list of sources based on current subscriptions.
        Call this after a user subscribes to a new channel.
        """
        await self._initialize_sources()
        logger.info(f"Sources refreshed: {len(self.sources)} active sources")

    async def _initialize_sources(self) -> None:
        """Initialize RSS sources from database - only sources with subscribers."""
        try:
            from datetime import datetime

            from sqlalchemy import distinct

            from database.models import Subscription

            async with get_session() as session:
                # Get source IDs that have at least one subscription
                subscribed_stmt = select(distinct(Subscription.source_fk))
                subscribed_result = await session.execute(subscribed_stmt)
                subscribed_source_ids = set(subscribed_result.scalars().all())

                if not subscribed_source_ids:
                    logger.info("No subscriptions found - RSS polling disabled")
                    self.sources = []
                    return

                # Get active sources that have subscribers
                stmt = select(Source).where(Source.is_active, Source.id.in_(subscribed_source_ids))
                result = await session.execute(stmt)
                sources = result.scalars().all()

            self.sources = []
            seen_keys = set()
            telegram_count = 0
            rss_count = 0
            twitter_count = 0

            for source in sources:
                source_key: str | None = None
                new_source: ContentSource | None = None

                if source.type == "telegram" and source.username:
                    source_key = source.username
                    new_source = TelegramRSSSource(source.username)
                    telegram_count += 1
                elif source.type == "twitter" and source.username:
                    # Use TwitterRSSSource with RSSHUB fallback
                    new_source = TwitterRSSSource(source.id, source.username, source.title)
                    source_key = new_source.offset_key
                    twitter_count += 1
                elif source.type == "rss" and source.feed_url:
                    new_source = GenericRSSSource(
                        source.id, source.feed_url, source.title, http_client=self.http_client
                    )
                    source_key = f"rss:{source.id}"
                    rss_count += 1

                if new_source and source_key and source_key not in seen_keys:
                    self.sources.append(new_source)
                    seen_keys.add(source_key)

                    # Always reset interval on init/refresh to avoid stale backoff
                    self.source_states[source_key] = {
                        "current_interval": config.rss.polling_interval,
                        "last_poll": datetime.min,
                    }
                elif source_key in seen_keys:
                    logger.debug(f"Source {source_key} already initialized, skipping duplicate")

            logger.info(
                f"Initialized {len(self.sources)} RSS sources",
                telegram=telegram_count,
                twitter=twitter_count,
                rss=rss_count,
            )

        except Exception as e:
            logger.error("Failed to initialize RSS sources", error=str(e))

    async def _poll_due_sources(self) -> None:
        """Find and poll sources that are due based on their adaptive intervals."""
        import random

        now = datetime.utcnow()
        due_sources = []

        for source in self.sources:
            # Determine source key based on source type
            if isinstance(source, TelegramRSSSource):
                key = source.channel_username
            elif isinstance(source, (GenericRSSSource, TwitterRSSSource)):
                key = source.offset_key
            else:
                continue

            state = self.source_states.get(key)
            if not state:
                # Re-init if missing
                self.source_states[key] = {
                    "current_interval": config.rss.polling_interval,
                    "last_poll": datetime.min,
                }
                state = self.source_states[key]

            elapsed = (now - state["last_poll"]).total_seconds()
            if elapsed >= state["current_interval"]:
                due_sources.append(source)

        if not due_sources:
            return

        # Shuffle to avoid fixed order
        random.shuffle(due_sources)

        logger.debug(f"Polling {len(due_sources)} due sources")

        for source in due_sources:
            if not self._running:
                break

            if isinstance(source, TelegramRSSSource):
                key = source.channel_username
                display_name = key
            elif isinstance(source, TwitterRSSSource):
                key = source.offset_key
                display_name = f"🐦 @{source.twitter_username}"
            elif isinstance(source, GenericRSSSource):
                key = source.offset_key
                display_name = source.title or key
            else:
                continue

            state = self.source_states[key]

            # Poll and track results
            poll_result = await self._poll_source(source)
            posts_found = len(poll_result.posts)

            # Update channel title from RSS feed if available
            channel_title = getattr(source, "channel_title", None)
            if channel_title:
                cleaned_title = (
                    channel_title.replace("Telegram Channel", "").strip().rstrip("-").strip()
                )
                if isinstance(source, TelegramRSSSource):
                    await self.source_service.update_source_title(key, cleaned_title)

            state["last_poll"] = datetime.utcnow()

            # Adaptive logic
            old_interval = state["current_interval"]
            if posts_found > 0:
                state["current_interval"] = config.rss.polling_interval
            else:
                new_interval = int(old_interval * config.rss.backoff_multiplier)
                state["current_interval"] = min(config.rss.max_polling_interval, new_interval)

            # Combined Logging
            log_msg = f"Poll {display_name}: {posts_found} new posts"
            if poll_result.db_last_id or poll_result.feed_newest_id:
                log_msg += f" (DB: {poll_result.db_last_id} | Feed: {poll_result.feed_newest_id})"

            if old_interval != state["current_interval"]:
                log_msg += f" | Interval: {old_interval}s -> {state['current_interval']}s"
                logger.debug(log_msg)
            else:
                logger.debug(log_msg)

            # Small stagger even between due sources
            if len(due_sources) > 1:
                # Use a larger random delay to avoid burst requests
                # stagger = random.uniform(5, 10)
                stagger = random.uniform(2, 5)  # Reduce slightly
                try:
                    await asyncio.wait_for(asyncio.sleep(stagger), timeout=6.0)
                except TimeoutError:
                    pass

                # Double check shutdown
                if not self._running:
                    logger.debug("Stopping poll_due_sources due to service shutdown")
                    break

    async def _poll_source(self, source: ContentSource) -> PollResult:
        """Poll a single RSS source and process posts. Returns PollResult."""
        poll_result = await source.poll()
        processed_count = 0

        for raw_post in poll_result.posts:
            try:
                # Find source in database
                channel_key = raw_post.channel
                if channel_key.startswith("rss:") or channel_key.startswith("twitter:"):
                    try:
                        source_pk = int(channel_key.split(":")[1])
                        source_info = await self.source_service.get_source_by_internal_id(source_pk)
                    except Exception:
                        source_info = None
                else:
                    source_info = await self.source_service.get_source_by_username(channel_key)

                if not source_info:
                    logger.warning("Source not found in database", channel=channel_key)
                    continue

                # Calculate media counts for ingestion validation
                photo_count = sum(1 for m in raw_post.media if m.type == "image")
                video_count = sum(1 for m in raw_post.media if m.type == "video")

                # Download first image
                photo_data = None
                if photo_count > 0:
                    for m in raw_post.media:
                        if m.type == "image":
                            photo_data = await self._download_media(m.url)
                            if photo_data:
                                break

                numeric_message_id = get_numeric_id(raw_post.post_id)

                # Ingest post
                ingestion_result = await self.ingestion_service.ingest(
                    content=raw_post.text,
                    message_id=numeric_message_id,
                    source_id=source_info.source_id,
                    source_primary_key=source_info.id,
                    metadata={
                        "url": raw_post.url,
                        "media": [vars(m) for m in raw_post.media],
                        "published_at": raw_post.published_at.isoformat(),
                        "channel_username": source_info.username,
                        "original_post_id": raw_post.post_id,
                    },
                    store_vector=True,
                    photo_count=photo_count,
                    video_count=video_count,
                    photo_data=photo_data,
                    event_type=raw_post.event_type,
                )

                if not ingestion_result.success:
                    if ingestion_result.should_advance_offset:
                        logger.warning(
                            "Advancing offset after permanent ingestion rejection",
                            channel=raw_post.channel,
                            post_id=raw_post.post_id,
                            error=ingestion_result.error,
                        )
                        await source.update_offset(raw_post)
                    logger.error(
                        "Ingestion failed",
                        channel=raw_post.channel,
                        post_id=raw_post.post_id,
                        error=ingestion_result.error,
                    )
                    continue

                show_duplicates = config.duplicates.enabled
                if ingestion_result.is_duplicate and not show_duplicates:
                    logger.info(
                        "Duplicate delivery skipped",
                        channel=raw_post.channel,
                        post_id=raw_post.post_id,
                        threshold=config.duplicates.threshold,
                    )
                    await source.update_offset(raw_post)
                    processed_count += 1
                    continue

                # Deliver to users
                await self.delivery_service.deliver_post(
                    raw_post, source_info.id, ingestion_result.message_id
                )

                # Update offset after successful processing (delivery or duplicate filtering).
                await source.update_offset(raw_post)

                processed_count += 1

                logger.debug(
                    "Post processed",
                    channel=raw_post.channel,
                    post_id=raw_post.post_id,
                    message_id=ingestion_result.message_id,
                )

            except Exception as e:
                logger.error(
                    "Failed to process post",
                    channel=raw_post.channel,
                    post_id=raw_post.post_id,
                    error=str(e),
                )

        return poll_result


__all__ = ["RSSPollingService"]

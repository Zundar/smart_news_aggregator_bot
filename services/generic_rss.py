"""
Generic RSS/Atom source implementation.

Fetches posts from standard RSS feeds and Twitter (via RSSHub).
"""

import asyncio
import time
from datetime import datetime
from typing import Any

import feedparser
import httpx
from dateutil import parser as date_parser

from core.logger import logger
from database.models import RSSOffset
from database.session import get_session
from services.content_sources import ContentSource
from services.ingestion_schemas import Media, PollResult, RawPost


class GenericRSSSource(ContentSource):
    """
    Content source for generic RSS/Atom feeds.

    Supports:
    - Standard RSS feeds (e.g. blogs, news sites)
    - RSSHub Twitter feeds
    """

    def __init__(
        self,
        source_id: int,
        feed_url: str,
        title: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        """
        Initialize Generic RSS source.

        Args:
            source_id: Database ID of the Source (used for offset tracking)
            feed_url: URL of the RSS feed
            title: Title of the feed (optional)
            http_client: Shared HTTP client (optional)
        """
        self.source_id = source_id
        self.feed_url = feed_url
        self.title = title
        self.http_client = http_client
        self.offset_key = f"rss:{source_id}"

    async def poll(self) -> PollResult:
        """
        Poll RSS feed and return PollResult.
        """
        if not self.feed_url:
            return PollResult(posts=[])

        try:
            # Fetch RSS feed content using httpx (to handle User-Agent)
            content = None
            if self.http_client:
                try:
                    resp = await self.http_client.get(
                        self.feed_url, headers={"User-Agent": "SmartNewsBot/1.0"}
                    )
                    if resp.status_code == 200:
                        content = resp.text
                    else:
                        logger.warning(
                            "RSS fetch failed", url=self.feed_url, status=resp.status_code
                        )
                except Exception as e:
                    logger.warning("RSS fetch error", url=self.feed_url, error=str(e))

            if content:
                feed = await asyncio.get_event_loop().run_in_executor(
                    None, feedparser.parse, content
                )
            else:
                feed = await asyncio.get_event_loop().run_in_executor(
                    None, feedparser.parse, self.feed_url
                )

            if feed.get("bozo") and feed.bozo:
                logger.warning(
                    "RSS feed parsing error", url=self.feed_url, error=str(feed.bozo_exception)
                )

            if not feed.entries:
                return PollResult(posts=[])

            # Get last known state
            last_id, last_pub_date = await self._get_offset()

            newest_entry_id = self._get_entry_id(feed.entries[0]) if feed.entries else None

            # Sort entries by date
            entries_with_date = []
            for entry in feed.entries:
                pub_date = self._parse_date(entry)
                entries_with_date.append((entry, pub_date))

            # Sort: Oldest first for processing
            entries_with_date.sort(key=lambda x: x[1])

            new_posts = []

            for entry, pub_date in entries_with_date:
                post_id = self._get_entry_id(entry)

                if last_pub_date and pub_date <= last_pub_date:
                    if pub_date < last_pub_date:
                        continue
                    if pub_date == last_pub_date and post_id == last_id:
                        continue

                if last_id and post_id == last_id:
                    continue

                # Parse content
                raw_post = self._parse_entry(entry, pub_date, post_id)
                if raw_post:
                    new_posts.append(raw_post)

            return PollResult(posts=new_posts, db_last_id=last_id, feed_newest_id=newest_entry_id)

        except Exception as e:
            logger.error("Error polling generic RSS", url=self.feed_url, error=str(e))
            return PollResult(posts=[])

    async def update_offset(self, post: RawPost) -> None:
        """Update last processed offset."""
        if post.post_id and post.published_at:
            await self._update_offset(post.post_id, post.published_at)

    def _get_entry_id(self, entry: Any) -> str:
        """Get unique ID for entry: guid > link > title hash."""
        if hasattr(entry, "id"):
            return str(entry.id)
        if hasattr(entry, "link"):
            return str(entry.link)
        if hasattr(entry, "title"):
            import hashlib

            return hashlib.md5(entry.title.encode()).hexdigest()
        return str(time.time())

    def _parse_date(self, entry: Any) -> datetime:
        """Parse publication date."""
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            return datetime(*entry.published_parsed[:6])
        if hasattr(entry, "updated_parsed") and entry.updated_parsed:
            return datetime(*entry.updated_parsed[:6])

        # Try string parsing if structured parse failed but string exists
        for date_attr in ["published", "updated", "created"]:
            if hasattr(entry, date_attr):
                try:
                    return date_parser.parse(getattr(entry, date_attr))
                except Exception:
                    pass

        return datetime.utcnow()  # Fallback

    def _parse_entry(self, entry: Any, pub_date: datetime, post_id: str) -> RawPost:
        """Convert RSS entry to RawPost."""
        # Content priority: content > summary > description
        content = ""
        if hasattr(entry, "content"):
            # entry.content is a list of dicts like {'type': 'text/html', 'value': '...'}
            for c in entry.content:
                if c.get("value"):
                    content += c.get("value", "") + "\n"

        if not content and hasattr(entry, "summary"):
            content = entry.summary
        if not content and hasattr(entry, "description"):
            content = entry.description

        # Clean HTML (simple pass, logic.py does heavy lifting or we do it here)
        # We'll use a simple stripper or pass HTML if logic.py handles it.
        # logic.py's sanitize_html is decent.

        # Extract specific media if possible
        media = []
        # Check enclosures
        if hasattr(entry, "enclosures"):
            for enc in entry.enclosures:
                if enc.type.startswith("image/"):
                    media.append(Media(type="image", url=enc.href))
                elif enc.type.startswith("video/"):
                    media.append(Media(type="video", url=enc.href))

        # Check Media RSS (media_content)
        if hasattr(entry, "media_content"):
            for m in entry.media_content:
                url = m.get("url")
                type_ = m.get("type")  # e.g. "image/jpeg" or "medium" attribute
                if url:
                    if type_ and type_.startswith("video"):
                        media.append(Media(type="video", url=url))
                    else:
                        # Default to image if unsure, or exclude
                        media.append(Media(type="image", url=url))

        # Channel name/title
        channel_name = self.title or "RSS Feed"
        if hasattr(entry, "author"):
            channel_name += f" ({entry.author})"

        return RawPost(
            source="rss",  # Generic source type
            channel=self.offset_key,  # Use our unique key as channel ID for internal tracking
            post_id=post_id,
            url=getattr(entry, "link", self.feed_url),
            text=content,
            media=media,
            published_at=pub_date,
        )

    async def _get_offset(self) -> tuple[str | None, datetime | None]:
        """Get last processed ID and date."""
        async with get_session() as session:
            offset = await session.get(RSSOffset, self.offset_key)
            if offset:
                return offset.last_post_id, offset.last_published_at
            return None, None

    async def _update_offset(self, post_id: str, pub_date: datetime) -> None:
        """Update offset."""
        async with get_session() as session:
            offset = await session.get(RSSOffset, self.offset_key)
            if offset:
                offset.last_post_id = post_id
                offset.last_published_at = pub_date
            else:
                offset = RSSOffset(
                    channel_username=self.offset_key,
                    last_post_id=post_id,
                    last_published_at=pub_date,
                )
                session.add(offset)
            await session.commit()

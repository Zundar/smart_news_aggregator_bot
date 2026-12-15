"""
Twitter RSS source implementation.

Fetches posts from Twitter via RSSHub with fallback support.
"""

import asyncio
from datetime import datetime
from typing import Any
from urllib.parse import urlparse, urlunparse

import feedparser
import httpx
from bs4 import BeautifulSoup
from dateutil import parser as date_parser

from core.config import config
from core.logger import logger
from database.models import RSSOffset
from database.session import get_session
from services.content_sources import ContentSource
from services.ingestion_schemas import Media, PollResult, RawPost
from services.rsshub_manager import rsshub_manager, rsshub_request_target, safe_rsshub_log


class TwitterRSSSource(ContentSource):
    """
    RSS-based content source for Twitter users.

    Uses RSSHub to fetch tweets from Twitter users.
    Supports multiple RSSHub URLs with fallback.
    """

    def __init__(self, source_id: int, twitter_username: str, title: str | None = None):
        """
        Initialize Twitter RSS source.

        Args:
            source_id: Database ID of the Source
            twitter_username: Twitter username (e.g., "elonmusk")
            title: Display title (optional)
        """
        self.source_id = source_id
        self.twitter_username = twitter_username
        self.title = title or f"Twitter @{twitter_username}"
        self.offset_key = f"twitter:{source_id}"
        self.health_key = f"twitter:{source_id}"
        self.feed_urls = [f"{url}/twitter/user/{twitter_username}" for url in config.rss.hubs.urls]

    @staticmethod
    def _trim_prefix(value: str, prefix: str) -> str:
        return value[len(prefix) :] if value.startswith(prefix) else value

    def _build_feed_url(self, base_url: str) -> str:
        """Build Twitter RSS feed URL with optional route/query parameters from config."""
        feed_url = f"{base_url}/twitter/user/{self.twitter_username}"

        route_params = self._trim_prefix(config.rss.twitter.route_params.strip(), "?")
        route_query = ""

        if route_params:
            if "=" in route_params or "&" in route_params:
                # Treat values that look like query params as accidental input.
                # Keep backward compatibility by moving them to query string.
                route_query = route_params.strip("&/")
            else:
                route = route_params.strip("/ ")
                if route:
                    feed_url = f"{feed_url}/{route}"

        query = self._trim_prefix(config.rss.twitter.query_params.strip(), "?")

        if route_query:
            query = f"{query}&{route_query}" if query else route_query

        if query:
            feed_url = f"{feed_url}?{query}"

        return feed_url

    async def _get_working_feed_url(
        self, exclude_urls: set[str] | None = None
    ) -> tuple[str | None, str | None]:
        """
        Try to find a working RSS feed URL by testing each RSSHub instance.

        Returns:
            Tuple of (working_url, content) or (None, None) if all failed
        """
        category = self.health_key
        ordered_urls = rsshub_manager.get_ordered_urls(category)
        exclude_urls = exclude_urls or set()
        parser_loop = asyncio.get_running_loop()
        attempted_count = 0

        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            for base_url in ordered_urls:
                try:
                    request_base_url, auth = rsshub_request_target(base_url)
                    if request_base_url in exclude_urls:
                        continue

                    feed_url = self._build_feed_url(request_base_url)
                    attempted_count += 1
                    response = await client.get(
                        feed_url,
                        headers={"User-Agent": rsshub_manager.get_random_ua()},
                        auth=auth,
                    )

                    content_type = response.headers.get("content-type", "").lower()

                    # Skip HTML responses (error pages)
                    if "text/html" in content_type:
                        logger.debug(
                            "Twitter RSS URL returned HTML",
                            url=safe_rsshub_log(feed_url),
                            username=self.twitter_username,
                        )
                        rsshub_manager.mark_failure(category, base_url)
                        continue

                    if response.status_code == 200:
                        content = response.text
                        content_lc = content.lower()
                        # Check for RSS/XML markers
                        has_rss_markers = "<rss" in content_lc or "<?xml" in content_lc
                        if has_rss_markers or "xml" in content_type:
                            feed = await parser_loop.run_in_executor(
                                None, feedparser.parse, content
                            )
                            if feed.get("bozo") and feed.bozo and not feed.entries:
                                logger.warning(
                                    "Twitter RSS parsing failed for candidate",
                                    url=safe_rsshub_log(feed_url),
                                    username=self.twitter_username,
                                    error=safe_rsshub_log(feed.bozo_exception),
                                )
                                rsshub_manager.mark_failure(category, base_url)
                                continue

                            if not feed.entries:
                                logger.debug(
                                    "Twitter RSS has no entries",
                                    url=safe_rsshub_log(feed_url),
                                    username=self.twitter_username,
                                )
                                continue

                            if feed.get("bozo") and feed.bozo:
                                logger.warning(
                                    "Twitter RSS parsing warning",
                                    url=safe_rsshub_log(feed_url),
                                    username=self.twitter_username,
                                    error=safe_rsshub_log(feed.bozo_exception),
                                )

                            logger.debug(
                                "Working Twitter RSS URL found",
                                url=safe_rsshub_log(feed_url),
                                username=self.twitter_username,
                                entries=len(feed.entries),
                            )
                            rsshub_manager.mark_success(category, base_url)
                            return feed_url, content

                    rsshub_manager.mark_failure(category, base_url)
                    logger.debug(
                        "Twitter RSS URL failed",
                        url=safe_rsshub_log(feed_url),
                        status=response.status_code,
                        username=self.twitter_username,
                    )
                except Exception as e:
                    rsshub_manager.mark_failure(category, base_url)
                    logger.debug(
                        "Twitter RSS URL error",
                        url=safe_rsshub_log(base_url),
                        error=safe_rsshub_log(e),
                        username=self.twitter_username,
                    )
                    continue

        configured_count = len(rsshub_manager.urls)
        logger.warning(
            "All Twitter RSS URLs failed"
            if attempted_count == configured_count
            else "No usable Twitter RSS URL available",
            username=self.twitter_username,
            attempted_count=attempted_count,
            configured_count=configured_count,
        )
        return None, None

    def _has_fresh_entries(
        self, feed: Any, last_pub_date: datetime | None, last_id: str | None
    ) -> bool:
        """Check if feed has at least one candidate post newer than current offset."""
        if last_pub_date is None and last_id is None:
            return True

        entries = getattr(feed, "entries", [])
        if not entries:
            return False

        for entry in entries:
            post_id = self._get_entry_id(entry)
            entry_pub_date = self._parse_date(entry)

            if last_pub_date is not None:
                if entry_pub_date > last_pub_date:
                    return True
                if entry_pub_date == last_pub_date and last_id and post_id != last_id:
                    return True
                continue

            if last_id and post_id != last_id:
                return True

        return False

    async def poll(self) -> PollResult:
        """Poll Twitter RSS feed and return PollResult."""
        last_id, last_pub_date = await self._get_offset()
        attempts = 0
        max_attempts = 2
        feed_newest_id: str | None = None
        last_feed_url: str | None = None
        parser_loop = asyncio.get_running_loop()
        excluded_urls: set[str] = set()

        while attempts < max_attempts:
            feed_url, content = await self._get_working_feed_url(excluded_urls)
            if not feed_url or not content:
                break

            excluded_urls.add(self._get_base_url(feed_url))
            last_feed_url = feed_url

            try:
                feed = await parser_loop.run_in_executor(None, feedparser.parse, content)
            except Exception as e:
                rsshub_manager.mark_failure(self.health_key, self._get_base_url(feed_url))
                logger.warning(
                    "Twitter RSS parsing failed",
                    username=self.twitter_username,
                    url=safe_rsshub_log(feed_url),
                    error=safe_rsshub_log(e),
                )
                attempts += 1
                continue

            if feed.get("bozo") and feed.bozo and not feed.entries:
                logger.warning(
                    "Twitter RSS parsing error",
                    username=self.twitter_username,
                    url=safe_rsshub_log(feed_url),
                    error=safe_rsshub_log(feed.bozo_exception),
                )
                attempts += 1
                continue

            if not feed.entries:
                attempts += 1
                continue

            if feed.get("bozo") and feed.bozo:
                logger.warning(
                    "Twitter RSS parsing error",
                    username=self.twitter_username,
                    feed_url=safe_rsshub_log(feed_url),
                    error=safe_rsshub_log(feed.bozo_exception),
                )

            newest_entry_id = self._get_entry_id(feed.entries[0]) if feed.entries else None
            feed_newest_id = newest_entry_id

            if not self._has_fresh_entries(feed, last_pub_date, last_id):
                attempts += 1
                continue

            # Get last known state
            # Sort: Oldest first for processing
            entries_with_date = []
            for entry in feed.entries:
                pub_date = self._parse_date(entry)
                entries_with_date.append((entry, pub_date))
            entries_with_date.sort(key=lambda x: x[1])

            new_posts = []

            for entry, pub_date in entries_with_date:
                post_id = self._get_entry_id(entry)

                # Skip old posts
                if last_pub_date and pub_date <= last_pub_date:
                    if pub_date < last_pub_date:
                        continue
                    if pub_date == last_pub_date and post_id == last_id:
                        continue

                if last_id and post_id == last_id:
                    continue

                raw_post = self._parse_entry(entry, pub_date, post_id)
                if raw_post:
                    new_posts.append(raw_post)

            if new_posts:
                return PollResult(
                    posts=new_posts, db_last_id=last_id, feed_newest_id=newest_entry_id
                )

            attempts += 1

        logger.warning(
            "No new Twitter posts found after attempts",
            username=self.twitter_username,
            attempts=attempts,
            feed_url=safe_rsshub_log(last_feed_url) if last_feed_url else None,
        )
        return PollResult(posts=[], db_last_id=last_id, feed_newest_id=feed_newest_id)

    def _get_base_url(self, feed_url: str) -> str:
        """Return base RSSHub URL from full feed URL."""
        suffix = f"/twitter/user/{self.twitter_username}"
        parsed = urlparse(feed_url)
        if parsed.path.endswith(suffix):
            base_path = parsed.path[: -len(suffix)]
            return urlunparse((parsed.scheme, parsed.netloc, base_path, "", "", ""))
        return feed_url

    async def update_offset(self, post: RawPost) -> None:
        """Update last processed offset."""
        if post.post_id and post.published_at:
            await self._update_offset(post.post_id, post.published_at)

    def _get_entry_id(self, entry: Any) -> str:
        """Get unique ID for entry."""
        if hasattr(entry, "id"):
            return str(entry.id)
        if hasattr(entry, "link"):
            return str(entry.link)
        return str(hash(entry.title) if hasattr(entry, "title") else datetime.utcnow().timestamp())

    def _parse_date(self, entry: Any) -> datetime:
        """Parse publication date."""
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            return datetime(*entry.published_parsed[:6])
        if hasattr(entry, "updated_parsed") and entry.updated_parsed:
            return datetime(*entry.updated_parsed[:6])

        for date_attr in ["published", "updated", "created"]:
            if hasattr(entry, date_attr):
                try:
                    return date_parser.parse(getattr(entry, date_attr))
                except Exception:
                    pass

        return datetime.utcnow()

    def _parse_entry(self, entry: Any, pub_date: datetime, post_id: str) -> RawPost:
        """Convert RSS entry to RawPost."""
        # Extract content
        content_html = ""
        if hasattr(entry, "content"):
            for c in entry.content:
                if c.get("value"):
                    content_html += c.get("value", "") + "\n"

        if not content_html and hasattr(entry, "summary"):
            content_html = entry.summary
        if not content_html and hasattr(entry, "description"):
            content_html = entry.description
        if not content_html and hasattr(entry, "title"):
            content_html = str(entry.title)
        if not content_html and hasattr(entry, "link"):
            content_html = str(entry.link)

        # Extract media
        media = []

        # 1. Structural media extraction (media_content)
        if hasattr(entry, "media_content"):
            for m in entry.media_content:
                url = m.get("url")
                if url:
                    media_type = m.get("type", "")
                    if media_type.startswith("video"):
                        media.append(Media(type="video", url=str(url)))
                    else:
                        media.append(Media(type="image", url=str(url)))

        # 2. HTML media extraction (img tags in description)
        if content_html:
            soup = BeautifulSoup(content_html, "html.parser")

            # Find images not in blockquotes (quotes usually repeat media)
            for img in soup.find_all("img"):
                if img.find_parent("div", class_="rsshub-quote") or img.find_parent("blockquote"):
                    continue

                src = img.get("src")
                if src and not any(m.url == str(src) for m in media):
                    media.append(Media(type="image", url=str(src)))

            # Pre-clean text: handle <br> and basic formatting
            for br in soup.find_all("br"):
                br.replace_with("\n")

            # We don't do full sanitization here, it's done in post_delivery.py
            # But we might want to get clean text for scoring if needed.
            # However, post_delivery expects text to be HTML, so we keep it.
            # Twitter RSS often has messy HTML, but let's keep it as is for now
            # to match the Telegram approach where we keep allowed tags.

        return RawPost(
            source="twitter",
            channel=self.offset_key,
            post_id=post_id,
            url=str(getattr(entry, "link", f"https://twitter.com/{self.twitter_username}")),
            text=content_html,  # Still return HTML as text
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


__all__ = ["TwitterRSSSource"]

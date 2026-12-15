"""
Telegram RSS source implementation.

Fetches posts from Telegram channels via RSSHub.
"""

import asyncio
import re
from datetime import datetime
from typing import Any

import feedparser
import httpx
from bs4 import BeautifulSoup
from bs4.element import Tag

from core.config import config
from core.logger import log_metric, logger
from database.models import RSSOffset
from database.session import get_session
from services.content_sources import ContentSource
from services.ingestion_schemas import UNSUPPORTED_MESSAGE_NOTICE, Media, PollResult, RawPost
from services.rsshub_manager import rsshub_manager, rsshub_request_target, safe_rsshub_log
from services.utils import normalize_telegram_url


class TelegramRSSSource(ContentSource):
    """
    RSS-based content source for Telegram channels.

    Uses RSSHub to fetch posts from public Telegram channels.
    Supports multiple RSSHub URLs with fallback.
    """

    def __init__(self, channel_username: str):
        """
        Initialize RSS source for a Telegram channel.

        Args:
            channel_username: Public username of the Telegram channel (e.g., "whackdoor")
        """
        self.channel_username = channel_username
        self.channel_title: str | None = None  # Will be extracted from RSS feed
        self.feed_urls = [self._feed_url(url) for url in config.rss.hubs.urls]

    def _feed_url(self, base_url: str) -> str:
        return f"{base_url}/telegram/channel/{self.channel_username}/includeUnsupportedMsg=1"

    async def _get_working_feed_url(
        self, exclude_urls: set[str] | None = None
    ) -> tuple[str | None, str | None]:
        """
        Try to find a working RSS feed URL by testing each RSSHub instance.

        Returns:
            Tuple of (working_url, content) or (None, None) if all failed.
        """
        category = "telegram"
        ordered_urls = rsshub_manager.get_ordered_urls(category)
        exclude_urls = exclude_urls or set()
        parser_loop = asyncio.get_running_loop()

        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            for base_url in ordered_urls:
                try:
                    request_base_url, auth = rsshub_request_target(base_url)
                    if request_base_url in exclude_urls:
                        continue

                    feed_url = self._feed_url(request_base_url)
                    # Test URL with GET request (some RSSHub instances block HEAD via Cloudflare)
                    response = await client.get(
                        feed_url,
                        headers={"User-Agent": rsshub_manager.get_random_ua()},
                        auth=auth,
                    )

                    # Check if response contains RSS data
                    content_type = response.headers.get("content-type", "").lower()
                    content = response.text
                    content_lc = content.lower()

                    # Skip if content-type is HTML (common for error pages)
                    if "text/html" in content_type:
                        logger.debug(
                            "RSS URL returned HTML instead of XML",
                            url=safe_rsshub_log(feed_url),
                            status=response.status_code,
                            content_type=content_type,
                        )
                        rsshub_manager.mark_failure(category, base_url)
                        continue

                    is_rss = response.status_code == 200 and (
                        "xml" in content_type
                        or "rss" in content_type
                        or ("<rss" in content_lc or "<?xml" in content_lc)
                    )

                    if not is_rss:
                        rsshub_manager.mark_failure(category, base_url)
                        logger.debug(
                            "RSS URL not valid",
                            url=safe_rsshub_log(feed_url),
                            status=response.status_code,
                            content_type=response.headers.get("content-type", "unknown"),
                        )
                        continue

                    feed = await parser_loop.run_in_executor(None, feedparser.parse, content)
                    if feed.get("bozo") and feed.bozo and not feed.entries:
                        logger.warning(
                            "RSS URL parsing error",
                            channel=self.channel_username,
                            feed_url=safe_rsshub_log(feed_url),
                            error=safe_rsshub_log(feed.bozo_exception),
                        )
                        rsshub_manager.mark_failure(category, base_url)
                        continue

                    if not feed.entries:
                        logger.debug(
                            "RSS URL has no entries",
                            url=safe_rsshub_log(feed_url),
                            channel=self.channel_username,
                        )
                        continue

                    if feed.get("bozo") and feed.bozo:
                        logger.warning(
                            "RSS feed parsing warning",
                            channel=self.channel_username,
                            feed_url=safe_rsshub_log(feed_url),
                            error=safe_rsshub_log(feed.bozo_exception),
                        )

                    logger.debug(
                        "Working RSS URL found",
                        url=safe_rsshub_log(feed_url),
                        channel=self.channel_username,
                    )
                    rsshub_manager.mark_success(category, base_url)
                    return feed_url, content
                except Exception as e:
                    rsshub_manager.mark_failure(category, base_url)
                    logger.debug(
                        "RSS URL failed",
                        url=safe_rsshub_log(base_url),
                        error=safe_rsshub_log(e),
                    )
                    continue

        logger.warning(
            "All RSS URLs failed",
            channel=self.channel_username,
            urls=safe_rsshub_log(ordered_urls),
        )
        return None, None

    async def poll(self) -> PollResult:
        """
        Poll RSS feed and return PollResult with new posts.
        """
        attempts = 0
        max_attempts = 2
        excluded_urls: set[str] = set()
        last_post_id = await self._get_last_post_id()
        parse_loop = asyncio.get_running_loop()
        newest_post_id: str | None = None

        while attempts < max_attempts:
            feed_url, content = await self._get_working_feed_url(excluded_urls)
            if not feed_url or not content:
                logger.error("No working RSS feed URL found", channel=self.channel_username)
                return PollResult(posts=[])

            excluded_urls.add(self._get_base_url(feed_url))

            try:
                feed = await parse_loop.run_in_executor(None, feedparser.parse, content)
            except Exception as e:
                logger.error(
                    "Error polling RSS feed",
                    channel=self.channel_username,
                    feed_url=safe_rsshub_log(feed_url),
                    error=safe_rsshub_log(e),
                )
                attempts += 1
                continue

            if feed.get("bozo") and feed.bozo and not feed.entries:
                logger.warning(
                    "RSS feed parsing error",
                    channel=self.channel_username,
                    feed_url=safe_rsshub_log(feed_url),
                    error=safe_rsshub_log(feed.bozo_exception),
                )
                attempts += 1
                continue

            if not feed.entries:
                logger.debug(
                    "No entries in RSS feed",
                    channel=self.channel_username,
                    feed_url=safe_rsshub_log(feed_url),
                )
                attempts += 1
                continue

            # Extract channel title from feed metadata
            if hasattr(feed, "feed") and hasattr(feed.feed, "title") and feed.feed.title:
                self.channel_title = feed.feed.title.strip()

            # Identify newest ID in the feed
            newest_post_id = self._extract_post_id(feed.entries[0].link) if feed.entries else None
            latest_post_id = newest_post_id
            if not self._has_fresh_entries(feed, last_post_id):
                attempts += 1
                continue

            new_posts = []

            # Process entries in reverse order (oldest first)
            # RSS feeds typically have newest entries first
            for entry in reversed(feed.entries):
                post_id = self._extract_post_id(entry.link)

                if not post_id:
                    logger.warning("Could not extract post ID from URL", url=entry.link)
                    continue

                # Skip already processed posts
                if last_post_id and int(post_id) <= last_post_id:
                    continue

                # Parse post content
                raw_post = self._parse_entry(entry)
                if raw_post:
                    new_posts.append(raw_post)

            if new_posts:
                return PollResult(
                    posts=new_posts,
                    db_last_id=str(last_post_id) if last_post_id else None,
                    feed_newest_id=latest_post_id,
                )

            attempts += 1

        logger.warning(
            "No new Telegram posts found after attempts",
            channel=self.channel_username,
            attempts=attempts,
        )
        return PollResult(
            posts=[],
            db_last_id=str(last_post_id) if last_post_id else None,
            feed_newest_id=newest_post_id,
        )

    def _get_base_url(self, feed_url: str) -> str:
        """Return base RSSHub URL from full feed URL."""
        suffix = self._feed_url("")
        if feed_url.endswith(suffix):
            return feed_url[: -len(suffix)]
        return feed_url

    @staticmethod
    def _has_fresh_entries(feed: Any, last_post_id: int | None) -> bool:
        """Check if feed has at least one post newer than current cursor."""
        if last_post_id is None:
            return True

        for entry in feed.entries:
            raw_link = getattr(entry, "link", "")
            link = str(raw_link)
            normalized = normalize_telegram_url(link)
            if not normalized:
                continue
            match = re.search(r"/(\d+)$", normalized)
            if not match:
                continue
            post_id = int(match.group(1))
            if post_id > last_post_id:
                return True

        return False

    async def update_offset(self, post: RawPost) -> None:
        """Update last processed post ID."""
        if post.post_id:
            await self._update_last_post_id(post.post_id)

    def _extract_post_id(self, url: str) -> str | None:
        """
        Extract post ID from Telegram URL.

        Example: https://t.me/whackdoor/25150 -> "25150"
        """
        normalized_url = normalize_telegram_url(url)
        if not normalized_url:
            return None
        match = re.search(r"/(\d+)$", normalized_url)
        return match.group(1) if match else None

    def _parse_entry(self, entry: Any) -> RawPost | None:
        """
        Parse RSS entry into RawPost.

        Extracts text, media URLs, and metadata from HTML content.
        Preserves safe HTML tags (a, b, i, etc.).
        """
        try:
            # 1. Extract title and summary
            # Note: RSS entries are often FeedParserDict-like objects.
            entry_title = getattr(entry, "title", None)
            summary_html = getattr(entry, "summary", None) or ""
            if not isinstance(summary_html, str):
                summary_html = str(summary_html)
            if not summary_html and hasattr(entry, "description"):
                summary_html = getattr(entry, "description", "")
                if not isinstance(summary_html, str):
                    summary_html = str(summary_html)
            if not summary_html and entry_title:
                summary_html = str(entry_title)

            # Parse HTML content
            soup = BeautifulSoup(summary_html, "html.parser")
            visible_strings = [re.sub(r"\s+", " ", text).strip() for text in soup.stripped_strings]
            unsupported_message = visible_strings == [
                "Please open Telegram to view this post",
                "VIEW IN TELEGRAM",
            ]

            # Normalize Telegram links inside HTML
            for a in soup.find_all("a"):
                href = a.get("href")
                if href:
                    href_str = str(href)
                    normalized = normalize_telegram_url(href_str)
                    if normalized and normalized != href_str:
                        a["href"] = normalized

            # 2. Extract media BEFORE cleaning HTML
            media = []
            media.extend(self._extract_images(soup))
            media.extend(self._extract_videos(soup))

            # 4. Clean HTML summary while preserving allowed tags
            allowed_tags = [
                "a",
                "b",
                "strong",
                "i",
                "em",
                "u",
                "ins",
                "s",
                "strike",
                "del",
                "code",
                "pre",
                "tg-emoji",
                "tg-spoiler",
                "blockquote",
            ]

            # Pre-processing: replace <br> with \n
            for br in soup.find_all("br"):
                br.replace_with("\n")

            # Remove unsafe and already extracted media tags; retain text from unknown wrappers.
            #
            # Important: iterate from deepest tags upwards. If we decompose a tag, BeautifulSoup may
            # null out attrs on descendants, and later calls like tag.get(...) would crash with
            # "'NoneType' object has no attribute 'get'".
            for tag in reversed(list(soup.find_all(True))):
                tag_name = getattr(tag, "name", None)
                if not isinstance(tag_name, str):
                    continue
                if getattr(tag, "attrs", None) is None:
                    # Tag may have been decomposed by an earlier operation on a parent.
                    continue

                tag_name_lower = tag_name.lower()
                if tag_name_lower in {"script", "style", "noscript", "img", "video", "source"}:
                    tag.decompose()
                    continue
                if tag_name_lower in allowed_tags:
                    continue

                classes = tag.get("class")
                class_list = classes if isinstance(classes, list) else []
                is_spoiler = tag_name_lower == "span" and "tg-spoiler" in class_list
                if is_spoiler:
                    continue
                if tag_name_lower in {"p", "div"} and tag.get_text(strip=True):
                    tag.insert_before(soup.new_string("\n\n"))
                    tag.insert_after(soup.new_string("\n\n"))
                tag.unwrap()

            # Get cleaned HTML
            # decode_contents() returns the HTML inside the root (which is <html><body>...</body></html> usually)
            # but BeautifulSoup parser on a snippet might just have the tags.
            text_html = soup.decode_contents().strip()

            if not text_html and media == [] and entry_title:
                text_html = str(entry_title)

            # Clean up excessive newlines
            text_html = re.sub(r"\n{3,}", "\n\n", text_html)

            # Parse publication date
            published_at = self._parse_published_date(entry)

            raw_link = getattr(entry, "link", None) or ""
            link = raw_link if isinstance(raw_link, str) else str(raw_link)
            normalized_link = normalize_telegram_url(link)
            post_id = self._extract_post_id(normalized_link or link)
            if not post_id:
                return None
            if unsupported_message:
                text_html = f"{self.channel_username}/{post_id} {UNSUPPORTED_MESSAGE_NOTICE}"
                log_metric(
                    "Telegram unsupported message detected",
                    metric_type="telegram_unsupported",
                    event="telegram_unsupported_detected",
                    channel=self.channel_username,
                    post_id=post_id,
                )
            return RawPost(
                source="telegram",
                channel=self.channel_username,
                post_id=post_id,
                url=normalized_link or link,
                text=text_html,
                media=media,
                published_at=published_at,
                event_type="unsupported_notice" if unsupported_message else "post",
            )

        except Exception as e:
            raw_link = getattr(entry, "link", None)
            raw_summary = getattr(entry, "summary", None)
            summary_str = raw_summary if isinstance(raw_summary, str) else str(raw_summary or "")
            summary_preview = re.sub(r"\s+", " ", summary_str).strip()[:400]

            logger.exception(
                "Error parsing RSS entry",
                channel=self.channel_username,
                url=raw_link,
                entry_type=type(entry).__name__,
                entry_title=entry_title,
                summary_len=len(summary_str),
                summary_preview=summary_preview,
                error=str(e),
            )
            return None

    def _extract_images(self, soup: BeautifulSoup) -> list[Media]:
        """Extract image URLs from HTML."""
        images = []
        for img in soup.find_all("img"):
            # Skip images inside blockquotes (usually quoted replies or link previews),
            # but keep Telegram "Video is too big" placeholders.
            blockquote_parent = img.find_parent("blockquote")
            if blockquote_parent and not self._is_failed_video_blockquote(blockquote_parent):
                continue

            src = img.get("src")
            if src:
                # Handle relative URLs if necessary (RSSHub usually provides absolute)
                images.append(Media(type="image", url=str(src)))
        return images

    @staticmethod
    def _is_failed_video_blockquote(blockquote: Tag) -> bool:
        """Detect Telegram's fallback blockquote for oversized videos."""
        text = blockquote.get_text(" ", strip=True)
        return "video is too big" in text.lower()

    def _extract_videos(self, soup: BeautifulSoup) -> list[Media]:
        """Extract video URLs from HTML."""
        videos = []
        for video in soup.find_all("video"):
            if video.find_parent("blockquote"):
                continue
            src = video.get("src")
            if not src:
                # Check for <source> tags
                source_tag = video.find("source")
                if source_tag:
                    src = source_tag.get("src")

            if src:
                videos.append(Media(type="video", url=str(src)))
        return videos

    def _extract_links(self, soup: BeautifulSoup, exclude_media: bool = False) -> list[str]:
        """Extract link URLs from HTML."""
        # This method is now less critical as we keep <a> tags in _parse_entry,
        # but kept for compatibility or internal logic.
        links = []
        for a in soup.find_all("a"):
            href = a.get("href")
            if href:
                url = str(href)
                if exclude_media:
                    if any(
                        url.lower().endswith(ext)
                        for ext in [".jpg", ".jpeg", ".png", ".gif", ".mp4", ".webm"]
                    ):
                        continue
                links.append(url)
        return links

    def _parse_published_date(self, entry: Any) -> datetime:
        """Parse publication date from RSS entry."""
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            return datetime(*entry.published_parsed[:6])

        # Fallback to current time if parsing fails
        return datetime.now()

    async def _get_last_post_id(self) -> int | None:
        """Get last processed post ID for this channel."""
        async with get_session() as session:
            offset = await session.get(RSSOffset, self.channel_username)
            if offset and offset.last_post_id.isdigit():
                return int(offset.last_post_id)
            return None

    async def _update_last_post_id(self, post_id: int | str) -> None:
        """Update last processed post ID for this channel."""
        async with get_session() as session:
            offset = await session.get(RSSOffset, self.channel_username)
            if offset:
                offset.last_post_id = str(post_id)
            else:
                offset = RSSOffset(
                    channel_username=self.channel_username, last_post_id=str(post_id)
                )
                session.add(offset)
            await session.commit()


__all__ = ["TelegramRSSSource"]

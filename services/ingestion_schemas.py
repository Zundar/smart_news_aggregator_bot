"""
Data schemas for ingestion pipeline.

Unifies data format across all content sources.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

type PostEventType = Literal["post", "unsupported_notice"]
UNSUPPORTED_MESSAGE_NOTICE = "🚫 Telegram не отдает содержимое этой публикации через RSSHub."


@dataclass
class Media:
    """Represents a media attachment (image/video)."""

    type: str  # "image" | "video"
    url: str


@dataclass
class RawPost:
    """
    Unified representation of a post from any content source.

    All content sources must return this format.
    """

    source: str  # "telegram"
    channel: str  # username канала (e.g., "whackdoor")
    post_id: str  # ID поста (из URL, монотонно возрастающий)
    url: str  # ссылка на пост
    text: str  # plain text
    media: list[Media]  # список медиа
    published_at: datetime
    event_type: PostEventType = "post"


@dataclass
class PollResult:
    """
    Result of a content source poll.
    Contains found posts and metadata for logging/offset tracking.
    """

    posts: list[RawPost]
    db_last_id: str | None = None
    feed_newest_id: str | None = None


__all__ = [
    "Media",
    "PollResult",
    "PostEventType",
    "RawPost",
    "UNSUPPORTED_MESSAGE_NOTICE",
]

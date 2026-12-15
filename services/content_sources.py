"""
Content source abstractions and implementations.

Provides unified interface for different content sources:
- RSS feeds (Telegram via RSSHub)
- Future: direct API sources, etc.
"""

from abc import ABC, abstractmethod

from services.ingestion_schemas import PollResult, RawPost


class ContentSource(ABC):
    """
    Abstract base class for content sources.

    All content sources must implement the poll() method that returns a PollResult.
    """

    @abstractmethod
    async def poll(self) -> PollResult:
        """Fetch and process new posts, returning a PollResult."""
        ...

    @abstractmethod
    async def update_offset(self, post: RawPost) -> None:
        """Update the last processed offset for this source."""
        ...


__all__ = ["ContentSource"]

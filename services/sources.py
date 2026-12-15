"""
Source management service.

Handles adding/removing news sources (channels) and tracking their status.
"""

from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from core.logger import logger
from database.models import Source
from database.session import get_session


@dataclass
class SourceInfo:
    """Information about a source."""

    id: int
    source_id: int | None
    title: str
    username: str | None
    is_active: bool
    priority: float


class SourceService:
    """Service for managing news sources."""

    async def add_source(
        self,
        source_id: int | None = None,
        title: str = "",
        username: str | None = None,
        priority: float = 1.0,
        type: str = "telegram",
        feed_url: str | None = None,
    ) -> Source | None:
        """
        Add a new source (channel).

        Args:
            source_id: Telegram channel ID (optional)
            title: Channel title
            username: Channel username (optional for RSS)
            priority: Source priority (default 1.0)
            type: Source type (telegram, rss, twitter)
            feed_url: RSS feed URL (for rss/twitter)

        Returns:
            Created Source or None if already exists
        """
        try:
            async with get_session() as session:
                # Check if source with this username already exists
                if username:
                    stmt = select(Source).where(Source.username == username)
                    result = await session.execute(stmt)
                    existing = result.scalar_one_or_none()
                    if existing:
                        logger.debug("Source already exists by username", username=username)
                        return existing

                # Check by feed_url for RSS
                if feed_url and type != "telegram":
                    stmt = select(Source).where(Source.feed_url == feed_url)
                    result = await session.execute(stmt)
                    existing = result.scalar_one_or_none()
                    if existing:
                        logger.debug("Source already exists by feed_url", feed_url=feed_url)
                        return existing

                source = Source(
                    source_id=source_id,
                    title=title or (f"@{username}" if username else "Unnamed"),
                    username=username,
                    priority=priority,
                    is_active=True,
                    type=type,
                    feed_url=feed_url,
                )
                session.add(source)
                await session.flush()

                logger.info(
                    "Source added",
                    source_id=source_id,
                    title=source.title,
                )
                return source

        except IntegrityError as e:
            logger.warning("Source already exists (integrity error)", error=str(e))
            return None

    async def remove_source(self, source_id: int) -> bool:
        """
        Remove a source by Telegram ID.

        Args:
            source_id: Telegram channel ID

        Returns:
            True if removed, False if not found
        """
        async with get_session() as session:
            stmt = delete(Source).where(Source.source_id == source_id)
            result = await session.execute(stmt)

            removed = int(getattr(result, "rowcount", 0) or 0)
            if removed > 0:
                logger.info("Source removed", source_id=source_id)
                return True
            return False

    async def get_source(self, source_id: int) -> SourceInfo | None:
        """Get source by Telegram ID."""
        async with get_session() as session:
            stmt = select(Source).where(Source.source_id == source_id)
            result = await session.execute(stmt)
            source = result.scalar_one_or_none()

            if source:
                return SourceInfo(
                    id=source.id,
                    source_id=source.source_id,
                    title=source.title,
                    username=source.username,
                    is_active=source.is_active,
                    priority=source.priority,
                )
            return None

    async def get_source_by_internal_id(self, internal_id: int) -> SourceInfo | None:
        """Get source by internal database ID."""
        async with get_session() as session:
            stmt = select(Source).where(Source.id == internal_id)
            result = await session.execute(stmt)
            source = result.scalar_one_or_none()

            if source:
                return SourceInfo(
                    id=source.id,
                    source_id=source.source_id,
                    title=source.title,
                    username=source.username,
                    is_active=source.is_active,
                    priority=source.priority,
                )
            return None

    async def update_source_title(self, username: str, new_title: str) -> bool:
        """
        Update source title if it changed.

        Args:
            username: Channel username
            new_title: New title from RSS feed

        Returns:
            True if updated, False otherwise
        """
        if not new_title or not username:
            return False

        async with get_session() as session:
            stmt = select(Source).where(Source.username == username)
            result = await session.execute(stmt)
            source = result.scalar_one_or_none()

            if not source:
                return False

            # Only update if title is different and not just @username
            current_title = source.title or ""
            if current_title == new_title:
                return False

            # Don't overwrite meaningful titles with @username format
            if new_title.startswith("@") and not current_title.startswith("@"):
                return False

            source.title = new_title
            logger.info("Source title updated", username=username, old=current_title, new=new_title)
            return True

    async def list_sources(self, active_only: bool = True) -> list[SourceInfo]:
        """
        List all sources.

        Args:
            active_only: If True, only return active sources

        Returns:
            List of SourceInfo
        """
        async with get_session() as session:
            stmt = select(Source)
            if active_only:
                stmt = stmt.where(Source.is_active)
            stmt = stmt.order_by(Source.priority.desc(), Source.title)

            result = await session.execute(stmt)
            sources = result.scalars().all()

            return [
                SourceInfo(
                    id=s.id,
                    source_id=s.source_id,
                    title=s.title,
                    username=s.username,
                    is_active=s.is_active,
                    priority=s.priority,
                )
                for s in sources
            ]

    async def toggle_source(self, source_id: int) -> bool | None:
        """
        Toggle source active status.

        Returns:
            New status (True/False) or None if not found
        """
        async with get_session() as session:
            stmt = select(Source).where(Source.source_id == source_id)
            result = await session.execute(stmt)
            source = result.scalar_one_or_none()

            if not source:
                return None

            source.is_active = not source.is_active
            await session.flush()

            logger.info(
                "Source toggled",
                source_id=source_id,
                is_active=source.is_active,
            )
            return source.is_active

    async def get_source_by_username(self, username: str) -> SourceInfo | None:
        """
        Get source by username, title match, or feed_url.

        Tries multiple matching strategies (filtering on Python side for Unicode safety):
        1. Exact username match
        2. Title contains the search query
        3. Feed URL contains the search query
        """
        async with get_session() as session:
            # Get all active sources (or all if we want to include inactive)
            stmt = select(Source)
            result = await session.execute(stmt)
            sources = result.scalars().all()

            query = username.lower()

            # 1. Try exact username match first
            for s in sources:
                if s.username and s.username.lower() == query:
                    return self._to_info(s)

            # 2. Try title contains
            for s in sources:
                if s.title and query in s.title.lower():
                    return self._to_info(s)

            # 3. Try feed_url contains
            for s in sources:
                if s.feed_url and query in s.feed_url.lower():
                    return self._to_info(s)

            return None

    def _to_info(self, s: Source) -> SourceInfo:
        """Convert Source model to SourceInfo dataclass."""
        return SourceInfo(
            id=s.id,
            source_id=s.source_id,
            title=s.title,
            username=s.username,
            is_active=s.is_active,
            priority=s.priority,
        )


__all__ = ["SourceService", "SourceInfo"]

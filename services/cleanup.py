"""
Cleanup service for removing old cached data.

Handles:
- Removing photo_data from old messages
- Optional: removing old messages entirely
"""

from datetime import datetime, timedelta

from sqlalchemy import func, select, update

from core.logger import logger
from database.models import Message
from database.session import get_session


class CleanupService:
    """Service for cleaning up old cached data."""

    def __init__(self, photo_retention_days: int = 7):
        """
        Initialize cleanup service.

        Args:
            photo_retention_days: Days to keep photo data (default 7)
        """
        self.photo_retention_days = photo_retention_days

    async def cleanup_old_photos(self) -> int:
        """
        Remove photo_data from messages older than retention period.

        Returns:
            Number of messages cleaned
        """
        cutoff_date = datetime.utcnow() - timedelta(days=self.photo_retention_days)

        async with get_session() as session:
            # Update messages with photo_data older than cutoff
            stmt = (
                update(Message)
                .where(Message.created_at < cutoff_date)
                .where(Message.photo_data.isnot(None))
                .values(photo_data=None)
            )
            result = await session.execute(stmt)
            cleaned = int(getattr(result, "rowcount", 0) or 0)

        if cleaned > 0:
            logger.info(
                "Cleaned up old photos",
                count=cleaned,
                retention_days=self.photo_retention_days,
            )

        return cleaned

    async def get_storage_stats(self) -> dict[str, float | int]:
        """
        Get storage statistics.

        Returns:
            Dict with storage info
        """
        async with get_session() as session:
            # Total messages
            total_stmt = select(func.count(Message.id))
            total = (await session.execute(total_stmt)).scalar() or 0

            # Messages with photos
            photos_stmt = select(func.count(Message.id)).where(Message.photo_data.isnot(None))
            with_photos = (await session.execute(photos_stmt)).scalar() or 0

            # Approximate photo storage size
            size_stmt = select(func.sum(func.length(Message.photo_data))).where(
                Message.photo_data.isnot(None)
            )
            photo_bytes = (await session.execute(size_stmt)).scalar() or 0

        return {
            "total_messages": total,
            "messages_with_photos": with_photos,
            "photo_storage_mb": round(photo_bytes / 1024 / 1024, 2),
        }


__all__ = ["CleanupService"]

"""
Statistics service for generating channel activity reports.
"""

from datetime import datetime, timedelta
from typing import TypedDict

from sqlalchemy import and_, case, func, select

from core.config import config
from core.logger import logger
from database.models import Message, Source
from database.session import get_session


class StatisticsService:
    """Service for collecting and aggregating channel statistics."""

    async def get_channel_stats(self, days: int = 7) -> list["ChannelStats"]:
        """
        Get statistics for all active channels over the last N days.

        Args:
            days: Number of days to look back.

        Returns:
            List of dicts with channel stats.
        """
        cutoff_date = datetime.utcnow() - timedelta(days=days)

        async with get_session() as session:
            # Query to aggregate stats per source
            # We enforce Source.is_active=True to show only relevant channels
            stmt = (
                select(
                    Source.title,
                    Source.username,
                    Source.type,
                    func.count(Message.id).label("total_msgs"),
                    func.sum(
                        case((Message.spam_score >= config.ad_detection.spam_threshold, 1), else_=0)
                    ).label("spam_count"),
                    func.sum(case((Message.spam_score < 0.3, 1), else_=0)).label(
                        "interesting_count"
                    ),
                    func.avg(Message.spam_score).label("avg_spam_score"),
                )
                .join(Source, Message.source_fk == Source.id)
                .where(and_(Message.created_at >= cutoff_date, Source.is_active))
                .group_by(Source.id)
                .order_by(func.count(Message.id).desc())
            )

            try:
                result = await session.execute(stmt)
                rows = result.all()

                stats: list[ChannelStats] = []
                for row in rows:
                    title, username, source_type, total, spam, interesting, avg_score = row

                    # Prevent division by zero
                    if not total:
                        continue

                    daily_avg = total / days
                    spam_pct = (spam / total) * 100
                    interesting_pct = (interesting / total) * 100

                    stats.append(
                        {
                            "title": title or "Unknown",
                            "username": username or "—",
                            "type": source_type,
                            "total": total,
                            "daily_avg": round(daily_avg, 1),
                            "spam_count": spam,
                            "spam_pct": round(spam_pct, 1),
                            "interesting_count": interesting,
                            "interesting_pct": round(interesting_pct, 1),
                            "avg_spam_score": round(avg_score, 2) if avg_score else 0.0,
                        }
                    )

                return stats

            except Exception as e:
                logger.error("Failed to collect stats", error=str(e))
                return []


class ChannelStats(TypedDict):
    title: str
    username: str
    type: str
    total: int
    daily_avg: float
    spam_count: int
    spam_pct: float
    interesting_count: int
    interesting_pct: float
    avg_spam_score: float

import asyncio
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.logger import logger, setup_logging


async def test_statistics_service() -> None:
    """Test statistics service logic with real DB query but no bot"""
    from services.stats import StatisticsService

    logger.info("TEST: Statistics Service")
    service = StatisticsService()

    try:
        stats = await service.get_channel_stats(days=30)
        logger.info(f"Retrieved stats for {len(stats)} channels")

        for s in stats:
            logger.info(f"Channel: {s['title']}")
            logger.info(f" - Total: {s['total']}")
            logger.info(f" - Avg: {s['daily_avg']}")
            logger.info(f" - Spam: {s['spam_pct']}%")
            logger.info(f" - Interesting: {s['interesting_pct']}%")

        if not stats:
            logger.warning("No stats found (maybe empty DB?)")

    except Exception as e:
        logger.error("Test failed", error=str(e))


if __name__ == "__main__":
    setup_logging()
    asyncio.run(test_statistics_service())

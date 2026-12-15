"""
Global state for bot components.

Provides access to shared services from handlers.
"""

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from services.rss_polling import RSSPollingService


# Global RSS polling service instance
_rss_polling_service: Optional["RSSPollingService"] = None


def set_rss_polling_service(service: "RSSPollingService") -> None:
    """Set the global RSS polling service instance."""
    global _rss_polling_service
    _rss_polling_service = service


def get_rss_polling_service() -> Optional["RSSPollingService"]:
    """Get the global RSS polling service instance."""
    return _rss_polling_service


__all__ = ["set_rss_polling_service", "get_rss_polling_service"]

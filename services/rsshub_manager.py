import random
import re
import time
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

import httpx

from core.config import config
from core.logger import logger

_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)


def rsshub_request_target(base_url: str) -> tuple[str, httpx.BasicAuth | None]:
    """Return a credential-free endpoint and endpoint-scoped Basic Auth."""
    parsed = urlsplit(base_url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Invalid RSSHub endpoint")
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port else host
    clean_url = urlunsplit((parsed.scheme, netloc, parsed.path.rstrip("/"), "", ""))
    auth = None
    if parsed.username is not None:
        auth = httpx.BasicAuth(unquote(parsed.username), unquote(parsed.password or ""))
    return clean_url, auth


def safe_rsshub_log(value: Any) -> Any:
    """Remove RSSHub credentials and non-path URL data before logging."""
    if isinstance(value, (list, tuple, set)):
        return [safe_rsshub_log(item) for item in value]
    text = str(value)

    def sanitize(match: re.Match[str]) -> str:
        try:
            return rsshub_request_target(match.group(0))[0]
        except (TypeError, ValueError):
            return "[INVALID_RSSHUB_URL]"

    return _URL_RE.sub(sanitize, text)


class RSSHubManager:
    """
    Manages RSSHub instances health, priority, and User-Agent rotation.
    Singleton pattern to share state across different pollers.
    """

    _instance: "RSSHubManager | None" = None
    _initialized: bool

    # Modern browser User-Agents for rotation
    USER_AGENTS = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36 Edg/119.0.0.0",
    ]

    def __new__(cls) -> "RSSHubManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return

        self.urls = list(config.rss.hubs.urls)
        # State stored as: {category: {url: value}}
        self.last_success_url: dict[str, str | None] = {}
        self.error_counts: dict[str, dict[str, int]] = {}
        self.excluded_until: dict[str, dict[str, float]] = {}
        self._url_priority = {url: index for index, url in enumerate(self.urls)}

        self.exclusion_threshold = config.rss.exclusion.threshold
        self.exclusion_duration = config.rss.exclusion.duration
        self.max_exclusion_duration = self.exclusion_duration * 8
        self._initialized = True

    def _init_category(self, category: str) -> None:
        """Initialize state for a new category if not exists."""
        if category not in self.error_counts:
            self.error_counts[category] = {url: 0 for url in self.urls}
            self.excluded_until[category] = {url: 0.0 for url in self.urls}
            self.last_success_url[category] = None

    def get_ordered_urls(self, category: str) -> list[str]:
        """Returns URLs in priority order for a specific category."""
        self._init_category(category)
        now = time.time()

        # Filter working URLs for this category
        available_urls = [
            url for url in self.urls if self.excluded_until[category].get(url, 0) < now
        ]

        # If all are excluded for this category, retry only the least penalized URL.
        if not available_urls:
            retry_url = min(
                self.urls,
                key=lambda url: (
                    self.excluded_until[category].get(url, 0.0),
                    self.error_counts[category].get(url, 0),
                    self._url_priority[url],
                ),
            )
            retry_after = max(self.excluded_until[category].get(retry_url, 0.0) - now, 0.0)
            logger.warning(
                f"All RSSHub URLs for category '{category}' are cooling down. "
                "Retrying least penalized instance.",
                url=safe_rsshub_log(retry_url),
                retry_after_seconds=round(retry_after, 1),
            )
            return [retry_url]

        # Priority: Last success first for this category
        last_success = self.last_success_url.get(category)
        ordered_urls = sorted(
            available_urls,
            key=lambda url: (self.error_counts[category].get(url, 0), self._url_priority[url]),
        )
        if last_success in ordered_urls:
            ordered_urls.remove(last_success)
            return [last_success] + ordered_urls

        return ordered_urls

    def mark_success(self, category: str, url: str) -> None:
        """Marks a URL as successful for a specific category."""
        self._init_category(category)
        self.last_success_url[category] = url
        self.error_counts[category][url] = 0
        self.excluded_until[category][url] = 0.0

    def mark_failure(self, category: str, url: str) -> None:
        """Records a failure and potentially excludes the URL for a category."""
        self._init_category(category)
        failures = self.error_counts[category].get(url, 0) + 1
        self.error_counts[category][url] = failures

        if failures >= self.exclusion_threshold:
            multiplier = 2 ** max(failures - self.exclusion_threshold, 0)
            backoff_seconds = min(
                int(self.exclusion_duration * multiplier * random.uniform(0.9, 1.1)),
                self.max_exclusion_duration,
            )
            until = time.time() + backoff_seconds
            self.excluded_until[category][url] = max(
                self.excluded_until[category].get(url, 0.0), until
            )
            logger.warning(
                f"RSSHub instance {safe_rsshub_log(url)} excluded for '{category}' due to repeated failures",
                failures=failures,
                backoff_seconds=backoff_seconds,
                until=time.strftime("%H:%M:%S", time.localtime(until)),
            )

        if self.last_success_url.get(category) == url:
            self.last_success_url[category] = None

    def get_random_ua(self) -> str:
        """Returns a random User-Agent from the pre-defined list."""
        return random.choice(self.USER_AGENTS)


# Singleton export
rsshub_manager = RSSHubManager()

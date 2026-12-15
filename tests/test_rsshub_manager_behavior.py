from pytest import MonkeyPatch

from services.rsshub_manager import RSSHubManager


def make_manager(urls: list[str]) -> RSSHubManager:
    RSSHubManager._instance = None
    manager = RSSHubManager()
    manager.urls = urls
    manager._url_priority = {url: index for index, url in enumerate(urls)}
    manager.last_success_url = {}
    manager.error_counts = {}
    manager.excluded_until = {}
    manager.exclusion_threshold = 3
    manager.exclusion_duration = 60
    manager.max_exclusion_duration = 480
    return manager


def test_get_ordered_urls_retries_least_penalized_when_all_excluded(
    monkeypatch: MonkeyPatch,
) -> None:
    manager = make_manager(["https://a.example", "https://b.example", "https://c.example"])
    category = "twitter:test_user"
    manager._init_category(category)

    now = 1_000.0
    monkeypatch.setattr("services.rsshub_manager.time.time", lambda: now)
    manager.excluded_until[category] = {
        "https://a.example": now + 90,
        "https://b.example": now + 15,
        "https://c.example": now + 30,
    }
    manager.error_counts[category] = {
        "https://a.example": 6,
        "https://b.example": 4,
        "https://c.example": 5,
    }

    assert manager.get_ordered_urls(category) == ["https://b.example"]


def test_mark_failure_uses_exponential_backoff(monkeypatch: MonkeyPatch) -> None:
    manager = make_manager(["https://a.example"])
    category = "twitter:test_user"
    manager._init_category(category)

    now = 2_000.0
    monkeypatch.setattr("services.rsshub_manager.time.time", lambda: now)
    monkeypatch.setattr("services.rsshub_manager.random.uniform", lambda _a, _b: 1.0)

    for _ in range(4):
        manager.mark_failure(category, "https://a.example")

    assert manager.error_counts[category]["https://a.example"] == 4
    assert manager.excluded_until[category]["https://a.example"] == now + 120

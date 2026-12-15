from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from services.rsshub_manager import RSSHubManager
from services.twitter_rss import TwitterRSSSource


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch) -> RSSHubManager:
    monkeypatch.setattr(RSSHubManager, "_instance", None)
    instance = RSSHubManager()
    instance.urls = ["https://primary.test", "https://fallback.test"]
    instance._url_priority = {url: i for i, url in enumerate(instance.urls)}
    instance.exclusion_threshold = 1
    monkeypatch.setattr("services.twitter_rss.rsshub_manager", instance)
    return instance


@pytest.fixture
def responses(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    statuses = {"a": 503, "b": 200}
    original_client = httpx.AsyncClient

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            statuses[request.url.path.rsplit("/", 1)[-1]],
            headers={"content-type": "application/xml"},
            text="<rss><channel><item><title>Post</title></item></channel></rss>",
        )

    monkeypatch.setattr(
        "services.twitter_rss.httpx.AsyncClient",
        lambda **kwargs: original_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    return statuses


@pytest.mark.asyncio
async def test_failure_a_does_not_exclude_primary_for_b(
    manager: RSSHubManager, responses: dict[str, int]
) -> None:
    a = TwitterRSSSource(1, "a")
    b = TwitterRSSSource(2, "b")
    assert await a._get_working_feed_url() == (None, None)
    assert manager.excluded_until[a.health_key][manager.urls[0]] > 0
    url, _ = await b._get_working_feed_url()
    assert url is not None and url.startswith(manager.urls[0])


@pytest.mark.asyncio
async def test_success_b_does_not_change_a_health(
    manager: RSSHubManager, responses: dict[str, int]
) -> None:
    a = TwitterRSSSource(1, "a")
    await a._get_working_feed_url()
    before = deepcopy(
        (
            manager.error_counts[a.health_key],
            manager.excluded_until[a.health_key],
            manager.last_success_url[a.health_key],
        )
    )
    await TwitterRSSSource(2, "b")._get_working_feed_url()
    assert before == (
        manager.error_counts[a.health_key],
        manager.excluded_until[a.health_key],
        manager.last_success_url[a.health_key],
    )


@pytest.mark.asyncio
async def test_exhaustion_log_distinguishes_cooldown_retry(
    monkeypatch: pytest.MonkeyPatch, manager: RSSHubManager, responses: dict[str, int]
) -> None:
    warning = Mock()
    monkeypatch.setattr("services.twitter_rss.logger.warning", warning)
    a = TwitterRSSSource(1, "a")
    await a._get_working_feed_url()
    warning.assert_called_with(
        "All Twitter RSS URLs failed", username="a", attempted_count=2, configured_count=2
    )
    warning.reset_mock()
    await a._get_working_feed_url()
    warning.assert_called_with(
        "No usable Twitter RSS URL available", username="a", attempted_count=1, configured_count=2
    )
    assert not any(call.args[0] == "All Twitter RSS URLs failed" for call in warning.call_args_list)


@pytest.mark.asyncio
async def test_poll_parse_exception_is_source_specific(
    monkeypatch: pytest.MonkeyPatch, manager: RSSHubManager
) -> None:
    a = TwitterRSSSource(1, "a")
    b = TwitterRSSSource(2, "b")
    primary = manager.urls[0]
    manager.mark_success(b.health_key, primary)
    before = deepcopy(
        (
            manager.error_counts[b.health_key],
            manager.excluded_until[b.health_key],
            manager.last_success_url[b.health_key],
        )
    )
    monkeypatch.setattr(a, "_get_offset", AsyncMock(return_value=(None, None)))
    monkeypatch.setattr(
        a,
        "_get_working_feed_url",
        AsyncMock(side_effect=[(primary + "/twitter/user/a?limit=50", "broken"), (None, None)]),
    )
    monkeypatch.setattr(
        "services.twitter_rss.feedparser.parse", Mock(side_effect=ValueError("broken feed"))
    )
    result = await a.poll()
    assert result.posts == []
    assert manager.error_counts[a.health_key][primary] == 1
    assert manager.excluded_until[a.health_key][primary] > 0
    assert before == (
        manager.error_counts[b.health_key],
        manager.excluded_until[b.health_key],
        manager.last_success_url[b.health_key],
    )
    assert "twitter" not in manager.error_counts

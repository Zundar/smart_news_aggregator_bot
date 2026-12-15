from datetime import datetime
from types import SimpleNamespace

import pytest

from core.config import config
from services.twitter_rss import TwitterRSSSource


def _entry(**kwargs: object) -> SimpleNamespace:
    return SimpleNamespace(
        **kwargs,
        link="https://twitter.com/testuser/status/999",
    )


def test_parse_entry_fallback_to_description_when_summary_empty() -> None:
    source = TwitterRSSSource(source_id=1, twitter_username="testuser")
    post = source._parse_entry(
        _entry(description="<p>desc</p>", summary="", title="Title"),
        datetime(2026, 6, 1, 12, 0, 0),
        "999",
    )

    assert post is not None
    assert post.text == "<p>desc</p>"


def test_parse_entry_fallback_to_title_when_summary_and_description_empty() -> None:
    source = TwitterRSSSource(source_id=1, twitter_username="testuser")
    post = source._parse_entry(
        _entry(summary="", description="", title="Title text"),
        datetime(2026, 6, 1, 12, 0, 0),
        "999",
    )

    assert post is not None
    assert post.text == "Title text"
    assert post.post_id == "999"


def test_parse_entry_fallback_to_link_when_no_text_or_title() -> None:
    source = TwitterRSSSource(source_id=1, twitter_username="testuser")
    post = source._parse_entry(
        _entry(summary="", description="", title=""),
        datetime(2026, 6, 1, 12, 0, 0),
        "999",
    )

    assert post is not None
    assert post.text == "https://twitter.com/testuser/status/999"


def test_build_feed_url_keeps_query_and_route(monkeypatch: pytest.MonkeyPatch) -> None:
    source = TwitterRSSSource(source_id=1, twitter_username="testuser")

    monkeypatch.setattr(config.rss.twitter, "route_params", "media")
    monkeypatch.setattr(config.rss.twitter, "query_params", "limit=50")

    assert (
        source._build_feed_url("https://example.com")
        == "https://example.com/twitter/user/testuser/media?limit=50"
    )


def test_build_feed_url_moves_query_like_route_params(monkeypatch: pytest.MonkeyPatch) -> None:
    source = TwitterRSSSource(source_id=1, twitter_username="testuser")

    monkeypatch.setattr(config.rss.twitter, "route_params", "limit=50&sorted=false")
    monkeypatch.setattr(config.rss.twitter, "query_params", "")

    assert (
        source._build_feed_url("https://example.com")
        == "https://example.com/twitter/user/testuser?limit=50&sorted=false"
    )


def test_get_base_url_removes_twitter_path_and_query() -> None:
    source = TwitterRSSSource(source_id=1, twitter_username="testuser")

    assert (
        source._get_base_url("https://rss.littlebaby.life/rsshub/twitter/user/testuser?limit=50")
        == "https://rss.littlebaby.life/rsshub"
    )

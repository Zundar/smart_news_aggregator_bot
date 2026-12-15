from types import SimpleNamespace

import pytest

from services.post_delivery import PostDeliveryService
from services.sources import SourceInfo
from services.telegram_rss import TelegramRSSSource


def _make_entry(summary: str, link: str = "https://t.me/test_channel/123") -> SimpleNamespace:
    return SimpleNamespace(
        title="Test",
        summary=summary,
        link=link,
        published_parsed=(2026, 3, 5, 12, 0, 0, 0, 0, 0),
    )


def test_parse_entry_keeps_video_too_big_placeholder_image() -> None:
    source = TelegramRSSSource("test_channel")
    summary = (
        "<p>Some text</p>"
        "<blockquote><b>Video is too big</b><br>"
        '<img src="https://cdn.example.com/preview.jpg"></blockquote>'
    )

    post = source._parse_entry(_make_entry(summary))

    assert post is not None
    assert len(post.media) == 1
    assert post.media[0].type == "image"
    assert post.media[0].url == "https://cdn.example.com/preview.jpg"


def test_parse_entry_skips_regular_blockquote_images() -> None:
    source = TelegramRSSSource("test_channel")
    summary = (
        "<p>Some text</p>"
        "<blockquote><b>Quoted article</b><br>"
        '<img src="https://cdn.example.com/quote-preview.jpg"></blockquote>'
    )

    post = source._parse_entry(_make_entry(summary, link="https://t.me/test_channel/124"))

    assert post is not None
    assert post.media == []


def test_parse_entry_replaces_unsupported_rich_message_with_notice() -> None:
    source = TelegramRSSSource("test_channel")
    summary = (
        "<blockquote><p>Please open Telegram to view this post</p>"
        '<p><a href="https://t.me/test_channel/125">VIEW IN TELEGRAM</a></p></blockquote>'
    )

    post = source._parse_entry(_make_entry(summary, link="https://t.me/test_channel/125"))

    assert post is not None
    assert post.text == (
        "test_channel/125 🚫 Telegram не отдает содержимое этой публикации через RSSHub."
    )
    assert post.url == "https://t.me/test_channel/125"
    assert post.media == []
    assert "https://t.me/test_channel/125" not in post.text

    next_post = source._parse_entry(_make_entry(summary, link="https://t.me/test_channel/126"))
    assert next_post is not None
    assert next_post.text != post.text


def test_rsshub_base_url_handles_unsupported_message_route_parameter() -> None:
    source = TelegramRSSSource("test_channel")

    assert (
        source._get_base_url(
            "https://rsshub.example/telegram/channel/test_channel/includeUnsupportedMsg=1"
        )
        == "https://rsshub.example"
    )


@pytest.mark.asyncio
async def test_unsupported_rich_notice_keeps_one_original_post_link() -> None:
    source = TelegramRSSSource("test_channel")
    summary = (
        "<blockquote><p>Please open Telegram to view this post</p>"
        '<p><a href="https://t.me/test_channel/125">VIEW IN TELEGRAM</a></p></blockquote>'
    )
    post = source._parse_entry(_make_entry(summary, link="https://t.me/test_channel/125"))
    assert post is not None
    delivery = PostDeliveryService()

    try:
        content, *_ = await delivery._prepare_content(
            post,
            SourceInfo(
                id=1,
                source_id=1,
                title="Test channel",
                username="test_channel",
                is_active=True,
                priority=1.0,
            ),
            "unknown",
            None,
        )
    finally:
        await delivery.close()

    assert content.count('href="https://t.me/test_channel/125"') == 1
    assert content.count("↗ пост") == 1
    assert content.count("Telegram не отдает содержимое") == 1

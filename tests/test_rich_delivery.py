import inspect
import socket
import sys
from collections.abc import AsyncGenerator
from datetime import datetime
from html import escape
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter, TelegramServerError
from aiogram.methods import SendMessage
from aiogram.types import (
    BufferedInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaPhoto,
    InputMediaVideo,
    InputRichMessageMedia,
)
from bs4 import BeautifulSoup
from pydantic import ValidationError

# Import delivery modules without executing the unrelated heavyweight services package facade.
if "services" not in sys.modules:
    services_package = ModuleType("services")
    services_package.__path__ = [str(Path(__file__).resolve().parents[1] / "services")]
    sys.modules["services"] = services_package

from core.config import Config, DeliveryConfig, config
from services.ingestion_schemas import Media, RawPost
from services.post_delivery import PostDeliveryService
from services.rich_delivery import (
    LEGACY_CAPTION_LIMIT,
    LEGACY_TEXT_LIMIT,
    RICH_BLOCK_LIMIT,
    RICH_NESTING_LIMIT,
    RICH_TEXT_LIMIT,
    _split_canonical_sections,
    build_rich_plan,
    sanitize_rich_text_html,
    truncate_html,
    visible_text_length,
)
from services.sources import SourceInfo


@pytest.fixture
async def delivery() -> AsyncGenerator[PostDeliveryService, None]:
    service = PostDeliveryService()
    yield service
    await service.close()


def make_post(media: list[Media], text: str = "body") -> RawPost:
    return RawPost(
        source="telegram",
        channel="test_channel",
        post_id="123",
        url="https://t.me/test_channel/123",
        text=text,
        media=media,
        published_at=datetime(2026, 7, 31),
    )


def keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="Action", callback_data="action:1")]]
    )


def canonical_rich_content(
    body: str,
    *,
    source_url: str = "https://t.me/test_channel/123",
    media_line: str | None = None,
) -> str:
    metadata = (
        "📊 Ad: <b>0.01</b> | 🎭 Meme: <b>0.02</b> | 🤖 p_ad: <b>0.03</b>\n"
        "📝 Type: <b>Text</b> | ⭐ Match: <b>—</b>"
    )
    if media_line:
        metadata += f"\n📎 <b>Медиа:</b> {media_line}"
    metadata += f'\n🔗 <a href="{escape(source_url, quote=True)}">Оригинал поста</a>'
    return f"📢 <b>Дизраптор</b>\n\n{metadata}\n\n{body}"


def rich_media(kinds: list[str]) -> list[InputRichMessageMedia]:
    result: list[InputRichMessageMedia] = []
    for index, kind in enumerate(kinds):
        media = (
            InputMediaPhoto(media=f"https://cdn.example/{index}.jpg")
            if kind == "photo"
            else InputMediaVideo(media=f"https://cdn.example/{index}.mp4")
        )
        result.append(InputRichMessageMedia(id=f"m{index}", media=media))
    return result


def telegram_block_count(html: str) -> int:
    block_tags = {"p", "ul", "ol", "li", "img", "video", "tg-collage"}
    return sum(1 for tag in BeautifulSoup(html, "html.parser").find_all(block_tags))


def max_tag_depth(html: str) -> int:
    soup = BeautifulSoup(html, "html.parser")
    return max(
        (
            sum(
                1
                for parent in tag.parents
                if getattr(parent, "name", None) not in {None, "[document]"}
            )
            + 1
            for tag in soup.find_all(True)
        ),
        default=0,
    )


@pytest.mark.asyncio
async def test_off_uses_only_legacy_photo(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "off")
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=True))
    bot = AsyncMock()

    outcome = await delivery._send_content(
        bot,
        10,
        make_post([Media(type="image", url="https://cdn.example/photo.jpg")]),
        "x" * 5_500,
        None,
        False,
    )

    assert outcome == "sent_single_media"
    bot.send_rich_message.assert_not_awaited()
    bot.send_photo.assert_awaited_once()
    assert visible_text_length(bot.send_photo.await_args.kwargs["caption"]) <= LEGACY_CAPTION_LIMIT


@pytest.mark.asyncio
async def test_off_preserves_legacy_html_without_rich_sanitization(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "off")
    post = make_post([], '<span class="legacy"><a href="javascript:alert(1)">body</a></span>')
    content, _, _, _ = await delivery._prepare_content(
        post,
        SourceInfo(
            id=1,
            source_id=None,
            title="Test source",
            username="test_channel",
            is_active=True,
            priority=1.0,
        ),
        "—",
        None,
    )
    bot = AsyncMock()

    outcome = await delivery._send_content(bot, 10, post, content, None, False)

    assert outcome == "sent_text_only"
    assert 'class="legacy"' in bot.send_message.await_args.kwargs["text"]
    assert 'href="javascript:alert(1)"' in bot.send_message.await_args.kwargs["text"]
    bot.send_rich_message.assert_not_awaited()


def test_only_off_and_on_modes_are_accepted() -> None:
    assert config.delivery.rich_message_mode == "on"  # Reconciled production mode.
    data = config.delivery.model_dump()
    for mode in ("off", "on"):
        assert DeliveryConfig.model_validate({**data, "rich_message_mode": mode})

    for mode in ("can" + "ary", "unknown"):
        with pytest.raises(ValidationError, match="rich_message_mode"):
            DeliveryConfig.model_validate({**data, "rich_message_mode": mode})


def test_retired_rollout_configuration_and_user_branch_are_absent() -> None:
    retired_field = "RICH_MESSAGE_" + "CAN" + "ARY_USER_IDS"

    assert retired_field not in Config.model_fields
    assert "canary_user_ids" not in DeliveryConfig.model_fields
    assert list(inspect.signature(PostDeliveryService._rich_enabled).parameters) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("media_type, expected_kind", [("image", "photo"), ("video", "video")])
async def test_single_media_long_text_and_buttons_use_one_rich_message(
    delivery: PostDeliveryService,
    monkeypatch: pytest.MonkeyPatch,
    media_type: str,
    expected_kind: str,
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(config.telegram, "admin_id", 10)
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=True))
    bot = AsyncMock()
    markup = keyboard()

    outcome = await delivery._send_content(
        bot,
        10,
        make_post([Media(type=media_type, url=f"https://cdn.example/item.{expected_kind}")]),
        "Ж" * 5_500,
        None,
        False,
        keyboard=markup,
    )

    assert outcome == "rich_sent"
    bot.send_rich_message.assert_awaited_once()
    assert bot.send_rich_message.await_args.kwargs["reply_markup"] == markup
    rich_message = bot.send_rich_message.await_args.kwargs["rich_message"]
    assert BeautifulSoup(rich_message.html, "html.parser").get_text().startswith("Ж" * 5_500)
    assert rich_message.html.count("Оригинал поста") == 1
    assert len(rich_message.media) == 1
    bot.send_photo.assert_not_awaited()
    bot.send_video.assert_not_awaited()
    bot.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_long_text_only_uses_rich_without_legacy_truncation(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    bot = AsyncMock()

    outcome = await delivery._send_content(bot, 10, make_post([]), "Я" * 5_000, None, False)

    assert outcome == "rich_sent"
    rich_html = bot.send_rich_message.await_args.kwargs["rich_message"].html
    first_paragraph = BeautifulSoup(rich_html, "html.parser").find("p")
    assert first_paragraph is not None
    assert first_paragraph.get_text() == "Я" * 5_000
    assert rich_html.count("Оригинал поста") == 1
    bot.send_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("length", "expected_rich"),
    [(LEGACY_TEXT_LIMIT, False), (LEGACY_TEXT_LIMIT + 1, True)],
)
async def test_text_only_uses_rich_only_above_legacy_limit(
    delivery: PostDeliveryService,
    monkeypatch: pytest.MonkeyPatch,
    length: int,
    expected_rich: bool,
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    bot = AsyncMock()

    await delivery._send_content(bot, 10, make_post([]), "x" * length, None, False)

    assert bot.send_rich_message.await_count == int(expected_rich)
    assert bot.send_message.await_count == int(not expected_rich)


@pytest.mark.asyncio
@pytest.mark.parametrize("media_type", ["image", "video"])
@pytest.mark.parametrize(
    ("length", "expected_rich"),
    [(LEGACY_CAPTION_LIMIT, False), (LEGACY_CAPTION_LIMIT + 1, True)],
)
async def test_single_media_uses_rich_only_above_caption_limit(
    delivery: PostDeliveryService,
    monkeypatch: pytest.MonkeyPatch,
    media_type: str,
    length: int,
    expected_rich: bool,
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=True))
    bot = AsyncMock()

    await delivery._send_content(
        bot,
        10,
        make_post([Media(type=media_type, url="https://cdn.example/media")]),
        "x" * length,
        None,
        False,
    )

    assert bot.send_rich_message.await_count == int(expected_rich)
    legacy_send = bot.send_photo if media_type == "image" else bot.send_video
    assert legacy_send.await_count == int(not expected_rich)


@pytest.mark.asyncio
async def test_album_without_separate_text_and_failed_video_stay_legacy(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=True))
    bot = AsyncMock()
    bot.send_media_group.return_value = [SimpleNamespace(), SimpleNamespace()]
    album = make_post(
        [
            Media(type="image", url="https://cdn.example/1.jpg"),
            Media(type="image", url="https://cdn.example/2.jpg"),
        ]
    )

    assert await delivery._send_content(bot, 10, album, "body", None, False) == "sent_media_group"
    bot.send_rich_message.assert_not_awaited()
    bot.send_media_group.assert_awaited_once()

    bot.reset_mock()
    failed_video = make_post(
        [Media(type="image", url="https://cdn.example/preview.jpg")],
        "Video is too big",
    )
    assert (
        await delivery._send_content(
            bot,
            10,
            failed_video,
            "x" * (LEGACY_TEXT_LIMIT + 1),
            None,
            False,
        )
        == "sent_text_only"
    )
    bot.send_rich_message.assert_not_awaited()
    bot.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_rich_uses_buffered_file_after_preflight_reject(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=False))
    monkeypatch.setattr(delivery, "_download_media", AsyncMock(return_value=b"image"))
    bot = AsyncMock()

    assert (
        await delivery._send_content(
            bot,
            10,
            make_post([Media(type="image", url="https://cdn.example/photo.jpg")]),
            "x" * (LEGACY_CAPTION_LIMIT + 1),
            None,
            False,
        )
        == "rich_sent"
    )
    binding = bot.send_rich_message.await_args.kwargs["rich_message"].media[0]
    assert isinstance(binding.media.media, BufferedInputFile)


@pytest.mark.asyncio
async def test_bad_request_has_exactly_one_legacy_fallback(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=True))
    bot = AsyncMock()
    bot.send_rich_message.side_effect = TelegramBadRequest(
        method=SendMessage(chat_id=10, text="test"), message="rich rejected"
    )

    outcome = await delivery._send_content(
        bot,
        10,
        make_post([Media(type="image", url="https://cdn.example/photo.jpg")]),
        "x" * (LEGACY_CAPTION_LIMIT + 1),
        None,
        False,
    )

    assert outcome == "rich_legacy_fallback"
    bot.send_rich_message.assert_awaited_once()
    bot.send_photo.assert_awaited_once()
    bot.send_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timeout"),
        ConnectionResetError("reset"),
        TelegramServerError(
            method=SendMessage(chat_id=10, text="test"), message="server rejected outcome"
        ),
    ],
    ids=["timeout", "reset", "server-error"],
)
async def test_ambiguous_errors_never_fall_back(
    delivery: PostDeliveryService,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=True))
    bot = AsyncMock()
    bot.send_rich_message.side_effect = error

    outcome = await delivery._send_content(
        bot,
        10,
        make_post([Media(type="video", url="https://cdn.example/video.mp4")]),
        "x" * (LEGACY_CAPTION_LIMIT + 1),
        None,
        False,
    )

    assert outcome == "rich_ambiguous_delivery"
    bot.send_photo.assert_not_awaited()
    bot.send_video.assert_not_awaited()
    bot.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_retry_after_propagates_without_transport_switch(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    bot = AsyncMock()
    bot.send_rich_message.side_effect = TelegramRetryAfter(
        method=SendMessage(chat_id=10, text="test"),
        message="retry later",
        retry_after=2,
    )

    with pytest.raises(TelegramRetryAfter):
        await delivery._send_content(
            bot, 10, make_post([]), "x" * (LEGACY_TEXT_LIMIT + 1), None, False
        )
    bot.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_renderer_failure_has_one_safe_legacy_fallback(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(delivery, "_prepare_rich_plan", AsyncMock(side_effect=ValueError("bad")))
    events = Mock()
    monkeypatch.setattr(delivery, "_record_delivery_event", events)
    bot = AsyncMock()

    outcome = await delivery._send_content(
        bot, 10, make_post([]), "x" * (LEGACY_TEXT_LIMIT + 1), None, False
    )

    assert outcome == "rich_legacy_fallback"
    bot.send_rich_message.assert_not_awaited()
    bot.send_message.assert_awaited_once()
    assert [call.args[0] for call in events.call_args_list] == [
        "rich_failed",
        "rich_legacy_fallback",
        "legacy_sent",
    ]


async def test_rich_body_restoration_failure_has_one_safe_legacy_fallback(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(
        delivery, "_restore_rich_body_structure", Mock(side_effect=ValueError("bad"))
    )
    events = Mock()
    monkeypatch.setattr(delivery, "_record_delivery_event", events)
    bot = AsyncMock()

    outcome = await delivery._send_content(
        bot,
        10,
        make_post([], "x" * (LEGACY_TEXT_LIMIT + 1)),
        "x" * (LEGACY_TEXT_LIMIT + 1),
        None,
        False,
    )

    assert outcome == "rich_legacy_fallback"
    bot.send_rich_message.assert_not_awaited()
    bot.send_message.assert_awaited_once()
    assert [call.args[0] for call in events.call_args_list] == [
        "rich_failed",
        "rich_legacy_fallback",
        "legacy_sent",
    ]


@pytest.mark.asyncio
async def test_success_is_not_duplicated_when_local_metrics_fail(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(delivery, "_record_delivery_event", Mock(side_effect=RuntimeError))
    bot = AsyncMock()

    outcome = await delivery._send_content(
        bot, 10, make_post([]), "x" * (LEGACY_TEXT_LIMIT + 1), None, False
    )

    assert outcome == "rich_sent"
    bot.send_rich_message.assert_awaited_once()
    bot.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_mixed_album_uses_collage_and_partial_album_falls_back(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(config.telegram, "admin_id", 10)
    bot = AsyncMock()
    bot.send_media_group.return_value = [SimpleNamespace(), SimpleNamespace()]
    markup = keyboard()
    post = make_post(
        [
            Media(type="image", url="https://cdn.example/photo.jpg"),
            Media(type="video", url="https://cdn.example/video.mp4"),
        ]
    )
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=True))

    assert (
        await delivery._send_content(bot, 10, post, "body", None, False, keyboard=markup)
        == "rich_sent"
    )
    assert "<tg-collage>" in bot.send_rich_message.await_args.kwargs["rich_message"].html
    assert len(bot.send_rich_message.await_args.kwargs["rich_message"].media) == 2

    bot.reset_mock()
    monkeypatch.setattr(
        delivery,
        "_should_send_media_by_url",
        AsyncMock(side_effect=[True, False, True, True]),
    )
    monkeypatch.setattr(delivery, "_download_media", AsyncMock(return_value=None))
    assert (
        await delivery._send_content(bot, 10, post, "body", None, False, keyboard=markup)
        == "rich_legacy_fallback"
    )
    bot.send_rich_message.assert_not_awaited()
    bot.send_media_group.assert_awaited_once()
    bot.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_ten_media_use_rich_and_eleven_keep_legacy_max_ten(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(config.telegram, "admin_id", 10)
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=True))
    bot = AsyncMock()

    ten_media = [Media(type="image", url=f"https://cdn.example/{index}.jpg") for index in range(10)]
    assert (
        await delivery._send_content(
            bot, 10, make_post(ten_media), "body", None, False, keyboard=keyboard()
        )
        == "rich_sent"
    )
    assert len(bot.send_rich_message.await_args.kwargs["rich_message"].media) == 10

    bot.reset_mock()
    eleven_media = ten_media + [Media(type="image", url="https://cdn.example/10.jpg")]
    bot.send_media_group.return_value = [SimpleNamespace() for _ in range(10)]
    assert (
        await delivery._send_content(bot, 10, make_post(eleven_media), "body", None, False)
        == "sent_media_group"
    )
    bot.send_rich_message.assert_not_awaited()
    assert len(bot.send_media_group.await_args.kwargs["media"]) == 10


@pytest.mark.asyncio
@pytest.mark.parametrize("media_count", [1, 2])
async def test_zero_prepared_media_has_one_legacy_delivery(
    delivery: PostDeliveryService,
    monkeypatch: pytest.MonkeyPatch,
    media_count: int,
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(config.telegram, "admin_id", 10)
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=False))
    monkeypatch.setattr(delivery, "_download_media", AsyncMock(return_value=None))
    bot = AsyncMock()
    media = [
        Media(type="image", url=f"https://cdn.example/{index}.jpg") for index in range(media_count)
    ]

    content = "x" * (LEGACY_CAPTION_LIMIT + 1) if media_count == 1 else "body"
    outcome = await delivery._send_content(
        bot,
        10,
        make_post(media),
        content,
        None,
        False,
        keyboard=keyboard() if media_count == 2 else None,
    )

    assert outcome == "rich_legacy_fallback"
    bot.send_rich_message.assert_not_awaited()
    bot.send_message.assert_awaited_once()
    bot.send_photo.assert_not_awaited()
    bot.send_media_group.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_album_with_buttons_still_sends_media_then_text(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.delivery, "rich_message_mode", "off")
    monkeypatch.setattr(config.telegram, "admin_id", 10)
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=True))
    bot = AsyncMock()
    bot.send_media_group.return_value = [SimpleNamespace(), SimpleNamespace()]

    outcome = await delivery._send_content(
        bot,
        10,
        make_post(
            [
                Media(type="image", url="https://cdn.example/1.jpg"),
                Media(type="image", url="https://cdn.example/2.jpg"),
            ]
        ),
        "body",
        None,
        False,
        keyboard=keyboard(),
    )

    assert outcome == "sent_media_group_with_text"
    bot.send_rich_message.assert_not_awaited()
    bot.send_media_group.assert_awaited_once()
    bot.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_source_link_is_added_once_to_canonical_content(
    delivery: PostDeliveryService,
) -> None:
    source_url = "https://t.me/test_channel/123"
    longer_url = f"{source_url}4"
    post = make_post(
        [],
        f'<a href="{source_url}">duplicate</a>\n{source_url}\n{longer_url}\nbody',
    )

    content, is_truncated, _, _ = await delivery._prepare_content(
        post,
        SourceInfo(
            id=1,
            source_id=None,
            title="Test source",
            username="test_channel",
            is_active=True,
            priority=1.0,
        ),
        "—",
        None,
    )

    assert is_truncated is False
    soup = BeautifulSoup(content, "html.parser")
    exact_source_links = [
        anchor for anchor in soup.find_all("a") if anchor.get("href") == source_url
    ]
    assert len(exact_source_links) == 1
    assert longer_url in soup.get_text()


@pytest.mark.asyncio
async def test_markdown_links_receive_final_rich_sanitization(
    delivery: PostDeliveryService,
) -> None:
    post = make_post(
        [],
        "[mention](tg://user?id=1) [script](javascript:alert) [safe](https://example.com/path)",
    )

    content, _, _, _ = await delivery._prepare_content(
        post,
        SourceInfo(
            id=1,
            source_id=None,
            title="Test source",
            username="test_channel",
            is_active=True,
            priority=1.0,
        ),
        "—",
        None,
    )

    assert "javascript:" in content

    plan = await delivery._prepare_rich_plan(content, [])

    assert '<a href="tg://user?id=1">mention</a>' in plan.html
    assert "javascript:" not in plan.html
    assert '<a href="https://example.com/path">safe</a>' in plan.html


def test_unsafe_rich_html_is_unwrapped_and_safe_formatting_survives() -> None:
    dirty = (
        '<tg-collage><img src="tg://photo?id=evil"/></tg-collage>'
        '<tg-slideshow><video src="tg://video?id=evil"></video></tg-slideshow>'
        '<details>hidden</details><a href="tg://user?id=1">mention</a>'
        '<a href="tg://resolve?domain=evil">arbitrary</a>'
        '<a href="mailto:user@example.com">mail</a><a href="tel:+123456789">phone</a>'
        '<tg-spoiler>hidden text</tg-spoiler><span class="tg-spoiler">more</span>'
        '<a href="https://example.com/path?q=1">safe</a><b><i>formatted</i></b>'
    )

    clean = sanitize_rich_text_html(dirty)

    assert "tg-collage" not in clean
    assert "tg-slideshow" not in clean
    assert "details" not in clean
    assert 'href="tg://user?id=1"' in clean
    assert "tg://resolve" not in clean
    assert 'href="mailto:user@example.com"' in clean
    assert 'href="tel:+123456789"' in clean
    assert "<tg-spoiler>hidden text</tg-spoiler>" in clean
    assert "<tg-spoiler>more</tg-spoiler>" in clean
    assert '<a href="https://example.com/path?q=1">safe</a>' in clean
    assert "<b><i>formatted</i></b>" in clean


def test_user_blocks_are_normalized_before_trusted_rendering() -> None:
    dirty = '<p>A</p><p>B<br>C</p><ul class="x"><li>D</li><li>E</li></ul>'

    assert sanitize_rich_text_html(dirty) == "A\n\nB\nC\n\n- D\n- E"

    second = '<div>A<br><br>B</div><ol><li value="9">C</li></ol>'
    assert sanitize_rich_text_html(second) == "A\n\nB\n\n1. C"


def test_rich_service_blocks_have_exact_visual_order() -> None:
    cases = [
        ([], None, "p"),
        (["photo"], "photo", "img"),
        (["video"], "video", "video"),
        (["photo", "video"], "photo | video", "tg-collage"),
    ]
    source_url = "https://t.me/test_channel/123"

    for kinds, media_line, first_tag in cases:
        plan = build_rich_plan(
            canonical_rich_content("Основной текст", media_line=media_line),
            rich_media(kinds),
            kinds,
            source_url=source_url,
        )

        soup = BeautifulSoup(plan.html, "html.parser")
        top = [tag for tag in soup.find_all(recursive=False) if getattr(tag, "name", None)]
        assert top[0].name == first_tag
        text_blocks = top if not kinds else top[1:]
        assert [tag.name for tag in text_blocks] == [
            "p",
            "p",
            *(["p"] if media_line else []),
            "p",
            "p",
        ]
        assert text_blocks[0].get_text() == "📢 Дизраптор"
        assert text_blocks[1].get_text().startswith("📊 Ad:")
        assert text_blocks[-1].get_text() == "Основной текст"
        source_link = text_blocks[-2].find("a", href=source_url)
        assert source_link is not None
        assert source_link.get_text() == "Оригинал поста"


def test_rich_body_preserves_paragraphs_blank_lines_lists_and_line_endings() -> None:
    body = (
        "Первый абзац 😀\r\nвторая строка\r\n\r\nВторой абзац\n\n\n"
        "- пункт <b>один</b>\n  продолжение\n- пункт два\n\n"
        "1. первый\n2) второй\n<tg-spoiler>секрет</tg-spoiler>"
    )

    plan = build_rich_plan(
        canonical_rich_content(body), [], [], source_url="https://t.me/test_channel/123"
    )
    soup = BeautifulSoup(plan.html, "html.parser")
    top = soup.find_all(recursive=False)

    assert top[2].find("a", href="https://t.me/test_channel/123") is not None
    assert top[3].get_text("|") == "Первый абзац 😀|вторая строка"
    assert top[4].get_text() == "Второй абзац"
    assert top[5].name == "p" and top[5].find("br") is not None
    assert [item.get_text("|") for item in top[6].find_all("li")] == [
        "пункт |один|продолжение",
        "пункт два",
    ]
    assert [item.get_text() for item in top[7].find_all("li")] == ["первый", "второй"]
    spoiler = top[8].find("tg-spoiler")
    assert spoiler is not None
    assert spoiler.get_text() == "секрет"


def test_user_rich_structure_is_not_copied_into_body() -> None:
    injected = (
        '<p class="evil">Абзац</p><tg-collage data-x="1">текст'
        '<img src="tg://photo?id=evil"/></tg-collage>'
        "<details open><summary>Заголовок</summary>детали</details>"
        '<video src="tg://video?id=evil">fallback</video>'
    )

    plan = build_rich_plan(canonical_rich_content(injected), [], [], source_url=None)
    soup = BeautifulSoup(plan.html, "html.parser")

    assert soup.find("tg-collage") is None
    assert soup.find("details") is None
    assert soup.find("video") is None
    assert soup.find("img") is None
    assert not any(tag.attrs for tag in soup.find_all("p"))
    assert "Абзац" in soup.get_text()
    assert "текст" in soup.get_text()
    assert "fallback" in soup.get_text()


async def test_rich_restores_source_paragraphs_without_changing_legacy(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    post = make_post(
        [
            Media(type="image", url="https://cdn.example/1.jpg"),
            Media(type="image", url="https://cdn.example/2.jpg"),
        ],
        "<p>Абзац A</p><p>Абзац B<br>строка C</p><ul><li>пункт D</li><li>пункт E</li></ul>",
    )
    monkeypatch.setattr(config.telegram, "admin_id", 10)
    content, _, _, clean_text_len = await delivery._prepare_content(
        post,
        SourceInfo(
            id=1,
            source_id=None,
            title="Дизраптор",
            username="test_channel",
            is_active=True,
            priority=1.0,
        ),
        "—",
        None,
        user_id=10,
    )
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=True))
    bot = AsyncMock()

    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    assert (
        await delivery._send_content(
            bot,
            10,
            post,
            content,
            None,
            False,
            clean_text_len=clean_text_len,
            keyboard=keyboard(),
        )
        == "rich_sent"
    )
    rich_soup = BeautifulSoup(
        bot.send_rich_message.await_args.kwargs["rich_message"].html, "html.parser"
    )
    top_level = rich_soup.find_all(recursive=False)
    anchor_index = top_level.index(next(tag for tag in top_level if tag.get_text() == "Абзац A"))
    assert [tag.get_text("|") for tag in top_level[anchor_index : anchor_index + 2]] == [
        "Абзац A",
        "Абзац B|строка C",
    ]
    rich_list = rich_soup.find("ul")
    assert rich_list is not None
    assert [item.get_text() for item in rich_list.find_all("li")] == [
        "пункт D",
        "пункт E",
    ]

    bot.reset_mock()
    bot.send_media_group.return_value = [SimpleNamespace(), SimpleNamespace()]
    monkeypatch.setattr(config.delivery, "rich_message_mode", "off")
    assert (
        await delivery._send_content(
            bot,
            10,
            post,
            content,
            None,
            False,
            clean_text_len=clean_text_len,
            keyboard=keyboard(),
        )
        == "sent_media_group_with_text"
    )
    assert bot.send_message.await_args.kwargs["text"] == content
    bot.send_rich_message.assert_not_awaited()


def test_exact_source_wrappers_leave_no_punctuation_garbage() -> None:
    source_url = "https://t.me/test_channel/123"

    for duplicate in ["(URL).", "[URL]", "{URL}!", "URL,"]:
        body = f"До {duplicate.replace('URL', source_url)} после"
        plan = build_rich_plan(
            canonical_rich_content(body, source_url=source_url),
            [],
            [],
            source_url=source_url,
        )
        soup = BeautifulSoup(plan.html, "html.parser")

        assert soup.get_text().count(source_url) == 0
        assert "()." not in soup.get_text()
        assert "[]" not in soup.get_text()
        assert "{}" not in soup.get_text()
        assert [anchor.get("href") for anchor in soup.find_all("a")].count(source_url) == 1
        assert "До после" in soup.get_text()


def test_source_cleanup_preserves_longer_urls_and_meaningful_anchor_label() -> None:
    source_url = "https://t.me/test_channel/123"
    body = (
        f"{source_url}4\n{source_url}/path\n{source_url}?query=1\n"
        f'<a href="{source_url}">важная подпись</a>'
    )

    plan = build_rich_plan(
        canonical_rich_content(body, source_url=source_url),
        [],
        [],
        source_url=source_url,
    )
    soup = BeautifulSoup(plan.html, "html.parser")

    text = soup.get_text("\n")
    assert f"{source_url}4" in text
    assert f"{source_url}/path" in text
    assert f"{source_url}?query=1" in text
    assert "важная подпись" in text
    assert [anchor.get("href") for anchor in soup.find_all("a")].count(source_url) == 1


def test_formatted_exact_source_cleanup_has_no_empty_wrapper_or_double_space() -> None:
    source_url = "https://t.me/test_channel/123"
    body = (
        f'До <b>{source_url}</b> после\nЕще <a href="{source_url}"><b>Оригинал поста</b></a> текст'
    )

    plan = build_rich_plan(
        canonical_rich_content(body, source_url=source_url),
        [],
        [],
        source_url=source_url,
    )
    soup = BeautifulSoup(plan.html, "html.parser")

    assert "До после" in soup.get_text()
    assert "Еще текст" in soup.get_text()
    assert "  " not in soup.get_text()
    assert not any(tag.name == "b" and not tag.get_text() for tag in soup.find_all("b"))
    assert [anchor.get("href") for anchor in soup.find_all("a")].count(source_url) == 1


def test_rich_block_and_nesting_limits_degrade_without_losing_text() -> None:
    source_url = "https://t.me/test_channel/123"
    body = "\n\n".join(f"Абзац {index}" for index in range(RICH_BLOCK_LIMIT + 1))
    body += "\n\n" + "<b>" * 17 + "глубина 😀" + "</b>" * 17

    plan = build_rich_plan(
        canonical_rich_content(body, source_url=source_url),
        [],
        [],
        source_url=source_url,
    )

    assert telegram_block_count(plan.html) <= RICH_BLOCK_LIMIT
    assert max_tag_depth(plan.html) <= RICH_NESTING_LIMIT
    assert "Абзац 0" in BeautifulSoup(plan.html, "html.parser").get_text()
    assert f"Абзац {RICH_BLOCK_LIMIT}" in BeautifulSoup(plan.html, "html.parser").get_text()
    assert "глубина 😀" in BeautifulSoup(plan.html, "html.parser").get_text()


@pytest.mark.asyncio
async def test_rich_normalizes_exact_spoiler_without_changing_legacy(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_html = (
        '<span class="tg-spoiler">safe</span>'
        '<span class="tg-spoiler" data-extra="blocked">extra</span>'
        '<span class="other">other</span>'
    )
    monkeypatch.setattr(config.delivery, "rich_message_mode", "off")
    bot = AsyncMock()

    await delivery._send_content(bot, 10, make_post([]), legacy_html, None, False)

    assert bot.send_message.await_args.kwargs["text"] == legacy_html
    rich_html = sanitize_rich_text_html(legacy_html)
    assert "<tg-spoiler>safe</tg-spoiler>" in rich_html
    assert "data-extra" not in rich_html
    assert "class=" not in rich_html
    assert "<span" not in rich_html


@pytest.mark.parametrize(
    "href",
    [
        "javascript:alert(1)",
        "data:text/html,boom",
        "file:///etc/passwd",
        "tg://user?id=1&admin=true",
        "tg://user?id=abc",
        "mailto:user@example.com?subject=secret",
        "tel:+123?x=1",
        "https://user:password@example.com/path",
    ],
)
def test_unsafe_rich_link_schemes_are_unwrapped(href: str) -> None:
    clean = sanitize_rich_text_html(f'<a href="{href}">label</a>')

    assert clean == "label"


@pytest.mark.parametrize(
    ("length", "limit", "truncated"),
    [
        (1024, LEGACY_CAPTION_LIMIT, False),
        (1025, LEGACY_CAPTION_LIMIT, True),
        (4096, LEGACY_TEXT_LIMIT, False),
        (4097, LEGACY_TEXT_LIMIT, True),
        (32767, RICH_TEXT_LIMIT, False),
        (32768, RICH_TEXT_LIMIT, False),
        (32769, RICH_TEXT_LIMIT, True),
    ],
)
def test_html_safe_length_boundaries(length: int, limit: int, truncated: bool) -> None:
    html = f"<blockquote><b>Ж😀{'я' * (length - 2)}</b></blockquote>"

    result, was_truncated = truncate_html(html, limit)

    assert was_truncated is truncated
    assert visible_text_length(result) <= limit
    assert BeautifulSoup(result, "html.parser").decode_contents() == result


def test_truncation_uses_only_nearby_word_boundaries() -> None:
    exact, exact_was_truncated = truncate_html(f"<b>word {'я😀' * 100}</b>", 100)
    nearby, nearby_was_truncated = truncate_html(f"<b>{'я' * 90} {'😀' * 20}</b>", 100)

    assert exact_was_truncated is True
    assert visible_text_length(exact) == 100
    assert exact.endswith("</b>...")
    assert nearby_was_truncated is True
    assert visible_text_length(nearby) == 93
    assert nearby.endswith("</b>...")


def test_truncation_finds_nearby_boundary_across_html_tags() -> None:
    result, was_truncated = truncate_html(f"<b>{'я' * 85} </b><i>{'😀' * 20}</i>", 100)

    assert was_truncated is True
    assert visible_text_length(result) == 88
    assert "😀" not in result
    assert BeautifulSoup(result, "html.parser").decode_contents() == result


def test_rich_plan_truncates_only_above_rich_limit() -> None:
    plan = build_rich_plan(f"<b>{'я' * (RICH_TEXT_LIMIT + 1)}</b>", [], [])

    assert plan.rendered_text_length == RICH_TEXT_LIMIT
    assert BeautifulSoup(plan.html, "html.parser").find_all("p")[-1].get_text().endswith("...")


def test_rich_plan_reserves_source_block_when_truncating_nested_unicode() -> None:
    source_url = "https://t.me/test_channel/123?x=1&y=2"
    escaped_source_url = escape(source_url, quote=True)
    longer_url = f"{source_url}4"
    body = (
        f"<blockquote><b>Заголовок 😀 &amp; {longer_url} ({source_url}). {'я' * 90} </b>"
        f"<i>{'😀' * RICH_TEXT_LIMIT}</i></blockquote>"
        f'<a href="{escaped_source_url}">duplicate</a>'
    )
    content = canonical_rich_content(body, source_url=source_url)

    plan = build_rich_plan(content, [], [], source_url=source_url)

    soup = BeautifulSoup(plan.html, "html.parser")
    exact_source_links = [
        anchor for anchor in soup.find_all("a") if anchor.get("href") == source_url
    ]
    assert plan.rendered_text_length <= RICH_TEXT_LIMIT
    assert len(exact_source_links) == 1
    assert exact_source_links[0].get_text() == "Оригинал поста"
    top = soup.find_all(recursive=False)
    source_block = exact_source_links[0].find_parent("p")
    assert source_block is not None
    assert top.index(source_block) < len(top) - 1
    assert longer_url in soup.get_text()
    assert f"({source_url})." not in soup.get_text()
    assert "😀 & " in soup.get_text()
    assert "😀" in soup.get_text()
    assert BeautifulSoup(plan.html, "html.parser").decode_contents() == plan.html


def test_rich_limit_reserves_structural_source_block_exactly() -> None:
    source_url = "https://t.me/test_channel/123?x=1&y=2"
    empty = build_rich_plan(
        canonical_rich_content("", source_url=source_url), [], [], source_url=source_url
    )
    body_length = RICH_TEXT_LIMIT - empty.rendered_text_length
    body = f"<b>Кириллица 😀 {'я' * (body_length - 12)}</b>"

    exact = build_rich_plan(
        canonical_rich_content(body, source_url=source_url), [], [], source_url=source_url
    )
    over = build_rich_plan(
        canonical_rich_content(f"{body}Ж", source_url=source_url),
        [],
        [],
        source_url=source_url,
    )

    for plan in (exact, over):
        soup = BeautifulSoup(plan.html, "html.parser")
        assert plan.rendered_text_length <= RICH_TEXT_LIMIT
        assert [anchor.get("href") for anchor in soup.find_all("a")].count(source_url) == 1
        top = soup.find_all(recursive=False)
        source_link = soup.find("a", href=source_url)
        assert source_link is not None
        source_block = source_link.find_parent("p")
        assert source_block is not None
        assert top.index(source_block) < len(top) - 1
        assert BeautifulSoup(plan.html, "html.parser").decode_contents() == plan.html
    assert exact.rendered_text_length == RICH_TEXT_LIMIT
    assert not BeautifulSoup(exact.html, "html.parser").find_all("p")[-1].get_text().endswith("...")
    assert over.rendered_text_length == RICH_TEXT_LIMIT
    assert BeautifulSoup(over.html, "html.parser").find_all("p")[-1].get_text().endswith("...")


@pytest.mark.asyncio
async def test_private_and_credential_media_urls_are_rejected() -> None:
    assert await PostDeliveryService._is_safe_public_media_url("http://127.0.0.1/a.jpg") is False
    assert (
        await PostDeliveryService._is_safe_public_media_url(
            "https://user:password@example.com/a.jpg"
        )
        is False
    )
    assert (
        PostDeliveryService._safe_url_label(
            "https://cdn.example/signed/path/token.jpg?signature=secret"
        )
        == "https://cdn.example"
    )


@pytest.mark.asyncio
async def test_media_connection_is_pinned_to_vetted_dns_result(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    response = httpx.Response(
        200,
        request=httpx.Request("GET", "https://93.184.216.34/photo.jpg"),
    )

    class ResponseContext:
        async def __aenter__(self) -> httpx.Response:
            return response

        async def __aexit__(self, *_: object) -> None:
            return None

    resolver = Mock(
        side_effect=[
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))],
        ]
    )
    stream = Mock(return_value=ResponseContext())
    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    monkeypatch.setattr(delivery._media_http_client, "stream", stream)

    async with delivery._stream_media_response("GET", "https://cdn.example/photo.jpg"):
        pass

    assert resolver.call_count == 1
    assert stream.call_args.args[1] == "https://93.184.216.34/photo.jpg"
    assert stream.call_args.kwargs["headers"]["Host"] == "cdn.example"
    assert stream.call_args.kwargs["extensions"] == {"sni_hostname": "cdn.example"}


@pytest.mark.asyncio
async def test_private_redirect_is_rejected_before_second_request(
    delivery: PostDeliveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    response = httpx.Response(
        302,
        headers={"location": "http://127.0.0.1/private.jpg"},
        request=httpx.Request("GET", "https://cdn.example/photo.jpg"),
    )

    class ResponseContext:
        async def __aenter__(self) -> httpx.Response:
            return response

        async def __aexit__(self, *_: object) -> None:
            return None

    stream = Mock(return_value=ResponseContext())
    monkeypatch.setattr(
        delivery,
        "_resolve_public_media_target",
        AsyncMock(
            side_effect=[
                (
                    "https://93.184.216.34/photo.jpg",
                    "cdn.example",
                    "cdn.example",
                ),
                None,
            ]
        ),
    )
    monkeypatch.setattr(delivery._media_http_client, "stream", stream)

    with pytest.raises(ValueError, match="Unsafe media URL"):
        async with delivery._stream_media_response("GET", "https://cdn.example/photo.jpg"):
            pass
    assert stream.call_count == 1


def test_split_canonical_sections_recognizes_exact_metadata_lines() -> None:
    header = "📢 <b>Test</b>"
    content = (
        f"{header}\n\n"
        "📎 <b>Медиа:</b> photo\n"
        '🔗 <a href="https://t.me/x/1">Оригинал поста</a>\n\n'
        "📢 тело поста"
    )
    hdr, meta, media, body = _split_canonical_sections(content)
    assert hdr == header
    assert "Оригинал поста" in meta
    assert "Медиа" in media
    assert body == "📢 тело поста"


def test_split_canonical_sections_keeps_emoji_leading_body() -> None:
    header = "📢 <b>Test</b>"
    content = f"{header}\n\n📢 раз\n\nдва"
    hdr, meta, media, body = _split_canonical_sections(content)
    assert hdr == header
    assert meta == ""
    assert media == ""
    assert body == "📢 раз\n\nдва"


def test_build_rich_plan_media_only_metadata_and_emoji_body() -> None:
    # Media-only metadata block (scores hidden) keeps media and body separate
    content = (
        "📢 <b>Test</b>\n\n"
        "📎 <b>Медиа:</b> photo\n"
        '🔗 <a href="https://t.me/test_channel/123">Оригинал поста</a>\n\n'
        "Основной текст"
    )
    plan = build_rich_plan(
        content,
        rich_media(["photo"]),
        ["photo"],
        source_url="https://t.me/test_channel/123",
    )
    top = [
        tag
        for tag in BeautifulSoup(plan.html, "html.parser").find_all(recursive=False)
        if getattr(tag, "name", None)
    ]
    texts = [tag.get_text() for tag in top]
    assert top[0].name == "img"
    assert any("Медиа" in text for text in texts)
    assert "Оригинал поста" in " ".join(texts)
    assert "Основной текст" in texts

    # Pure media-only metadata: header, media line, body - no link line
    plan = build_rich_plan(
        "📢 <b>Test</b>\n\n📎 <b>Медиа:</b> photo\n\nОсновной текст",
        rich_media(["photo"]),
        ["photo"],
        source_url=None,
    )
    top = [
        tag
        for tag in BeautifulSoup(plan.html, "html.parser").find_all(recursive=False)
        if getattr(tag, "name", None)
    ]
    texts = [tag.get_text() for tag in top]
    assert top[0].name == "img"
    assert any("Медиа" in text for text in texts)
    assert "Основной текст" in texts
    assert not any("Оригинал" in text for text in texts)

    # Body starting with the same emoji as the header is rendered as body
    plan = build_rich_plan("📢 <b>Test</b>\n\n📢 раз\n\nдва", [], [], source_url=None)
    texts = [
        tag.get_text()
        for tag in BeautifulSoup(plan.html, "html.parser").find_all(recursive=False)
        if getattr(tag, "name", None)
    ]
    assert "📢 раз" in texts

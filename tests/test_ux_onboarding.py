"""Focused UX contract tests: onboarding, plain-text fallback, admin-only diagnostics, feedback labels."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from aiogram.types import CallbackQuery, Message
from bs4 import BeautifulSoup

import bot.handlers as handlers
from bot.handlers import (
    ADD_SOURCE_TEXT,
    NAV_HINT,
    START_ONBOARDING,
    START_RETURNING,
    cmd_start,
    handle_nav,
    handle_text,
)
from core.config import config
from database.models import Message as DbMessage
from database.models import Source, Subscription, User
from services.ingestion_schemas import RawPost
from services.post_delivery import PostDeliveryService
from services.rich_delivery import build_rich_plan
from services.sources import SourceInfo


def make_message(**kwargs: Any) -> Any:
    msg = Mock(spec=Message)
    msg.answer = AsyncMock()
    msg.from_user = kwargs.pop("from_user", Mock(id=777, username="tester"))
    for key, value in kwargs.items():
        setattr(msg, key, value)
    return msg


SOURCE_INFO = SourceInfo(
    id=1, source_id=1, title="Test", username="test_channel", is_active=True, priority=1.0
)


def make_post(
    text: str = "Обычный достаточно длинный текст поста для проверки форматирования",
) -> RawPost:
    return RawPost(
        source="telegram",
        channel="test_channel",
        post_id="1",
        url="https://t.me/test_channel/1",
        text=text,
        media=[],
        published_at=datetime.now(UTC),
    )


# --- 1. /start onboarding ---


@pytest.mark.asyncio
async def test_start_new_user_shows_full_onboarding(db_session: Any) -> None:
    msg = make_message()
    await cmd_start(msg)

    text = msg.answer.call_args.args[0]
    markup = msg.answer.call_args.kwargs["reply_markup"]
    assert "@channel" in text
    assert "https://t.me/channel" in text
    assert "https://site.com/rss" in text
    assert "https://x.com/user" in text
    assert "👍 Интересно" in text and "👎 Неинтересно" in text
    callbacks = [btn.callback_data for row in markup.inline_keyboard for btn in row]
    labels = [btn.text for row in markup.inline_keyboard for btn in row]
    assert callbacks == ["nav:add_source", "nav:feed", "nav:help"]
    assert labels == ["➕ Добавить источник", "📰 Моя лента", "❓ Помощь"]


@pytest.mark.asyncio
async def test_start_existing_user_gets_short_welcome(db_session: Any) -> None:
    user = User(user_id=777, is_active=True, cached_preferences=[], cached_avoidances=[])
    db_session.add(user)
    await db_session.flush()
    src = Source(title="S", username="s1", is_active=True, type="telegram")
    db_session.add(src)
    await db_session.flush()
    db_session.add(Subscription(user_fk=user.id, source_fk=src.id))
    await db_session.commit()

    msg = make_message()
    await cmd_start(msg)

    text = msg.answer.call_args.args[0]
    assert text == START_RETURNING
    assert "С возвращением" in text


@pytest.mark.asyncio
async def test_start_rss_only_user_gets_short_welcome(db_session: Any) -> None:
    user = User(user_id=778, is_active=True, cached_preferences=[], cached_avoidances=[])
    db_session.add(user)
    await db_session.flush()
    src = Source(
        title="RSS Feed", username=None, feed_url="https://site.com/rss", is_active=True, type="rss"
    )
    db_session.add(src)
    await db_session.flush()
    db_session.add(Subscription(user_fk=user.id, source_fk=src.id))
    await db_session.commit()

    msg = make_message(from_user=Mock(id=778, username="rss_fan"))
    await cmd_start(msg)

    assert msg.answer.call_args.args[0] == START_RETURNING


# --- 2. Plain text vs forwarded ---


@pytest.mark.asyncio
async def test_plain_text_gets_navigation_not_analysis(monkeypatch: pytest.MonkeyPatch) -> None:
    ingestion_mock = Mock()
    monkeypatch.setattr("services.ingestion.IngestionService", ingestion_mock)

    msg = make_message(
        text="привет",
        photo=None,
        video=None,
        document=None,
        caption=None,
        media_group_id=None,
    )
    msg.forward_date = None
    msg.forward_origin = None
    await handle_text(msg)

    ingestion_mock.assert_not_called()
    text = msg.answer.call_args.args[0]
    assert text == NAV_HINT
    assert "переслать" in text
    assert msg.answer.call_args.kwargs["reply_markup"] is not None


@pytest.mark.asyncio
async def test_forwarded_message_still_analyzed(monkeypatch: pytest.MonkeyPatch) -> None:
    analyze = AsyncMock(
        return_value=(Mock(total_score=0.1, reasons=[]), Mock(total_score=0.0, reasons=[]), "text")
    )
    ingestion_mock = Mock()
    ingestion_mock.return_value.analyze_content = analyze
    monkeypatch.setattr(handlers, "IngestionService", ingestion_mock)

    msg = make_message(
        text="Пересланный пост из канала про новости",
        photo=None,
        video=None,
        document=None,
        caption=None,
        media_group_id=None,
    )
    msg.forward_date = datetime.now(UTC)
    msg.forward_origin = None
    msg.forward_from_chat = None
    await handle_text(msg)

    analyze.assert_awaited_once()
    assert "Анализ контента" in msg.answer.call_args.args[0]


# --- 3. Admin-only diagnostics ---


@dataclass
class DummyMessage:
    id: int = 1
    spam_score: float = 0.1
    meme_score: float = 0.2
    content_type: str = "text"
    extra_data: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.extra_data is None:
            self.extra_data = {"ad_reasons": [], "meme_reasons": []}


@pytest.mark.asyncio
async def test_regular_user_has_no_diagnostic_metadata() -> None:
    delivery = PostDeliveryService()
    content, *_ = await delivery._prepare_content(
        make_post(), SOURCE_INFO, "🔥 +0.90", None, user_id=config.telegram.admin_id + 1
    )
    await delivery.close()

    assert "📊 Ad:" not in content
    assert "Meme:" not in content
    assert "p_ad" not in content
    assert "Type:" not in content
    assert "Match:" not in content
    assert "clone" not in content
    assert '📢 <b>Test</b> · <a href="https://t.me/test_channel/1">↗ пост</a>' in content
    assert "Оригинал поста" not in content
    assert "📢 <b>Test</b>" in content


@pytest.mark.asyncio
async def test_admin_keeps_diagnostic_metadata(db_session: Any) -> None:
    delivery = PostDeliveryService()
    db_msg = DummyMessage(
        extra_data={"semantic_duplicate": True, "ad_reasons": ["kw"], "meme_reasons": []}
    )
    content, *_ = await delivery._prepare_content(
        make_post(),
        SOURCE_INFO,
        "🔥 +0.90",
        cast(DbMessage, db_msg),
        user_id=config.telegram.admin_id,
    )
    await delivery.close()

    # Default config hides Ad/Meme/Type scores and p_ad below threshold;
    # real Match and duplicate stay visible.
    assert "📊 Ad:" not in content
    assert "Meme:" not in content
    assert "Type:" not in content
    assert "p_ad" not in content
    assert "⭐ Match: <b>🔥 +0.90</b>" in content
    assert "clone" in content


@pytest.mark.asyncio
async def test_admin_shows_p_ad_only_when_above_uncertain_high(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute = AsyncMock(return_value=Mock(scalar=Mock(return_value=0.73)))
    session_cm = Mock()
    session_cm.__aenter__ = AsyncMock(return_value=Mock(execute=execute))
    session_cm.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr("services.post_delivery.get_session", Mock(return_value=session_cm))
    delivery = PostDeliveryService()
    try:
        content, *_ = await delivery._prepare_content(
            make_post(),
            SOURCE_INFO,
            "—",
            cast(DbMessage, DummyMessage()),
            user_id=config.telegram.admin_id,
        )
        assert "🤖 p_ad: <b>0.73</b>" in content

        execute = AsyncMock(return_value=Mock(scalar=Mock(return_value=0.69)))
        session_cm.__aenter__ = AsyncMock(return_value=Mock(execute=execute))
        content, *_ = await delivery._prepare_content(
            make_post(),
            SOURCE_INFO,
            "—",
            cast(DbMessage, DummyMessage()),
            user_id=config.telegram.admin_id,
        )
        assert "p_ad" not in content
    finally:
        await delivery.close()


@pytest.mark.asyncio
async def test_admin_match_dash_is_hidden_but_real_match_shown() -> None:
    delivery = PostDeliveryService()
    try:
        content, *_ = await delivery._prepare_content(
            make_post(), SOURCE_INFO, "—", None, user_id=config.telegram.admin_id
        )
        assert "Match:" not in content

        content, *_ = await delivery._prepare_content(
            make_post(), SOURCE_INFO, "🟢 +0.45", None, user_id=config.telegram.admin_id
        )
        assert "⭐ Match: <b>🟢 +0.45</b>" in content
    finally:
        await delivery.close()


@pytest.mark.asyncio
async def test_admin_normal_photo_hides_media_line_but_failed_video_keeps_it() -> None:
    from services.ingestion_schemas import Media

    delivery = PostDeliveryService()
    try:
        photo_post = make_post()
        photo_post.media = [Media(type="image", url="https://example.com/photo.jpg")]
        content, *_ = await delivery._prepare_content(
            photo_post, SOURCE_INFO, "—", None, user_id=config.telegram.admin_id
        )
        assert "Медиа:" not in content

        failed_video_post = make_post("Video is too big")
        failed_video_post.media = [Media(type="image", url="https://example.com/preview.jpg")]
        content, *_ = await delivery._prepare_content(
            failed_video_post, SOURCE_INFO, "—", None, user_id=config.telegram.admin_id
        )
        assert "📎 <b>Медиа:</b> video [превью]" in content
    finally:
        await delivery.close()


@pytest.mark.asyncio
async def test_individual_visibility_change_keeps_other_yaml_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.delivery.diagnostics.show, "match", False)
    delivery = PostDeliveryService()
    content, *_ = await delivery._prepare_content(
        make_post(), SOURCE_INFO, "🔥 +0.90", None, user_id=config.telegram.admin_id
    )
    await delivery.close()

    # Other explicitly configured YAML visibility flags are unchanged.
    assert "Match:" not in content
    assert "📊 Ad:" not in content
    assert "🎭 Meme:" not in content
    assert "Type:" not in content
    assert "🤖 p_ad:" not in content


@pytest.mark.asyncio
async def test_delivery_scoring_reasons_flag_shows_reasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.delivery.diagnostics.show, "scoring_reasons", True)
    delivery = PostDeliveryService()
    content, *_ = await delivery._prepare_content(
        make_post(), SOURCE_INFO, "🔥 +0.90", None, user_id=config.telegram.admin_id
    )
    await delivery.close()

    assert "🧠 Ad:" in content


@pytest.mark.asyncio
async def test_regular_user_skips_p_ad_query(monkeypatch: pytest.MonkeyPatch) -> None:
    execute = AsyncMock()
    session_cm = Mock()
    session_cm.__aenter__ = AsyncMock(return_value=Mock(execute=execute))
    session_cm.__aexit__ = AsyncMock(return_value=False)
    get_session = Mock(return_value=session_cm)
    monkeypatch.setattr("services.post_delivery.get_session", get_session)

    delivery = PostDeliveryService()
    try:
        await delivery._prepare_content(
            make_post(),
            SOURCE_INFO,
            "🔥 +0.90",
            cast(DbMessage, DummyMessage()),
            user_id=config.telegram.admin_id + 1,
        )
    finally:
        await delivery.close()

    get_session.assert_not_called()


# --- 4. Feedback buttons ---


def test_feedback_keyboard_uses_descriptive_labels() -> None:
    delivery = PostDeliveryService()
    kb = delivery._get_feedback_keyboard(
        42, content_length=config.recommendations.min_preference_length
    )

    assert kb is not None
    texts = [btn.text for row in kb.inline_keyboard for btn in row]
    datas = [btn.callback_data for row in kb.inline_keyboard for btn in row]
    assert texts == ["👍 Интересно", "👎 Неинтересно"]
    assert datas == ["like:42", "dislike:42"]


# --- 5. Rich body without metadata section ---


@pytest.mark.asyncio
async def test_rich_restore_without_url_keeps_body_blocks() -> None:
    delivery = PostDeliveryService()
    post = RawPost(
        source="rss",
        channel="blog",
        post_id="9",
        url="",
        text=(
            "<p>Первый абзац.</p>\n\n<p>Второй абзац.</p>\n\n"
            "<ul><li>Пункт один</li><li>Пункт два</li></ul>"
        ),
        media=[],
        published_at=datetime.now(UTC),
    )
    try:
        content, *_ = await delivery._prepare_content(
            post, SOURCE_INFO, "—", None, user_id=config.telegram.admin_id + 1
        )
        restored = delivery._restore_rich_body_structure(content, post)
    finally:
        await delivery.close()

    assert "Оригинал поста" not in content
    assert content.split("\n\n", 1)[0] == "📢 <b>Test</b>"
    assert restored.count("Первый абзац") == 1
    plan = build_rich_plan(restored, [], [], source_url=None)
    soup = BeautifulSoup(plan.html, "html.parser")
    top = soup.find_all(recursive=False)

    assert all(tag.name in {"p", "ul"} for tag in top)
    texts = [tag.get_text() for tag in top]
    assert texts[0] == "📢 Test"
    assert texts.count("Первый абзац.") == 1
    assert "Второй абзац." in texts
    ul = next(tag for tag in top if tag.name == "ul")
    assert [li.get_text() for li in ul.find_all("li")] == ["Пункт один", "Пункт два"]


# --- 5. Nav callback ---


@pytest.mark.asyncio
async def test_nav_add_source_callback_shows_instructions() -> None:
    message = make_message()
    callback = Mock(spec=CallbackQuery)
    callback.data = "nav:add_source"
    callback.answer = AsyncMock()
    callback.message = message
    callback.from_user = Mock(id=777, username="tester")

    await handle_nav(callback)

    callback.answer.assert_awaited_once()
    message.answer.assert_awaited_once_with(ADD_SOURCE_TEXT)


@pytest.mark.asyncio
async def test_nav_feed_callback_routes_to_feed(monkeypatch: pytest.MonkeyPatch) -> None:
    send_feed = AsyncMock()
    monkeypatch.setattr(handlers, "_send_feed", send_feed)

    message = make_message()
    callback = Mock(spec=CallbackQuery)
    callback.data = "nav:feed"
    callback.answer = AsyncMock()
    callback.message = message
    callback.from_user = Mock(id=777, username="tester")

    await handle_nav(callback)

    callback.answer.assert_awaited_once()
    send_feed.assert_awaited_once_with(message, 777, "tester")


# --- 6. Shared texts stay consistent ---


def test_onboarding_and_subscribe_help_share_source_examples() -> None:
    for text in (START_ONBOARDING, ADD_SOURCE_TEXT):
        assert "/subscribe @channel" in text
        assert "/subscribe https://t.me/channel" in text
        assert "https://site.com/rss" in text
        assert "https://x.com/user" in text


# --- 7. /unsubscribe without args lists RSS sources too ---


@pytest.mark.asyncio
async def test_unsubscribe_without_args_lists_rss_source(db_session: Any) -> None:
    user = User(user_id=779, is_active=True, cached_preferences=[], cached_avoidances=[])
    db_session.add(user)
    await db_session.flush()
    src = Source(
        title="Habr News",
        username=None,
        feed_url="https://habr.com/rss",
        is_active=True,
        type="rss",
    )
    db_session.add(src)
    await db_session.flush()
    db_session.add(Subscription(user_fk=user.id, source_fk=src.id))
    await db_session.commit()

    from bot.handlers import cmd_unsubscribe

    msg = make_message(from_user=Mock(id=779, username="rss_fan"), text="/unsubscribe")
    await cmd_unsubscribe(msg)

    text = msg.answer.call_args.args[0]
    assert "Habr News" in text
    assert "📰" in text
    assert "@None" not in text


@pytest.mark.parametrize("admin", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("visible", [False, True])
@pytest.mark.parametrize("has_message", [False, True])
async def test_p_ad_query_requires_all_display_conditions(
    monkeypatch: pytest.MonkeyPatch, admin: bool, enabled: bool, visible: bool, has_message: bool
) -> None:
    monkeypatch.setattr(config.delivery.diagnostics, "enabled", enabled)
    monkeypatch.setattr(config.delivery.diagnostics.show, "ml_ad_probability", visible)
    execute = AsyncMock(return_value=Mock(scalar=Mock(return_value=0.73)))
    session_cm = Mock()
    session_cm.__aenter__ = AsyncMock(return_value=Mock(execute=execute))
    session_cm.__aexit__ = AsyncMock(return_value=False)
    get_session = Mock(return_value=session_cm)
    monkeypatch.setattr("services.post_delivery.get_session", get_session)
    delivery = PostDeliveryService()
    try:
        content, *_ = await delivery._prepare_content(
            make_post(),
            SOURCE_INFO,
            "match-value",
            cast(DbMessage, DummyMessage()) if has_message else None,
            user_id=config.telegram.admin_id if admin else config.telegram.admin_id + 1,
        )
    finally:
        await delivery.close()
    if admin and enabled and visible and has_message:
        execute.assert_awaited_once()
        assert "0.73" in content
        assert execute.await_args is not None
        assert "model_predictions" in str(execute.await_args.args[0])
    else:
        get_session.assert_not_called()
        execute.assert_not_awaited()


@pytest.mark.parametrize("admin", [False, True])
@pytest.mark.parametrize("original_link", [False, True])
@pytest.mark.parametrize("media_status", [False, True])
async def test_functional_ui_independent_of_diagnostics_in_legacy_and_rich(
    monkeypatch: pytest.MonkeyPatch, admin: bool, original_link: bool, media_status: bool
) -> None:
    from services.ingestion_schemas import Media

    monkeypatch.setattr(config.delivery.diagnostics, "enabled", False)
    monkeypatch.setattr(config.delivery.ui, "original_link", original_link)
    monkeypatch.setattr(config.delivery.ui, "media_status", media_status)
    post = make_post("Video is too big\n<p>Body text.</p>\nhttps://t.me/test_channel/1")
    post.media = [Media(type="image", url="https://example.com/preview.jpg")]
    delivery = PostDeliveryService()
    try:
        content, _, is_short_video, _ = await delivery._prepare_content(
            post,
            SOURCE_INFO,
            "match-value",
            None,
            user_id=config.telegram.admin_id if admin else config.telegram.admin_id + 1,
        )
        restored = delivery._restore_rich_body_structure(content, post)
        plan = await delivery._prepare_rich_plan(restored, [], source_url=post.url)
    finally:
        await delivery.close()
    assert is_short_video  # media accounting still runs when its UI is hidden
    for rendered in (content, plan.html):
        assert ("↗ пост" in rendered) == original_link
        assert (post.url in rendered) == original_link
        assert "Оригинал поста" not in rendered
        assert ("Медиа:" in rendered) == media_status
        assert "p_ad" not in rendered
        assert "Match:" not in rendered
        assert "Ad:" not in rendered


async def test_analyze_reasons_do_not_enable_delivery_reasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.commands.analyze, "scoring_reasons", True)
    monkeypatch.setattr(config.delivery.diagnostics.show, "scoring_reasons", False)
    delivery = PostDeliveryService()
    try:
        content, *_ = await delivery._prepare_content(
            make_post(), SOURCE_INFO, "match-value", None, user_id=config.telegram.admin_id
        )
    finally:
        await delivery.close()
    assert "🧠 Ad:" not in content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "expected", "forwarded"),
    [
        ("#tag@TEST_CHANNEL", "#tag", ""),
        ("#tag@other_channel", "#tag@other_channel", ""),
        ("Body\n\n👍 Test", "Body", ""),
        ("Мне нравится Test", "Мне нравится Test", ""),
        ("Forwarded From Other\n\nBody", "Body", "Other"),
        (
            '<p>Forwarded From <a href="https://t.me/other">Other</a></p><p>Body</p>',
            "<p>Body</p>",
            '<a href="https://t.me/other">Other</a>',
        ),
        (
            'Forwarded From <a href="javascript:bad">Other</a>\n\nBody',
            'Forwarded From <a href="javascript:bad">Other</a>\n\nBody',
            "",
        ),
        ("Forwarded From\n\nBody", "Forwarded From\n\nBody", ""),
    ],
)
async def test_display_body_cleanup(body: str, expected: str, forwarded: str) -> None:
    assert PostDeliveryService.cleanup_display_body(body, SOURCE_INFO) == (expected, forwarded)
    post = make_post(body)
    delivery = PostDeliveryService()
    try:
        content, *_ = await delivery._prepare_content(post, SOURCE_INFO, "—", None)
        restored = delivery._restore_rich_body_structure(content, post, SOURCE_INFO)
        plan = await delivery._prepare_rich_plan(restored, [], source_url=post.url)
    finally:
        await delivery.close()
    for rendered in (content, plan.html):
        assert "Оригинал поста" not in rendered
        expected_text = BeautifulSoup(expected, "html.parser").get_text()
        rendered_text = BeautifulSoup(rendered, "html.parser").get_text()
        assert expected_text.replace("\n", "") in rendered_text.replace("\n", "")
        if forwarded:
            assert f"↪ {forwarded}" in rendered
            assert "Forwarded From" not in rendered
    assert post.text == body

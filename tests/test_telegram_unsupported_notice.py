from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from core.config import DuplicatesConfig, config
from database.models import Message, ModelPrediction, Source
from ml.scoring import MemeResult, ScoringResult
from services.content_sources import ContentSource
from services.ingestion import IngestionService
from services.ingestion_schemas import PollResult, RawPost
from services.post_delivery import PostDeliveryService
from services.rss_polling import RSSPollingService
from services.sources import SourceInfo
from services.telegram_rss import TelegramRSSSource


def _entry(post_id: str, body: str) -> SimpleNamespace:
    return SimpleNamespace(
        title="Test",
        summary=body,
        link=f"https://t.me/s/test_channel/{post_id}",
        published_parsed=(2026, 8, 2, 12, 0, 0, 0, 0, 0),
    )


def _unsupported_body() -> str:
    return (
        "<div class='safe'><blockquote><span> Please   open Telegram\n"
        "to view this post </span>"
        '<p><a href="https://t.me/test_channel/125"> VIEW IN TELEGRAM </a></p>'
        "</blockquote></div>"
    )


class _FeedSource(ContentSource):
    def __init__(self, posts: list[RawPost]) -> None:
        self.posts = posts
        self.updated_posts: list[RawPost] = []

    async def poll(self) -> PollResult:
        return PollResult(posts=self.posts)

    async def update_offset(self, post: RawPost) -> None:
        self.updated_posts.append(post)


class _SourceService:
    def __init__(self, source: SourceInfo) -> None:
        self.source = source

    async def get_source_by_username(self, _channel: str) -> SourceInfo:
        return self.source

    async def get_source_by_internal_id(self, _source_id: int) -> SourceInfo:
        return self.source


class _UserService:
    async def get_active_subscribers(self, *, source_id: int) -> list[int]:
        assert source_id == 1
        return [777]


def test_placeholder_detection_is_wrapper_tolerant_but_not_fuzzy() -> None:
    source = TelegramRSSSource("test_channel")

    with patch("services.telegram_rss.log_metric") as metric:
        unsupported = source._parse_entry(_entry("125", _unsupported_body()))

    assert unsupported is not None
    assert unsupported.event_type == "unsupported_notice"
    metric.assert_called_once_with(
        "Telegram unsupported message detected",
        metric_type="telegram_unsupported",
        event="telegram_unsupported_detected",
        channel="test_channel",
        post_id="125",
    )

    near_match = source._parse_entry(
        _entry(
            "126",
            "<p>Please open Telegram to view this post later</p><p>VIEW IN TELEGRAM</p>",
        )
    )
    assert near_match is not None
    assert near_match.event_type == "post"
    assert "later" in near_match.text


@pytest.mark.asyncio
async def test_two_notices_poll_ingest_and_deliver_once_without_ml_or_dedup(
    db_session: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = TelegramRSSSource("test_channel")
    posts = [
        parser._parse_entry(_entry(post_id, _unsupported_body())) for post_id in ("125", "126")
    ]
    raw_posts = [post for post in posts if post is not None]
    assert len(raw_posts) == 2

    db_source = Source(
        source_id=1,
        title="Test channel",
        username="test_channel",
        is_active=True,
        priority=1.0,
    )
    db_session.add(db_source)
    await db_session.commit()

    source_info = SourceInfo(
        id=db_source.id,
        source_id=1,
        title="Test channel",
        username="test_channel",
        is_active=True,
        priority=1.0,
    )
    source_service = _SourceService(source_info)
    delivery = PostDeliveryService()
    delivery.source_service = cast(Any, source_service)
    delivery.user_service = cast(Any, _UserService())
    polling = RSSPollingService()
    polling.source_service = cast(Any, source_service)
    polling.ingestion_service = IngestionService()
    polling.ingestion_service.spam_threshold = 0
    polling.delivery_service = delivery
    feed_source = _FeedSource(raw_posts)

    bot = SimpleNamespace(
        send_message=AsyncMock(
            side_effect=[SimpleNamespace(message_id=9001), SimpleNamespace(message_id=9002)]
        ),
        send_rich_message=AsyncMock(),
    )
    analyze = AsyncMock(side_effect=AssertionError("unsupported notice reached scoring"))
    ml_block = AsyncMock(side_effect=AssertionError("unsupported notice reached ML blocking"))
    interest = AsyncMock(side_effect=AssertionError("unsupported notice reached interest matching"))
    feedback = Mock(side_effect=AssertionError("unsupported notice reached min-length buttons"))
    monkeypatch.setattr(polling.ingestion_service, "analyze_content", analyze)
    monkeypatch.setattr(delivery, "_get_ml_ad_probability", ml_block)
    monkeypatch.setattr(delivery, "_calculate_interest_level", interest)
    monkeypatch.setattr(delivery, "_get_feedback_keyboard", feedback)
    monkeypatch.setattr(
        "services.ingestion.vectorizer.get_embedding",
        Mock(side_effect=AssertionError("unsupported notice reached embeddings")),
    )
    monkeypatch.setattr(
        "services.post_delivery.vectorizer.get_embedding",
        Mock(side_effect=AssertionError("unsupported notice reached delivery embeddings")),
    )
    monkeypatch.setattr("services.post_delivery.get_aiogram_bot", lambda: bot)
    monkeypatch.setattr("services.ingestion.config.recommendations.min_preference_length", 0)
    monkeypatch.setattr(
        "services.ingestion.config.duplicates",
        DuplicatesConfig.model_validate({"enabled": False, "threshold": 0.0, "lookback_days": 30}),
    )
    monkeypatch.setattr("services.ingestion.config.vector_store.embeddings.enabled", True)
    monkeypatch.setattr("services.ingestion.config.ad_detection.ml.enabled", True)

    with patch("services.post_delivery.log_metric") as delivery_metric:
        await polling._poll_source(feed_source)

    assert analyze.await_count == 0
    assert ml_block.await_count == 0
    assert interest.await_count == 0
    assert feedback.call_count == 0
    assert bot.send_message.await_count == 2
    assert bot.send_rich_message.await_count == 0
    assert feed_source.updated_posts == raw_posts

    sent = bot.send_message.await_args_list
    assert [call.kwargs["chat_id"] for call in sent] == [777, 777]
    assert [call.kwargs["text"] for call in sent] == [
        "test_channel/125 🚫 Telegram не отдает содержимое этой публикации через RSSHub."
        '\n\n🔗 <a href="https://t.me/test_channel/125">Оригинал поста</a>',
        "test_channel/126 🚫 Telegram не отдает содержимое этой публикации через RSSHub."
        '\n\n🔗 <a href="https://t.me/test_channel/126">Оригинал поста</a>',
    ]

    rows = (await db_session.execute(select(Message).order_by(Message.message_id))).scalars().all()
    assert [row.message_id for row in rows] == [125, 126]
    assert [row.content_type for row in rows] == ["unsupported_notice", "unsupported_notice"]
    assert [row.extra_data["event_type"] for row in rows if row.extra_data] == [
        "unsupported_notice",
        "unsupported_notice",
    ]
    assert rows[0].content_hash != rows[1].content_hash
    assert all(row.embedding_id is None for row in rows)
    assert all(row.spam_score == 0 for row in rows)
    assert all(not row.is_spam for row in rows)
    predictions = (await db_session.execute(select(ModelPrediction))).scalars().all()
    assert predictions == []

    succeeded = [
        call
        for call in delivery_metric.call_args_list
        if call.kwargs.get("event") == "telegram_unsupported_delivery_succeeded"
    ]
    failed = [
        call
        for call in delivery_metric.call_args_list
        if call.kwargs.get("event") == "telegram_unsupported_delivery_failed"
    ]
    assert len(succeeded) == 2
    assert failed == []

    await polling.http_client.aclose()
    await delivery.close()


@pytest.mark.asyncio
async def test_failed_notice_send_counts_failed_without_false_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_post = RawPost(
        source="telegram",
        channel="test_channel",
        post_id="127",
        url="https://t.me/test_channel/127",
        text="test_channel/127 placeholder",
        media=[],
        published_at=datetime(2026, 8, 2, 12, 0),
        event_type="unsupported_notice",
    )
    bot = SimpleNamespace(send_message=AsyncMock(side_effect=RuntimeError("Bot API failed")))
    delivery = PostDeliveryService()

    monkeypatch.setattr("services.post_delivery.get_aiogram_bot", lambda: bot)
    with patch("services.post_delivery.log_metric") as metric:
        with pytest.raises(RuntimeError, match="Bot API failed"):
            await delivery._deliver_to_user(
                raw_post,
                cast(Any, SimpleNamespace()),
                777,
                None,
                None,
            )

    assert bot.send_message.await_count == 1
    events = [call.kwargs.get("event") for call in metric.call_args_list]
    assert events.count("telegram_unsupported_delivery_failed") == 1
    assert "telegram_unsupported_delivery_succeeded" not in events
    await delivery.close()


@pytest.mark.asyncio
async def test_same_notice_identity_retry_stays_non_spam_at_zero_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = IngestionService()
    service.spam_threshold = 0
    content_hash = service.compute_hash("unsupported_notice:test_channel/129")
    existing = Message(
        id=42,
        message_id=129,
        content="test_channel/129 placeholder",
        content_hash=content_hash,
        spam_score=0,
        is_spam=False,
        meme_score=0,
        content_type="unsupported_notice",
    )
    insert_session = SimpleNamespace(
        add=Mock(),
        commit=AsyncMock(side_effect=IntegrityError("insert", {}, Exception("duplicate"))),
    )
    recovered_result = SimpleNamespace(scalar_one_or_none=lambda: existing)
    recovery_session = SimpleNamespace(execute=AsyncMock(return_value=recovered_result))
    sessions = iter([insert_session, recovery_session])

    @asynccontextmanager
    async def fake_get_session() -> AsyncIterator[Any]:
        yield next(sessions)

    monkeypatch.setattr("services.ingestion.get_session", fake_get_session)

    result = await service.ingest(
        content="test_channel/129 placeholder",
        message_id=129,
        source_id=1,
        source_primary_key=1,
        metadata={"channel_username": "test_channel", "original_post_id": "129"},
        event_type="unsupported_notice",
    )

    assert result.success
    assert result.is_duplicate
    assert not result.is_spam
    assert result.content_hash == content_hash


@pytest.mark.asyncio
async def test_normal_post_keeps_default_type_and_standard_renderer() -> None:
    raw_post = RawPost(
        source="telegram",
        channel="test_channel",
        post_id="128",
        url="https://t.me/test_channel/128",
        text="Обычная публикация",
        media=[],
        published_at=datetime(2026, 8, 2, 12, 0),
    )
    delivery = PostDeliveryService()
    assert raw_post.event_type == "post"

    user_content, *_ = await delivery._prepare_content(
        raw_post,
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
        user_id=1,
    )

    assert "Обычная публикация" in user_content
    assert "📊 Ad:" not in user_content
    assert "Type:" not in user_content
    assert "↗ пост" in user_content
    assert "Оригинал поста" not in user_content
    await delivery.close()


@pytest.mark.asyncio
async def test_admin_post_keeps_default_type_and_standard_renderer() -> None:
    raw_post = RawPost(
        source="telegram",
        channel="test_channel",
        post_id="128",
        url="https://t.me/test_channel/128",
        text="Обычная публикация",
        media=[],
        published_at=datetime(2026, 8, 2, 12, 0),
    )
    delivery = PostDeliveryService()
    assert raw_post.event_type == "post"

    content, *_ = await delivery._prepare_content(
        raw_post,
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
        user_id=config.telegram.admin_id,
    )

    # Default config hides Ad/Meme/Type scores; p_ad shown only above threshold,
    # Match only when calculated.
    assert "📊 Ad:" not in content
    assert "Type:" not in content
    assert "🤖 p_ad:" not in content
    assert "⭐ Match:" in content
    assert "Обычная публикация" in content
    await delivery.close()


@pytest.mark.asyncio
async def test_normal_post_keeps_scoring_semantic_and_ml_path(
    db_session: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = IngestionService()
    analyze = AsyncMock(
        return_value=(
            ScoringResult(0.1, "not promo", [], {}),
            MemeResult(0.2, []),
            "text",
        )
    )
    semantic = AsyncMock(return_value=(False, None, 0.1))
    predict = AsyncMock(return_value=0.2)
    monkeypatch.setattr(service, "analyze_content", analyze)
    monkeypatch.setattr(service, "check_semantic_duplicate", semantic)
    monkeypatch.setattr("services.ingestion.vectorizer.get_embedding", lambda _text: [0.1])
    monkeypatch.setattr("services.ingestion.vector_store.add_message", Mock())
    monkeypatch.setattr("services.ingestion.ad_detector.predict", predict)
    monkeypatch.setattr("services.ingestion.config.recommendations.min_preference_length", 0)
    monkeypatch.setattr("services.ingestion.config.vector_store.embeddings.enabled", True)
    monkeypatch.setattr("services.ingestion.config.ad_detection.ml.enabled", True)

    result = await service.ingest(
        content="Обычная публикация для ML",
        message_id=12890,
        source_id=1,
        metadata={"channel_username": "test_channel", "original_post_id": "12890"},
    )

    assert result.success
    analyze.assert_awaited_once()
    semantic.assert_awaited_once()
    predict.assert_awaited_once()
    row = (
        await db_session.execute(select(Message).where(Message.message_id == 12890))
    ).scalar_one()
    assert row.content_type == "text"
    assert row.extra_data is not None
    assert row.extra_data["event_type"] == "post"

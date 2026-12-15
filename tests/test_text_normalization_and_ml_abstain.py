from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock, patch

import pytest

from core.config import AdDetectionBlockingConfig, config
from database.models import Message
from services.ingestion import IngestionService
from services.ingestion_schemas import Media, RawPost
from services.post_delivery import PostDeliveryService
from services.sources import SourceInfo
from services.utils import normalize_analysis_text


def test_normalize_analysis_text_basic_html() -> None:
    html = "<b>Breaking:</b> <i>Major update</i> on the project."
    expected = "Breaking: Major update on the project."
    assert normalize_analysis_text(html) == expected


def test_normalize_analysis_text_preserves_visible_link_text() -> None:
    html = (
        'Read <a href="https://example.com/some/long/url?param=1">the full report</a> '
        'and visit <a href="https://t.me/whackdoor/12345">whackdoor channel</a>.'
    )
    expected = "Read the full report and visit whackdoor channel."
    assert normalize_analysis_text(html) == expected


def test_normalize_analysis_text_removes_standalone_and_service_urls() -> None:
    html = (
        "Check this post: https://t.me/s/whackdoor/25816\n"
        '<a href="https://t.me/s/whackdoor/25816">https://t.me/s/whackdoor/25816</a>\n'
        "Direct link: http://example.org/article"
    )
    expected = "Check this post:\n\nDirect link:"
    assert normalize_analysis_text(html) == expected


def test_normalize_analysis_text_decodes_entities() -> None:
    html = "&quot;Hello &amp; welcome!&quot;&nbsp;&nbsp;Tag: &lt;news&gt; &#39;test&#39;"
    expected = "\"Hello & welcome!\" Tag: <news> 'test'"
    assert normalize_analysis_text(html) == expected


def test_normalize_analysis_text_normalizes_whitespace_and_newlines() -> None:
    html = (
        "<p>Paragraph 1 with   extra    spaces.</p>\n\n\n\n"
        "<p>Paragraph 2<br/><br/><br/>Line after break</p>"
    )
    expected = "Paragraph 1 with extra spaces.\n\nParagraph 2\n\nLine after break"
    assert normalize_analysis_text(html) == expected


def test_normalize_analysis_text_empty_and_none() -> None:
    assert normalize_analysis_text(None) == ""
    assert normalize_analysis_text("") == ""
    assert normalize_analysis_text("   \n\t  ") == ""


def test_chroma_collection_name_is_clean_v2() -> None:
    assert config.vector_store.collection_name == "messages_bge_m3_clean_v2"


@pytest.mark.asyncio
async def test_ingestion_skips_semantic_duplicate_when_clean_text_under_180(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = IngestionService()

    # Short post with HTML that exceeds 180 chars raw, but < 180 clean
    short_content = (
        '<p><a href="https://t.me/s/very_long_channel_name_prefix_12345/99999999999999999999">'
        "Short news</a></p>"
        '<p><a href="https://example.com/another_very_long_url_with_lots_of_parameters_and_tracking_id_9999999999">'
        "Read more</a></p>"
    )
    # Verify raw length is >= 180, but clean length is < 180
    assert len(short_content) >= 180
    clean = normalize_analysis_text(short_content)
    assert len(clean) < 180

    semantic_mock = AsyncMock(return_value=(False, None, 0.0))
    vectorizer_mock = Mock(return_value=[0.1] * 1024)
    vs_add_mock = Mock()

    monkeypatch.setattr(service, "check_semantic_duplicate", semantic_mock)
    monkeypatch.setattr("services.ingestion.vectorizer.get_embedding", vectorizer_mock)
    monkeypatch.setattr("services.ingestion.vector_store.add_message", vs_add_mock)
    monkeypatch.setattr("services.ingestion.config.vector_store.embeddings.enabled", True)
    monkeypatch.setattr("services.ingestion.config.recommendations.min_preference_length", 180)

    monkeypatch.setattr(
        service,
        "analyze_content",
        AsyncMock(
            return_value=(
                Mock(total_score=0.1, reasons=[]),
                Mock(total_score=0.0, reasons=[]),
                "text",
            )
        ),
    )
    monkeypatch.setattr("services.ingestion.ad_detector.predict", AsyncMock(return_value=0.1))

    with patch("services.ingestion.get_session") as mock_session_ctx:
        mock_session = AsyncMock()
        mock_session.add = Mock()
        mock_session_ctx.return_value.__aenter__.return_value = mock_session
        result = await service.ingest(
            content=short_content,
            message_id=22228,
            source_id=1,
            metadata={"channel_username": "test_chan"},
        )

    assert result.success
    # Embedding and semantic duplicate check should NOT have been called
    vectorizer_mock.assert_not_called()
    semantic_mock.assert_not_called()
    vs_add_mock.assert_not_called()
    assert result.is_duplicate is False


@pytest.mark.asyncio
async def test_ingestion_runs_semantic_duplicate_when_clean_text_over_180(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = IngestionService()

    long_text = "Это достаточно длинный информационный пост, содержащий более ста восьмидесяти символов чистейшего полезного текста для векторного поиска и проверки на семантические дубликаты в новой коллекции."
    assert len(normalize_analysis_text(long_text)) >= 180

    semantic_mock = AsyncMock(return_value=(False, None, 0.0))
    vectorizer_mock = Mock(return_value=[0.1] * 1024)
    vs_add_mock = Mock()

    monkeypatch.setattr(service, "check_semantic_duplicate", semantic_mock)
    monkeypatch.setattr("services.ingestion.vectorizer.get_embedding", vectorizer_mock)
    monkeypatch.setattr("services.ingestion.vector_store.add_message", vs_add_mock)
    monkeypatch.setattr("services.ingestion.config.vector_store.embeddings.enabled", True)
    monkeypatch.setattr("services.ingestion.config.recommendations.min_preference_length", 180)
    monkeypatch.setattr(
        service,
        "analyze_content",
        AsyncMock(
            return_value=(
                Mock(total_score=0.1, reasons=[]),
                Mock(total_score=0.0, reasons=[]),
                "text",
            )
        ),
    )
    monkeypatch.setattr("services.ingestion.ad_detector.predict", AsyncMock(return_value=0.1))

    with patch("services.ingestion.get_session") as mock_session_ctx:
        mock_session = AsyncMock()
        mock_session.add = Mock()
        mock_session_ctx.return_value.__aenter__.return_value = mock_session
        result = await service.ingest(
            content=long_text,
            message_id=22229,
            source_id=1,
            metadata={"channel_username": "test_chan"},
        )

    assert result.success
    vectorizer_mock.assert_called_once_with(long_text)
    semantic_mock.assert_awaited_once()
    vs_add_mock.assert_called_once()


@pytest.mark.asyncio
async def test_delivery_ml_abstain_allows_low_scoring_short_media_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delivery = PostDeliveryService()

    # Post with media and short text (< 50 chars), ML p_ad=1.00, but spam_score=0.08 (e.g. post 22228)
    raw_post = RawPost(
        source="telegram",
        channel="test_chan",
        post_id="22228",
        url="https://t.me/test_chan/22228",
        text="Красивое фото заката",
        media=[Media(type="image", url="https://example.com/photo.jpg")],
        published_at=datetime.now(UTC),
    )
    db_message = Message(
        id=22228,
        message_id=22228,
        content=raw_post.text,
        spam_score=0.08,
        photo_count=1,
    )
    source_info = SourceInfo(
        id=1, source_id=1, title="Test Chan", username="test_chan", is_active=True, priority=1.0
    )

    monkeypatch.setattr(
        delivery.source_service, "get_source_by_internal_id", AsyncMock(return_value=source_info)
    )
    monkeypatch.setattr(delivery, "_get_message_by_db_id", AsyncMock(return_value=db_message))
    # ML returns 1.00, which would normally block under threshold=0.95
    monkeypatch.setattr(delivery, "_get_ml_ad_probability", AsyncMock(return_value=1.0))
    monkeypatch.setattr(
        delivery.user_service, "get_active_subscribers", AsyncMock(return_value=[123])
    )
    deliver_to_user_mock = AsyncMock()
    monkeypatch.setattr(delivery, "_deliver_to_user", deliver_to_user_mock)

    monkeypatch.setattr(
        "services.post_delivery.config.ad_detection.blocking",
        AdDetectionBlockingConfig.model_validate({"threshold": 0.95, "source": "ml"}),
    )
    monkeypatch.setattr("services.post_delivery.config.ad_detection.spam_threshold", 0.6)

    await delivery.deliver_post(raw_post, source_id=1, message_db_id=22228)

    # Post should NOT be blocked, because ML abstained and heuristic score 0.08 < 0.6
    deliver_to_user_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_delivery_ml_abstain_blocks_high_scoring_short_media_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delivery = PostDeliveryService()

    # Short post with media and hard ad keyword/signal -> spam_score=0.85
    raw_post = RawPost(
        source="telegram",
        channel="test_chan",
        post_id="22229",
        url="https://t.me/test_chan/22229",
        text="Скидки! #реклама erid: 123",
        media=[Media(type="image", url="https://example.com/photo.jpg")],
        published_at=datetime.now(UTC),
    )
    db_message = Message(
        id=22229,
        message_id=22229,
        content=raw_post.text,
        spam_score=0.85,
        photo_count=1,
    )
    source_info = SourceInfo(
        id=1, source_id=1, title="Test Chan", username="test_chan", is_active=True, priority=1.0
    )

    monkeypatch.setattr(
        delivery.source_service, "get_source_by_internal_id", AsyncMock(return_value=source_info)
    )
    monkeypatch.setattr(delivery, "_get_message_by_db_id", AsyncMock(return_value=db_message))
    monkeypatch.setattr(
        delivery.user_service, "get_active_subscribers", AsyncMock(return_value=[123])
    )
    deliver_to_user_mock = AsyncMock()
    monkeypatch.setattr(delivery, "_deliver_to_user", deliver_to_user_mock)

    monkeypatch.setattr(
        "services.post_delivery.config.ad_detection.blocking",
        AdDetectionBlockingConfig.model_validate({"threshold": 0.95, "source": "ml"}),
    )
    monkeypatch.setattr("services.post_delivery.config.ad_detection.spam_threshold", 0.6)

    with patch("services.post_delivery.log_metric") as mock_log_metric:
        await delivery.deliver_post(raw_post, source_id=1, message_db_id=22229)

    # Post should be blocked by heuristic fallback: 0.85 >= SPAM_THRESHOLD (0.6)
    deliver_to_user_mock.assert_not_called()
    mock_log_metric.assert_called_once()
    _, kwargs = mock_log_metric.call_args
    assert kwargs.get("outcome") == "skipped_spam_threshold"
    assert kwargs.get("score_source") == "scoring"
    assert kwargs.get("decision_source") == "scoring"
    assert kwargs.get("reason") == "ml_abstained_insufficient_text"


@pytest.mark.asyncio
async def test_delivery_ml_abstain_on_hashtag_only_media_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delivery = PostDeliveryService()

    # Post with media and text > 50 chars but consisting only of hashtags/mentions
    raw_post = RawPost(
        source="telegram",
        channel="test_chan",
        post_id="22230",
        url="https://t.me/test_chan/22230",
        text="#nature #photography #travel #photooftheday @channel_name",
        media=[Media(type="image", url="https://example.com/photo.jpg")],
        published_at=datetime.now(UTC),
    )
    assert len(normalize_analysis_text(raw_post.text)) >= 50

    db_message = Message(
        id=22230,
        message_id=22230,
        content=raw_post.text,
        spam_score=0.05,
        photo_count=1,
    )
    source_info = SourceInfo(
        id=1, source_id=1, title="Test Chan", username="test_chan", is_active=True, priority=1.0
    )

    monkeypatch.setattr(
        delivery.source_service, "get_source_by_internal_id", AsyncMock(return_value=source_info)
    )
    monkeypatch.setattr(delivery, "_get_message_by_db_id", AsyncMock(return_value=db_message))
    # ML returns 1.00
    monkeypatch.setattr(delivery, "_get_ml_ad_probability", AsyncMock(return_value=1.0))
    monkeypatch.setattr(
        delivery.user_service, "get_active_subscribers", AsyncMock(return_value=[123])
    )
    deliver_to_user_mock = AsyncMock()
    monkeypatch.setattr(delivery, "_deliver_to_user", deliver_to_user_mock)

    monkeypatch.setattr(
        "services.post_delivery.config.ad_detection.blocking",
        AdDetectionBlockingConfig.model_validate({"threshold": 0.95, "source": "ml"}),
    )
    monkeypatch.setattr("services.post_delivery.config.ad_detection.spam_threshold", 0.6)

    await delivery.deliver_post(raw_post, source_id=1, message_db_id=22230)

    # Post should NOT be blocked, because ML abstains on hashtag-only text with media
    deliver_to_user_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_delivery_missing_ml_prediction_allows_low_scoring_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delivery = PostDeliveryService()

    raw_post = RawPost(
        source="telegram",
        channel="test_chan",
        post_id="22231",
        url="https://t.me/test_chan/22231",
        text="Обычный текст без рекламы и без предсказания ML",
        media=[],
        published_at=datetime.now(UTC),
    )
    db_message = Message(
        id=22231,
        message_id=22231,
        content=raw_post.text,
        spam_score=0.15,
        photo_count=0,
    )
    source_info = SourceInfo(
        id=1, source_id=1, title="Test Chan", username="test_chan", is_active=True, priority=1.0
    )

    monkeypatch.setattr(
        delivery.source_service, "get_source_by_internal_id", AsyncMock(return_value=source_info)
    )
    monkeypatch.setattr(delivery, "_get_message_by_db_id", AsyncMock(return_value=db_message))
    # ML prediction is missing (returns None)
    monkeypatch.setattr(delivery, "_get_ml_ad_probability", AsyncMock(return_value=None))
    monkeypatch.setattr(
        delivery.user_service, "get_active_subscribers", AsyncMock(return_value=[123])
    )
    deliver_to_user_mock = AsyncMock()
    monkeypatch.setattr(delivery, "_deliver_to_user", deliver_to_user_mock)

    monkeypatch.setattr(
        "services.post_delivery.config.ad_detection.blocking",
        AdDetectionBlockingConfig.model_validate({"threshold": 0.95, "source": "ml"}),
    )
    monkeypatch.setattr("services.post_delivery.config.ad_detection.spam_threshold", 0.6)

    await delivery.deliver_post(raw_post, source_id=1, message_db_id=22231)

    # Post should be delivered because spam_score 0.15 < SPAM_THRESHOLD (0.6)
    deliver_to_user_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_delivery_missing_ml_prediction_blocks_high_scoring_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delivery = PostDeliveryService()

    raw_post = RawPost(
        source="telegram",
        channel="test_chan",
        post_id="22232",
        url="https://t.me/test_chan/22232",
        text="Срочно подпишись на канал! #реклама erid: test123",
        media=[],
        published_at=datetime.now(UTC),
    )
    db_message = Message(
        id=22232,
        message_id=22232,
        content=raw_post.text,
        spam_score=0.85,
        photo_count=0,
    )
    source_info = SourceInfo(
        id=1, source_id=1, title="Test Chan", username="test_chan", is_active=True, priority=1.0
    )

    monkeypatch.setattr(
        delivery.source_service, "get_source_by_internal_id", AsyncMock(return_value=source_info)
    )
    monkeypatch.setattr(delivery, "_get_message_by_db_id", AsyncMock(return_value=db_message))
    # ML prediction is missing (returns None)
    monkeypatch.setattr(delivery, "_get_ml_ad_probability", AsyncMock(return_value=None))
    monkeypatch.setattr(
        delivery.user_service, "get_active_subscribers", AsyncMock(return_value=[123])
    )
    deliver_to_user_mock = AsyncMock()
    monkeypatch.setattr(delivery, "_deliver_to_user", deliver_to_user_mock)

    monkeypatch.setattr(
        "services.post_delivery.config.ad_detection.blocking",
        AdDetectionBlockingConfig.model_validate({"threshold": 0.95, "source": "ml"}),
    )
    monkeypatch.setattr("services.post_delivery.config.ad_detection.spam_threshold", 0.6)

    with patch("services.post_delivery.log_metric") as mock_log_metric:
        await delivery.deliver_post(raw_post, source_id=1, message_db_id=22232)

    # Post should be blocked by scoring fallback: 0.85 >= SPAM_THRESHOLD (0.6)
    deliver_to_user_mock.assert_not_called()
    mock_log_metric.assert_called_once()
    _, kwargs = mock_log_metric.call_args
    assert kwargs.get("outcome") == "skipped_spam_threshold"
    assert kwargs.get("score_source") == "scoring"
    assert kwargs.get("decision_source") == "scoring"
    assert kwargs.get("reason") == "ml_prediction_missing"
    assert kwargs.get("threshold") == 0.6
    assert kwargs.get("blocked_score") == 0.85

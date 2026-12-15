"""
Unit tests for interpretable symmetric Match, /feed subscription filtering & batch embeddings,
and positive vector de-duplication in user profiles.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from bot.handlers import cmd_feed as feed_command
from core.config import config
from database.models import Message as DbMessage
from database.models import Source, Subscription, User
from ml.vector_store import vector_store
from ml.vectorizer import vectorizer
from services.ingestion_schemas import RawPost
from services.post_delivery import PostDeliveryService
from services.recsys import InterestBreakdown, RecommendationService
from services.sources import SourceInfo
from services.users import UserService

# --- 1. Match score & Symmetric Formula Tests ---


def test_match_score_symmetric_formula_balanced_zero() -> None:
    recsys = RecommendationService()
    recsys.compute_top_k_mean_similarity = Mock(side_effect=[0.55, 0.55])  # type: ignore[method-assign]

    content_vec = np.zeros(1024, dtype=np.float32)
    user_prefs = [[0.1] * 1024]
    avoidances = [[0.1] * 1024]

    score = recsys.compute_interest_score(content_vec, user_prefs, avoidances)
    assert abs(score.final - 0.0) < 1e-6
    assert abs(score.positive - 0.55) < 1e-6
    assert abs(score.negative - 0.55) < 1e-6


def test_match_score_symmetric_formula_negative_result() -> None:
    recsys = RecommendationService()
    recsys.compute_top_k_mean_similarity = Mock(side_effect=[0.20, 0.75])  # type: ignore[method-assign]

    content_vec = np.zeros(1024, dtype=np.float32)
    score = recsys.compute_interest_score(content_vec, [[0.1] * 1024], [[0.2] * 1024])
    assert abs(score.final - (-0.55)) < 1e-6
    assert abs(score.positive - 0.20) < 1e-6
    assert abs(score.negative - 0.75) < 1e-6


def test_match_score_negative_cosine_clamped_to_zero() -> None:
    """Ensure negative raw similarities (cosine < 0) are clamped to 0.0, guaranteeing score in [-1, +1]."""
    recsys = RecommendationService()
    # positive = 0.90, negative = -0.20 (dissimilar to avoidance vector)
    recsys.compute_top_k_mean_similarity = Mock(side_effect=[0.90, -0.20])  # type: ignore[method-assign]

    content_vec = np.zeros(1024, dtype=np.float32)
    score = recsys.compute_interest_score(content_vec, [[0.1] * 1024], [[0.2] * 1024])
    assert abs(score.positive - 0.90) < 1e-6
    assert abs(score.negative - 0.0) < 1e-6  # Clamped to 0.0
    assert abs(score.final - 0.90) < 1e-6  # Bounded in [-1, 1], not 1.10
    assert score.format_display() == "🔥 +0.90 · 👍0.90 / 👎0.00"


def test_match_five_categories_boundaries() -> None:
    # +0.60 .. +1.00   🔥 Strong match
    assert RecommendationService.get_match_category(1.00) == "🔥 Strong match"
    assert RecommendationService.get_match_category(0.85) == "🔥 Strong match"
    assert RecommendationService.get_match_category(0.60) == "🔥 Strong match"
    assert RecommendationService.get_match_emoji(0.85) == "🔥"

    # +0.30 .. +0.60   🟢 Match
    assert RecommendationService.get_match_category(0.599) == "🟢 Match"
    assert RecommendationService.get_match_category(0.45) == "🟢 Match"
    assert RecommendationService.get_match_category(0.30) == "🟢 Match"
    assert RecommendationService.get_match_emoji(0.45) == "🟢"

    # -0.30 .. +0.30   ⚪ Neutral / mixed
    assert RecommendationService.get_match_category(0.299) == "⚪ Neutral / mixed"
    assert RecommendationService.get_match_category(0.00) == "⚪ Neutral / mixed"
    assert RecommendationService.get_match_category(-0.30) == "⚪ Neutral / mixed"
    assert RecommendationService.get_match_emoji(0.00) == "⚪"

    # -0.60 .. -0.30   🟠 Not interesting
    assert RecommendationService.get_match_category(-0.301) == "🟠 Not interesting"
    assert RecommendationService.get_match_category(-0.45) == "🟠 Not interesting"
    assert RecommendationService.get_match_category(-0.60) == "🟠 Not interesting"
    assert RecommendationService.get_match_emoji(-0.45) == "🟠"

    # -1.00 .. -0.60   🔴 Strong dislike
    assert RecommendationService.get_match_category(-0.601) == "🔴 Strong dislike"
    assert RecommendationService.get_match_category(-0.85) == "🔴 Strong dislike"
    assert RecommendationService.get_match_category(-1.00) == "🔴 Strong dislike"
    assert RecommendationService.get_match_emoji(-0.85) == "🔴"


def test_match_format_display() -> None:
    score1 = InterestBreakdown(positive=0.76, negative=0.34, final=0.42)
    assert score1.format_display() == "🟢 +0.42 · 👍0.76 / 👎0.34"
    assert score1.category == "🟢 Match"

    score2 = InterestBreakdown(positive=0.20, negative=0.85, final=-0.65)
    assert score2.format_display() == "🔴 -0.65 · 👍0.20 / 👎0.85"
    assert score2.category == "🔴 Strong dislike"

    assert RecommendationService.format_match_display(None) == "—"


# --- 2. Delivery & Match UI Tests ---


@pytest.mark.asyncio
async def test_delivery_match_ui_format(monkeypatch: pytest.MonkeyPatch) -> None:
    delivery = PostDeliveryService()

    user_id = 99999
    vec_len = config.vector_store.embeddings.dimension
    unit_vec = [1.0] + [0.0] * (vec_len - 1)

    monkeypatch.setattr(
        delivery.user_service,
        "get_user_preferences",
        AsyncMock(return_value=[unit_vec]),
    )
    monkeypatch.setattr(
        delivery.user_service,
        "get_user_avoidances",
        AsyncMock(return_value=[[0.0] * vec_len]),
    )

    interest_str = await delivery._calculate_interest_level(
        user_id=user_id,
        msg_embedding=unit_vec,
        channel="test_chan",
        post_id="123",
    )

    assert interest_str == "🔥 +1.00 · 👍1.00 / 👎0.00"

    raw_post = RawPost(
        source="telegram",
        channel="test_chan",
        post_id="123",
        url="https://t.me/test_chan/123",
        text="Sample post text",
        media=[],
        published_at=datetime.now(UTC),
    )
    source_info = SourceInfo(
        id=1, source_id=1, title="Test Chan", username="test_chan", is_active=True, priority=1.0
    )
    formatted_msg, _, _, _ = await delivery._prepare_content(
        raw_post=raw_post,
        source_info=source_info,
        interest_level=interest_str,
        db_message=None,
        user_id=config.telegram.admin_id,
    )
    assert "⭐ Match: <b>🔥 +1.00 · 👍1.00 / 👎0.00</b>" in formatted_msg
    assert "⭐" in formatted_msg
    assert "👍" in formatted_msg
    assert "👎" in formatted_msg

    user_msg, _, _, _ = await delivery._prepare_content(
        raw_post=raw_post,
        source_info=source_info,
        interest_level=interest_str,
        db_message=None,
        user_id=config.telegram.admin_id + 1,
    )
    assert "Match:" not in user_msg


@pytest.mark.asyncio
async def test_delivery_continues_sending_regardless_of_negative_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delivery = PostDeliveryService()

    raw_post = RawPost(
        source="telegram",
        channel="test_chan",
        post_id="55555",
        url="https://t.me/test_chan/55555",
        text="Полный текст длинного поста для отправки подписчику независимо от матча",
        media=[],
        published_at=datetime.now(UTC),
    )
    db_message = DbMessage(
        id=55555,
        message_id=55555,
        content=raw_post.text,
        spam_score=0.10,
        photo_count=0,
    )
    source_info = SourceInfo(
        id=1, source_id=1, title="Test Chan", username="test_chan", is_active=True, priority=1.0
    )

    monkeypatch.setattr(
        delivery.source_service, "get_source_by_internal_id", AsyncMock(return_value=source_info)
    )
    monkeypatch.setattr(delivery, "_get_message_by_db_id", AsyncMock(return_value=db_message))
    monkeypatch.setattr(delivery, "_get_ml_ad_probability", AsyncMock(return_value=0.10))
    monkeypatch.setattr(
        delivery.user_service, "get_active_subscribers", AsyncMock(return_value=[12345])
    )

    deliver_to_user_mock = AsyncMock()
    monkeypatch.setattr(delivery, "_deliver_to_user", deliver_to_user_mock)

    monkeypatch.setattr(
        delivery.recsys_service,
        "compute_interest_score",
        Mock(return_value=InterestBreakdown(positive=0.10, negative=0.90, final=-0.80)),
    )

    await delivery.deliver_post(raw_post, source_id=1, message_db_id=55555)

    deliver_to_user_mock.assert_awaited_once()


# --- 3. Vector De-duplication Tests (Positive and Negative) ---


def test_update_vector_profile_dedup_and_freshness() -> None:
    vec1 = [1.0, 0.0, 0.0]
    vec2 = [0.0, 1.0, 0.0]
    vec1_similar = [0.99, 0.01, 0.0]
    vec1_similar = (np.array(vec1_similar) / np.linalg.norm(vec1_similar)).tolist()

    vectors: list[list[float]] = []
    vectors, added, refreshed = UserService._update_vector_profile(
        vectors, vec1, max_capacity=50, duplicate_threshold=0.95
    )
    assert len(vectors) == 1
    assert added is True and refreshed is False

    vectors, added, refreshed = UserService._update_vector_profile(
        vectors, vec2, max_capacity=50, duplicate_threshold=0.95
    )
    assert len(vectors) == 2
    assert added is True and refreshed is False
    assert vectors[0] == vec1 and vectors[1] == vec2

    vectors, added, refreshed = UserService._update_vector_profile(
        vectors, vec1_similar, max_capacity=50, duplicate_threshold=0.95
    )
    assert len(vectors) == 2
    assert added is False and refreshed is True
    assert vectors[0] == vec2
    assert vectors[1] == vec1


def test_update_vector_profile_fifo_limit() -> None:
    vectors: list[list[float]] = []
    max_cap = 3

    for i in range(4):
        v = [0.0] * 4
        v[i] = 1.0
        vectors, _, _ = UserService._update_vector_profile(
            vectors, v, max_capacity=max_cap, duplicate_threshold=0.95
        )

    assert len(vectors) == 3
    assert vectors[0] == [0.0, 1.0, 0.0, 0.0]
    assert vectors[1] == [0.0, 0.0, 1.0, 0.0]
    assert vectors[2] == [0.0, 0.0, 0.0, 1.0]


@pytest.mark.asyncio
async def test_add_preference_vector_dedup(db_session: AsyncSession) -> None:
    service = UserService()
    user_id = 777001

    vec_dim = config.vector_store.embeddings.dimension
    vec_a = [1.0] + [0.0] * (vec_dim - 1)
    vec_a_almost = [0.999] + [0.001] * (vec_dim - 1)
    vec_a_almost = (np.array(vec_a_almost) / np.linalg.norm(vec_a_almost)).tolist()

    user = User(
        user_id=user_id,
        is_active=True,
        cached_preferences=[],
        cached_avoidances=[],
    )
    db_session.add(user)
    await db_session.commit()

    count1, added1, refreshed1 = await service.add_preference_vector(
        user_id, vec_a, session=db_session
    )
    assert count1 == 1
    assert added1 is True and refreshed1 is False

    count2, added2, refreshed2 = await service.add_preference_vector(
        user_id, vec_a_almost, session=db_session
    )
    assert count2 == 1
    assert added2 is False and refreshed2 is True


@pytest.mark.asyncio
async def test_add_preference_triple_return_and_flow(
    monkeypatch: pytest.MonkeyPatch, db_session: AsyncSession
) -> None:
    service = UserService()
    user_id = 777002
    vec_dim = config.vector_store.embeddings.dimension

    # Mock vectorizer
    vec1 = np.zeros(vec_dim, dtype=np.float32)
    vec1[0] = 1.0
    vec2 = np.zeros(vec_dim, dtype=np.float32)
    vec2[0] = 0.999
    vec2[1] = 0.001
    vec2 = vec2 / np.linalg.norm(vec2)

    monkeypatch.setattr(vectorizer, "get_embedding", Mock(side_effect=[vec1, vec2]))

    long_text = (
        "Достаточно длинный текст сообщения для прохождения минимального порога длины при "
        "сохранении предпочтения. Этот подробный пост содержит более ста восьмидесяти полезных "
        "символов для корректной векторизации и проверки добавления в профиль пользователя."
    )

    # 1. Add first preference
    likes, added, refreshed = await service.add_preference(user_id=user_id, content=long_text)
    assert likes == 1
    assert added is True
    assert refreshed is False

    # 2. Add duplicate preference
    likes2, added2, refreshed2 = await service.add_preference(user_id=user_id, content=long_text)
    assert likes2 == 2  # Likes counter increments
    assert added2 is False
    assert refreshed2 is True


# --- 4. /feed Handler Tests (Subscriptions, Batch Embeddings, Reuse) ---


@pytest.mark.asyncio
async def test_feed_filters_unsubscribed_sources(
    monkeypatch: pytest.MonkeyPatch, db_session: AsyncSession
) -> None:
    user_id = 888001

    user = User(
        user_id=user_id,
        is_active=True,
        cached_preferences=[],
        cached_avoidances=[],
    )
    db_session.add(user)
    await db_session.flush()

    src_a = Source(
        title="Source A",
        username="source_a",
        is_active=True,
        type="telegram",
    )
    src_b = Source(
        title="Source B",
        username="source_b",
        is_active=True,
        type="telegram",
    )
    db_session.add_all([src_a, src_b])
    await db_session.flush()

    sub = Subscription(user_fk=user.id, source_fk=src_a.id)
    db_session.add(sub)

    msg_a = DbMessage(
        message_id=101,
        content="Пост из канала А",
        content_hash="hash_a_101",
        source_fk=src_a.id,
        is_spam=False,
        created_at=datetime.now(UTC),
    )
    msg_b = DbMessage(
        message_id=102,
        content="Пост из канала B (не подписан)",
        content_hash="hash_b_102",
        source_fk=src_b.id,
        is_spam=False,
        created_at=datetime.now(UTC),
    )
    db_session.add_all([msg_a, msg_b])
    await db_session.commit()

    mock_msg = AsyncMock()
    mock_msg.from_user.id = user_id
    mock_msg.from_user.username = "user_888001"
    mock_msg.answer = AsyncMock()

    await feed_command(mock_msg)

    assert mock_msg.answer.call_count >= 1
    sent_texts = [
        call.kwargs.get("text", "") or call.args[0] if call.args else ""
        for call in mock_msg.answer.call_args_list
    ]
    all_sent = " ".join(sent_texts)
    assert "Source A" in all_sent
    assert "Source B" not in all_sent


@pytest.mark.asyncio
async def test_feed_batch_embeddings_and_normalization(
    monkeypatch: pytest.MonkeyPatch, db_session: AsyncSession
) -> None:
    user_id = 888002
    vec_dim = config.vector_store.embeddings.dimension
    user_pref = [1.0] + [0.0] * (vec_dim - 1)

    user = User(
        user_id=user_id,
        is_active=True,
        cached_preferences=[user_pref],
        cached_avoidances=[],
    )
    db_session.add(user)
    await db_session.flush()

    src = Source(
        title="Source Feed Batch",
        username="src_feed_batch",
        is_active=True,
        type="telegram",
    )
    db_session.add(src)
    await db_session.flush()

    sub = Subscription(user_fk=user.id, source_fk=src.id)
    db_session.add(sub)

    long_html = (
        "<p><b>Важная новость!</b> Читайте подробности в нашем новом отчёте.</p>"
        "<p>Длинный текст для проверки пакетной векторизации в ленте новостей, содержащий достаточное количество полезных символов для полного прохождения минимального порога длины.</p>"
    )
    for i in range(3):
        msg = DbMessage(
            message_id=200 + i,
            content=f"{long_html} (вариант {i})",
            content_hash=f"hash_batch_{i}",
            source_fk=src.id,
            is_spam=False,
            created_at=datetime.now(UTC) - timedelta(minutes=i),
        )
        db_session.add(msg)
    await db_session.commit()

    batch_mock = Mock(return_value=np.array([[0.5] * vec_dim] * 3, dtype=np.float32))
    single_mock = Mock()
    chroma_mock = Mock(return_value={})  # Isolated from real ChromaDB
    monkeypatch.setattr(vectorizer, "get_embeddings", batch_mock)
    monkeypatch.setattr(vectorizer, "get_embedding", single_mock)
    monkeypatch.setattr(vector_store, "get_embeddings_by_ids", chroma_mock)

    mock_msg = AsyncMock()
    mock_msg.from_user.id = user_id
    mock_msg.from_user.username = "user_batch_888002"
    mock_msg.answer = AsyncMock()

    await feed_command(mock_msg)

    batch_mock.assert_called_once()
    single_mock.assert_not_called()
    chroma_mock.assert_called_once()
    passed_texts = batch_mock.call_args[0][0]
    assert len(passed_texts) == 3
    for t in passed_texts:
        assert "<p>" not in t
        assert "<b>" not in t


@pytest.mark.asyncio
async def test_feed_embedding_reuse_and_batch(
    monkeypatch: pytest.MonkeyPatch, db_session: AsyncSession
) -> None:
    """
    Test that /feed reuses existing embeddings from vector_store and ONLY calls
    batch get_embeddings for missing post texts.
    Scenario: 3 posts in DB; 2 embeddings exist in ChromaDB; 1 is missing.
    Expected: batch get_embeddings called with EXACTLY 1 text.
    """
    user_id = 888003
    vec_dim = config.vector_store.embeddings.dimension
    user_pref = [1.0] + [0.0] * (vec_dim - 1)

    user = User(
        user_id=user_id,
        is_active=True,
        cached_preferences=[user_pref],
        cached_avoidances=[],
    )
    db_session.add(user)
    await db_session.flush()

    src = Source(
        title="Source Feed Reuse",
        username="src_feed_reuse",
        is_active=True,
        type="telegram",
    )
    db_session.add(src)
    await db_session.flush()

    sub = Subscription(user_fk=user.id, source_fk=src.id)
    db_session.add(sub)

    long_text = (
        "Достаточно длинный текст новости для проверки частичного переиспользования эмбеддингов. "
        "Пост содержит более ста восьмидесяти полезных символов для полного прохождения минимального порога длины."
    )
    for i in range(3):
        msg = DbMessage(
            message_id=300 + i,
            content=f"{long_text} (вариант {i})",
            content_hash=f"hash_reuse_{i}",
            source_fk=src.id,
            is_spam=False,
            created_at=datetime.now(UTC) - timedelta(minutes=i),
        )
        db_session.add(msg)
    await db_session.commit()

    # 2 embeddings already exist in ChromaDB (for hash_reuse_0 and hash_reuse_1)
    existing_store = {
        "msg_hash_reuse_0": [0.9] + [0.0] * (vec_dim - 1),
        "msg_hash_reuse_1": [0.6] + [0.0] * (vec_dim - 1),
    }
    chroma_mock = Mock(return_value=existing_store)
    # Batch calculation for the 1 missing post (hash_reuse_2)
    batch_mock = Mock(return_value=np.array([[0.3] + [0.0] * (vec_dim - 1)], dtype=np.float32))
    single_mock = Mock()

    monkeypatch.setattr(vector_store, "get_embeddings_by_ids", chroma_mock)
    monkeypatch.setattr(vectorizer, "get_embeddings", batch_mock)
    monkeypatch.setattr(vectorizer, "get_embedding", single_mock)

    mock_msg = AsyncMock()
    mock_msg.from_user.id = user_id
    mock_msg.from_user.username = "user_reuse_888003"
    mock_msg.answer = AsyncMock()

    await feed_command(mock_msg)

    # 1. vector_store queried once with all 3 post vector IDs
    chroma_mock.assert_called_once()
    # 2. Batch get_embeddings called with EXACTLY 1 missing text (вариант 2)
    batch_mock.assert_called_once()
    passed_texts = batch_mock.call_args[0][0]
    assert len(passed_texts) == 1
    assert "вариант 2" in passed_texts[0]
    # 3. Sequential get_embedding never called
    single_mock.assert_not_called()
    # 4. Answers sent with match header
    assert mock_msg.answer.call_count >= 1
    sent_texts = [
        call.kwargs.get("text", "") or call.args[0] if call.args else ""
        for call in mock_msg.answer.call_args_list
    ]
    all_sent = " ".join(sent_texts)
    assert "⭐ Match:" in all_sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "photo, long_content", [(False, False), (False, True), (True, False), (True, True)]
)
async def test_feed_sanitizes_and_truncates_html(
    db_session: AsyncSession, photo: bool, long_content: bool
) -> None:
    from bs4 import BeautifulSoup

    user = User(user_id=888010, is_active=True, cached_preferences=[], cached_avoidances=[])
    source = Source(title="HTML source", username="html_source", is_active=True, type="telegram")
    db_session.add_all([user, source])
    await db_session.flush()
    db_session.add(Subscription(user_fk=user.id, source_fk=source.id))
    content = "<hr><b>" + ("x" * 3600 if long_content else "News &amp; details") + "</b>"
    db_session.add(
        DbMessage(
            message_id=400,
            content_hash="html_feed_400",
            source_fk=source.id,
            content=content,
            is_spam=False,
            created_at=datetime.now(UTC),
            photo_data=b"photo" if photo else None,
        )
    )
    await db_session.commit()
    message = AsyncMock()
    message.from_user.id = user.user_id
    message.from_user.username = "html_reader"
    await feed_command(message)
    texts = [call.args[0] for call in message.answer.call_args_list]
    texts += [call.kwargs["caption"] for call in message.answer_photo.call_args_list]
    post_texts = [text for text in texts if "<b>" in text]
    assert post_texts
    for text in post_texts:
        assert "<hr" not in text
        assert text.count("<b>") == text.count("</b>")
        assert len(BeautifulSoup(text, "html.parser").get_text()) < 4096
    assert (
        any("...</b>" in text or "</b>..." in text for text in texts)
        if long_content
        else any("News &amp; details" in text for text in texts)
    )
    sent = message.answer_photo if photo else message.answer
    assert any(call.kwargs.get("reply_markup") is not None for call in sent.call_args_list)

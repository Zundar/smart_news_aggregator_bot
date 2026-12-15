from collections.abc import Generator
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import config
from database.models import Message, ModelPrediction, UserAction
from services.ingestion import IngestionService
from services.post_delivery import PostDeliveryService


@pytest.fixture
def mock_ad_detector() -> Generator[MagicMock, None, None]:
    with patch("services.ingestion.ad_detector", new_callable=MagicMock) as mock:
        mock.predict = MagicMock(return_value=0.85)  # Sync wrapper call
        yield mock


@pytest.mark.asyncio
async def test_ingestion_stores_prediction(
    mock_ad_detector: MagicMock, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that ingestion process stores ModelPrediction."""

    # Mock AdDetector.predict to return a float
    # In code: ad_detector.predict(content) -> returns float (via threadpool but mocked here as direct call if we mock the instance)
    # Actually ad_detector.predict IS async? No, in my implementation it is sync hidden behind threadpool?
    # Let's check ad_detector.py... predict is async.
    # So we should mock it as async.
    mock_ad_detector.predict = AsyncMock(return_value=0.85)

    monkeypatch.setattr(config.ad_detection.ml, "model_name", "test-model-version")
    service = IngestionService()

    # Ingest
    result = await service.ingest(
        content="Test post content", message_id=12345, source_id=1, user_id=None
    )

    assert result.success or result.is_duplicate

    # Check DB
    stmt = select(ModelPrediction).join(Message).where(Message.message_id == 12345)
    prediction = (await db_session.execute(stmt)).scalars().first()

    assert prediction is not None
    assert prediction.p_ad == 0.85
    assert prediction.model_version == "test-model-version"


@pytest.mark.asyncio
async def test_admin_keyboard_logic_high_confidence(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test logic: p_ad > 0.7 (Confidence Zone) -> Buttons shown only 5-10%."""

    monkeypatch.setattr(config.ad_detection.admin_buttons, "uncertainty_min", 0.3)
    monkeypatch.setattr(config.ad_detection.admin_buttons, "uncertainty_max", 0.7)
    monkeypatch.setattr(config.ad_detection.admin_buttons, "random_check_probability", 0.1)
    service = PostDeliveryService()

    # Create Message
    msg = Message(
        message_id=999,
        content="T" * config.recommendations.min_preference_length,
        content_hash="hash999",
        created_at=datetime.utcnow(),
    )
    db_session.add(msg)
    await db_session.flush()
    await db_session.refresh(msg)

    # Create Prediction (High confidence)
    pred = ModelPrediction(post_id=msg.id, model_version="v1", p_ad=0.95)
    db_session.add(pred)
    await db_session.commit()

    # Check logic (mock random to 0.0 to force show, or 0.9 to force hide)
    with patch("random.random", return_value=0.05):  # Less than 0.1 -> Show
        kb = await service._get_admin_keyboard_logic(msg)
        assert kb is not None

    with patch("random.random", return_value=0.5):  # > 0.1 -> Hide
        kb = await service._get_admin_keyboard_logic(msg)
        assert kb is None


@pytest.mark.asyncio
async def test_admin_keyboard_logic_uncertainty(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test logic: 0.3 <= p_ad <= 0.7 -> Always show."""

    monkeypatch.setattr(config.ad_detection.admin_buttons, "uncertainty_min", 0.3)
    monkeypatch.setattr(config.ad_detection.admin_buttons, "uncertainty_max", 0.7)
    monkeypatch.setattr(config.ad_detection.admin_buttons, "random_check_probability", 0.1)

    service = PostDeliveryService()

    msg = Message(
        message_id=888,
        content="T" * config.recommendations.min_preference_length,
        content_hash="hash888",
        created_at=datetime.utcnow(),
    )
    db_session.add(msg)
    await db_session.flush()

    pred = ModelPrediction(post_id=msg.id, model_version="v1", p_ad=0.5)
    db_session.add(pred)
    await db_session.commit()

    # Random shouldn't matter
    with patch("random.random", return_value=0.9):
        kb = await service._get_admin_keyboard_logic(msg)
        assert kb is not None
        assert await service._get_admin_keyboard_logic(msg, clean_text_len=1) is None


@pytest.mark.asyncio
async def test_user_action_model(db_session: AsyncSession) -> None:
    """Test UserAction creation."""
    action = UserAction(
        post_id=1, user_id=100, label="ad", model_confidence=0.75, model_version="v1"
    )
    db_session.add(action)
    await db_session.commit()

    stored = await db_session.get(UserAction, action.action_id)
    assert stored is not None
    assert stored.label == "ad"
    assert stored.model_confidence == 0.75

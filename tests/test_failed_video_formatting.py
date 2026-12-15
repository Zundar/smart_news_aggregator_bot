from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

import pytest

from database.models import Message
from services.ingestion_schemas import Media, RawPost
from services.post_delivery import PostDeliveryService
from services.sources import SourceInfo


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
async def test_single_failed_video_formatting() -> None:
    delivery = PostDeliveryService()
    raw_post = RawPost(
        source="telegram",
        channel="test_channel",
        post_id="123",
        url="https://t.me/test_channel/123",
        text="Check this out! Video is too big",
        media=[Media(type="image", url="https://example.com/preview.jpg")],
        published_at=datetime.now(),
    )
    source_info = SourceInfo(
        id=1,
        source_id=1,
        title="Test Channel",
        username="test_channel",
        is_active=True,
        priority=1.0,
    )

    content, is_truncated, is_short_video, clean_text_len = await delivery._prepare_content(
        raw_post=raw_post,
        source_info=source_info,
        interest_level="Match",
        db_message=cast(Message, DummyMessage()),
    )

    assert "📎 <b>Медиа:</b> video [превью]" in content
    assert "Video is too big" not in content
    assert "photo" not in content.lower()


@pytest.mark.asyncio
async def test_multi_failed_video_formatting() -> None:
    delivery = PostDeliveryService()
    raw_post = RawPost(
        source="telegram",
        channel="strangedalle",
        post_id="1510",
        url="https://t.me/strangedalle/1510",
        text=(
            "Тест видеонейронок.\n"
            "<blockquote><b>Video is too big</b></blockquote>\n"
            "<blockquote><b>Video is too big</b></blockquote>\n"
            "<blockquote><b>Video is too big</b></blockquote>"
        ),
        media=[
            Media(type="image", url="https://example.com/preview1.jpg"),
            Media(type="image", url="https://example.com/preview2.jpg"),
            Media(type="image", url="https://example.com/preview3.jpg"),
        ],
        published_at=datetime.now(),
    )
    source_info = SourceInfo(
        id=1,
        source_id=1,
        title="Ai molodca",
        username="strangedalle",
        is_active=True,
        priority=1.0,
    )

    content, is_truncated, is_short_video, clean_text_len = await delivery._prepare_content(
        raw_post=raw_post,
        source_info=source_info,
        interest_level="Match",
        db_message=cast(Message, DummyMessage()),
    )

    assert "📎 <b>Медиа:</b> video (3) [превью]" in content
    assert "Video is too big" not in content
    assert "photo" not in content.lower()


@pytest.mark.asyncio
async def test_mixed_photo_and_failed_video_formatting() -> None:
    delivery = PostDeliveryService()
    raw_post = RawPost(
        source="telegram",
        channel="test_channel",
        post_id="456",
        url="https://t.me/test_channel/456",
        text=(
            "Фото и видео в одном посте.\n"
            "<blockquote><b>Video is too big</b></blockquote>\n"
            "<blockquote><b>Video is too big</b></blockquote>"
        ),
        media=[
            Media(type="image", url="https://example.com/real_photo.jpg"),
            Media(type="image", url="https://example.com/preview1.jpg"),
            Media(type="image", url="https://example.com/preview2.jpg"),
        ],
        published_at=datetime.now(),
    )
    source_info = SourceInfo(
        id=1,
        source_id=1,
        title="Test Channel",
        username="test_channel",
        is_active=True,
        priority=1.0,
    )

    content, is_truncated, is_short_video, clean_text_len = await delivery._prepare_content(
        raw_post=raw_post,
        source_info=source_info,
        interest_level="Match",
        db_message=cast(Message, DummyMessage()),
    )

    assert "📎 <b>Медиа:</b> photo | video (2) [превью]" in content
    assert "Video is too big" not in content

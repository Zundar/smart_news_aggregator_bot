from datetime import datetime
from types import SimpleNamespace
from typing import Any, cast

import pytest

from services.content_sources import ContentSource
from services.ingestion import IngestionResult
from services.ingestion_schemas import PollResult, RawPost
from services.rss_polling import RSSPollingService


class _FakeSource(ContentSource):
    def __init__(self, post: RawPost) -> None:
        self.post = post
        self.updated_posts: list[RawPost] = []

    async def poll(self) -> PollResult:
        return PollResult(posts=[self.post])

    async def update_offset(self, post: RawPost) -> None:
        self.updated_posts.append(post)


class _FakeSourceService:
    async def get_source_by_username(self, _channel_key: str) -> SimpleNamespace:
        return SimpleNamespace(id=10, source_id=20, username="twitt_ota")

    async def get_source_by_internal_id(self, _source_pk: int) -> SimpleNamespace:
        raise AssertionError("internal source lookup is not expected in this test")


class _FakeDeliveryService:
    def __init__(self) -> None:
        self.calls = 0

    async def deliver_post(self, _raw_post: RawPost, _source_id: int, _message_id: int) -> None:
        self.calls += 1


@pytest.mark.asyncio
async def test_poll_source_advances_offset_for_permanent_ingestion_rejection() -> None:
    raw_post = RawPost(
        source="telegram",
        channel="twitt_ota",
        post_id="27586",
        url="https://t.me/twitt_ota/27586",
        text="",
        media=[],
        published_at=datetime(2026, 5, 31, 20, 30, 11),
    )
    source = _FakeSource(raw_post)
    polling_service = RSSPollingService()
    delivery_service = _FakeDeliveryService()
    polling_service.source_service = cast(Any, _FakeSourceService())
    polling_service.delivery_service = cast(Any, delivery_service)
    polling_service.ingestion_service = cast(
        Any,
        SimpleNamespace(
            ingest=_fake_permanent_rejection_ingest,
        ),
    )

    await polling_service._poll_source(source)

    assert source.updated_posts == [raw_post]
    assert delivery_service.calls == 0

    await polling_service.http_client.aclose()


async def _fake_permanent_rejection_ingest(**_kwargs: object) -> IngestionResult:
    return IngestionResult(
        success=False,
        error="Empty content and no media",
        should_advance_offset=True,
    )

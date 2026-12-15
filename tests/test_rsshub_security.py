import base64
from types import SimpleNamespace

import httpx
import pytest

from services.rsshub_manager import rsshub_request_target, safe_rsshub_log
from services.telegram_rss import TelegramRSSSource

PRIVATE = "https://user%40name:p%40ss%3Fword@private.example/rsshub?token=secret#fragment"


def test_rsshub_target_separates_auth_and_sanitizes_all_url_parts() -> None:
    url, auth = rsshub_request_target(PRIVATE)

    assert url == "https://private.example/rsshub"
    assert auth is not None
    request = next(auth.auth_flow(httpx.Request("GET", url)))
    encoded = request.headers["Authorization"].removeprefix("Basic ")
    assert base64.b64decode(encoded).decode() == "user@name:p@ss?word"
    assert safe_rsshub_log([PRIVATE, RuntimeError(f"failed {PRIVATE}")]) == [
        "https://private.example/rsshub",
        "failed https://private.example/rsshub",
    ]
    assert safe_rsshub_log(PRIVATE.replace("https://", "HTTPS://")) == (
        "https://private.example/rsshub"
    )


@pytest.mark.asyncio
async def test_private_auth_is_not_forwarded_to_public_fallback_or_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, object]] = []
    log_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    xml = (
        '<?xml version="1.0"?><rss version="2.0"><channel><title>x</title>'
        "<item><title>x</title><link>https://t.me/test/1</link></item>"
        "</channel></rss>"
    )

    class Client:
        async def __aenter__(self) -> "Client":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def get(self, url: str, **kwargs: object) -> SimpleNamespace:
            calls.append((url, kwargs.get("auth")))
            if len(calls) == 1:
                raise httpx.ConnectError(f"failed {PRIVATE}")
            return SimpleNamespace(
                status_code=200,
                headers={"content-type": "application/xml"},
                text=xml,
            )

    monkeypatch.setattr(
        "services.telegram_rss.rsshub_manager.get_ordered_urls",
        lambda _category: [PRIVATE, "https://public.example"],
    )
    monkeypatch.setattr("services.telegram_rss.httpx.AsyncClient", lambda **_kwargs: Client())
    monkeypatch.setattr(
        "services.telegram_rss.logger.debug",
        lambda *args, **kwargs: log_calls.append((args, kwargs)),
    )

    url, content = await TelegramRSSSource("test")._get_working_feed_url()

    assert url == ("https://public.example/telegram/channel/test/includeUnsupportedMsg=1")
    assert content == xml
    assert calls[0][0] == (
        "https://private.example/rsshub/telegram/channel/test/includeUnsupportedMsg=1"
    )
    assert isinstance(calls[0][1], httpx.BasicAuth)
    assert calls[1][1] is None
    rendered_logs = repr(log_calls)
    for forbidden in ("user%40name", "p%40ss%3Fword", "token=secret"):
        assert forbidden not in rendered_logs


@pytest.mark.asyncio
async def test_malformed_private_endpoint_fails_closed_then_uses_public_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xml = (
        '<?xml version="1.0"?><rss version="2.0"><channel><title>x</title>'
        "<item><title>x</title><link>https://t.me/test/1</link></item>"
        "</channel></rss>"
    )

    class Client:
        async def __aenter__(self) -> "Client":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def get(self, _url: str, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                status_code=200,
                headers={"content-type": "application/xml"},
                text=xml,
            )

    monkeypatch.setattr(
        "services.telegram_rss.rsshub_manager.get_ordered_urls",
        lambda _category: ["https://user:password@[invalid", "https://public.example"],
    )
    monkeypatch.setattr("services.telegram_rss.httpx.AsyncClient", lambda **_kwargs: Client())

    url, content = await TelegramRSSSource("test")._get_working_feed_url()

    assert (url, content) == (
        "https://public.example/telegram/channel/test/includeUnsupportedMsg=1",
        xml,
    )
    assert safe_rsshub_log("https://user:password@[invalid") == "[INVALID_RSSHUB_URL]"

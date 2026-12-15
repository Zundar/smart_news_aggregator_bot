from html import escape
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaPhoto,
    InputRichMessageMedia,
)
from bs4 import BeautifulSoup

from core.config import config
from services.post_delivery import PostDeliveryService
from services.rich_delivery import (
    RICH_BLOCK_LIMIT,
    RICH_NESTING_LIMIT,
    RICH_TEXT_LIMIT,
    build_rich_plan,
    visible_text_length,
)
from services.sources import SourceInfo
from services.telegram_rss import TelegramRSSSource

REPLY_TEXT = "В первый день лета хочу признаться. Мой тайный <i>guilty pleasure</i>. Мячин"
OWN_TEXT = "Прошло два месяца, и я понял, в чем преимущество заблокированных соцсетей."
POST_1616 = (
    '<div class="rsshub-quote"><blockquote>'
    '<p><a href="https://t.me/prostoecon/1543"><b>Простая экономика</b>:</a></p>'
    f"<p>{REPLY_TEXT}</p>"
    "</blockquote></div><p></p>"
    f'<div class="tgme_widget_message_text" dir="auto">{OWN_TEXT}<br><br>'
    '<a href="https://t.me/nikolai_miachin" target="_blank" '
    'onclick="unsafe()">Мячин</a></div><p></p>'
    + "".join(f'<img src="https://cdn.example/{index}.jpg">' for index in range(4))
)
POST_1601 = (
    '<div class="rsshub-quote"><blockquote>'
    '<p><a href="https://t.me/prostoecon/1595"><b>Простая экономика</b>:</a></p>'
    "<p><small>Video message</small></p>"
    "</blockquote></div>"
    "<p>Я вас предупреждал? Предупреждал.</p>"
)
POST_1606 = (
    "<p><b>Токаев предлагает Путину заморозить конфликт.</b></p>"
    "<blockquote>Авторская цитата с <i>форматированием</i>.</blockquote>"
    "<br><br>Основной авторский текст после цитаты."
)


def _entry(post_id: str, summary: str) -> SimpleNamespace:
    return SimpleNamespace(
        title=f"Post {post_id}",
        summary=summary,
        link=f"https://t.me/prostoecon/{post_id}",
        published_parsed=(2026, 8, 2, 10, 0, 0, 0, 0, 0),
    )


def _canonical(body: str, post_id: str = "1616") -> str:
    source_url = f"https://t.me/prostoecon/{post_id}"
    return (
        "📢 <b>Простая экономика</b>\n\n"
        "📊 Ad: <b>0.01</b> | 🎭 Meme: <b>0.02</b>\n"
        "📎 <b>Медиа:</b> photo (4)\n"
        f'🔗 <a href="{escape(source_url, quote=True)}">Оригинал поста</a>\n\n'
        f"{body}"
    )


def _block_count(html: str) -> int:
    names = {"p", "ul", "ol", "li", "blockquote", "img", "video", "tg-collage"}
    return sum(1 for tag in BeautifulSoup(html, "html.parser").find_all(names))


def _max_depth(html: str) -> int:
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


def test_parser_preserves_real_rsshub_quote_blocks_and_unknown_text() -> None:
    source = TelegramRSSSource("prostoecon")

    reply = source._parse_entry(_entry("1616", POST_1616))
    video_message = source._parse_entry(_entry("1601", POST_1601))
    author_quote = source._parse_entry(_entry("1606", POST_1606))

    assert reply is not None
    assert len(reply.media) == 4
    assert reply.text.count("<blockquote>") == 1
    assert reply.text.count(REPLY_TEXT) == 1
    assert reply.text.index("</blockquote>") < reply.text.index(OWN_TEXT)
    quote = BeautifulSoup(reply.text, "html.parser").find("blockquote")
    assert quote is not None
    assert quote.find("a", href="https://t.me/prostoecon/1543") is not None
    quote_author = quote.find("b")
    assert quote_author is not None
    assert quote_author.get_text() == "Простая экономика"

    assert video_message is not None
    assert video_message.media == []
    assert video_message.text.count("Video message") == 1
    video_quote = BeautifulSoup(video_message.text, "html.parser").find("blockquote")
    assert video_quote is not None
    assert video_quote.get_text(" ", strip=True).endswith("Video message")

    assert author_quote is not None
    assert author_quote.text.count("<blockquote>") == 1
    assert "Авторская цитата с <i>форматированием</i>." in author_quote.text
    assert author_quote.text.index("</blockquote>") < author_quote.text.index(
        "Основной авторский текст"
    )


def test_parser_unwraps_unknown_text_and_drops_dangerous_or_quoted_media() -> None:
    source = TelegramRSSSource("prostoecon")
    summary = (
        "<p>До <small>тихого текста</small></p>"
        "<blockquote>Цитата"
        '<img src="https://cdn.example/reply.jpg">'
        '<video src="https://cdn.example/reply.mp4">video fallback</video>'
        "</blockquote>"
        "<custom-box>После</custom-box>"
        "<script>script leak</script><style>style leak</style><noscript>noscript leak</noscript>"
    )

    post = source._parse_entry(_entry("1700", summary))

    assert post is not None
    assert post.media == []
    assert "До тихого текста" in BeautifulSoup(post.text, "html.parser").get_text(" ")
    assert "После" in post.text
    for leaked in ("video fallback", "script leak", "style leak", "noscript leak"):
        assert leaked not in post.text

    current_video = source._parse_entry(
        _entry(
            "1701",
            "<p>Current video</p>"
            '<video poster="https://cdn.example/poster.jpg">video fallback'
            '<source src="https://cdn.example/current.mp4"></video>',
        )
    )
    assert current_video is not None
    assert [(item.type, item.url) for item in current_video.media] == [
        ("video", "https://cdn.example/current.mp4")
    ]
    assert "video fallback" not in current_video.text
    assert "poster.jpg" not in current_video.text


def test_rich_plan_keeps_quote_top_level_and_blocks_injection() -> None:
    body = (
        "<p><b>До цитаты.</b></p>\n\n"
        '<blockquote onclick="unsafe()"><a href="https://t.me/prostoecon/1543" '
        'onclick="unsafe()"><b>Источник</b></a><small> reply</small>'
        '<a href="javascript:alert(1)"> bad link</a>'
        '<tg-collage><img src="tg://photo?id=evil"></tg-collage></blockquote>\n\n'
        "<p>Первый абзац.</p>\n\n<p>Второй 😀 абзац.</p>"
        "<ul><li>Первый пункт</li><li><i>Второй пункт</i></li></ul>"
    )

    plan = build_rich_plan(
        _canonical(body),
        [],
        [],
        source_url="https://t.me/prostoecon/1616",
    )
    soup = BeautifulSoup(plan.html, "html.parser")
    quote = soup.find("blockquote")

    assert quote is not None
    assert quote.find_parent("p") is None
    assert quote.attrs == {}
    source_anchor = quote.find("a", href="https://t.me/prostoecon/1543")
    assert source_anchor is not None
    assert source_anchor.attrs == {"href": "https://t.me/prostoecon/1543"}
    assert quote.find("a", href="javascript:alert(1)") is None
    assert "reply" in quote.get_text()
    assert soup.find("tg-collage") is None
    assert soup.find("img") is None
    own_paragraphs = [p.get_text() for p in soup.find_all("p") if "абзац" in p.get_text()]
    assert own_paragraphs == ["Первый абзац.", "Второй 😀 абзац."]
    assert [item.get_text() for item in soup.find_all("li")] == ["Первый пункт", "Второй пункт"]
    assert plan.html.index("До цитаты") < plan.html.index("<blockquote>")
    assert plan.html.index("</blockquote>") < plan.html.index("Первый абзац")


def test_rich_plan_preserves_extra_separators_around_quote() -> None:
    plan = build_rich_plan(
        _canonical("До\n\n\n<blockquote>Цитата</blockquote>\n\n\nПосле"),
        [],
        [],
        source_url="https://t.me/prostoecon/1616",
    )
    body = BeautifulSoup(plan.html, "html.parser").find_all(recursive=False)[4:]

    assert [tag.name for tag in body] == ["p", "p", "blockquote", "p", "p"]
    assert [tag.get_text() for tag in body] == ["До", "", "Цитата", "", "После"]


@pytest.mark.asyncio
async def test_full_1616_replay_sends_one_rich_collage_with_keyboard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = TelegramRSSSource("prostoecon")
    post = source._parse_entry(_entry("1616", POST_1616))
    assert post is not None
    delivery = PostDeliveryService()
    markup = InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="Action", callback_data="action:1")]]
    )
    bot = AsyncMock()
    monkeypatch.setattr(config.delivery, "rich_message_mode", "on")
    monkeypatch.setattr(config.telegram, "admin_id", 10)
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=True))

    try:
        content, *_ = await delivery._prepare_content(
            post,
            SourceInfo(
                id=1,
                source_id=1,
                title="Простая экономика",
                username="prostoecon",
                is_active=True,
                priority=1.0,
            ),
            "—",
            None,
        )
        restored = delivery._restore_rich_body_structure(content, post)
        plan = build_rich_plan(restored, [], [], source_url=post.url)
        outcome = await delivery._send_content(
            bot,
            10,
            post,
            content,
            None,
            False,
            keyboard=markup,
        )
    finally:
        await delivery.close()

    replay_quote = BeautifulSoup(plan.html, "html.parser").find("blockquote")
    assert replay_quote is not None
    assert replay_quote.find_parent("p") is None
    assert outcome == "rich_sent"
    bot.send_rich_message.assert_awaited_once()
    payload = bot.send_rich_message.await_args.kwargs["rich_message"]
    payload_soup = BeautifulSoup(payload.html, "html.parser")
    assert payload.html.startswith("<tg-collage>")
    assert len(payload.media) == 4
    payload_quote = payload_soup.find("blockquote")
    assert payload_quote is not None
    assert payload_quote.find_parent("p") is None
    assert payload.html.index("</blockquote>") < payload.html.index(OWN_TEXT)
    assert bot.send_rich_message.await_args.kwargs["reply_markup"] == markup
    bot.send_media_group.assert_not_awaited()
    bot.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_1616_off_stays_on_legacy_album_path(monkeypatch: pytest.MonkeyPatch) -> None:
    source = TelegramRSSSource("prostoecon")
    post = source._parse_entry(_entry("1616", POST_1616))
    assert post is not None
    delivery = PostDeliveryService()
    bot = AsyncMock()
    bot.send_media_group.return_value = [SimpleNamespace() for _ in range(4)]
    markup = InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="Action", callback_data="action:1")]]
    )
    monkeypatch.setattr(config.delivery, "rich_message_mode", "off")
    monkeypatch.setattr(config.telegram, "admin_id", 10)
    monkeypatch.setattr(delivery, "_should_send_media_by_url", AsyncMock(return_value=True))

    try:
        content, *_ = await delivery._prepare_content(
            post,
            SourceInfo(
                id=1,
                source_id=1,
                title="Простая экономика",
                username="prostoecon",
                is_active=True,
                priority=1.0,
            ),
            "—",
            None,
        )
        outcome = await delivery._send_content(bot, 10, post, content, None, False, keyboard=markup)
    finally:
        await delivery.close()

    assert outcome == "sent_media_group_with_text"
    bot.send_rich_message.assert_not_awaited()
    bot.send_media_group.assert_awaited_once()
    bot.send_message.assert_awaited_once()
    assert "<blockquote>" in bot.send_message.await_args.kwargs["text"]


def test_quote_blocks_obey_500_block_budget() -> None:
    media = [
        InputRichMessageMedia(
            id=f"m{index}",
            media=InputMediaPhoto(media=f"https://cdn.example/{index}.jpg"),
        )
        for index in range(2)
    ]
    exact_body = "".join(f"<blockquote>quote {index}</blockquote>" for index in range(490))
    exact_body += "<ul><li>one</li><li>two</li></ul>"
    over_body = exact_body + "<blockquote>overflow</blockquote>"

    exact = build_rich_plan(
        _canonical(exact_body),
        media,
        ["photo", "photo"],
        source_url="https://t.me/prostoecon/1616",
    )
    over = build_rich_plan(
        _canonical(over_body),
        media,
        ["photo", "photo"],
        source_url="https://t.me/prostoecon/1616",
    )

    assert _block_count(exact.html) == RICH_BLOCK_LIMIT
    exact_soup = BeautifulSoup(exact.html, "html.parser")
    assert len(exact_soup.find_all("blockquote")) == 490
    assert len(exact_soup.find_all("li")) == 2
    assert _block_count(over.html) <= RICH_BLOCK_LIMIT
    over_soup = BeautifulSoup(over.html, "html.parser")
    assert over_soup.find("ul") is None
    assert over_soup.find_all(recursive=False)[-1].name == "p"
    assert "one" in over_soup.find_all(recursive=False)[-1].get_text()
    assert "overflow" in over_soup.get_text()


def test_quote_truncation_and_nesting_keep_rich_limits() -> None:
    source_url = "https://t.me/prostoecon/1616"
    empty = build_rich_plan(_canonical(""), [], [], source_url=source_url)
    body_length = RICH_TEXT_LIMIT - empty.rendered_text_length
    exact_body = f"<blockquote>Ж😀{'я' * (body_length - 2)}</blockquote>"

    exact = build_rich_plan(_canonical(exact_body), [], [], source_url=source_url)
    over = build_rich_plan(
        _canonical(exact_body[:-13] + "Ж</blockquote>"), [], [], source_url=source_url
    )

    assert exact.rendered_text_length == RICH_TEXT_LIMIT
    exact_quote = BeautifulSoup(exact.html, "html.parser").find("blockquote")
    assert exact_quote is not None
    assert not exact_quote.get_text().endswith("...")
    assert over.rendered_text_length == RICH_TEXT_LIMIT
    over_soup = BeautifulSoup(over.html, "html.parser")
    over_quote = over_soup.find("blockquote")
    assert over_quote is not None
    assert over_quote.get_text().endswith("...")
    assert over_soup.find("a", href=source_url) is not None
    assert len(over_soup.find_all("a", href=source_url)) == 1

    nested_16 = "text"
    nested_17 = "text"
    for _ in range(RICH_NESTING_LIMIT - 1):
        nested_16 = f"<b>{nested_16}</b>"
    for _ in range(RICH_NESTING_LIMIT):
        nested_17 = f"<i>{nested_17}</i>"
    plan_16 = build_rich_plan(_canonical(nested_16), [], [], source_url=source_url)
    plan_17 = build_rich_plan(_canonical(nested_17), [], [], source_url=source_url)

    assert _max_depth(plan_16.html) == RICH_NESTING_LIMIT
    assert len(BeautifulSoup(plan_16.html, "html.parser").find_all("b")) >= 15
    assert _max_depth(plan_17.html) == RICH_NESTING_LIMIT
    assert len(BeautifulSoup(plan_17.html, "html.parser").find_all("i")) == 15
    assert "text" in plan_16.html
    assert "text" in plan_17.html
    assert visible_text_length(plan_16.html) == visible_text_length(plan_17.html)

    list_tail = build_rich_plan(
        _canonical(f"<ul><li>short</li><li>{'Ж😀' * RICH_TEXT_LIMIT}</li></ul>"),
        [],
        [],
        source_url=source_url,
    )
    list_soup = BeautifulSoup(list_tail.html, "html.parser")
    list_items = list_soup.find_all("li")
    assert list_tail.rendered_text_length <= RICH_TEXT_LIMIT
    assert list_items[-1].get_text().endswith("...")
    assert len(list_soup.find_all("a", href=source_url)) == 1


@pytest.mark.parametrize("list_tag", ["ul", "ol"])
def test_deep_inline_formatting_inside_list_obeys_nesting_limit(list_tag: str) -> None:
    nested = "text"
    for _ in range(RICH_NESTING_LIMIT + 5):
        nested = f"<b>{nested}</b>"

    plan = build_rich_plan(
        _canonical(f"<{list_tag}><li>{nested}</li></{list_tag}>"),
        [],
        [],
        source_url="https://t.me/prostoecon/1616",
    )

    assert _max_depth(plan.html) <= RICH_NESTING_LIMIT
    assert "text" in BeautifulSoup(plan.html, "html.parser").get_text()

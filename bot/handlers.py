from contextlib import suppress
from datetime import UTC, datetime, timedelta
from typing import Any

from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from bot.logic import sanitize_html
from core.config import config
from core.logger import log_metric, logger
from services.ingestion import IngestionService
from services.rich_delivery import truncate_html
from services.utils import (
    extract_telegram_username,
    normalize_analysis_text,
    normalize_telegram_url,
)

router = Router(name="main")

START_ONBOARDING = (
    "👋 <b>Smart News собирает новости вместо вас</b>\n\n"
    "Добавляйте Telegram-каналы, RSS и X/Twitter.\n"
    "Я буду автоматически собирать новые публикации, отсеивать рекламу "
    "и подстраивать ленту под ваши интересы.\n\n"
    "<b>1️⃣ Добавьте источник</b>\n\n"
    "Telegram:\n"
    "<code>/subscribe @channel</code>\n"
    "или\n"
    "<code>/subscribe https://t.me/channel</code>\n\n"
    "RSS:\n"
    "<code>/subscribe https://site.com/rss</code>\n\n"
    "X/Twitter:\n"
    "<code>/subscribe https://x.com/user</code>\n\n"
    "<b>2️⃣ Оценивайте новости</b>\n\n"
    "👍 Интересно — показывать больше похожего\n"
    "👎 Неинтересно — показывать меньше такого\n\n"
    "Чем больше оценок, тем точнее становится ваша лента."
)

START_RETURNING = (
    "👋 <b>С возвращением!</b>\n\n📰 Откройте персональную ленту или управляйте источниками."
)

ADD_SOURCE_TEXT = (
    "➕ <b>Добавить источник</b>\n\n"
    "Telegram:\n"
    "<code>/subscribe @channel</code>\n"
    "или\n"
    "<code>/subscribe https://t.me/channel</code>\n\n"
    "RSS:\n"
    "<code>/subscribe https://site.com/rss</code>\n\n"
    "X/Twitter:\n"
    "<code>/subscribe https://x.com/user</code>"
)

NAV_HINT = (
    "👋 Я собираю новости из ваших источников и обучаю персональную ленту.\n\n"
    "➕ Добавить источник — /subscribe\n"
    "📰 Лента — /feed\n"
    "❓ Все возможности — /help\n\n"
    "Можно также переслать мне публикацию для анализа."
)

FEEDBACK_HINT = (
    "💡 Ставьте 👍 Интересно и 👎 Неинтересно под публикациями — "
    "так бот подстроит ленту под ваши интересы."
)


def _nav_keyboard() -> InlineKeyboardMarkup:
    """Compact navigation keyboard used by /start and the plain-text fallback."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="➕ Добавить источник", callback_data="nav:add_source")],
            [
                InlineKeyboardButton(text="📰 Моя лента", callback_data="nav:feed"),
                InlineKeyboardButton(text="❓ Помощь", callback_data="nav:help"),
            ],
        ]
    )


@router.callback_query(F.data.startswith("ad_label:"))
async def handle_ad_label(callback: CallbackQuery) -> None:
    """Handle Admin ad labeling (Ad / NotAd)."""
    from sqlalchemy import select

    from database.models import ModelPrediction, UserAction
    from database.session import get_session

    # Verify Admin
    if callback.from_user.id != config.telegram.admin_id:
        await callback.answer("⛔ Access denied", show_alert=True)
        return

    # Parse data: ad_label:{label}:{post_id}
    if not callback.data:
        await callback.answer("Invalid data")
        return
    parts = callback.data.split(":")
    if len(parts) != 3:
        await callback.answer("Invalid data")
        return

    label = parts[1]  # "ad" or "not_ad"
    post_id_str = parts[2]

    try:
        post_id = int(post_id_str)
    except ValueError:
        await callback.answer("Invalid post ID")
        return

    # Save to UserAction
    try:
        async with get_session() as session:
            # Fetch model confidence to snapshot it
            stmt = select(ModelPrediction.p_ad, ModelPrediction.model_version).where(
                ModelPrediction.post_id == post_id
            )
            res = await session.execute(stmt)
            prediction = res.first()  # (p_ad, version)

            p_ad = prediction[0] if prediction else None
            ver = prediction[1] if prediction else None

            action = UserAction(
                post_id=post_id,
                user_id=callback.from_user.id,
                label=label,
                model_confidence=p_ad,
                model_version=ver,
                timestamp=datetime.utcnow(),
            )
            # Log AFTER fetching data
            logger.info(
                "Admin ad label saved",
                user_id=callback.from_user.id,
                label=label,
                post_id=post_id,
                model_confidence=p_ad,
                model_version=ver,
            )

            session.add(action)
            await session.commit()

        await callback.answer(f"Label saved: {label}")

        # Remove buttons or update
        # Option: Remove buttons
        # Preserve Like/Dislike buttons, remove Ad buttons
        msg = callback.message
        if not isinstance(msg, Message):
            return
        current_markup = msg.reply_markup
        if current_markup:
            new_rows = []
            for row in current_markup.inline_keyboard:
                # Keep row if it doesn't contain ad_label buttons
                if not any(
                    btn.callback_data and btn.callback_data.startswith("ad_label:") for btn in row
                ):
                    new_rows.append(row)

            # Update markup if changed
            if new_rows != list(current_markup.inline_keyboard):
                await msg.edit_reply_markup(
                    reply_markup=InlineKeyboardMarkup(inline_keyboard=new_rows)
                )

    except Exception as e:
        logger.error("Failed to save admin label", error=str(e))
        await callback.answer("Failed to save label")


# Keep only strict imports to avoid circular deps if moving handlers to separate file


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    """Handle /start command with onboarding or welcome-back message."""
    from services.users import UserService

    user = message.from_user
    logger.info(
        "User started bot",
        user_id=user.id if user else None,
        username=user.username if user else None,
    )

    has_sources = bool(await UserService().get_user_subscribed_sources(user.id)) if user else False
    text = START_RETURNING if has_sources else START_ONBOARDING

    await message.answer(text, reply_markup=_nav_keyboard())


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    """Handle /help command."""
    if not message.from_user:
        return
    await _send_help(message, message.from_user.id)


async def _send_help(message: Message, user_id: int) -> None:
    """Send help text (shared by /help and onboarding button)."""
    is_admin = user_id == config.telegram.admin_id

    logger.info(
        "Help command", user_id=user_id, admin_id=config.telegram.admin_id, is_admin=is_admin
    )

    base_help = (
        "📖 <b>Справка</b>\n\n"
        "Бот собирает новости из Telegram-каналов, RSS и X/Twitter, "
        "фильтрует спам и рекомендует по интересам.\n\n"
        "<b>Как работает:</b>\n"
        "1. Добавляешь источники\n"
        "2. Посты приходят автоматически\n"
        "3. Ставишь 👍/👎 — бот учится\n\n"
        "<b>Источники:</b>\n"
        "/subscribe @channel или ссылка — добавить\n"
        "/unsubscribe название — удалить\n"
        "/sources — список источников\n\n"
        "<b>Лента:</b>\n"
        "/feed — последние посты\n"
        "/fetch @channel — загрузить историю\n\n"
        "<b>Профиль:</b>\n"
        "/profile — лайки и настройки\n"
        "/filter — языковой фильтр\n"
        "/stats — статистика\n\n"
        "<i>Перешли пост — анализ на спам!</i>"
    )

    admin_help = (
        "\n\n<b>🔧 Админ-команды:</b>\n"
        "/preferences — векторы предпочтений\n"
        "/labels_stats — статистика разметки\n"
        "/flood_status — статус ограничений\n"
        "/refetch @channel N — перезагрузить канал\n"
        "/join_all_channels — подписать userbot на все каналы\n"
        "/clear_messages — очистить все посты\n"
        "/cleanup — очистить старые фото\n"
        "/clear_profile — сбросить профиль\n"
        "/test_delivery — тест доставки постов"
    )

    if is_admin:
        await message.answer(base_help + admin_help)
    else:
        await message.answer(base_help)


@router.message(Command("status"))
async def cmd_status(message: Message) -> None:
    """Handle /status command."""
    from sqlalchemy import func, select

    from database.models import Message as DbMessage
    from database.session import get_session
    from ml.vectorizer import vectorizer

    if not message.from_user:
        return
    user_id = message.from_user.id
    logger.info("Status command", user_id=user_id)

    # Get message count
    async with get_session() as session:
        count_stmt = select(func.count(DbMessage.id))
        msg_count = (await session.execute(count_stmt)).scalar() or 0

    status_text = (
        "📊 <b>Статус системы</b>\n\n"
        f"🤖 Bot: <code>Online</code>\n"
        f"🧠 ML Model: <code>{'Loaded' if vectorizer.is_loaded() else 'Lazy (not loaded)'}</code>\n"
        f"📨 Сообщений в БД: <code>{msg_count}</code>\n"
        f"📏 Spam Threshold: <code>{config.ad_detection.spam_threshold}</code>\n"
    )

    await message.answer(status_text)


@router.message(Command("sources"))
async def cmd_sources(message: Message) -> None:
    """Handle /sources command - list user's subscriptions."""
    from services.users import UserService

    if not message.from_user:
        return
    user_id = message.from_user.id
    logger.info("Sources command", user_id=user_id)

    user_service = UserService()

    # Get user's subscriptions (full source info)
    subscribed_sources = await user_service.get_user_subscribed_sources(user_id)

    if not subscribed_sources:
        await message.answer(
            "📢 <b>Твои источники</b>\n\n"
            "Пока пусто. Добавьте первый:\n"
            "<code>/subscribe @channel</code>\n"
            "или\n"
            "<code>/subscribe https://t.me/channel</code>\n\n"
            "Также поддерживаются RSS и X/Twitter.",
            reply_markup=_nav_keyboard(),
        )
        return

    lines = ["📢 <b>Твои источники</b>\n"]
    for source in subscribed_sources:
        status = "✅" if source["is_active"] else "⏸"
        source_type = source.get("type", "telegram")
        title = source.get("title", "Unnamed")
        username = source.get("username")

        if source_type == "telegram" and username:
            # Telegram channels show @username
            if title and title != f"@{username}" and title != username:
                display = f"<b>{title}</b> @{username}"
            else:
                display = f"<b>@{username}</b>"
        elif source_type == "twitter":
            # Twitter shows 🐦 icon
            display = f"🐦 <b>{title}</b>"
        elif source_type == "rss":
            # RSS shows 📰 icon
            display = f"📰 <b>{title}</b>"
        else:
            display = f"<b>{title}</b>"

        lines.append(f"{status} {display}")

    lines.append("\n<code>/subscribe @channel</code> — добавить")
    lines.append("<code>/unsubscribe @channel</code> — удалить")

    await message.answer("\n".join(lines))


@router.message(Command("subscribe"))
async def cmd_subscribe(message: Message) -> None:
    """Handle /subscribe command - subscribe to channel, generic RSS, or Twitter."""
    import asyncio

    import feedparser
    import httpx

    from services.sources import SourceService
    from services.users import UserService

    if not message.from_user:
        return
    user_id = message.from_user.id
    if not message.text:
        return
    args = message.text.split(maxsplit=1)

    logger.info("Subscribe command", user_id=user_id, args=args[1] if len(args) > 1 else None)

    if len(args) < 2:
        await message.answer(ADD_SOURCE_TEXT)
        return

    input_str = args[1].strip()
    normalized_input = input_str.lower()
    is_telegram_link = normalized_input.startswith(
        (
            "https://t.me/",
            "http://t.me/",
            "https://telegram.me/",
            "http://telegram.me/",
            "t.me/",
            "telegram.me/",
        )
    )
    source_type = "telegram"
    feed_url = None
    username = None
    title = None

    status_msg = await message.answer("🔄 Анализирую ссылку...")

    try:
        # 1. Detect type
        if "twitter.com" in input_str or "x.com" in input_str:
            # Twitter -> RSSHub (TwitterRSSSource will handle fallback)
            source_type = "twitter"
            # Extract username
            # https://x.com/elonmusk -> elonmusk
            parts = input_str.rstrip("/").split("/")
            username = parts[-1]
            if username == "with_replies" or username == "media":  # Handle /user/media etc
                username = parts[-2]

            # Don't set feed_url - TwitterRSSSource uses RSSHUB_URLS fallback
            feed_url = None
            title = f"🐦 Twitter @{username}"

        elif (
            input_str.startswith("http://") or input_str.startswith("https://")
        ) and not is_telegram_link:
            # Generic RSS
            source_type = "rss"
            feed_url = input_str

            # Validate and fetch title
            try:
                # Use httpx to fetch content with User-Agent
                async with httpx.AsyncClient(follow_redirects=True) as client:
                    resp = await client.get(
                        feed_url, headers={"User-Agent": "SmartNewsBot/1.0 Mozilla/5.0"}
                    )

                    if resp.status_code != 200:
                        await status_msg.edit_text(
                            f"❌ Ошибка доступа к ленте (Status: {resp.status_code})"
                        )
                        return

                    content = resp.text

                feed = await asyncio.get_event_loop().run_in_executor(
                    None, feedparser.parse, content
                )

                if not feed.entries and feed.bozo:
                    await status_msg.edit_text("❌ Некорректная RSS лента или ошибка парсинга.")
                    return

                title = feed.feed.title if hasattr(feed.feed, "title") else "RSS Feed"

            except Exception as e:
                logger.warning("RSS validation failed", url=feed_url, error=str(e))
                await status_msg.edit_text(f"❌ Не удалось прочитать RSS ленту: {str(e)[:50]}")
                return

        else:
            # Telegram
            source_type = "telegram"
            username = extract_telegram_username(input_str)
            if not username:
                await status_msg.edit_text(
                    "❌ Не удалось распознать Telegram-канал. Используй формат @channel или https://t.me/channel"
                )
                return
            title = f"@{username}"

        # 2. Add Source
        source_service = SourceService()
        user_service = UserService()

        source = await source_service.add_source(
            username=username, title=title, type=source_type, feed_url=feed_url
        )

        if not source:
            await status_msg.edit_text("❌ Не удалось добавить источник.")
            return

        # 3. Subscribe user
        success, msg = await user_service.subscribe_to_source(user_id, source)

        if success:
            # Refresh RSS sources
            from bot.state import get_rss_polling_service

            rss_service = get_rss_polling_service()
            if rss_service:
                await rss_service.refresh_sources()

            await status_msg.edit_text(
                f"✅ <b>Подписка оформлена!</b>\n\n"
                f"📢 Источник: <b>{source.title}</b>\n"
                f"Тип: {source_type}\n"
                f"Новые посты будут приходить автоматически!\n\n"
                f"{FEEDBACK_HINT}"
            )

            # Preview for Generic RSS / Twitter
            if source_type in ["rss", "twitter"] and feed_url:
                try:
                    # Use httpx for preview too
                    async with httpx.AsyncClient(follow_redirects=True) as client:
                        resp = await client.get(
                            feed_url, headers={"User-Agent": "SmartNewsBot/1.0 Mozilla/5.0"}
                        )
                        if resp.status_code == 200:
                            feed = await asyncio.get_event_loop().run_in_executor(
                                None, feedparser.parse, resp.text
                            )
                            if feed.entries:
                                latest = feed.entries[0]
                                link = latest.link if hasattr(latest, "link") else feed_url
                                link = normalize_telegram_url(link)
                                title_prev = (
                                    latest.title[:200]
                                    if hasattr(latest, "title")
                                    else "Без заголовка"
                                )
                                if not title_prev:
                                    title_prev = "Post"

                                preview_text = (
                                    f"📬 <b>Последний пост:</b>\n\n"
                                    f"<i>{title_prev}...</i>\n\n"
                                    f'🔗 <a href="{link}">Читать</a>'
                                )
                                await message.answer(preview_text, disable_web_page_preview=True)
                except Exception as e:
                    logger.warning("Preview generation failed", error=str(e))
                    pass

        else:
            await status_msg.edit_text(f"ℹ️ {msg}")

    except Exception as e:
        logger.error("Subscribe failed", input=input_str, error=str(e))
        await status_msg.edit_text(f"❌ Ошибка: {str(e)[:100]}")


@router.message(Command("unsubscribe"))
async def cmd_unsubscribe(message: Message) -> None:
    """Handle /unsubscribe command - remove channel subscription."""
    from services.users import UserService

    if not message.from_user:
        return
    user_id = message.from_user.id
    if not message.text:
        return
    args = message.text.split(maxsplit=1)

    logger.info("Unsubscribe command", user_id=user_id, args=args[1] if len(args) > 1 else None)

    if len(args) < 2:
        # Show current subscriptions (full source info: RSS/Twitter have no @username)
        user_service = UserService()
        subs_info = await user_service.get_user_subscribed_sources(user_id)

        if not subs_info:
            await message.answer(
                "📢 <b>Отписка от источника</b>\n\n"
                "У тебя пока нет активных подписок.\n\n"
                "<code>/subscribe @channel</code> или <code>/subscribe https://site.com/rss</code>"
            )
        else:
            subs_text = "\n".join(
                f"• {('🐦' if s['type'] == 'twitter' else '📰' if s['type'] == 'rss' else '📢')} "
                f"{s['title']}"
                for s in subs_info
            )
            await message.answer(
                "📢 <b>Твои источники:</b>\n"
                f"{subs_text}\n\n"
                "Чтобы отписаться:\n"
                "<code>/unsubscribe название</code>"
            )
        return

    channel_input = args[1].strip()

    user_service = UserService()
    success, msg = await user_service.unsubscribe_from_source(user_id, channel_input)

    if success:
        await message.answer(f"✅ {msg}")
    else:
        # If failed, try to show current subscriptions to help user
        subs_info = await user_service.get_user_subscribed_sources(user_id)

        error_text = f"❌ {msg}\n\n"
        if subs_info:
            error_text += "<b>Ваши текущие подписки:</b>\n"
            for s in subs_info:
                # Add a clickable command for easy unsubscription
                icon = "🐦" if s["type"] == "twitter" else "📡" if s["type"] == "rss" else "📢"
                display_name = s["username"] or s["title"]
                error_text += f"{icon} {s['title']} — <code>/unsubscribe {display_name}</code>\n"
            error_text += (
                "\n<i>Совет: скопируйте имя или часть названия после команды /unsubscribe</i>"
            )
        else:
            error_text += "У вас пока нет активных подписок."

        await message.answer(error_text)


@router.message(Command("feed"))
async def cmd_feed(message: Message) -> None:
    """Handle /feed command - personalized top posts for recent window."""
    if not message.from_user:
        return
    await _send_feed(message, message.from_user.id, message.from_user.username)


async def _send_feed(message: Message, user_id: int, username: str | None = None) -> None:
    """Send personalized feed (shared by /feed and onboarding button)."""
    from sqlalchemy import select

    from bot.logic import escape_html
    from database.models import Message as DbMessage
    from database.models import Source, User
    from database.session import get_session
    from ml.vectorizer import vectorizer
    from services.recsys import RecommendationService
    from services.users import UserService

    logger.info("Feed command", user_id=user_id)

    user_service = UserService()
    await user_service.get_or_create_user(user_id=user_id, username=username)

    user_prefs = await user_service.get_user_preferences(user_id)
    user_avoidances = await user_service.get_user_avoidances(user_id)
    has_feedback_profile = bool(user_prefs or user_avoidances)
    recsys = RecommendationService()

    def _resolve_source_name(db_msg: DbMessage, source: Source | None) -> str:
        if source and source.title:
            return source.title
        if db_msg.extra_data and isinstance(db_msg.extra_data, dict):
            maybe_title = db_msg.extra_data.get("channel_title")
            if isinstance(maybe_title, str) and maybe_title.strip():
                return maybe_title
        return "Unknown"

    def _resolve_original_link(db_msg: DbMessage, source: Source | None) -> str | None:
        if db_msg.extra_data and isinstance(db_msg.extra_data, dict):
            raw_url = db_msg.extra_data.get("url")
            if isinstance(raw_url, str) and raw_url.strip():
                return normalize_telegram_url(raw_url) or raw_url

        channel_username: str | None = None
        if source and source.username:
            channel_username = source.username
        elif db_msg.extra_data and isinstance(db_msg.extra_data, dict):
            maybe_username = db_msg.extra_data.get("channel_username")
            if isinstance(maybe_username, str):
                channel_username = maybe_username

        if channel_username:
            return f"https://t.me/{channel_username}/{db_msg.message_id}"

        channel_id: str | None = None
        if source and source.source_id is not None:
            channel_id = str(source.source_id)
        elif db_msg.extra_data and isinstance(db_msg.extra_data, dict):
            chat_id = db_msg.extra_data.get("chat_id")
            if chat_id is not None:
                channel_id = str(chat_id)

        if not channel_id:
            return None
        if channel_id.startswith("-100"):
            channel_id = channel_id[4:]
        elif channel_id.startswith("-"):
            channel_id = channel_id[1:]
        return f"https://t.me/c/{channel_id}/{db_msg.message_id}"

    async with get_session() as session:
        user_stmt = select(User).where(User.user_id == user_id)
        user_result = await session.execute(user_stmt)
        user = user_result.scalar_one_or_none()

        if not user:
            await message.answer(
                "📰 <b>Лента новостей</b>\n\nПока нет постов. Подожди, пока бот соберет новые новости."
            )
            return

        from database.models import Subscription

        subs_stmt = select(Subscription.source_fk).where(Subscription.user_fk == user.id)
        subscribed_source_ids = list((await session.execute(subs_stmt)).scalars().all())

        if not subscribed_source_ids:
            await message.answer(
                "📰 <b>Лента пока пустая</b>\n\n"
                "Сначала добавьте источник:\n"
                "<code>/subscribe @channel</code>\n"
                "или\n"
                "<code>/subscribe https://t.me/channel</code>\n\n"
                "Также поддерживаются RSS и X/Twitter.",
                reply_markup=_nav_keyboard(),
            )
            return

        now = datetime.now(UTC)
        lookback_start = now - timedelta(hours=48)
        window_start = lookback_start
        if user.last_feed_requested_at:
            last_feed_requested_at = user.last_feed_requested_at
            if last_feed_requested_at.tzinfo is None:
                last_feed_requested_at = last_feed_requested_at.replace(tzinfo=UTC)
            if last_feed_requested_at > lookback_start:
                window_start = last_feed_requested_at

        user.last_feed_requested_at = now
        await session.flush()

        base_filters = [
            DbMessage.is_spam.is_(False),
            DbMessage.source_fk.in_(subscribed_source_ids),
        ]

        stmt = (
            select(DbMessage, Source)
            .outerjoin(Source, DbMessage.source_fk == Source.id)
            .where(
                *base_filters,
                DbMessage.created_at >= window_start,
            )
            .order_by(DbMessage.created_at.desc())
            .limit(500)
        )
        rows = list((await session.execute(stmt)).all())

        # If user requested /feed recently and no new posts appeared, fallback to full 48h window.
        if not rows and window_start > lookback_start:
            fallback_stmt = (
                select(DbMessage, Source)
                .outerjoin(Source, DbMessage.source_fk == Source.id)
                .where(
                    *base_filters,
                    DbMessage.created_at >= lookback_start,
                )
                .order_by(DbMessage.created_at.desc())
                .limit(500)
            )
            rows = list((await session.execute(fallback_stmt)).all())

        # Final fallback: at least one latest non-spam post from subscribed sources if DB has any.
        if not rows:
            latest_stmt = (
                select(DbMessage, Source)
                .outerjoin(Source, DbMessage.source_fk == Source.id)
                .where(*base_filters)
                .order_by(DbMessage.created_at.desc())
                .limit(1)
            )
            rows = list((await session.execute(latest_stmt)).all())

    if not rows:
        await message.answer(
            "📰 <b>Лента новостей</b>\n\nПока нет постов. Подожди, пока бот соберет новые новости."
        )
        return

    from services.recsys import InterestBreakdown

    scored_rows: list[tuple[DbMessage, Source | None, float, InterestBreakdown | None]] = []

    if has_feedback_profile:
        # Step 1: Reuse existing embeddings from vector store where available
        vector_store_ids = [
            f"msg_{db_msg.content_hash[:16]}" for db_msg, _ in rows if db_msg.content_hash
        ]
        from ml.vector_store import vector_store

        existing_embeddings = vector_store.get_embeddings_by_ids(vector_store_ids)

        import numpy as np

        # Step 2: Identify missing embeddings that meet minimum text length
        embeddings_by_idx: dict[int, Any] = {}
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, (db_msg, _) in enumerate(rows):
            v_id = f"msg_{db_msg.content_hash[:16]}" if db_msg.content_hash else None
            if v_id and v_id in existing_embeddings:
                embeddings_by_idx[idx] = np.array(existing_embeddings[v_id], dtype=np.float32)
            else:
                clean_text = normalize_analysis_text(db_msg.content or "")
                if len(clean_text) >= config.recommendations.min_preference_length:
                    missing_indices.append(idx)
                    missing_texts.append(clean_text)

        # Step 3: Batch compute missing embeddings in ONE batch call
        if missing_texts:
            try:
                batch_embeddings = vectorizer.get_embeddings(missing_texts, normalize=True)
                for idx, emb in zip(missing_indices, batch_embeddings):
                    embeddings_by_idx[idx] = emb
            except Exception as e:
                logger.warning(
                    "Feed batch embedding generation failed",
                    count=len(missing_texts),
                    error=str(e),
                )

        # Step 4: Compute interest scores
        for idx, (db_msg, source) in enumerate(rows):
            interest_score = 0.0
            interest_breakdown: InterestBreakdown | None = None
            if idx in embeddings_by_idx:
                try:
                    interest = recsys.compute_interest_score(
                        content_vector=embeddings_by_idx[idx],
                        user_vectors=user_prefs,
                        avoidance_vectors=user_avoidances,
                    )
                    interest_score = float(interest.final)
                    interest_breakdown = interest
                except Exception as e:
                    logger.warning(
                        "Feed interest scoring failed", message_id=db_msg.id, error=str(e)
                    )
            scored_rows.append((db_msg, source, interest_score, interest_breakdown))

        def _sort_key(
            item: tuple[DbMessage, Source | None, float, InterestBreakdown | None],
        ) -> tuple[float, float]:
            dt = item[0].created_at
            ts = dt.timestamp() if dt is not None else 0.0
            return (item[2], ts)

        scored_rows.sort(
            key=_sort_key,
            reverse=True,
        )
    else:
        for db_msg, source in rows:
            scored_rows.append((db_msg, source, 0.0, None))

    top_count = max(1, min(10, len(scored_rows)))
    top_rows = scored_rows[:top_count]

    for db_msg, source, interest_score, interest_breakdown in top_rows:
        source_name = _resolve_source_name(db_msg, source)
        original_link = _resolve_original_link(db_msg, source)

        if interest_breakdown is not None:
            interest_label = interest_breakdown.format_display()
        else:
            interest_label = "—"

        safe_source_name = escape_html(source_name[:30])
        header = f"📢 <b>{safe_source_name}</b>\n⭐ Match: <b>{escape_html(interest_label)}</b>"

        content, _ = truncate_html(sanitize_html(db_msg.content or ""), 3500)
        keyboard = None
        if original_link:
            keyboard = InlineKeyboardMarkup(
                inline_keyboard=[
                    [InlineKeyboardButton(text="📎 К посту", url=original_link)],
                ]
            )

        full_text = header
        if content:
            full_text += f"\n\n{content}"

        has_photo = db_msg.photo_data is not None and not bool(
            getattr(db_msg, "photo_oversized", False)
        )
        photo_sent = False
        if has_photo:
            from aiogram.types import BufferedInputFile

            try:
                photo_bytes = db_msg.photo_data
                if photo_bytes is None:
                    photo_bytes = b""
                input_file = BufferedInputFile(file=photo_bytes, filename="photo.jpg")
                if len(full_text) <= config.telegram.caption_limit:
                    await message.answer_photo(
                        photo=input_file,
                        caption=full_text,
                        reply_markup=keyboard,
                    )
                else:
                    await message.answer_photo(
                        photo=input_file,
                        caption=header,
                        reply_markup=keyboard,
                    )
                    if content:
                        await message.answer(content, disable_web_page_preview=True)
                photo_sent = True
            except Exception as e:
                logger.debug("Feed photo send failed", message_id=db_msg.id, error=str(e))

        if not photo_sent:
            await message.answer(
                full_text,
                disable_web_page_preview=True,
                reply_markup=keyboard,
            )


@router.message(Command("profile"))
async def cmd_profile(message: Message) -> None:
    """Handle /profile command - show user profile and preferences."""
    from services.users import UserService

    if not message.from_user:
        return
    user_id = message.from_user.id
    logger.info("Profile command", user_id=user_id)
    user_service = UserService()

    profile = await user_service.get_profile(user_id)

    if not profile:
        await message.answer(
            "👤 <b>Твой профиль</b>\n\n"
            "Ты ещё не взаимодействовал с ботом.\n"
            "Начни с /feed и ставь лайки!"
        )
        return

    # Calculate profile strength
    pref_count = profile.preference_count
    avoid_count = profile.dislikes_count
    if pref_count == 0:
        strength = "🔴 Пустой"
        hint = "Ставь 👍 на интересные посты!"
    elif pref_count < 5:
        strength = "🟡 Начальный"
        hint = f"Нужно ещё {5 - pref_count} лайков"
    elif pref_count < 20:
        strength = "🟢 Хороший"
        hint = "Рекомендации уже работают"
    else:
        strength = "🔵 Отличный"
        hint = "Персонализация максимальная"

    filter_status = "✅ Включен" if profile.filter_non_russian else "❌ Выключен"

    await message.answer(
        f"👤 <b>Твой профиль</b>\n\n"
        f"🆔 ID: <code>{user_id}</code>\n"
        f"👍 Векторов интересов: <b>{pref_count}</b>\n"
        f"👎 Векторов неинтереса: <b>{avoid_count}</b>\n"
        f"🌍 Фильтр ин. языков: <b>{filter_status}</b>\n"
        f"📊 Профиль: {strength}\n"
        f"💡 {hint}\n\n"
        f"<i>Лимиты профиля: +{config.recommendations.max_user_vectors} / -{config.recommendations.interest.max_user_avoidances}</i>\n\n"
        f"⚙️ /filter — переключить языковой фильтр\n"
        f"🗑 /clear_profile — сбросить предпочтения"
    )


@router.message(Command("filter"))
async def cmd_filter(message: Message) -> None:
    """Handle /filter command - toggle foreign language filter."""
    from services.users import UserService

    if not message.from_user:
        return
    user_id = message.from_user.id
    logger.info("Filter command", user_id=user_id)
    user_service = UserService()

    # Toggle preference
    current = await user_service.get_filter_non_russian(user_id)
    new_value = not current
    await user_service.set_filter_non_russian(user_id, new_value)

    status_msg = "<b>ВКЛЮЧЕН</b> ✅" if new_value else "<b>ВЫКЛЮЧЕН</b> ❌"

    await message.answer(
        f"🌍 <b>Языковой фильтр</b>\n\n"
        f"Теперь он {status_msg}.\n\n"
        f"ℹ️ Если фильтр включен, бот будет скрывать посты длиннее "
        f"{config.content.non_russian_filter_min_length} символов, в которых нет ни одной русской буквы."
    )


@router.message(Command("clear_profile"))
async def cmd_clear_profile(message: Message) -> None:
    """Handle /clear_profile command - reset user preferences."""
    from services.users import UserService

    if not message.from_user:
        return
    user_id = message.from_user.id
    logger.info("Clear profile command", user_id=user_id)
    user_service = UserService()

    cleared = await user_service.clear_preferences(user_id)

    if cleared:
        await message.answer(
            "✅ Профиль очищен!\n\n"
            "Все твои лайки и дизлайки сброшены.\n"
            "Interest Match теперь будет показывать '—' пока не поставишь новый фидбек."
        )
    else:
        await message.answer("ℹ️ Профиль и так пустой")


@router.message(Command("preferences"))
async def cmd_preferences(message: Message) -> None:
    """Handle /preferences command - show detailed preference statistics."""
    from services.users import UserService

    if not message.from_user:
        return
    user_id = message.from_user.id
    logger.info("Preferences command", user_id=user_id)
    user_service = UserService()

    stats = await user_service.get_preferences_stats(user_id)
    is_flood_controlled = await user_service.is_flood_controlled(user_id)

    status_icon = "🚫" if is_flood_controlled else "✅"
    status_text = "Flood control активен" if is_flood_controlled else "Нормальный режим"

    if not stats["has_preferences"]:
        await message.answer(
            "🔍 <b>Ваши предпочтения</b>\n\n"
            f"{status_icon} <b>Статус:</b> {status_text}\n"
            "📊 <b>Векторов интересов:</b> 0\n"
            "🚫 <b>Векторов неинтереса:</b> 0\n"
            "👍 <b>Всего лайков:</b> 0\n\n"
            "ℹ️ Начните ставить 👍/👎 длинным постам для улучшения рекомендаций!"
        )
        return

    # Show sample of positive vectors
    vectors_text = ""
    for i, vector in enumerate(stats["vectors_sample"][:2]):  # Show only first 2 for brevity
        # Show first 5 dimensions of each vector
        dims = [f"{x:.3f}" for x in vector[:5]]
        vectors_text += f"  • Вектор {i + 1}: [{', '.join(dims)}...]\n"

    # Show sample of negative vectors
    avoidances_text = ""
    for i, vector in enumerate(stats["avoidances_sample"][:2]):  # Show only first 2 for brevity
        dims = [f"{x:.3f}" for x in vector[:5]]
        avoidances_text += f"  • Антивектор {i + 1}: [{', '.join(dims)}...]\n"

    await message.answer(
        "🔍 <b>Ваши предпочтения (детально)</b>\n\n"
        f"{status_icon} <b>Статус:</b> {status_text}\n"
        f"📊 <b>Векторов интересов:</b> {stats['total_vectors']}\n"
        f"🚫 <b>Векторов неинтереса:</b> {stats['total_avoidances']}\n"
        f"👍 <b>Всего лайков:</b> {stats['total_likes']}\n\n"
        "🧠 <b>Позитивные векторы:</b>\n"
        + vectors_text
        + ("\n🚫 <b>Негативные векторы:</b>\n" + avoidances_text if avoidances_text else "")
        + "\nℹ️ Позитивные векторы усиливают интерес, негативные — мягко понижают похожие темы."
    )


@router.message(Command("stats"))
async def cmd_stats(message: Message) -> None:
    """Handle /stats command - show channel statistics."""
    from services.stats import StatisticsService

    if not message.from_user:
        return
    user_id = message.from_user.id
    logger.info("Stats command", user_id=user_id)

    stats_service = StatisticsService()
    days = 7

    # Check for arguments (e.g. /stats 30)
    if not message.text:
        return
    args = message.text.split()
    if len(args) > 1 and args[1].isdigit():
        days = int(args[1])

    await message.answer(f"🔄 Собираю статистику за {days} дн...")

    stats = await stats_service.get_channel_stats(days=days)

    if not stats:
        await message.answer("📊 <b>Статистика пуста</b>\n\nНет данных за этот период.")
        return

    # Format report
    header = f"📊 <b>Статистика (последние {days} дн.)</b>\n\n"
    report_lines = []

    for s in stats:
        # Icons based on spam percentage
        status_icon = "🟢"
        if s["spam_pct"] > 50:
            status_icon = "🔴"
        elif s["spam_pct"] > 20:
            status_icon = "🟡"

        line = (
            f"{status_icon} <b>{s['title'][:20]}</b>\n"
            f"   📝 Постов: {s['total']} (~{s['daily_avg']}/день)\n"
            f"   🚫 Спам: {s['spam_pct']}% ({s['spam_count']})\n"
            f"   💎 Интересные: {s['interesting_pct']}%"
        )
        report_lines.append(line)

    report = header + "\n\n".join(report_lines)

    # Split if too long
    if len(report) > 4000:
        # Simple truncation for now, or split into chunks
        await message.answer(report[:4000] + "\n...(обрезано)")
    else:
        await message.answer(report)


@router.message(Command("labels_stats"))
async def cmd_labels_stats(message: Message) -> None:
    """Handle /labels_stats command - show user_actions statistics."""
    from datetime import timedelta

    from sqlalchemy import func, select

    from database.models import UserAction
    from database.session import get_session

    if not message.from_user:
        return
    user_id = message.from_user.id

    # Только для админа
    if user_id != config.telegram.admin_id:
        await message.answer("⛔ Команда доступна только администратору.")
        return

    logger.info("Labels stats command", user_id=user_id)

    async with get_session() as session:
        # Всего разметок
        total_stmt = select(func.count(UserAction.action_id))
        total_count = (await session.execute(total_stmt)).scalar() or 0

        # По типам
        ad_stmt = select(func.count(UserAction.action_id)).where(UserAction.label == "ad")
        ad_count = (await session.execute(ad_stmt)).scalar() or 0

        not_ad_stmt = select(func.count(UserAction.action_id)).where(UserAction.label == "not_ad")
        not_ad_count = (await session.execute(not_ad_stmt)).scalar() or 0

        # Уникальных постов
        unique_posts_stmt = select(func.count(func.distinct(UserAction.post_id)))
        unique_posts = (await session.execute(unique_posts_stmt)).scalar() or 0

        # За последние 7 дней
        week_ago = datetime.utcnow() - timedelta(days=7)
        week_stmt = select(func.count(UserAction.action_id)).where(UserAction.timestamp >= week_ago)
        week_count = (await session.execute(week_stmt)).scalar() or 0

    # Формируем ответ
    ad_pct = (ad_count / total_count * 100) if total_count > 0 else 0
    not_ad_pct = (not_ad_count / total_count * 100) if total_count > 0 else 0

    report = (
        "🏷 <b>Статистика разметки</b>\n\n"
        f"📊 <b>Всего разметок:</b> {total_count}\n"
        f"  • 🚫 ad: {ad_count} ({ad_pct:.1f}%)\n"
        f"  • ✅ not_ad: {not_ad_count} ({not_ad_pct:.1f}%)\n\n"
        f"📝 <b>Уникальных постов:</b> {unique_posts}\n"
        f"📅 <b>За 7 дней:</b> {week_count}\n\n"
        f"<i>Данные используются для обучения модели AdDetector</i>"
    )

    await message.answer(report)


@router.message(Command("flood_status"))
async def cmd_flood_status(message: Message) -> None:
    """Handle /flood_status command - check and manage flood control status."""
    from services.users import UserService

    if not message.from_user:
        return
    user_id = message.from_user.id
    logger.info("Flood status command", user_id=user_id)
    user_service = UserService()

    is_flood_controlled = await user_service.is_flood_controlled(user_id)

    if is_flood_controlled:
        await message.answer(
            "🚫 <b>Flood Control активен</b>\n\n"
            "Ваш аккаунт временно ограничен в получении уведомлений из-за превышения лимитов Telegram.\n\n"
            "🔄 <b>Что делать:</b>\n"
            "• Подождите несколько минут\n"
            "• Ограничение снимется автоматически\n\n"
            "ℹ️ Это происходит когда бот отправляет слишком много сообщений подряд."
        )
    else:
        await message.answer(
            "✅ <b>Flood Control не активен</b>\n\n"
            "Ваш аккаунт работает в нормальном режиме.\n"
            "Все уведомления отправляются без ограничений."
        )


@router.message(Command("cleanup"))
async def cmd_cleanup(message: Message) -> None:
    """Handle /cleanup command - remove old cached photos."""
    from services.cleanup import CleanupService

    if not message.from_user:
        return
    user_id = message.from_user.id
    logger.info("Cleanup command", user_id=user_id)

    service = CleanupService(photo_retention_days=7)

    # Get stats before
    stats = await service.get_storage_stats()

    await message.answer(
        f"🗑 <b>Очистка кеша</b>\n\n"
        f"📊 Сообщений с фото: {stats['messages_with_photos']}\n"
        f"💾 Размер: {stats['photo_storage_mb']} MB\n\n"
        f"Удаляю фото старше 7 дней..."
    )

    # Cleanup
    cleaned = await service.cleanup_old_photos()

    # Get stats after
    stats_after = await service.get_storage_stats()

    await message.answer(
        f"✅ <b>Очистка завершена</b>\n\n"
        f"🗑 Очищено: {cleaned} фото\n"
        f"💾 Размер теперь: {stats_after['photo_storage_mb']} MB"
    )


@router.message(Command("clear_messages"))
async def cmd_clear_messages(message: Message) -> None:
    """Handle /clear_messages command - clear all messages from database."""
    from sqlalchemy import delete, func, select

    from database.models import Message as DbMessage
    from database.session import get_session

    if not message.from_user:
        return
    user_id = message.from_user.id
    logger.info("Clear messages command", user_id=user_id)

    async with get_session() as session:
        # Count before
        count_stmt = select(func.count(DbMessage.id))
        count_result = await session.execute(count_stmt)
        count = count_result.scalar() or 0

        # Delete all
        del_stmt = delete(DbMessage)
        await session.execute(del_stmt)

    await message.answer(
        f"🗑 <b>Таблица messages очищена</b>\n\n"
        f"Удалено: <b>{count}</b> записей\n\n"
        f"Теперь можешь заново загрузить каналы через /fetch или /refetch"
    )

    logger.info("Messages table cleared", count=count)


@router.message(Command("test_delivery"))
async def cmd_test_delivery(message: Message) -> None:
    """Handle /test_delivery command - send test post via subscription system."""
    from datetime import datetime

    from services.ingestion_schemas import RawPost
    from services.post_delivery import PostDeliveryService
    from services.sources import SourceService

    if not message.from_user:
        return
    user_id = message.from_user.id
    logger.info("Test delivery command", user_id=user_id)

    # Проверяем, что пользователь - админ
    if user_id != config.telegram.admin_id:
        await message.answer("❌ Эта команда доступна только администратору")
        return

    await message.answer("🔄 Отправляю тестовый пост через систему доставки...")

    try:
        # Инициализируем сервисы
        delivery_service = PostDeliveryService()
        ingestion_service = IngestionService()
        source_service = SourceService()

        # Получаем источник
        source_info = await source_service.get_source_by_username("whatabigdeal")
        if not source_info:
            await message.answer("❌ Источник не найден")
            return
        source_id = source_info.source_id
        if source_id is None:
            await message.answer("? ? ????????? ??? Telegram source_id")
            return

        # Создаем уникальный тестовый пост
        unique_id = str(int(datetime.now().timestamp()))
        test_post = RawPost(
            source="telegram",
            channel="whatabigdeal",
            post_id=unique_id,
            text=f"""<b>🧪 Тестовый пост через систему подписки</b>

Это тестовое сообщение отправлено через систему доставки подписки бота.
Время отправки: {datetime.now().strftime("%H:%M:%S")}

Если вы видите это сообщение, значит автоматическая доставка постов работает корректно!

#test #subscription #delivery""",
            url=f"https://t.me/whatabigdeal/{unique_id}",
            published_at=datetime.now(),
            media=[],
        )

        # Ингритируем пост
        ingestion_result = await ingestion_service.ingest(
            content=test_post.text,
            message_id=int(test_post.post_id),
            source_id=source_id,
            metadata={
                "url": test_post.url,
                "media": [],
                "published_at": test_post.published_at.isoformat(),
                "channel_username": test_post.channel,
            },
            store_vector=True,
        )

        if not ingestion_result.success:
            await message.answer(f"❌ Ошибка ингритации: {ingestion_result.error}")
            return

        # Доставляем пост
        await delivery_service.deliver_post(test_post, source_id)

        await message.answer(
            "✅ Тестовый пост отправлен через систему доставки!\n\nПроверьте сообщения - вы должны получить новый пост в том же формате, что и обычные RSS посты."
        )

    except Exception as e:
        logger.error("Test delivery failed", error=str(e))
        await message.answer(f"❌ Ошибка: {str(e)}")


@router.callback_query(F.data.startswith("like:"))
async def callback_like(callback: CallbackQuery) -> None:
    """Handle like button - save to user preferences."""
    from sqlalchemy import select

    from database.models import Message as DbMessage
    from database.session import get_session
    from services.users import UserService

    if not callback.data:
        return
    msg_id = int(callback.data.split(":")[1])
    user_id = callback.from_user.id

    # Get message content
    async with get_session() as session:
        stmt = select(DbMessage.content).where(DbMessage.id == msg_id)
        result = await session.execute(stmt)
        content = result.scalar_one_or_none()

    if not content:
        await callback.answer("❌ Сообщение не найдено")
        return

    # Add to user preferences
    user_service = UserService()
    likes_count, added_new, refreshed_existing = await user_service.add_preference(
        user_id=user_id,
        content=content,
        is_positive=True,
    )

    if added_new:
        logger.info(
            "User liked message - preference added",
            message_id=msg_id,
            user_id=user_id,
            likes_count=likes_count,
        )
        await callback.answer(f"👍 Лайк учтен! Теперь {likes_count} лайков. Рекомендации улучшены!")
    elif refreshed_existing:
        logger.info(
            "User liked message - preference refreshed",
            message_id=msg_id,
            user_id=user_id,
            likes_count=likes_count,
        )
        await callback.answer("👍 Лайк учтен! Похожий интерес уже был, обновили его свежесть.")
    else:
        logger.info(
            "User liked message - short content",
            message_id=msg_id,
            user_id=user_id,
            likes_count=likes_count,
        )
        await callback.answer(
            "👍 Спасибо! Короткие сообщения не влияют на рекомендации, но лайк учтен."
        )

    # Remove Like/Dislike buttons (preserve Admin buttons if any)
    with suppress(Exception):
        msg = callback.message
        if not isinstance(msg, Message):
            return
        current_markup = msg.reply_markup
        if current_markup:
            new_rows = []
            for row in current_markup.inline_keyboard:
                # Keep row if it doesn't contain like/dislike buttons
                if not any(
                    btn.callback_data
                    and (
                        btn.callback_data.startswith("like:")
                        or btn.callback_data.startswith("dislike:")
                    )
                    for btn in row
                ):
                    new_rows.append(row)

            if new_rows != list(current_markup.inline_keyboard):
                await msg.edit_reply_markup(
                    reply_markup=InlineKeyboardMarkup(inline_keyboard=new_rows)
                )


@router.callback_query(F.data.startswith("dislike:"))
async def callback_dislike(callback: CallbackQuery) -> None:
    """Handle dislike button - save to user negative profile."""
    from sqlalchemy import select

    from database.models import Message as DbMessage
    from database.session import get_session
    from services.users import UserService

    if not callback.data:
        return
    msg_id = int(callback.data.split(":")[1])
    user_id = callback.from_user.id

    # Get message content
    async with get_session() as session:
        stmt = select(DbMessage.content).where(DbMessage.id == msg_id)
        result = await session.execute(stmt)
        content = result.scalar_one_or_none()

    if not content:
        await callback.answer("❌ Сообщение не найдено")
        return

    user_service = UserService()
    avoid_count, embedding_added, refreshed_existing = await user_service.add_avoidance(
        user_id=user_id,
        content=content,
    )

    logger.info("User disliked message", message_id=msg_id, user_id=user_id)
    log_metric(
        "Dislike recorded",
        metric_type="feedback",
        message_id=msg_id,
        user_id=user_id,
        is_positive=False,
    )

    if embedding_added:
        await callback.answer(
            f"👎 Учтено! Добавили в анти-профиль ({avoid_count}). Будем показывать меньше такого."
        )
    elif refreshed_existing:
        await callback.answer(
            "👎 Учтено! Похожий дизлайк уже был, обновили его свежесть в анти-профиле."
        )
    else:
        await callback.answer(
            "👎 Спасибо! Короткие сообщения не влияют на рекомендации, но дизлайк учтен."
        )

    # Remove Like/Dislike buttons (preserve Admin buttons if any)
    with suppress(Exception):
        msg = callback.message
        if not isinstance(msg, Message):
            return
        current_markup = msg.reply_markup
        if current_markup:
            new_rows = []
            for row in current_markup.inline_keyboard:
                # Keep row if it doesn't contain like/dislike buttons
                if not any(
                    btn.callback_data
                    and (
                        btn.callback_data.startswith("like:")
                        or btn.callback_data.startswith("dislike:")
                    )
                    for btn in row
                ):
                    new_rows.append(row)

            if new_rows != list(current_markup.inline_keyboard):
                await msg.edit_reply_markup(
                    reply_markup=InlineKeyboardMarkup(inline_keyboard=new_rows)
                )


@router.callback_query(F.data.startswith("spam:"))
async def callback_spam(callback: CallbackQuery) -> None:
    """Handle spam report button - mark as false negative."""
    from sqlalchemy import update

    from database.models import Message as DbMessage
    from database.session import get_session

    if not callback.data:
        return
    msg_id = int(callback.data.split(":")[1])
    user_id = callback.from_user.id

    # Mark message as spam in DB
    async with get_session() as session:
        stmt = update(DbMessage).where(DbMessage.id == msg_id).values(is_spam=True)
        await session.execute(stmt)

    logger.info("User reported spam", message_id=msg_id, user_id=user_id)
    log_metric(
        "False Negative reported",
        metric_type="feedback",
        message_id=msg_id,
        user_id=user_id,
    )

    await callback.answer("📢 Помечено как реклама. Спасибо!")


@router.callback_query(F.data.startswith("nav:"))
async def handle_nav(callback: CallbackQuery) -> None:
    """Handle onboarding navigation callbacks (add source / feed / help)."""
    action = (callback.data or "").removeprefix("nav:")

    if action == "add_source":
        await callback.answer()
        if isinstance(callback.message, Message):
            with suppress(Exception):
                await callback.message.answer(ADD_SOURCE_TEXT)
    elif action == "feed":
        await callback.answer()
        if isinstance(callback.message, Message):
            await _send_feed(callback.message, callback.from_user.id, callback.from_user.username)
    elif action == "help":
        await callback.answer()
        if isinstance(callback.message, Message):
            await _send_help(callback.message, callback.from_user.id)
    else:
        await callback.answer("Unknown action")


@router.message(F.text | F.caption | F.photo | F.video | F.document)
async def handle_text(message: Message) -> None:
    """Analyze explicitly forwarded/content messages; plain chat text gets navigation."""
    is_forward = message.forward_date is not None or message.forward_origin is not None
    has_content_media = (
        message.photo is not None
        or message.video is not None
        or message.document is not None
        or bool(message.caption)
    )

    if not is_forward and not has_content_media:
        # Plain chat text: never run scoring pipeline, just show navigation.
        logger.info("Plain text fallback (no analysis)", text_len=len(message.text or ""))
        await message.answer(NAV_HINT, reply_markup=_nav_keyboard())
        return

    # Get text from message or caption (for media with text)
    text = message.text or message.caption or ""
    has_image = message.photo is not None
    photo_count = len(message.photo) if message.photo else 0

    # If it's a media group (album) member without text, skip it to avoid duplicates
    if message.media_group_id and not text:
        return

    logger.debug(
        "Manual analysis requested",
        text_len=len(text),
        has_forward=message.forward_date is not None,
        content_type=message.content_type,
    )

    if len(text) < 10 and not has_image:
        await message.answer("Отправь текст подлиннее для анализа (минимум 10 символов)")
        return

    # 0. Download image bytes for unified scoring
    image_bytes = None
    if has_image:
        try:
            # Download photo (get largest)
            if not message.photo:
                return
            photo = message.photo[-1]
            bot = message.bot
            if not bot:
                return

            # Use io.BytesIO to download
            import io

            file_data = io.BytesIO()
            await bot.download(photo, destination=file_data)
            image_bytes = file_data.getvalue()
        except Exception as e:
            logger.warning("Manual photo download failed", error=str(e))

    # Unified scoring via ingestion service
    ingestion = IngestionService()
    source_id = message.forward_from_chat.id if message.forward_from_chat else None
    source_username = message.forward_from_chat.username if message.forward_from_chat else None
    ad_result, meme_result, content_type = await ingestion.analyze_content(
        content=text,
        photo_data=image_bytes,
        photo_count=photo_count,
        source_id=source_id,
        source_username=source_username,
    )

    # Verdict (Unified logic)
    score = ad_result.total_score
    if score >= 0.8:
        verdict = "Hard Promo 🔥"
    elif score >= config.ad_detection.spam_threshold:
        verdict = "Promo ⚠️"
    elif score < 0.3:
        verdict = "Clean ✅"
    else:
        verdict = "Low risk"

    # Source info (Removed "От:", kept source channel title)
    source_info = ""
    if message.forward_from_chat:
        source_info = f"📢 Источник: <code>{message.forward_from_chat.title}</code>\n"

    # Emoji based on type
    type_icons = {"hard promo": "🔥📢", "promo": "📢", "meme": "🎭", "longread": "📚", "text": "📝"}
    icon = type_icons.get(content_type, "📄")

    def _format_signals(signals: list[str]) -> str:
        if not signals:
            return "—"
        return ", ".join(signals[:8])

    ad_signals = _format_signals(ad_result.reasons)
    meme_signals = _format_signals(meme_result.reasons)

    response = (
        f"🔍 <b>Анализ контента</b>\n\n"
        f"{source_info}"
        f"📊 Ad Score: <code>{ad_result.total_score:.2f}</code>"
    )
    if config.commands.analyze.scoring_reasons:
        response += f" (сигналы: {ad_signals})"
    response += "\n"

    response += f"🎭 Meme Score: <code>{meme_result.total_score:.2f}</code>"
    if config.commands.analyze.scoring_reasons:
        response += f" (сигналы: {meme_signals})"
    response += "\n"

    response += f"{icon} Тип: <b>{content_type.capitalize()}</b>\n🚦 Вердикт: {verdict}\n"

    await message.answer(response)


@router.message()
async def handle_any(message: Message) -> None:
    """Fallback handler for any unhandled message."""
    logger.info(
        "Unhandled message",
        content_type=message.content_type,
        has_text=bool(message.text),
        has_caption=bool(message.caption),
        is_forward=message.forward_date is not None,
    )
    # If it's an album member (not first), just ignore it silently
    if message.media_group_id:
        return

    await message.answer(
        f"🤔 Получил сообщение типа: <code>{message.content_type}</code>\n"
        "Отправь текстовое сообщение или перешли пост из канала."
    )


__all__ = ["router"]

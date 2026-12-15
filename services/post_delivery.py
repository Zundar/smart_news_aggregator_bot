"""
Post delivery service.

Handles sending processed posts to users via Telegram bot.
Supports different media types and formats.
"""

import asyncio
import ipaddress
import random
import re
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from html import escape as escape_html_attribute
from time import perf_counter
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlparse

import httpx
from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.types import (
    BufferedInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaAudio,
    InputMediaDocument,
    InputMediaLivePhoto,
    InputMediaPhoto,
    InputMediaVideo,
    InputRichMessageMedia,
    LinkPreviewOptions,
)
from bs4 import BeautifulSoup
from sqlalchemy import select

from bot.logic import convert_markdown_to_html, escape_html, get_aiogram_bot, sanitize_html
from core.config import config
from core.logger import log_metric, logger
from database.models import Message, ModelPrediction, User
from database.session import get_session
from ml.vectorizer import vectorizer
from services.ingestion_schemas import UNSUPPORTED_MESSAGE_NOTICE, RawPost
from services.recsys import RecommendationService
from services.rich_delivery import (
    LEGACY_CAPTION_LIMIT,
    LEGACY_TEXT_LIMIT,
    METADATA_LINE_PREFIXES,
    RichDeliveryPlan,
    build_rich_plan,
    sanitize_rich_text_html,
    truncate_html,
    visible_text_length,
)
from services.sources import SourceService
from services.users import UserService
from services.utils import get_numeric_id, normalize_analysis_text, normalize_telegram_url

if TYPE_CHECKING:
    from services.sources import SourceInfo

type InputMediaType = (
    InputMediaAudio | InputMediaDocument | InputMediaLivePhoto | InputMediaPhoto | InputMediaVideo
)


class PostDeliveryService:
    """
    Service for delivering posts to users.

    Handles media formatting, interest matching, and Telegram API calls.
    """

    FORCE_DOWNLOAD_HOST_SUFFIXES = (
        "telesco.pe",
        "telegram-cdn.org",
    )

    def __init__(self) -> None:
        self.user_service = UserService()
        self.source_service = SourceService()
        self.recsys_service = RecommendationService()
        self._media_http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=False,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
                ),
                "Accept": "*/*",
            },
        )

    async def close(self) -> None:
        """Close shared HTTP clients."""
        await self._media_http_client.aclose()

    @staticmethod
    def _normalize_error_type(exc: Exception) -> str:
        """Map exception to a low-cardinality error type for metrics."""
        if isinstance(exc, TelegramRetryAfter):
            return "retry_after"

        err_text = str(exc).lower()
        if "request entity too large" in err_text:
            return "payload_too_large"
        if "chat not found" in err_text:
            return "chat_not_found"
        if "forbidden" in err_text or "blocked by the user" in err_text:
            return "forbidden"
        if "timeout" in err_text:
            return "timeout"
        if "network" in err_text or "connector" in err_text:
            return "network_error"
        return type(exc).__name__

    async def deliver_post(
        self, raw_post: RawPost, source_id: int, message_db_id: int | None = None
    ) -> None:
        """
        Deliver a post to all subscribed users.

        Args:
            raw_post: Processed post data
            source_id: Database ID of the source
            message_db_id: Optional database primary key of the message
        """
        try:
            # Get source info by internal database ID
            source_info = await self.source_service.get_source_by_internal_id(source_id)
            if not source_info:
                logger.warning("Source not found", source_id=source_id)
                return

            # Get message from database (for metadata and feedback buttons)
            if message_db_id:
                db_message = await self._get_message_by_db_id(message_db_id)
            else:
                db_message = await self._get_message_by_post_id(raw_post.post_id, source_id)

            if not db_message:
                logger.error(
                    "Database message missing for delivery",
                    channel=raw_post.channel,
                    post_id=raw_post.post_id,
                    db_id=message_db_id,
                )
                return

            # Check spam threshold blocking using configured score source
            block_source: str = config.ad_detection.blocking.source
            block_threshold = config.ad_detection.blocking.threshold
            block_score = db_message.spam_score
            block_reason: str | None = None

            if block_source == "ml" and raw_post.event_type != "unsupported_notice":
                has_media = (
                    bool(raw_post.media)
                    or (db_message.photo_count > 0 if db_message else False)
                    or (db_message.photo_data is not None if db_message else False)
                )
                clean_text = normalize_analysis_text(
                    raw_post.text or (db_message.content if db_message else "")
                )
                is_insufficient_text = False
                if has_media:
                    if len(clean_text) < 50:
                        is_insufficient_text = True
                    else:
                        text_without_tags = re.sub(r"#[^\s#@]+|@[^\s#@]+", "", clean_text)
                        text_without_tags = re.sub(r"[^\w\s]", "", text_without_tags).strip()
                        if not text_without_tags:
                            is_insufficient_text = True

                if is_insufficient_text:
                    block_source = "scoring"
                    block_threshold = config.ad_detection.spam_threshold
                    block_score = db_message.spam_score
                    block_reason = "ml_abstained_insufficient_text"
                    logger.info(
                        "ML abstained due to insufficient text with media; fallback to scoring",
                        channel=raw_post.channel,
                        post_id=raw_post.post_id,
                        spam_score=block_score,
                        threshold=block_threshold,
                        decision_source="scoring",
                        reason="ml_abstained_insufficient_text",
                    )
                else:
                    ml_score = await self._get_ml_ad_probability(db_message.id)
                    if ml_score is None:
                        block_source = "scoring"
                        block_threshold = config.ad_detection.spam_threshold
                        block_score = db_message.spam_score
                        block_reason = "ml_prediction_missing"
                        logger.warning(
                            "ML blocking source selected but prediction missing, fallback to scoring",
                            channel=raw_post.channel,
                            post_id=raw_post.post_id,
                            db_id=db_message.id,
                            decision_source="scoring",
                            reason="ml_prediction_missing",
                            spam_score=block_score,
                            threshold=block_threshold,
                        )
                    else:
                        block_score = ml_score

            if raw_post.event_type != "unsupported_notice" and block_score >= block_threshold:
                log_extra: dict[str, Any] = {
                    "channel": raw_post.channel,
                    "post_id": raw_post.post_id,
                    "score_source": block_source,
                    "decision_source": block_source,
                    "score_value": f"{block_score:.2f}",
                    "threshold": block_threshold,
                }
                if block_reason:
                    log_extra["reason"] = block_reason
                logger.info("Post delivery blocked by spam threshold", **log_extra)
                metric_extra: dict[str, Any] = {
                    "metric_type": "delivery_outcome",
                    "outcome": "skipped_spam_threshold",
                    "source": raw_post.source,
                    "channel": raw_post.channel,
                    "post_id": raw_post.post_id,
                    "score_source": block_source,
                    "decision_source": block_source,
                    "blocked_score": round(block_score, 4),
                    "threshold": round(block_threshold, 4),
                }
                if block_reason:
                    metric_extra["reason"] = block_reason
                log_metric("Delivery skipped by spam threshold", **metric_extra)
                return

            # Get only users subscribed to this specific source
            target_user_ids = await self.user_service.get_active_subscribers(source_id=source_id)

            if not target_user_ids:
                logger.debug(
                    "No active subscribers for source",
                    source_id=source_id,
                    channel=raw_post.channel,
                    post_id=raw_post.post_id,
                )
                log_metric(
                    "Delivery skipped: no subscribers",
                    metric_type="delivery_outcome",
                    outcome="skipped_no_subscribers",
                    source=raw_post.source,
                    channel=raw_post.channel,
                    post_id=raw_post.post_id,
                )
                return

            logger.info(
                "Delivering post to source subscribers",
                channel=raw_post.channel,
                post_id=raw_post.post_id,
                subscribers_count=len(target_user_ids),
            )

            # Calculate message embedding for interest matching
            msg_embedding: list[float] | None = None
            if (
                raw_post.event_type != "unsupported_notice"
                and config.vector_store.embeddings.enabled
                and raw_post.text
            ):
                clean_post_text = normalize_analysis_text(raw_post.text)
                if len(clean_post_text) >= config.recommendations.min_preference_length:
                    try:
                        embedding_array = vectorizer.get_embedding(clean_post_text)
                        msg_embedding = embedding_array.tolist()
                    except Exception as e:
                        logger.warning(
                            "Failed to get embedding",
                            error=str(e),
                            channel=raw_post.channel,
                            post_id=raw_post.post_id,
                        )

            logger.info(
                f"Delivering post to {len(target_user_ids)} subscribers",
                channel=raw_post.channel,
                post_id=raw_post.post_id,
            )

            # Deliver to each user
            for user_id in target_user_ids:
                try:
                    await self._deliver_to_user(
                        raw_post, source_info, user_id, msg_embedding, db_message
                    )
                except Exception as e:
                    error_type = self._normalize_error_type(e)
                    logger.error(
                        "Failed to deliver post to user",
                        user_id=user_id,
                        channel=raw_post.channel,
                        post_id=raw_post.post_id,
                        error=str(e),
                        error_type=error_type,
                    )
                    log_metric(
                        "Delivery failed",
                        metric_type="delivery_outcome",
                        outcome="failed_unhandled",
                        source=raw_post.source,
                        channel=raw_post.channel,
                        post_id=raw_post.post_id,
                        error_type=error_type,
                    )

        except Exception as e:
            logger.error(
                "Post delivery failed",
                channel=raw_post.channel,
                post_id=raw_post.post_id,
                error=str(e),
            )

    async def _deliver_to_user(
        self,
        raw_post: RawPost,
        source_info: "SourceInfo",
        user_id: int,
        msg_embedding: list[float] | None,
        db_message: Message | None,
    ) -> None:
        """Deliver post to a specific user."""
        delivery_started_at = perf_counter()
        bot = get_aiogram_bot()
        if not bot:
            logger.error(
                "Bot not available for delivery",
                user_id=user_id,
                channel=raw_post.channel,
                post_id=raw_post.post_id,
            )
            total_ms = int((perf_counter() - delivery_started_at) * 1000)
            log_metric(
                "Delivery failed: bot unavailable",
                metric_type="delivery_outcome",
                outcome="failed_bot_unavailable",
                source=raw_post.source,
                channel=raw_post.channel,
                post_id=raw_post.post_id,
                error_type="bot_unavailable",
            )
            log_metric(
                "Delivery latency",
                metric_type="delivery_latency",
                source=raw_post.source,
                channel=raw_post.channel,
                post_id=raw_post.post_id,
                outcome="failed_bot_unavailable",
                total_ms=total_ms,
            )
            return

        logger.info(
            "Sending message to user",
            user_id=user_id,
            channel=raw_post.channel,
            post_id=raw_post.post_id,
        )

        if raw_post.event_type == "unsupported_notice":
            await self._send_unsupported_notice(bot, user_id, raw_post)
            return

        # Calculate interest level
        interest_level = await self._calculate_interest_level(
            user_id, msg_embedding, raw_post.channel, raw_post.post_id
        )

        # Check for foreign language filter
        # Rule: if text is long enough and has NO russian letters, and filter is enabled
        if raw_post.text and len(raw_post.text) > config.content.non_russian_filter_min_length:
            user_filter_enabled = await self.user_service.get_filter_non_russian(user_id)
            if user_filter_enabled:
                import re

                if not re.search(r"[а-яА-ЯёЁ]", raw_post.text):
                    logger.info(
                        "Post filtered: non-Russian long text",
                        user_id=user_id,
                        channel=raw_post.channel,
                        post_id=raw_post.post_id,
                        text_len=len(raw_post.text),
                    )
                    total_ms = int((perf_counter() - delivery_started_at) * 1000)
                    log_metric(
                        "Delivery skipped: non-Russian filter",
                        metric_type="delivery_outcome",
                        outcome="skipped_non_russian",
                        source=raw_post.source,
                        channel=raw_post.channel,
                        post_id=raw_post.post_id,
                    )
                    log_metric(
                        "Delivery latency",
                        metric_type="delivery_latency",
                        source=raw_post.source,
                        channel=raw_post.channel,
                        post_id=raw_post.post_id,
                        outcome="skipped_non_russian",
                        total_ms=total_ms,
                    )
                    return

        # Prepare content
        content, is_truncated, is_short_video, clean_text_len = await self._prepare_content(
            raw_post, source_info, interest_level, db_message, user_id=user_id
        )

        # Determine Button Visibility (Admin Hybrid Logic)
        keyboard = None
        if user_id == config.telegram.admin_id:
            keyboard = await self._get_admin_keyboard_logic(db_message, clean_text_len)

        # Send based on media type
        try:
            send_started_at = perf_counter()
            send_outcome = await self._send_content(
                bot,
                user_id,
                raw_post,
                content,
                db_message,
                is_truncated,
                is_short_video,
                clean_text_len,
                keyboard=keyboard,
                source_info=source_info,
            )
            send_ms = int((perf_counter() - send_started_at) * 1000)
            total_ms = int((perf_counter() - delivery_started_at) * 1000)
            log_metric(
                "Delivery outcome",
                metric_type="delivery_outcome",
                outcome=send_outcome,
                source=raw_post.source,
                channel=raw_post.channel,
                post_id=raw_post.post_id,
                has_media=bool(raw_post.media),
                media_count=len(raw_post.media),
            )
            log_metric(
                "Delivery latency",
                metric_type="delivery_latency",
                source=raw_post.source,
                channel=raw_post.channel,
                post_id=raw_post.post_id,
                outcome=send_outcome,
                send_ms=send_ms,
                total_ms=total_ms,
            )
        except TelegramRetryAfter as e:
            # Handle flood control
            await self._handle_flood_control(user_id, e.retry_after)
            total_ms = int((perf_counter() - delivery_started_at) * 1000)
            log_metric(
                "Delivery postponed by flood control",
                metric_type="delivery_outcome",
                outcome="postponed_retry_after",
                source=raw_post.source,
                channel=raw_post.channel,
                post_id=raw_post.post_id,
                error_type="retry_after",
                retry_after=e.retry_after,
            )
            log_metric(
                "Delivery latency",
                metric_type="delivery_latency",
                source=raw_post.source,
                channel=raw_post.channel,
                post_id=raw_post.post_id,
                outcome="postponed_retry_after",
                total_ms=total_ms,
            )
        except Exception as e:
            error_type = self._normalize_error_type(e)
            logger.error(
                "Failed to send content to user",
                user_id=user_id,
                error=str(e),
                error_type=error_type,
                post_id=raw_post.post_id,
                channel=raw_post.channel,
            )
            total_ms = int((perf_counter() - delivery_started_at) * 1000)
            log_metric(
                "Delivery failed",
                metric_type="delivery_outcome",
                outcome="failed_send_exception",
                source=raw_post.source,
                channel=raw_post.channel,
                post_id=raw_post.post_id,
                error_type=error_type,
            )
            log_metric(
                "Delivery latency",
                metric_type="delivery_latency",
                source=raw_post.source,
                channel=raw_post.channel,
                post_id=raw_post.post_id,
                outcome="failed_send_exception",
                total_ms=total_ms,
            )

    async def _calculate_interest_level(
        self, user_id: int, msg_embedding: list[float] | None, channel: str, post_id: str
    ) -> str:
        """Calculate interest level for user."""
        if msg_embedding is None:
            return "—"

        try:
            prefs = await self.user_service.get_user_preferences(user_id)
            avoidances = await self.user_service.get_user_avoidances(user_id)
            if not prefs and not avoidances:
                return "—"

            import numpy as np

            msg_emb = np.array(msg_embedding, dtype=np.float32)
            score = self.recsys_service.compute_interest_score(
                content_vector=msg_emb,
                user_vectors=prefs,
                avoidance_vectors=avoidances,
            )

            return score.format_display()
        except Exception as e:
            logger.warning(
                "Interest calculation failed",
                user_id=user_id,
                channel=channel,
                post_id=post_id,
                error=str(e),
            )
            return "—"

    def _is_failed_video_post(self, raw_post: RawPost) -> bool:
        """Detect if post is a failed video upload (marker present + 1 image)."""
        if not raw_post.text or "Video is too big" not in raw_post.text:
            return False

        image_count = sum(1 for m in raw_post.media if m.type == "image")
        video_count = sum(1 for m in raw_post.media if m.type == "video")

        return image_count == 1 and video_count == 0

    @staticmethod
    def _ensure_original_link_at_end(content: str, post_url: str | None) -> str:
        """
        Remove raw source link from message body if it is on a line by itself.

        Preserves the formatted 'Оригинал поста' link in the metadata block.
        """
        normalized_post_url = normalize_telegram_url(post_url) if post_url else None
        if not normalized_post_url:
            return content

        escaped_url = re.escape(normalized_post_url)
        content_without_link = re.sub(rf"(?m)^\s*{escaped_url}\s*$\n?", "", content)
        return content_without_link.rstrip()

    @staticmethod
    def cleanup_display_body(text: str, source_info: "SourceInfo") -> tuple[str, str]:
        """Return display-only body and confidently recognized forwarded metadata."""
        soup = BeautifulSoup(text, "html.parser")
        username = source_info.username or ""
        if username:
            pattern = re.compile(rf"(#[\w]+)@{re.escape(username)}(?![\w@])", re.IGNORECASE)
            for node in list(soup.find_all(string=True)):
                node.replace_with(pattern.sub(r"\1", str(node)))

        # Keep block markup intact; only complete standalone fragments are removable.
        lines = re.split(
            r"(\r?\n|<br\s*/?>|(?<=</p>)|(?<=</div>)|(?=<p[ >])|(?=<div[ >]))",
            soup.decode_contents().strip(),
        )
        lines = [line for line in lines if line]
        if not lines:
            return "", ""
        forwarded = ""
        first = BeautifulSoup(lines[0], "html.parser")
        match = re.fullmatch(r"Forwarded From[ \t]+(.+)", first.get_text().strip())
        if (
            match
            and first.decode_contents() == lines[0]
            and all(
                tag.name in {"a", "b", "strong", "i", "em", "p", "div"}
                and (tag.name not in {"p", "div"} or not tag.attrs)
                for tag in first.find_all(True)
            )
        ):
            anchors = first.find_all("a")
            name = match.group(1).strip()
            if not anchors:
                forwarded = escape_html(name)
            elif len(anchors) == 1 and anchors[0].get_text().strip() == name:
                href = str(anchors[0].get("href", ""))
                try:
                    safe_url = PostDeliveryService._safe_source_url(href)
                except ValueError:
                    safe_url = None
                if safe_url:
                    forwarded = f'<a href="{escape_html_attribute(safe_url, quote=True)}">{escape_html(name)}</a>'
            if forwarded:
                lines.pop(0)

        while lines and (not lines[-1].strip() or lines[-1].startswith("<br")):
            lines.pop()
        if lines:
            last = BeautifulSoup(f"<div>{lines[-1]}</div>", "html.parser").find("div")
            assert last is not None
            signature = last.get_text().strip()
            # Only decorative emoji prefixes, never punctuation such as '#'.
            signature = (
                re.sub(r"^[\s\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]+", "", signature)
                .removeprefix("@")
                .casefold()
            )
            identities = {value.casefold() for value in (source_info.title, username) if value}
            if (
                signature in identities
                and last.decode_contents() == lines[-1]
                and all(
                    tag.name in {"a", "b", "strong", "i", "em", "span", "p", "div"}
                    and (tag.name not in {"p", "div"} or not tag.attrs)
                    for tag in last.find_all(True)
                )
            ):
                lines.pop()
        while lines and (not lines[0].strip() or lines[0].startswith("<br")):
            lines.pop(0)
        return "".join(lines).strip(), forwarded

    @staticmethod
    def _safe_source_url(post_url: str | None) -> str | None:
        """Normalize a public HTTP(S) source link for message markup."""
        normalized = normalize_telegram_url(post_url) if post_url else None
        parsed = urlparse(normalized) if normalized else None
        if (
            parsed is None
            or parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            return None
        return normalized

    @staticmethod
    def _render_unsupported_notice(raw_post: RawPost) -> str:
        """Render the compact non-rich notice for an unsupported Telegram post."""
        source_url = PostDeliveryService._safe_source_url(raw_post.url)
        if not source_url:
            raise ValueError("Unsupported notice has no safe source URL")
        identity = f"{escape_html(raw_post.channel)}/{escape_html(raw_post.post_id)}"
        safe_url = escape_html_attribute(source_url, quote=True)
        return (
            f'{identity} {UNSUPPORTED_MESSAGE_NOTICE}\n\n🔗 <a href="{safe_url}">Оригинал поста</a>'
        )

    async def _send_unsupported_notice(self, bot: Bot, user_id: int, raw_post: RawPost) -> None:
        """Send one compact notice and record the actual Bot API outcome."""
        content = self._render_unsupported_notice(raw_post)
        try:
            sent = await bot.send_message(
                chat_id=user_id,
                text=content,
                parse_mode="HTML",
                link_preview_options=LinkPreviewOptions(is_disabled=True),
            )
        except Exception as exc:
            log_metric(
                "Telegram unsupported delivery failed",
                metric_type="telegram_unsupported",
                event="telegram_unsupported_delivery_failed",
                channel=raw_post.channel,
                post_id=raw_post.post_id,
                error_type=self._normalize_error_type(exc),
            )
            raise
        log_metric(
            "Telegram unsupported delivery succeeded",
            metric_type="telegram_unsupported",
            event="telegram_unsupported_delivery_succeeded",
            channel=raw_post.channel,
            post_id=raw_post.post_id,
            telegram_message_id=getattr(sent, "message_id", None),
        )

    @staticmethod
    def _remove_source_url_from_body(content: str, post_url: str | None) -> str:
        """Reserve the normalized source URL for the canonical metadata link."""
        normalized = PostDeliveryService._safe_source_url(post_url)
        if not normalized:
            return content
        soup = BeautifulSoup(content, "html.parser")
        for anchor in list(soup.find_all("a")):
            href = anchor.get("href")
            if isinstance(href, str) and normalize_telegram_url(href) == normalized:
                anchor.unwrap()
        candidates = {normalized}
        if post_url:
            candidates.add(post_url)
        for node in list(soup.find_all(string=True)):
            value = str(node)
            for candidate in candidates:
                value = re.sub(rf"(?<!\S){re.escape(candidate)}(?!\S)", "", value)
            node.replace_with(value)
        return soup.decode_contents().strip()

    @staticmethod
    def _cleanup_failed_video_artifacts(text: str) -> str:
        """
        Remove placeholder artifacts for oversized Telegram videos.

        RSS can contain a `Video is too big` blockquote that degrades into an empty quote marker.
        """
        if not text:
            return text

        if "Video is too big" not in text and "<blockquote" not in text:
            return text

        soup = BeautifulSoup(text, "html.parser")
        for blockquote in list(soup.find_all("blockquote")):
            blockquote_text = re.sub(r"\s+", " ", blockquote.get_text(" ", strip=True)).strip()
            if "video is too big" in blockquote_text.lower():
                blockquote.decompose()
                continue
            if not blockquote_text:
                blockquote.decompose()

        cleaned = soup.decode_contents()
        cleaned = re.sub(r"(?i)\bVideo is too big\b", "", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    @staticmethod
    def _album_text_link_preview_options(
        partial_album: bool, preview_url: str | None
    ) -> LinkPreviewOptions:
        """
        Build link preview options for text sent after media group.

        If album delivery is partial, keep preview enabled to give direct path to original post.
        """
        if partial_album and preview_url:
            return LinkPreviewOptions(is_disabled=False, url=preview_url)
        return LinkPreviewOptions(is_disabled=True)

    @staticmethod
    def _media_download_limit(media_type: str) -> int:
        """Return conservative download limit for media fallback."""
        if media_type == "video":
            return 50 * 1024 * 1024
        return 15 * 1024 * 1024

    @staticmethod
    def _has_direct_media_extension(url: str, media_type: str) -> bool:
        """Check if URL path looks like a direct media file."""
        path = urlparse(url).path.lower()
        photo_exts = (".jpg", ".jpeg", ".png", ".webp", ".gif")
        video_exts = (".mp4", ".mov", ".m4v", ".webm")
        if media_type == "video":
            return path.endswith(video_exts)
        return path.endswith(photo_exts)

    @classmethod
    def _matches_expected_media_content_type(
        cls, media_type: str, content_type: str, url: str
    ) -> bool:
        """Validate content type against expected media kind."""
        normalized = content_type.split(";", 1)[0].strip().lower()
        if media_type == "video":
            if normalized.startswith("video/"):
                return True
        else:
            if normalized.startswith("image/"):
                return True

        if normalized in {"application/octet-stream", "binary/octet-stream"}:
            return cls._has_direct_media_extension(url, media_type)

        return False

    @classmethod
    def _should_force_media_download(cls, host: str) -> bool:
        """Return True for hosts that are known to fail Telegram URL fetches."""
        normalized_host = host.lower().rstrip(".")
        return any(
            normalized_host == suffix or normalized_host.endswith(f".{suffix}")
            for suffix in cls.FORCE_DOWNLOAD_HOST_SUFFIXES
        )

    @staticmethod
    def _safe_url_label(url: str) -> str:
        """Return only scheme and hostname for safe media URL logging."""
        parsed = urlparse(url)
        host = parsed.hostname or "invalid"
        return f"{parsed.scheme}://{host}"

    @staticmethod
    async def _resolve_public_media_target(url: str) -> tuple[str, str, str] | None:
        """Resolve a public URL once and return a pinned request URL, SNI, and Host."""
        try:
            parsed = urlparse(url)
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError:
            return None
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            return None

        try:
            addresses = [ipaddress.ip_address(parsed.hostname)]
        except ValueError:
            try:
                resolved = await asyncio.to_thread(
                    socket.getaddrinfo,
                    parsed.hostname,
                    port,
                    type=socket.SOCK_STREAM,
                )
            except socket.gaierror:
                return None
            addresses = list(dict.fromkeys(ipaddress.ip_address(item[4][0]) for item in resolved))

        if not addresses or not all(address.is_global for address in addresses):
            return None

        address = sorted(addresses, key=lambda item: item.version)[0]
        connect_host = f"[{address}]" if address.version == 6 else str(address)
        connect_netloc = (
            f"{connect_host}:{parsed.port}" if parsed.port is not None else connect_host
        )
        connect_url = parsed._replace(netloc=connect_netloc, fragment="").geturl()
        return connect_url, parsed.hostname, parsed.netloc

    @classmethod
    async def _is_safe_public_media_url(cls, url: str) -> bool:
        """Reject credentials and non-public destinations before media requests."""
        return await cls._resolve_public_media_target(url) is not None

    @asynccontextmanager
    async def _stream_media_response(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
    ) -> AsyncIterator[httpx.Response]:
        """Stream a media response through a bounded, validated redirect chain."""
        current_url = url
        for _ in range(6):
            target = await self._resolve_public_media_target(current_url)
            if target is None:
                raise ValueError("Unsafe media URL")
            connect_url, sni_hostname, host_header = target
            request_headers = {
                **(headers or {}),
                "Host": host_header,
                "Connection": "close",
            }
            async with self._media_http_client.stream(
                method,
                connect_url,
                headers=request_headers,
                extensions={"sni_hostname": sni_hostname},
            ) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("Media redirect is missing Location")
                    current_url = urljoin(current_url, location)
                    continue
                yield response
                return
        raise ValueError("Too many media redirects")

    async def _should_send_media_by_url(self, media_type: str, url: str) -> bool:
        """Check whether Telegram is likely to accept media by URL directly."""
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return False

        blocked_hosts = {
            "x.com",
            "www.x.com",
            "twitter.com",
            "www.twitter.com",
            "t.me",
            "telegram.me",
        }
        host = parsed.netloc.lower()
        if host in blocked_hosts:
            return False
        if self._should_force_media_download(host):
            return False

        for method in ("HEAD", "GET"):
            headers = {"Range": "bytes=0-0"} if method == "GET" else {}
            try:
                async with self._stream_media_response(method, url, headers) as response:
                    if method == "HEAD" and response.status_code in {405, 501}:
                        continue
                    if response.status_code not in {200, 206}:
                        return False

                    content_type = response.headers.get("content-type", "")
                    if content_type and not self._matches_expected_media_content_type(
                        media_type, content_type, url
                    ):
                        return False

                    content_length = response.headers.get("content-length")
                    if content_length and int(content_length) > self._media_download_limit(
                        media_type
                    ):
                        return False

                    return bool(content_type) or self._has_direct_media_extension(url, media_type)
            except (ValueError, httpx.HTTPError):
                if method == "GET":
                    return False

        return False

    async def _send_downloaded_single_media(
        self,
        bot: Bot,
        user_id: int,
        media_type: str,
        media_bytes: bytes,
        content: str,
        reply_markup: InlineKeyboardMarkup | None,
    ) -> None:
        """Send a downloaded single media file."""
        if media_type == "photo":
            await bot.send_photo(
                chat_id=user_id,
                photo=BufferedInputFile(media_bytes, filename="photo.jpg"),
                caption=content,
                parse_mode="HTML",
                reply_markup=reply_markup,
            )
            return

        await bot.send_video(
            chat_id=user_id,
            video=BufferedInputFile(media_bytes, filename="video.mp4"),
            caption=content,
            parse_mode="HTML",
            reply_markup=reply_markup,
        )

    def _build_input_media(
        self,
        media_type: str,
        media_payload: str | BufferedInputFile,
        caption: str | None,
    ) -> InputMediaType:
        """Build aiogram input media item."""
        if media_type == "photo":
            return InputMediaPhoto(media=media_payload, caption=caption, parse_mode="HTML")
        return InputMediaVideo(media=media_payload, caption=caption, parse_mode="HTML")

    async def _prepare_album_media_group(
        self,
        media_items: list[tuple[str, str]],
        use_separate_text: bool,
        content: str,
        force_download: bool = False,
    ) -> tuple[list[InputMediaType], int]:
        """Prepare media group with direct URLs where safe and bytes fallback otherwise."""
        prepared_group: list[InputMediaType] = []
        downloaded_items = 0

        for index, (media_type, media_url) in enumerate(media_items[:10]):
            item_caption = None
            if not use_separate_text and index == 0:
                item_caption = content

            use_url = False
            if not force_download:
                use_url = await self._should_send_media_by_url(media_type, media_url)

            if use_url:
                prepared_group.append(self._build_input_media(media_type, media_url, item_caption))
                continue

            media_bytes = await self._download_media(media_url, media_type)
            if not media_bytes:
                continue

            downloaded_items += 1
            filename = f"m{index}.jpg" if media_type == "photo" else f"m{index}.mp4"
            media_obj = BufferedInputFile(media_bytes, filename=filename)
            prepared_group.append(self._build_input_media(media_type, media_obj, item_caption))

        return prepared_group, downloaded_items

    async def _prepare_content(
        self,
        raw_post: RawPost,
        source_info: "SourceInfo",
        interest_level: str,
        db_message: Message | None,
        user_id: int | None = None,
    ) -> tuple[str, bool, bool, int]:
        """Prepare content for sending. Returns (content, is_truncated, is_short_video, clean_text_len)."""

        # Get metadata from message if available
        extra = db_message.extra_data or {} if db_message else {}
        spam_score = db_message.spam_score if db_message else 0.0
        meme_score = db_message.meme_score if db_message else 0.0
        content_type = db_message.content_type if db_message else "text"

        is_admin = user_id is not None and user_id == config.telegram.admin_id

        diagnostics = config.delivery.diagnostics
        show = diagnostics.show

        # Fetch p_ad only when the diagnostic value will be displayed.
        ml_p_ad = 0.0
        if is_admin and diagnostics.enabled and show.ml_ad_probability and db_message:
            try:
                async with get_session() as session:
                    stmt = select(ModelPrediction.p_ad).where(
                        ModelPrediction.post_id == db_message.id
                    )
                    result = await session.execute(stmt)
                    ml_p_ad = result.scalar() or 0.0
            except Exception as e:
                logger.warning("Failed to fetch p_ad for display", error=str(e))
        ad_reasons = extra.get("ad_reasons", [])
        meme_reasons = extra.get("meme_reasons", [])

        # Detect failed video upload
        is_failed_video = self._is_failed_video_post(raw_post)

        # Type icons
        type_icons = {
            "hard promo": "🔥📢",
            "promo": "📢",
            "meme": "🎭",
            "longread": "📚",
            "text": "📝",
        }
        icon = type_icons.get(content_type, "📄")

        # Prepare metadata block
        meta_block = ""
        if is_admin and diagnostics.enabled:
            meta_lines: list[str] = []

            score_parts: list[str] = []
            if show.ad_score:
                score_parts.append(f"📊 Ad: <b>{spam_score:.2f}</b>")
            if show.meme_score:
                score_parts.append(f"🎭 Meme: <b>{meme_score:.2f}</b>")
            if show.ml_ad_probability and ml_p_ad >= config.ad_detection.training.uncertain_high:
                score_parts.append(f"🤖 p_ad: <b>{ml_p_ad:.2f}</b>")
            if score_parts:
                meta_lines.append(" | ".join(score_parts))

            type_parts: list[str] = []
            if show.content_type:
                type_parts.append(f"{icon} Type: <b>{escape_html(content_type.capitalize())}</b>")
            if show.match and interest_level != "—":
                type_parts.append(f"⭐ Match: <b>{escape_html(interest_level)}</b>")
            if show.duplicate and extra.get("semantic_duplicate"):
                type_parts.append("♻️ <b>clone</b>")
            if type_parts:
                meta_lines.append(" | ".join(type_parts))

            if show.scoring_reasons:
                ad_signals = ", ".join(ad_reasons[:6]) if ad_reasons else "—"
                meme_signals = ", ".join(meme_reasons[:6]) if meme_reasons else "—"
                meta_lines.append(
                    f"🧠 Ad: {escape_html(ad_signals)} | Meme: {escape_html(meme_signals)}"
                )

            meta_block = "\n".join(meta_lines)

        # Media accounting (video_count also drives is_short_video)
        failed_video_count = len(re.findall(r"(?i)\bvideo is too big\b", raw_post.text or ""))
        total_images = sum(1 for m in raw_post.media if m.type == "image")
        normal_videos = sum(1 for m in raw_post.media if m.type == "video")

        video_count = 0
        if raw_post.media or failed_video_count > 0 or is_failed_video:
            media_parts = []
            if failed_video_count > 0:
                failed_previews = min(failed_video_count, total_images)
                actual_images = max(0, total_images - failed_previews)
                preview_videos = failed_video_count
            elif is_failed_video:
                actual_images = 0
                preview_videos = 1
            else:
                actual_images = total_images
                preview_videos = 0

            video_count = normal_videos + preview_videos

            if actual_images > 0:
                media_parts.append(f"photo ({actual_images})" if actual_images > 1 else "photo")
            if normal_videos > 0:
                media_parts.append(f"video ({normal_videos})" if normal_videos > 1 else "video")
            if preview_videos > 0:
                media_parts.append(
                    f"video ({preview_videos}) [превью]" if preview_videos > 1 else "video [превью]"
                )

            # Shown only when it explains an incomplete publication
            # (unavailable video previews), for admins and users alike.
            if media_parts and config.delivery.ui.media_status and preview_videos > 0:
                media_line = f"📎 <b>Медиа:</b> {' | '.join(media_parts)}"
                meta_block = f"{meta_block}\n{media_line}" if meta_block else media_line

        # Text processing
        text = raw_post.text or ""

        # Sanitize HTML (remove unsupported tags/attributes)
        text = sanitize_html(text)
        # Normalize Telegram preview links inside content
        text = re.sub(r"(https?://t\.me)/s/", r"\1/", text)
        text = self._remove_source_url_from_body(text, raw_post.url)
        # Clean failed-video placeholders that can leave an empty quote marker in Telegram
        text = self._cleanup_failed_video_artifacts(text)

        # Special casing for video-only posts with very short text
        clean_text_len = len(normalize_analysis_text(text))

        is_short_video = clean_text_len < 130 and video_count == 1

        display_body, forwarded = self.cleanup_display_body(raw_post.text or "", source_info)
        text = sanitize_html(display_body)
        text = re.sub(r"(https?://t\.me)/s/", r"\1/", text)
        text = self._remove_source_url_from_body(text, raw_post.url)
        text = self._cleanup_failed_video_artifacts(text)

        # Clean potential garbage URLs at end of text
        text = re.sub(
            r"https?://\S+\.(?:jpg|png|gif|jpeg)\s*$", "", text, flags=re.IGNORECASE
        ).strip()

        # Assemble the complete canonical message. Renderers own all truncation.
        safe_title = escape_html(source_info.title)[:30]
        header_html = f"📢 <b>{safe_title}</b>"
        normalized_post_url = self._safe_source_url(raw_post.url)
        if normalized_post_url and config.delivery.ui.original_link:
            safe_post_url = escape_html_attribute(normalized_post_url, quote=True)
            header_html += f' · <a href="{safe_post_url}">↗ пост</a>'
        if forwarded:
            header_html += f"\n↪ {forwarded}"

        # Convert formatting (safeguard for mixed content)
        content = convert_markdown_to_html(text)

        # Assemble final message (meta_block may be empty for non-admin users)
        full_content = (
            f"{header_html}\n\n{meta_block}\n\n{content}"
            if text
            else f"{header_html}\n\n{meta_block}"
        )
        full_content = re.sub(r"\n{3,}", "\n\n", full_content).rstrip()
        return full_content, False, is_short_video, clean_text_len

    @staticmethod
    def _rich_enabled() -> bool:
        """Return whether rich delivery is globally enabled."""
        return config.delivery.rich_message_mode == "on"

    @staticmethod
    def _rich_is_beneficial(
        content: str,
        media_count: int,
        *,
        album_needs_separate_text: bool,
    ) -> bool:
        """Use rich transport only when it avoids a legacy limit or extra message."""
        text_length = visible_text_length(content)
        if media_count == 0:
            return text_length > LEGACY_TEXT_LIMIT
        if media_count == 1:
            return text_length > LEGACY_CAPTION_LIMIT
        return 2 <= media_count <= 10 and album_needs_separate_text

    @staticmethod
    def _record_delivery_event(
        event: str,
        *,
        delivery_mode: str,
        media_count: int,
        rendered_text_length: int,
        fallback_reason: str | None = None,
        prepared_media_count: int | None = None,
        legacy_outcome: str | None = None,
    ) -> None:
        """Emit low-cardinality delivery telemetry without content or URLs."""
        log_metric(
            event,
            metric_type="rich_delivery",
            event=event,
            delivery_mode=delivery_mode,
            media_count=media_count,
            prepared_media_count=prepared_media_count,
            rendered_text_length=rendered_text_length,
            fallback_reason=fallback_reason,
            legacy_outcome=legacy_outcome,
        )

    async def _prepare_rich_plan(
        self,
        content: str,
        media_items: list[tuple[str, str]],
        source_url: str | None = None,
    ) -> RichDeliveryPlan:
        """Prepare validated URL or bounded-upload bindings before the send call."""
        bindings: list[InputRichMessageMedia] = []
        kinds: list[str] = []
        for source_index, (media_type, media_url) in enumerate(media_items[:10]):
            payload: str | BufferedInputFile
            if await self._should_send_media_by_url(media_type, media_url):
                payload = media_url
            else:
                media_bytes = await self._download_media(media_url, media_type)
                if not media_bytes:
                    continue
                suffix = "jpg" if media_type == "photo" else "mp4"
                payload = BufferedInputFile(media_bytes, filename=f"m{source_index}.{suffix}")

            media = (
                InputMediaPhoto(media=payload)
                if media_type == "photo"
                else InputMediaVideo(media=payload)
            )
            binding_id = f"m{len(bindings)}"
            bindings.append(InputRichMessageMedia(id=binding_id, media=media))
            kinds.append(media_type)

        if media_items and len(bindings) != len(media_items):
            raise ValueError("Not all rich media could be prepared")
        return build_rich_plan(
            content,
            bindings,
            kinds,
            source_url=source_url if config.delivery.ui.original_link else None,
        )

    @staticmethod
    def _restore_rich_body_structure(
        content: str, raw_post: RawPost, source_info: "SourceInfo | None" = None
    ) -> str:
        """Restore source block boundaries only for the rich renderer."""
        sections = content.split("\n\n", 2)
        if len(sections) < 2 or not raw_post.text:
            return content

        body = raw_post.text
        if source_info is not None:
            body, _ = PostDeliveryService.cleanup_display_body(body, source_info)
        body = sanitize_rich_text_html(body)
        body = convert_markdown_to_html(body)
        body = re.sub(r"(https?://t\.me)/s/", r"\1/", body)
        body = PostDeliveryService._remove_source_url_from_body(body, raw_post.url)
        body = PostDeliveryService._cleanup_failed_video_artifacts(body)
        body = re.sub(
            r"https?://\S+\.(?:jpg|png|gif|jpeg)\s*$", "", body, flags=re.IGNORECASE
        ).strip()
        if len(sections) == 2 and sections[1].startswith(METADATA_LINE_PREFIXES):
            # Metadata-only message (empty body): nothing to restore.
            return content
        # ponytail: metadata lines are recognized by METADATA_LINE_PREFIXES;
        # otherwise the second chunk is already part of the body and must not
        # be kept as a section.
        if sections[1].startswith(METADATA_LINE_PREFIXES):
            return f"{sections[0]}\n\n{sections[1]}\n\n{body}"
        return f"{sections[0]}\n\n\n\n{body}"

    async def _attempt_rich_delivery(
        self,
        bot: Bot,
        user_id: int,
        content: str,
        media_items: list[tuple[str, str]],
        reply_markup: InlineKeyboardMarkup | None,
        source_url: str | None = None,
        raw_post: RawPost | None = None,
        source_info: "SourceInfo | None" = None,
    ) -> str | None:
        """Return a rich terminal status, or None when one legacy fallback is safe."""
        try:
            if raw_post is not None:
                content = self._restore_rich_body_structure(content, raw_post, source_info)
            plan = await self._prepare_rich_plan(content, media_items, source_url)
        except Exception as exc:
            reason = self._normalize_error_type(exc)
            for event in ("rich_failed", "rich_legacy_fallback"):
                try:
                    self._record_delivery_event(
                        event,
                        delivery_mode="rich",
                        media_count=len(media_items),
                        rendered_text_length=visible_text_length(content),
                        fallback_reason=reason,
                        prepared_media_count=0,
                    )
                except Exception:
                    pass
            return None

        try:
            self._record_delivery_event(
                "rich_attempted",
                delivery_mode="rich",
                media_count=len(media_items),
                prepared_media_count=plan.media_count,
                rendered_text_length=plan.rendered_text_length,
            )
        except Exception:
            pass

        try:
            await bot.send_rich_message(
                chat_id=user_id,
                rich_message=plan.rich_message,
                reply_markup=reply_markup,
            )
        except TelegramRetryAfter:
            raise
        except TelegramBadRequest as exc:
            reason = self._normalize_error_type(exc)
            for event in ("rich_rejected", "rich_legacy_fallback"):
                try:
                    self._record_delivery_event(
                        event,
                        delivery_mode="rich",
                        media_count=len(media_items),
                        prepared_media_count=plan.media_count,
                        rendered_text_length=plan.rendered_text_length,
                        fallback_reason=reason,
                    )
                except Exception:
                    pass
            return None
        except Exception as exc:
            try:
                self._record_delivery_event(
                    "rich_ambiguous_delivery",
                    delivery_mode="rich",
                    media_count=len(media_items),
                    prepared_media_count=plan.media_count,
                    rendered_text_length=plan.rendered_text_length,
                    fallback_reason=self._normalize_error_type(exc),
                )
            except Exception:
                pass
            return "rich_ambiguous_delivery"

        try:
            self._record_delivery_event(
                "rich_sent",
                delivery_mode="rich",
                media_count=len(media_items),
                prepared_media_count=plan.media_count,
                rendered_text_length=plan.rendered_text_length,
            )
        except Exception:
            pass
        return "rich_sent"

    def _legacy_result(
        self,
        outcome: str,
        *,
        rich_fallback: bool,
        media_count: int,
        rendered_text_length: int,
    ) -> str:
        """Record the legacy outcome and expose a rich-fallback status when applicable."""
        if not outcome.startswith("failed_"):
            try:
                self._record_delivery_event(
                    "legacy_sent",
                    delivery_mode="legacy",
                    media_count=media_count,
                    rendered_text_length=rendered_text_length,
                    legacy_outcome=outcome,
                )
            except Exception:
                pass
        if rich_fallback and not outcome.startswith("failed_"):
            return "rich_legacy_fallback"
        return outcome

    async def _send_content(
        self,
        bot: Bot,
        user_id: int,
        raw_post: RawPost,
        content: str,
        db_message: Message | None,
        is_truncated: bool,
        is_short_video: bool = False,
        clean_text_len: int = 0,
        keyboard: InlineKeyboardMarkup | None = None,
        source_info: "SourceInfo | None" = None,
    ) -> str:
        """Send content to user based on media type."""

        # Always generate feedback keyboard (Like/Dislike) if content is long enough
        user_keyboard = self._get_feedback_keyboard(
            db_message.id if db_message else None, content_length=clean_text_len
        )

        final_keyboard = user_keyboard

        # ADMIN ONLY: Merge with admin keyboard if provided
        if user_id == config.telegram.admin_id and keyboard:
            if final_keyboard:
                # Merge keyboards
                current_rows = list(final_keyboard.inline_keyboard)
                admin_rows = list(keyboard.inline_keyboard)
                final_keyboard = InlineKeyboardMarkup(inline_keyboard=current_rows + admin_rows)
            else:
                final_keyboard = keyboard

        media_failed = False
        fallback_preview_url = self._safe_source_url(raw_post.url)
        is_failed_video = self._is_failed_video_post(raw_post)
        media_items = [
            ("photo" if media.type == "image" else "video", media.url)
            for media in raw_post.media
            if media.type in {"image", "video"}
        ]
        total_media = len(media_items)
        use_separate_album_text = total_media > 1 and final_keyboard is not None

        rich_fallback = False
        rich_eligible = not is_failed_video and self._rich_is_beneficial(
            content,
            total_media,
            album_needs_separate_text=use_separate_album_text,
        )
        if self._rich_enabled() and rich_eligible:
            rich_outcome = await self._attempt_rich_delivery(
                bot,
                user_id,
                content,
                media_items,
                final_keyboard,
                fallback_preview_url,
                raw_post,
                source_info,
            )
            if rich_outcome is not None:
                return rich_outcome
            rich_fallback = True

        legacy_limit = (
            LEGACY_TEXT_LIMIT
            if total_media == 0 or is_failed_video or use_separate_album_text
            else LEGACY_CAPTION_LIMIT
        )
        content, is_truncated = truncate_html(content, legacy_limit)
        rendered_text_length = visible_text_length(content)

        def finish_legacy(outcome: str) -> str:
            return self._legacy_result(
                outcome,
                rich_fallback=rich_fallback,
                media_count=total_media,
                rendered_text_length=rendered_text_length,
            )

        try:
            if total_media == 0 or is_failed_video:
                # Text only or fallback for failed video
                text_only_content = content
                text_only_link_preview = LinkPreviewOptions(
                    is_disabled=not (is_truncated or media_failed)
                )
                if is_failed_video:
                    text_only_content = self._ensure_original_link_at_end(content, raw_post.url)
                    text_only_link_preview = LinkPreviewOptions(
                        is_disabled=not bool(fallback_preview_url),
                        url=fallback_preview_url,
                    )
                await bot.send_message(
                    chat_id=user_id,
                    text=text_only_content,
                    parse_mode="HTML",
                    reply_markup=final_keyboard,
                    link_preview_options=text_only_link_preview,
                )
                return self._legacy_result(
                    "sent_text_only",
                    rich_fallback=rich_fallback,
                    media_count=total_media,
                    rendered_text_length=rendered_text_length,
                )

            if total_media == 1:
                # Single media (photo or video)
                m_type, m_url = media_items[0]
                send_by_url = await self._should_send_media_by_url(m_type, m_url)
                if send_by_url:
                    try:
                        if m_type == "photo":
                            await bot.send_photo(
                                chat_id=user_id,
                                photo=m_url,
                                caption=content,
                                parse_mode="HTML",
                                reply_markup=final_keyboard,
                            )
                        else:
                            await bot.send_video(
                                chat_id=user_id,
                                video=m_url,
                                caption=content,
                                parse_mode="HTML",
                                reply_markup=final_keyboard,
                            )
                        return finish_legacy("sent_single_media")
                    except Exception as e:
                        media_bytes = await self._download_media(m_url, m_type)
                        if media_bytes:
                            logger.info(
                                "Single media URL send failed, downloaded fallback succeeded",
                                user_id=user_id,
                                channel=raw_post.channel,
                                post_id=raw_post.post_id,
                                media_type=m_type,
                                error=str(e),
                            )
                            await self._send_downloaded_single_media(
                                bot, user_id, m_type, media_bytes, content, final_keyboard
                            )
                            return finish_legacy("sent_single_media_downloaded")

                        logger.warning(
                            "Failed to deliver single media via URL and download fallback",
                            user_id=user_id,
                            channel=raw_post.channel,
                            post_id=raw_post.post_id,
                            media_type=m_type,
                            error=str(e),
                        )
                else:
                    media_bytes = await self._download_media(m_url, m_type)
                    if media_bytes:
                        logger.info(
                            "Single media sent via downloaded fallback after preflight",
                            user_id=user_id,
                            channel=raw_post.channel,
                            post_id=raw_post.post_id,
                            media_type=m_type,
                        )
                        await self._send_downloaded_single_media(
                            bot, user_id, m_type, media_bytes, content, final_keyboard
                        )
                        return finish_legacy("sent_single_media_downloaded")

                # Last resort fallback to text
                media_failed = True
                fallback_content = self._ensure_original_link_at_end(content, raw_post.url)
                await bot.send_message(
                    chat_id=user_id,
                    text=fallback_content,
                    parse_mode="HTML",
                    reply_markup=final_keyboard,
                    link_preview_options=LinkPreviewOptions(
                        is_disabled=not bool(fallback_preview_url),
                        url=fallback_preview_url,
                    ),
                )
                return finish_legacy("fallback_text_after_single_media_failure")

            # 3. Media Group (> 1 item)
            # Strategy:
            # - If we have buttons, send media without caption, then text with buttons.
            # - If NO buttons, send media with caption on first item.
            use_separate_text = final_keyboard is not None
            expected_album_items = len(media_items[:10])
            media_group, downloaded_items = await self._prepare_album_media_group(
                media_items,
                use_separate_text=use_separate_text,
                content=content,
            )

            try:
                if not media_group:
                    raise RuntimeError("No album media prepared for delivery")

                # Try sending album via URL
                sent_group = await bot.send_media_group(chat_id=user_id, media=media_group)
                partial_album = len(sent_group) != expected_album_items
                if partial_album:
                    logger.warning(
                        "Album appears partially delivered via URL",
                        user_id=user_id,
                        channel=raw_post.channel,
                        post_id=raw_post.post_id,
                        expected_items=expected_album_items,
                        sent_items=len(sent_group),
                    )
                elif downloaded_items:
                    logger.info(
                        "Media group sent with downloaded fallback items",
                        user_id=user_id,
                        channel=raw_post.channel,
                        post_id=raw_post.post_id,
                        downloaded_items=downloaded_items,
                    )

                if use_separate_text:
                    # Album succeeded, now send the text block
                    try:
                        await bot.send_message(
                            chat_id=user_id,
                            text=content,
                            parse_mode="HTML",
                            reply_markup=final_keyboard,
                            link_preview_options=self._album_text_link_preview_options(
                                partial_album=partial_album,
                                preview_url=fallback_preview_url,
                            ),
                        )
                    except Exception as msg_err:
                        logger.error(
                            "Media group sent but text message failed",
                            user_id=user_id,
                            error=str(msg_err),
                        )
                        # We don't want to re-send the album, so we just retry message once if it's a transient error
                        if isinstance(msg_err, TelegramRetryAfter):
                            await asyncio.sleep(msg_err.retry_after)
                            await bot.send_message(
                                chat_id=user_id,
                                text=content,
                                parse_mode="HTML",
                                reply_markup=final_keyboard,
                                link_preview_options=self._album_text_link_preview_options(
                                    partial_album=partial_album,
                                    preview_url=fallback_preview_url,
                                ),
                            )
                if use_separate_text:
                    return finish_legacy("sent_media_group_with_text")
                return finish_legacy("sent_media_group")

            except Exception as e:
                downloaded_group, downloaded_retry_items = await self._prepare_album_media_group(
                    media_items,
                    use_separate_text=use_separate_text,
                    content=content,
                    force_download=True,
                )

                if downloaded_group:
                    sent_group = await bot.send_media_group(chat_id=user_id, media=downloaded_group)
                    partial_album = len(downloaded_group) != expected_album_items or len(
                        sent_group
                    ) != len(downloaded_group)
                    if partial_album:
                        logger.warning(
                            "Album partially delivered after download fallback",
                            user_id=user_id,
                            channel=raw_post.channel,
                            post_id=raw_post.post_id,
                            expected_items=expected_album_items,
                            prepared_items=len(downloaded_group),
                            sent_items=len(sent_group),
                        )
                    else:
                        logger.info(
                            "Media group URL send failed, downloaded retry succeeded",
                            user_id=user_id,
                            channel=raw_post.channel,
                            post_id=raw_post.post_id,
                            downloaded_items=downloaded_retry_items,
                            error=str(e),
                        )
                    if use_separate_text:
                        await bot.send_message(
                            chat_id=user_id,
                            text=content,
                            parse_mode="HTML",
                            reply_markup=final_keyboard,
                            link_preview_options=self._album_text_link_preview_options(
                                partial_album=partial_album,
                                preview_url=fallback_preview_url,
                            ),
                        )
                        return finish_legacy("sent_media_group_downloaded_with_text")
                    return finish_legacy("sent_media_group_downloaded")

                logger.warning(
                    "Failed to deliver media group after URL and download attempts",
                    user_id=user_id,
                    channel=raw_post.channel,
                    post_id=raw_post.post_id,
                    error=str(e),
                )
                # Final fallback to text only if no media could be downloaded
                fallback_content = self._ensure_original_link_at_end(content, raw_post.url)
                await bot.send_message(
                    chat_id=user_id,
                    text=fallback_content,
                    parse_mode="HTML",
                    reply_markup=final_keyboard,
                    link_preview_options=LinkPreviewOptions(
                        is_disabled=not bool(fallback_preview_url),
                        url=fallback_preview_url,
                    ),
                )
                return finish_legacy("fallback_text_after_media_group_failure")

        except Exception as e:
            error_type = self._normalize_error_type(e)
            logger.error(
                "Failed to send content to user",
                user_id=user_id,
                error=str(e),
                error_type=error_type,
                post_id=raw_post.post_id,
                channel=raw_post.channel,
            )
            # Last resort: try text-only send and explicitly log outcome.
            try:
                last_resort_content = content
                if raw_post.media or is_failed_video:
                    last_resort_content = self._ensure_original_link_at_end(content, raw_post.url)
                    last_resort_link_preview = LinkPreviewOptions(
                        is_disabled=not bool(fallback_preview_url),
                        url=fallback_preview_url,
                    )
                else:
                    last_resort_link_preview = LinkPreviewOptions(
                        is_disabled=not (is_truncated or media_failed)
                    )
                sent = await bot.send_message(
                    chat_id=user_id,
                    text=last_resort_content,
                    parse_mode="HTML",
                    reply_markup=final_keyboard,
                    link_preview_options=last_resort_link_preview,
                )
                logger.info(
                    "Last resort text send succeeded",
                    user_id=user_id,
                    post_id=raw_post.post_id,
                    channel=raw_post.channel,
                    telegram_message_id=getattr(sent, "message_id", None),
                )
                return finish_legacy("last_resort_text")
            except Exception as last_err:
                last_error_type = self._normalize_error_type(last_err)
                logger.error(
                    "Last resort text send failed",
                    user_id=user_id,
                    post_id=raw_post.post_id,
                    channel=raw_post.channel,
                    error=str(last_err),
                    error_type=last_error_type,
                )
                return finish_legacy("failed_last_resort")

    async def _download_media(self, url: str, media_type: str | None = None) -> bytes | None:
        """Download media file from URL."""
        try:
            max_bytes = self._media_download_limit(media_type or "photo")
            async with self._stream_media_response("GET", url) as response:
                if response.status_code != 200:
                    logger.warning(
                        "Failed to download media",
                        media_url=self._safe_url_label(url),
                        status=response.status_code,
                    )
                    return None

                content_type = response.headers.get("content-type", "")
                if (
                    media_type
                    and content_type
                    and not self._matches_expected_media_content_type(media_type, content_type, url)
                ):
                    logger.warning(
                        "Downloaded media has unexpected content type",
                        media_url=self._safe_url_label(url),
                        media_type=media_type,
                        content_type=content_type,
                    )
                    return None

                content_length = response.headers.get("content-length")
                if content_length and int(content_length) > max_bytes:
                    logger.warning(
                        "Media too large for fallback download",
                        media_url=self._safe_url_label(url),
                        media_type=media_type,
                        size_bytes=int(content_length),
                        limit_bytes=max_bytes,
                    )
                    return None

                content = bytearray()
                async for chunk in response.aiter_bytes():
                    content.extend(chunk)
                    if len(content) > max_bytes:
                        logger.warning(
                            "Media download exceeded fallback limit",
                            media_url=self._safe_url_label(url),
                            media_type=media_type,
                            downloaded_bytes=len(content),
                            limit_bytes=max_bytes,
                        )
                        return None

                return bytes(content)
        except (ValueError, httpx.HTTPError) as e:
            logger.warning(
                "Error downloading media",
                media_url=self._safe_url_label(url),
                error_type=type(e).__name__,
            )
        return None

    async def _get_admin_keyboard_logic(
        self, db_message: Message | None, clean_text_len: int | None = None
    ) -> InlineKeyboardMarkup | None:
        """
        Determine if Admin buttons should be shown based on Hybrid Logic.

        Logic:
        1. 0.3 <= p_ad <= 0.7 -> Always show
        2. < 0.3 or > 0.7 -> Show with 5-10% probability
        3. Text must be >= MIN_PREFERENCE_LENGTH to be useful for training
        """
        if not db_message:
            return None

        # Calculate clean length if not provided
        if clean_text_len is None:
            text_content = db_message.content or ""
            clean_text_len = len(normalize_analysis_text(text_content))

        # Skip short texts - not useful for training
        if clean_text_len < config.recommendations.min_preference_length:
            return None

        p_ad = 0.5  # Default uncertainty

        # Fetch Prediction
        try:
            async with get_session() as session:
                stmt = select(ModelPrediction).where(ModelPrediction.post_id == db_message.id)
                result = await session.execute(stmt)
                prediction = result.scalars().first()
                if prediction:
                    p_ad = prediction.p_ad
        except Exception as e:
            logger.warning("Failed to fetch prediction for logic", error=str(e))

        show_buttons = False

        # Hybrid Logic
        uncertainty_min = config.ad_detection.admin_buttons.uncertainty_min
        uncertainty_max = config.ad_detection.admin_buttons.uncertainty_max
        random_prob = config.ad_detection.admin_buttons.random_check_probability

        if uncertainty_min <= p_ad <= uncertainty_max:
            show_buttons = True
        else:
            # Random chance check
            if random.random() < random_prob:
                show_buttons = True

        if show_buttons:
            return InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text="📢 Ad", callback_data=f"ad_label:ad:{db_message.id}"
                        ),
                        InlineKeyboardButton(
                            text="📰 NotAd", callback_data=f"ad_label:not_ad:{db_message.id}"
                        ),
                    ]
                ]
            )
        return None

    def _get_feedback_keyboard(
        self, db_msg_id: int | None, content_length: int = 0
    ) -> InlineKeyboardMarkup | None:
        """Get standard feedback keyboard (Like/Dislike)."""
        if not db_msg_id:
            return None

        # Hide feedback buttons for short posts
        if content_length < config.recommendations.min_preference_length:
            return None

        return InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="👍 Интересно", callback_data=f"like:{db_msg_id}"),
                    InlineKeyboardButton(
                        text="👎 Неинтересно", callback_data=f"dislike:{db_msg_id}"
                    ),
                ]
            ]
        )

    async def _get_message_by_db_id(self, db_id: int) -> Message | None:
        """Get message by its database primary key."""
        try:
            async with get_session() as session:
                return await session.get(Message, db_id)
        except Exception as e:
            logger.warning("Failed to get message by db_id", db_id=db_id, error=str(e))
            return None

    async def _get_ml_ad_probability(self, db_id: int) -> float | None:
        """Get ML ad probability for a message from ModelPrediction."""
        try:
            async with get_session() as session:
                stmt = select(ModelPrediction.p_ad).where(ModelPrediction.post_id == db_id)
                result = await session.execute(stmt)
                p_ad = result.scalar()
                if p_ad is None:
                    return None
                return float(p_ad)
        except Exception as e:
            logger.warning("Failed to fetch ML ad probability", db_id=db_id, error=str(e))
            return None

    async def _get_message_by_post_id(self, post_id: str, source_id: int) -> Message | None:
        """Get message by post ID and source internal ID."""
        try:
            from sqlalchemy import desc

            async with get_session() as session:
                numeric_msg_id = get_numeric_id(post_id)
                stmt = (
                    select(Message)
                    .where(
                        Message.message_id == numeric_msg_id,
                        Message.source_fk == source_id,  # Use internal source ID
                    )
                    .order_by(desc(Message.created_at))
                    .limit(1)
                )
                result = await session.execute(stmt)
                return result.scalars().first()
        except Exception as e:
            logger.warning(
                "Failed to get message",
                post_id=post_id,
                source_id=source_id,
                error=str(e),
                type=type(e).__name__,
            )
            return None

    async def _handle_flood_control(self, user_id: int, retry_after: int) -> None:
        """Handle Telegram flood control."""
        try:
            flood_until = datetime.utcnow() + timedelta(
                seconds=retry_after + config.delivery.flood_control_buffer
            )

            async with get_session() as session:
                stmt = select(User).where(User.user_id == user_id)
                result = await session.execute(stmt)
                user = result.scalar_one_or_none()

                if user:
                    user.flood_control_until = flood_until
                    await session.commit()

            logger.warning(
                "Flood control activated",
                user_id=user_id,
                retry_after=retry_after,
                flood_until=flood_until.isoformat(),
            )

            # Send notification to user
            bot = get_aiogram_bot()
            if bot:
                try:
                    await bot.send_message(
                        chat_id=user_id,
                        text=(
                            "🚫 <b>Временное ограничение уведомлений</b>\n\n"
                            f"Обнаружено превышение лимитов Telegram. "
                            f"Уведомления будут приостановлены на {retry_after + config.delivery.flood_control_buffer} секунд.\n\n"
                        ),
                        parse_mode="HTML",
                    )
                except Exception as e:
                    logger.warning(
                        "Failed to send flood notification", user_id=user_id, error=str(e)
                    )

        except Exception as e:
            logger.error("Flood control handling failed", user_id=user_id, error=str(e))

    def _truncate_html(
        self, html_content: str, max_length: int, url: str | None = None
    ) -> tuple[str, bool]:
        """Backward-compatible entry point for the shared renderer."""
        del url  # The canonical metadata already contains the source link exactly once.
        return truncate_html(html_content, max_length)


__all__ = ["PostDeliveryService"]
